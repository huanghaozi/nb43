// One fixed 12+12 executor. A separate counter per node prevents 24
// interleaved RMWs bouncing one cache line between sockets. Only the last
// arrival on a node polls the other node. Keep polling off the RMW line.
#pragma once
#include <atomic>
#include <cstdint>
namespace nbdual {
struct alignas(128) Line {std::atomic<uint32_t> value{0};};
struct Barrier {
    struct Node {Line count,arrived,released;};
    Node nodes[2];
    static void wait_for(Line& word,uint32_t epoch){
        // The other node can publish epoch+1 before we observe epoch.
        // A later release carries all earlier writes via the local RMW chain.
        while(word.value.load(std::memory_order_acquire)<epoch){
#if defined(__aarch64__)
            asm volatile("yield");
#elif defined(__x86_64__)
            asm volatile("pause");
#endif
        }
    }
    void wait(unsigned slot){
        const unsigned group=slot/12;
        auto &local=nodes[group];
        // Every increment acquires the preceding local publications.
        // A process handles at most 32 decode calls, far below wraparound.
        const uint32_t old=local.count.value.fetch_add(1,std::memory_order_acq_rel);
        const uint32_t epoch=old/12+1;
        if(old%12==11){
            local.arrived.value.store(epoch,std::memory_order_release);
            wait_for(nodes[group^1].arrived,epoch);
            local.released.value.store(epoch,std::memory_order_release);
        }else wait_for(local.released,epoch);
    }
};
}
