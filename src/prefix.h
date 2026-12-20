#pragma once
#include <atomic>
#include <cstdint>
namespace prefix {
struct alignas(128) Line {std::atomic<unsigned> n{0};};
// One call per producer per generation. Events are reused only after the
// enclosing graph barrier. 32 steps * 44 layers stays far below wraparound.
struct Event {
    Line arrivals,done;
    void publish(){
        const unsigned t=arrivals.n.fetch_add(1,std::memory_order_acq_rel)+1;
        if(t%12==0)done.n.store(t/12,std::memory_order_release);
    }
    bool ready(unsigned g)const{return done.n.load(std::memory_order_acquire)>=g;}
    void wait(unsigned g)const{
        while(!ready(g)){
#if defined(__aarch64__)
            asm volatile("yield");
#elif defined(__x86_64__)
            asm volatile("pause");
#endif
        }
    }
};
struct Phase {
    struct alignas(128) Owner {unsigned generation=0;};
    Owner owners[24];
    Event first,all[2];
    unsigned start(int slot){return ++owners[slot].generation;}
    bool ready(unsigned g)const{return all[0].ready(g)&&all[1].ready(g);}
    void wait(unsigned g)const{all[0].wait(g);all[1].wait(g);}
};
constexpr int K=3072;
struct Slice {int first,n;};
// Node A computes all of [0,K) before finishing its remaining rows.
// All cuts are complete 32-element Q8 blocks, with no redistribution.
inline Slice gate(int slot,int cut,bool front){
    if(slot>=12)return front?Slice{0,0}:Slice{cut+(slot-12)*((10752-cut)/12),(10752-cut)/12};
    if(front)return {slot*(K/12),K/12};
    return {K+slot*((cut-K)/12),(cut-K)/12};
}
// Member 2 finishes the two adjoining Q fragments first. The remaining
// projection rows stay private to their original RoPE and attention owners.
inline Slice query(int slot){
    const int q=slot*256;
    if(slot%3==0)return {q,216};
    if(slot%3==1)return {q+40,216};
    return {q,256};
}
}
