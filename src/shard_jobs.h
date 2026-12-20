// Bounded intra-node work sharing for a fixed set of 2 x 12 workers.
#pragma once
#include "placement.h"
namespace shard {
struct alignas(128) Queue {std::atomic<unsigned> next{0};};
struct Jobs {
    Queue q[2];
    // Each node has 36 tail chunks and exactly 12 failed claims. A full
    // graph barrier separates calls, so the next phase starts at zero mod
    // 48. This single-request runner stays far below unsigned wraparound.
    // The queue only allocates indices. Graph barriers publish results.
    template<int Tile,class F> inline void run(int slot,int rows,F job){
        const int node=slot/12;
        const int half=n2::cut(rows);
        const int begin=node?half:0, size=node?rows-half:half;
        const int fixed=size/12-3*Tile;
        if(fixed<=0||fixed%Tile||size%12)std::abort();
        job(begin+fixed*(slot%12),fixed);
        for(;;){
            const unsigned index=q[node].next.fetch_add(1,std::memory_order_relaxed)%48;
            if(index>=36)break;
            job(begin+fixed*12+int(index)*Tile,Tile);
        }
    }
};
// Three Q slices per KV head, with independent contiguous rope ownership.
// Projection rows per worker, including K or V, are 344, 344 and 336.
inline n2::Rows query(int slot){
    const int base=(slot/3)*768;
    switch(slot%3){
        case 0:return {base,216};
        case 1:return {base+552,216};
        default:return {base+216,336};
    }
}
inline int owner(int slot){return slot/3*3+(slot%3==0?0:(slot%3==1?2:1));}
}
