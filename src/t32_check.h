// Bounded post-decode contrasts. No extra model, prompt, or generated tokens.
#pragma once
#include "diagnose.h"
#include "t32_fast.h"
#include <pthread.h>
namespace tcheck {
constexpr int blocks=96, width=3072, rows=10752, gates=16, passes=6;
static const t32::Panel *panel(int j){
    return static_cast<const t32::Panel*>(n2::gate[j]);
}
// External linkage prevents the compiler specializing the loop for 3072
// and emitting a different load sequence from the original runtime path.
__attribute__((noinline)) void reference(int n,int m,const t32::Panel *w,const void *q,float *out){
    t32::dot<1>(n,m,w,q,0,out,0);
}
// Time the same 8 output rows repeatedly. "open" has the same scales,
// reductions and dot products but 272 bytes instead of 112 per panel.
// This is a small working-set contrast, not a DRAM speed prediction.
static bool hot(const tfast::Input& a){
    alignas(128) tfast::Open tile[blocks];
    alignas(128) float y[3][8]={};
    tfast::open_tile(panel(0),tile,blocks);
    constexpr int reps=128;
    auto run=[&](int mode,int count){
        uint64_t start=nb_now();
        for(int i=0;i<count;i++){
            asm volatile("" ::: "memory");
            if(mode==0)reference(width,8,panel(0),n2::gate_q,y[0]);
            else if(mode==1)tfast::dot(width,8,panel(0),a,y[1]);
            else tfast::dot(width,8,tile,a,y[2]);
        }
        asm volatile("" ::: "memory");
        return nb_now()-start;
    };
    for(int k=0;k<3;k++)run(k,8);
    uint64_t timings[3][3];
    for(int i=0;i<3;i++)for(int j=0;j<3;j++){
        int k=(i+j)%3;
        timings[k][i]=run(k,reps);
    }
    for(auto &times:timings)std::sort(times,times+3);
    const bool ok=!memcmp(y[0],y[1],32)&&!memcmp(y[1],y[2],32);
    fprintf(stderr,"HOT ns_panel old=%.2f fast=%.2f open=%.2f same=%d cpu=%d\n",
        double(timings[0][1])/(reps*blocks),double(timings[1][1])/(reps*blocks),
        double(timings[2][1])/(reps*blocks),int(ok),n2::cores[0]);
    return ok;
}
struct alignas(128) Stats {
    uint64_t begin[passes],end[passes];
    unsigned hash;
    bool pin;
};
static bool report(){
    if(n2::gate_count<gates){
        fprintf(stderr,"STREAM unavailable gates=%u\n",n2::gate_count);
        return true;
    }
    tfast::Input a;
    tfast::prepare(a,n2::gate_q,0,width);
    // Resident weights, identical sharding and activation. Synchronize once
    // per sweep, deliberately excluding per-layer barriers and quantization.
    constexpr int order[passes]={0,1,2,2,1,0};
    static float y[2][gates][rows];
    Stats s[16]={};
    std::atomic<int> go{0},ready{0};
    std::thread workers[16];
    pthread_barrier_t barrier;
    if(pthread_barrier_init(&barrier,nullptr,16)){
        fprintf(stderr,"STREAM unavailable barrier\n");return true;
    }
    int made=0;
    try {
        for(;made<16;made++)workers[made]=std::thread([&,i=made](){
            cpu_set_t mask;
            CPU_ZERO(&mask);CPU_SET(n2::cores[i],&mask);
            s[i].pin=!sched_setaffinity(0,sizeof(mask),&mask);
            const auto r=n2::rows(i,16,rows);
            const auto offset=(r.start/8)*blocks;
            unsigned sum=0;
            ++ready;
            while(!go.load())std::this_thread::yield();
            if(go.load()!=1)return;
            for(int j=0;j<gates;j++)
                for(int k=0;k<2;k++)memset(y[k][j]+r.start,0,r.len*sizeof(float));
            reference(width,8,panel(0)+offset,n2::gate_q,y[0][0]+r.start);
            tfast::dot(width,8,panel(0)+offset,a,y[1][0]+r.start);
            for(int pass=0;pass<passes;pass++){
                int k=order[pass];
                pthread_barrier_wait(&barrier);
                s[i].begin[pass]=nb_now();
                for(int j=0;j<gates;j++){
                    auto p=panel(j)+offset;
                    if(k==0)reference(width,r.len,p,n2::gate_q,y[0][j]+r.start);
                    else if(k==1)tfast::dot(width,r.len,p,a,y[1][j]+r.start);
                    else sum+=nbdiag::stream_part((const uint8_t*)p,t32::bytes(width,r.len));
                }
                s[i].end[pass]=nb_now();
            }
            s[i].hash=sum;
        });
    }catch(...){go.store(2);}
    if(made==16){
        while(ready.load()!=16)std::this_thread::yield();
        bool pinned=true;
        for(auto &item:s)pinned&=item.pin;
        go.store(pinned?1:2);
    }
    for(int i=0;i<made;i++)workers[i].join();
    pthread_barrier_destroy(&barrier);
    if(go.load()!=1){
        fprintf(stderr,"STREAM unavailable affinity or threads\n");return true;
    }
    unsigned sum=0;
    for(auto &item:s)sum+=item.hash;
    uint64_t time[passes],skew=0;
    for(int j=0;j<passes;j++){
        uint64_t lo=UINT64_MAX,hi=0,last=0;
        for(auto &item:s){
            lo=std::min(lo,item.begin[j]);last=std::max(last,item.begin[j]);hi=std::max(hi,item.end[j]);
        }
        time[j]=hi-lo;skew=std::max(skew,last-lo);
    }
    bool ok=!memcmp(y[0],y[1],sizeof(y[0]));
    fprintf(stderr,"STREAM MB=%.2f ms old=%.3f/%.3f fast=%.3f/%.3f read=%.3f/%.3f skew=%.3f same=%d check=%u\n",
        gates*t32::bytes(width,rows)*1.e-6,time[0]*1.e-6,time[5]*1.e-6,time[1]*1.e-6,time[4]*1.e-6,
        time[2]*1.e-6,time[3]*1.e-6,skew*1.e-6,int(ok),sum);
    cpu_set_t prev,mask;
    CPU_ZERO(&mask);CPU_SET(n2::cores[0],&mask);
    if(!sched_getaffinity(0,sizeof(prev),&prev)&&!sched_setaffinity(0,sizeof(mask),&mask)){
        ok=hot(a)&&ok;
        if(sched_setaffinity(0,sizeof(prev),&prev))return false;
    }else fprintf(stderr,"HOT unavailable affinity\n");
    return ok;
}
}
