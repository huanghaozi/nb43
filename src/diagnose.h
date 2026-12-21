#pragma once
#include "meter.h"
#include <thread>
#include <atomic>
#include <array>
#include <algorithm>
#include <cstdio>
#include <arm_neon.h>

extern "C" { struct nb_span nb_spans[24]; struct nb_worker nb_workers[24],nb_alt[24]; }
namespace nbdiag {
enum Kind {Cold,Base,Pair,Trace};
static constexpr Kind pattern[]={Base,Pair,Trace,Trace,Pair,Base,Trace,Trace,Base,Pair,Trace,Trace,Pair,Base};
static std::atomic<int> mode{NB_OFF};
struct Run {
    double wall[4]={},sample=0,ms[32]={};
    int seen[4]={};
    Kind which=Cold;
    uint64_t start=0,ready=0;
    void begin(int pos){
        which=pos<4?Cold:pattern[(pos-4)/2];
        mode.store(which==Pair ? NB_JOIN : which==Trace ? NB_TRACE : NB_OFF);
        start=nb_now();
    }
    void end(int pos){
        uint64_t t=nb_now();
        mode.store(NB_OFF);
        ms[pos]=(t-start)*1.e-6;
        wall[which]+=ms[pos];
        seen[which]++;
        if(which==Trace)sample+=(t-ready)*1.e-6;
    }
    void report(int net){
        if(net!=32||seen[Base]!=8||seen[Pair]!=8||seen[Trace]!=12){
            fprintf(stderr,"TIME incomplete net=%d\n",net);
            return;
        }
        double ref=wall[Base]/8,alt=wall[Pair]/8,t=wall[Trace]/12;
        fprintf(stderr,"TIME ms/t first=%.2f next3=%.2f base=%.2f join=%.2f trace=%.2f\n",
                ms[0],(wall[Cold]-ms[0])/3,ref,alt,t);
        fprintf(stderr,"TEST ms/t");
        for(int i=4;i<32;i+=2)
            if(pattern[(i-4)/2]!=Trace)fprintf(stderr," %c%.2f",pattern[(i-4)/2]==Base?'B':'J',(ms[i]+ms[i+1])/2);
        fprintf(stderr," joined=%u/352\n",n2::joins.load());
        double time[NB_PARTS]={},wait[NB_PARTS]={},extra[2]={},outer=0,inner=0;
        double scale=1.e-6/(16*12);
        for(int i=0;i<16;i++)for(int j=0;j<NB_PARTS;j++){
            auto &c=nb_workers[i].part[j];
            time[j]+=c.total*scale;
            wait[j]+=(c.outer+c.inner)*scale;
            outer+=c.outer*scale;
            inner+=c.inner*scale;
            if(j==NB_UP||j==NB_DOWN)extra[n2::rank(i,16)/8]+=(c.total-c.outer-c.inner)*scale*2;
        }
        double gap=t-sample/12;
        for(double x:time)gap-=x;
        const auto *p=nb_workers[0].part;
        fprintf(stderr,"OPS per_t up=%.1f down=%.1f qo=%.1f kv=%.1f head=%.1f attn=%.1f\n",
            p[0].calls/12.,p[1].calls/12.,p[2].calls/12.,p[3].calls/12.,p[4].calls/12.,p[5].calls/12.);
        fprintf(stderr,"COST ms/t up=%.2f down=%.2f qo=%.2f kv=%.2f head=%.2f attn=%.2f\n",
            time[0],time[1],time[2],time[3],time[4],time[5]);
        fprintf(stderr,"REST ms/t other=%.2f sample=%.2f gap=%.2f FFN_pct=%.1f\n",
                time[6],sample/12,gap,100*(time[0]+time[1])/t);
        fprintf(stderr,"WAIT ms/t outer=%.2f inner=%.2f ffn=%.2f ffn_work_A=%.2f B=%.2f\n",
                outer,inner,wait[0]+wait[1],extra[0],extra[1]);
    }
};

// The separate one-pass probe executes only after the inference pool exits.
// Touch all payload and scale bytes once, using the same per-node row split.
// No second model, mempolicy change, allocation of synthetic test weights,
// return to the decoder or inclusion in its timing.
struct alignas(128) Shard { uint64_t start,end; unsigned sum; bool ok; };
static inline uint32_t stream_part(const uint8_t *p,size_t bytes){
    uint8x16_t a={},b={},c={},d={};
    size_t j=0;
    for(;j+64<=bytes;j+=64){
        a=veorq_u8(a,vld1q_u8(p+j));
        b=veorq_u8(b,vld1q_u8(p+j+16));
        c=veorq_u8(c,vld1q_u8(p+j+32));
        d=veorq_u8(d,vld1q_u8(p+j+48));
    }
    for(;j<bytes;j+=16)a=veorq_u8(a,vld1q_u8(p+j));
    return vaddlvq_u8(veorq_u8(veorq_u8(a,b),veorq_u8(c,d)));
}
static void scan(){
    if(n2::ff_count!=66){fprintf(stderr,"READ unavailable count=%u\n",n2::ff_count);return;}
    uint64_t bytes=0;
    for(unsigned j=0;j<66;j++){
        size_t n=n2::ff[j].bytes;
        if(n!=16773120){fprintf(stderr,"READ unexpected size=%zu\n",n);return;}
        bytes+=n;
    }
    Shard stat[16]={};
    std::atomic<int> ready{0},go{0};
    std::thread workers[16];
    int made=0;
    try {
        for(;made<16;made++)workers[made]=std::thread([&,i=made](){
            cpu_set_t mask;
            CPU_ZERO(&mask);CPU_SET(n2::cores[i],&mask);
            auto &s=stat[i];
            s.ok=sched_setaffinity(0,sizeof(mask),&mask)==0;
            ready.fetch_add(1);
            while(!go.load(std::memory_order_acquire))std::this_thread::yield();
            if(!s.ok||go.load()!=1)return;
            unsigned v=0;
            s.start=nb_now();
            for(unsigned k=0;k<66;k++){
                const auto &f=n2::ff[k];
                size_t scale=f.bytes/65,data=scale*64;
                v+=stream_part(f.data+i*(data/16),data/16);
                v+=stream_part(f.data+data+i*(scale/16),scale/16);
            }
            s.end=nb_now();s.sum=v;
        });
    }catch(...){go.store(2);}
    if(made==16){
        while(ready.load()!=16)std::this_thread::yield();
        go.store(1);
    }
    for(int i=0;i<made;i++)workers[i].join();
    uint64_t lo=UINT64_MAX,hi=0,last=0;unsigned sum=0;
    for(auto &s:stat){
        if(!s.ok||s.end<=s.start){fprintf(stderr,"READ unavailable cpu\n");return;}
        lo=std::min(lo,s.start);hi=std::max(hi,s.end);last=std::max(last,s.start);sum+=s.sum;
    }
    fprintf(stderr,"READ FFN_MB=%.2f GBs=%.2f twice_ms=%.2f start_skew_ms=%.3f check=%u\n",
        bytes/1.e6,double(bytes)/(hi-lo),2.e-6*(hi-lo),1.e-6*(last-lo),sum);
}
}
extern "C" int nb_stage_now(void){return nbdiag::mode.load(std::memory_order_acquire);}
