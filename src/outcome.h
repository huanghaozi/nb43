// The first six controls are saved and counters reset before the first pair.
// Only inspect the 24 worker totals after the graph has fully synchronized.
#pragma once
#include "meter.h"
#include <algorithm>
#include <cstdio>
namespace outcome {
struct Sample {
    double ffn,attn,head,wait,ms;
};
struct Bucket {
    Sample sum{};
    int count=0;
    double time[32]={};
    void add(const Sample &s){
        time[count++]=s.ms;
        sum.ffn+=s.ffn;sum.attn+=s.attn;sum.head+=s.head;
        sum.wait+=s.wait;sum.ms+=s.ms;
    }
    void report(const char *name){
        if(!count)return;
        std::sort(time,time+count);
        double med=(time[(count-1)/2]+time[count/2])*.5;
        fprintf(stderr,"CAUSE %s n=%d med=%.3f ffn=%.3f attn=%.3f head=%.3f rest=%.3f sync_in=%.3f min=%.3f max=%.3f\n",
            name,count,med,sum.ffn/count,sum.attn/count,sum.head/count,
            (sum.ms-sum.ffn-sum.attn-sum.head)/count,sum.wait/count,time[0],time[count-1]);
    }
};
struct Trace {
    uint64_t last[NB_PARTS]={},last_wait=0;
    Bucket misses{},hits{};
    Sample slow{};
    int peak=0,rounds=0;
    bool hit=false;
    void record(int64_t us,bool matched,bool eos){
        uint64_t cost[NB_PARTS]={},wait=0;
        for(const auto &w:nb_workers){
            wait+=w.kv_wait;
            for(int j=0;j<NB_PARTS;j++){
                cost[j]+=w.part[j].total;
                wait+=w.part[j].outer+w.part[j].inner;
            }
        }
        constexpr double unit=1.e-6/24;
        double ms[NB_PARTS];
        for(int j=0;j<NB_PARTS;j++){
            ms[j]=unit*(cost[j]-last[j]);
            last[j]=cost[j];
        }
        Sample s={ms[NB_UP]+ms[NB_DOWN],ms[NB_QO]+ms[NB_KV]+ms[NB_ATTN],
                  ms[NB_HEAD],unit*(wait-last_wait),us*.001};
        ++rounds;
        last_wait=wait;
        if(eos)return;
        (matched?hits:misses).add(s);
        if(s.ms>slow.ms){slow=s;peak=rounds;hit=matched;}
    }
    void report(){
        hits.report("hit");misses.report("miss");
        if(peak)fprintf(stderr,"SLOW round=%d hit=%d ms=%.3f ffn=%.3f attn=%.3f head=%.3f sync_in=%.3f\n",
            peak,int(hit),slow.ms,slow.ffn,slow.attn,slow.head,slow.wait);
    }
};
}
