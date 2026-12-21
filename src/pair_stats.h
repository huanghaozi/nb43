// Two graph boundary samples per worker. No per-operator timer or
// additional synchronization is required to publish these observations.
#pragma once
#include "meter.h"
#include "placement.h"
#include <algorithm>
#include <cstdio>
namespace joint {
struct Round {
    double ms=0,gap=0,skew=0,head=0,graph=0;
    int cpu=-1,valid=0,heads=0;
    long switches=0;
    char result='?';
};
struct Trace {
    Round r[32]{};
    int n=0;
    void record(int64_t us,bool hit,bool eos){
        auto &t=r[n++];
        t.ms=us*.001;t.result=eos?'E':hit?'H':'M';
        uint64_t first=UINT64_MAX,last=0,end=0,begin_head=UINT64_MAX,end_head=0;
        for(int i=0;i<24;i++){
            const auto &s=nb_spans[i];
            first=std::min(first,s.start);last=std::max(last,s.start);end=std::max(end,s.stop);
            if(s.head_start&&s.head_end>=s.head_start){
                begin_head=std::min(begin_head,s.head_start);
                end_head=std::max(end_head,s.head_end);
                t.heads++;
            }
            if(!s.valid)continue;
            ++t.valid;t.switches+=s.involuntary;
            double gap=std::max(0.,(double(s.stop-s.start)-double(s.used))*1.e-6);
            if(t.cpu<0||gap>t.gap){t.gap=gap;t.cpu=n2::cores[n2::rank(i,24)];}
        }
        t.skew=(last-first)*1.e-6;t.graph=(end-first)*1.e-6;
        if(t.heads==24)t.head=(end_head-begin_head)*1.e-6;
    }
    void report(int net){
        if(!n)return;
        double head[2]={},total=0,busy=0,extra=0,gap=0,times[32]={};
        int c[2]={},worst=0,valid=0,heads=0;
        long sw=0;
        for(int i=0;i<n;i++){
            auto &t=r[i];
            times[i]=t.ms;total+=t.ms;busy+=t.graph;extra+=t.ms-t.graph;
            if(t.heads==24){
                ++heads;
                if(t.result!='E'){
                    int k=t.result=='H';head[k]+=t.head;c[k]++;
                }
            }
            gap+=t.gap;valid+=t.valid;sw+=t.switches;
            if(t.ms>r[worst].ms)worst=i;
        }
        std::sort(times,times+n);
        fprintf(stderr,"HEAD2 shared=%u/%d timed=%d/%d hit_ms=%.3f miss_ms=%.3f rms_rows=%u fallback=%u\n",
            n2::joint_calls.load(),n,heads,n,c[1]?head[1]/c[1]:-1.,c[0]?head[0]/c[0]:-1.,
            n2::fast_norm.load(),n2::guard_norm.load());
        fprintf(stderr,"SCHED valid=%d/%d invol=%ld mean_max_gap_ms=%.3f graph_ms=%.3f outside_ms=%.3f\n",
            valid,n*24,sw,gap/n,busy/n,extra/n);
        const auto &s=r[worst];
        fprintf(stderr,"TAIL round=%d result=%c ms=%.3f graph=%.3f head=%.3f start_skew=%.3f max_gap=%.3f cpu=%d invol=%ld\n",
            worst+1,s.result,s.ms,s.graph,s.head,s.skew,s.gap,s.cpu,s.switches);
        fprintf(stderr,"TARGET net=%d med_ms=%.3f mean_ms=%.3f for40_ms=%.3f excess_ms=%.3f\n",
            net,(times[(n-1)/2]+times[n/2])*.5,total/n,25.*net/n,(total-25.*net)/n);
        fprintf(stderr,"ROUNDS ms");
        for(int i=0;i<n;i++)fprintf(stderr," %c%.1f",r[i].result,r[i].ms);
        fprintf(stderr,"\n");
    }
};
}
