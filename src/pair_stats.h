// Two graph boundary samples per worker. No per-operator timer or
// additional synchronization is required to publish these observations.
#pragma once
#include "meter.h"
#include "placement.h"
#include <algorithm>
#include <cstdio>
namespace joint {
struct Round {
    double propose=0,enter=0,leave=0,emit=0;
    double ms=0,gap=0,skew=0,head=0,graph=0;
    int cpu=-1,valid=0,heads=0;
    double ffn=0,attention=0,norm=0,head0=0;
    int stages=0;
    long switches=0,minor=0,major=0,sys_us=0;
    char result='?';
};
struct Trace {
    static constexpr int capacity=96;
    Round r[capacity]{};
    int n=0;
    void record(int64_t us,bool hit,bool eos,int64_t tick,int64_t call,int64_t logits){
        if(n>=capacity)std::abort();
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
            t.minor+=s.minor;t.major+=s.major;
            t.sys_us=std::max(t.sys_us,s.system_us);
            double gap=std::max(0.,(double(s.stop-s.start)-double(s.used))*1.e-6);
            if(t.cpu<0||gap>t.gap){t.gap=gap;t.cpu=n2::cores[n2::rank(i,24)];}
        }
        const auto &lane=nb_spans[0];
        t.stages=lane.stages;
        t.ffn=lane.ffn*1.e-6;t.attention=lane.attention*1.e-6;t.norm=lane.norm*1.e-6;
        if(lane.head_start&&lane.head_end>=lane.head_start)t.head0=(lane.head_end-lane.head_start)*1.e-6;
        t.skew=(last-first)*1.e-6;t.graph=(end-first)*1.e-6;
        // ggml_time_us and nb_now both use CLOCK_MONOTONIC on Linux.
        t.propose=(call-tick)*.001;
        t.enter=(first*.001-call)*.001;
        t.leave=(logits-end*.001)*.001;
        t.emit=(tick+us-logits)*.001;
        if(t.heads==24)t.head=(end_head-begin_head)*1.e-6;
    }
    void report(int net){
        if(!n)return;
        double head[2]={},total=0,busy=0,extra=0,gap=0,times[capacity]={};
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
        if(n2::run18){
            // A worker gap or kernel CPU time can overlap the same wall
            // interval. Report their peaks separately, never sum as latency.
            for(int slow=0;slow<=1;slow++){
                int count=0;long minor=0,major=0,invol=0;
                double elapsed=0,peak=0,sys=0,ffn=0,attn=0,rms=0,lm=0,other=0;
                int stages=0;
                for(int i=0;i<n;++i){
                    const Round& a=r[i];
                    if((a.ms>40.)!=slow)continue;
                    count++;minor+=a.minor;major+=a.major;invol+=a.switches;
                    elapsed+=a.ms;peak+=a.gap;sys+=a.sys_us*.001;
                    ffn+=a.ffn;attn+=a.attention;rms+=a.norm;lm+=a.head0;stages+=a.stages;
                    other+=a.graph-(a.ffn+a.attention+a.norm+a.head0);
                }
                if(count&&n2::run20)
                    fprintf(stderr,"ROUTE %s n=%d pair=%.3f ffn=%.3f attn=%.3f rms=%.3f head=%.3f rest=%.3f stages=%d/%d\n",
                        slow?"gt40":"le40",count,elapsed/count,ffn/count,attn/count,rms/count,lm/count,
                        other/count,stages,88*count);
                if(count)fprintf(stderr,"STALL %s n=%d mean_ms=%.3f minor=%ld major=%ld invol=%ld avg_max_gap=%.3f avg_max_sys=%.3f\n",
                    slow?"gt40":"le40",count,elapsed/count,minor,major,invol,peak/count,sys/count);
            }
            fprintf(stderr,"STALL worst=%d minor=%ld major=%ld max_sys_ms=%.3f\n",
                worst+1,s.minor,s.major,s.sys_us*.001);
        }
        if(n2::live){
            for(int i:{0,worst}){
                const auto &a=r[i];
                fprintf(stderr,"PHASE round=%d ms=%.3f predict=%.3f enter=%.3f graph=%.3f leave=%.3f emit=%.3f gap=%.3f skew=%.3f\n",
                    i+1,a.ms,a.propose,a.enter,a.graph,a.leave,a.emit,a.gap,a.skew);
                if(!worst)break;
            }
            if(n>1){
                Round avg{};
                for(int i=1;i<n;i++){
                    avg.propose+=r[i].propose;avg.enter+=r[i].enter;avg.graph+=r[i].graph;
                    avg.leave+=r[i].leave;avg.emit+=r[i].emit;
                }
                const double d=n-1.;
                fprintf(stderr,"PHASE next=%d ms=%.3f predict=%.3f enter=%.3f graph=%.3f leave=%.3f emit=%.3f\n",
                    n-1,(total-r[0].ms)/d,avg.propose/d,avg.enter/d,avg.graph/d,avg.leave/d,avg.emit/d);
            }
        }
        fprintf(stderr,"TARGET net=%d med_ms=%.3f mean_ms=%.3f for40_ms=%.3f excess_ms=%.3f\n",
            net,(times[(n-1)/2]+times[n/2])*.5,total/n,25.*net/n,(total-25.*net)/n);
        fprintf(stderr,"ROUNDS ms");
        for(int i=0;i<n;i++){
            if(i&&i%24==0)fprintf(stderr,"\nROUNDS +%d",i);
            fprintf(stderr," %c%.1f",r[i].result,r[i].ms);
        }
        fprintf(stderr,"\n");
    }
};
}
