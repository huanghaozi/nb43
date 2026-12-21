#pragma once
#include "meter.h"
#include "placement.h"
#include <algorithm>
namespace nbteam {
// Within each four-token block both paths have equal mean position.
// Flip the outside pair in the next block. Never replay or discard a token.
inline bool variant(int i){
    return n2::dual_opt&&(!n2::crosscheck||(((i+1)/2%2)^(i/4%2)));
}
struct Run{
    int measured[2]={};
    uint64_t us[2]={},part[2]={};
    double ratios[7]={};
    void finish(int i,uint64_t delta){
        const int k=variant(i);
        if(i<4)return;
        ++measured[k];us[k]+=delta;part[k]+=delta;
        if(n2::crosscheck&&i%4==3){
            ratios[i/4-1]=double(part[0])/std::max<uint64_t>(1,part[1]);
            part[0]=part[1]=0;
        }
    }
};
// Same start/stop boundaries as v0.1.8. Timings include synchronization.
// The early Q8 pack is counted in rest, so compare total times as well.
static void detail(const char *label,nb_worker *workers,int count){
    if(count<=0)return;
    double local=0,cost[NB_PARTS]={},wait[NB_PARTS]={},active[2][NB_PARTS]={};
    double tail[NB_PARTS]={},mid[NB_PARTS]={},outer[NB_PARTS]={};
    const double scale=1.e-6/(n2::width*count);
    for(int i=0;i<n2::width;i++){
        local+=scale*workers[i].kv_wait;
        const int node=n2::rank(i,n2::width)/(n2::width/2);
        for(int j=0;j<NB_PARTS;j++){
            const auto& x=workers[i].part[j];
            cost[j]+=scale*x.total;
            tail[j]+=scale*x.tail;
            mid[j]+=scale*x.mid;
            outer[j]+=scale*x.outer;
            wait[j]+=scale*(x.outer+x.inner);
            active[node][j]+=2*scale*(x.total-x.outer-x.inner);
        }
    }
    const double ffn=cost[NB_UP]+cost[NB_DOWN],at=cost[NB_QO]+cost[NB_ATTN]+cost[NB_KV];
    const char *unit=n2::continuous?"ms/round":"ms/t";
    fprintf(stderr,"BLOCK %s %s ffn=%.3f attn_path=%.3f head=%.3f rest=%.3f n=%d\n",
        label,unit,ffn,at,cost[NB_HEAD],cost[NB_OTHER],count);
    fprintf(stderr,"SYNC %s included_%s ffn=%.3f attn_global=%.3f kv_local=%.3f other=%.3f ffn_work_A=%.3f B=%.3f\n",
        label,unit,wait[NB_UP]+wait[NB_DOWN],wait[NB_QO]+wait[NB_ATTN]+wait[NB_KV],
        local,wait[NB_OTHER]+wait[NB_HEAD],active[0][NB_UP]+active[0][NB_DOWN],active[1][NB_UP]+active[1][NB_DOWN]);
    // A full fused group has a last internal barrier before DOWN or O.
    // Include local group waits only in SYNC, not in the QKV work estimate.
    if((n2::stream||n2::flow) && workers[0].part[NB_UP].calls==44u*count &&
       workers[0].part[NB_QO].calls==44u*count && !workers[0].part[NB_ATTN].calls &&
       !workers[0].part[NB_DOWN].calls){
        fprintf(stderr,"SPLIT %s ms/t gate_up=%.3f down=%.3f qkv_attn=%.3f o=%.3f wait_down=%.3f wait_ffn_end=%.3f wait_o=%.3f wait_attn_end=%.3f\n",
            label,ffn-wait[NB_UP]-wait[NB_DOWN]-tail[NB_UP],tail[NB_UP],
            at-wait[NB_QO]-wait[NB_KV]-wait[NB_ATTN]-local-tail[NB_QO],tail[NB_QO],
            mid[NB_UP],outer[NB_UP],mid[NB_QO],outer[NB_QO]);
    }
}
static void report(int rounds,int done,Run& r,int pairs){
    fprintf(stderr,"TEAM width=%d groups=%u/%d heads_per_cpu=%d q_A=%d early=%u private=%u\n",
        n2::width,n2::grouped.load(),44*rounds,48/n2::width,n2::cut(6144),
        n2::early.load(),n2::priv_ffn.load());
    if(n2::joint)return;
    if(n2::continuous){
        // The final single-row tail is excluded from both operator controls.
        detail("B1",pairs?nb_alt:nb_workers,std::min(6,rounds-4));
        detail("B2",nb_workers,pairs);
        return;
    }
    // If EOS ends a sequence, its graph was executed but it was not emitted.
    if(rounds>done&&done>=4)++r.measured[variant(done)];
    detail("base",nb_workers,r.measured[0]);
    detail("new",nb_alt,r.measured[1]);
    if(n2::flow){
        uint64_t early=0,total=0,late=0;
        for(const auto& t:nb_alt){early+=t.issued;total+=t.possible;late+=t.paused;}
        fprintf(stderr,"FLOW ffn=%u qhelp=%u rms=%u fallback=%u prefix_rows_pct=%.2f prefix_work_pct=%.2f tail_wait_ms=%.3f\n",
          n2::prefix_ffn.load(),n2::helper_q.load(),n2::fast_norm.load(),n2::guard_norm.load(),
          total?100.*early/total:0.,total?100.*early/total*3072./10752.:0.,
          r.measured[1]?late*1.e-6/(24*r.measured[1]):0.);
    }
    if(!n2::crosscheck)return;
    if(done!=32||!r.us[0]||!r.us[1]){
        fprintf(stderr,"MATCH incomplete net=%d\n",done);return;
    }
    std::sort(r.ratios,r.ratios+7);
    int wins=0;
    for(double v:r.ratios)wins+=v>1;
    fprintf(stderr,"MATCH net_each=14 base_tps=%.3f new_tps=%.3f gain=%.3fx median=%.3fx wins=%d/7\n",
        14.e6/r.us[0],14.e6/r.us[1],double(r.us[0])/r.us[1],r.ratios[3],wins);
}
}
