#pragma once
#include "meter.h"
#include "placement.h"
namespace nbteam {
// The graph executor already ends each fused node with a full barrier.
// Report average elapsed time per worker including these barriers. Waiting
// is a subset of elapsed time, never a separate additive cost.
static void report(int done){
    fprintf(stderr,"TEAM width=%d groups=%u/%d heads_per_cpu=%d q_A=%d\n",
        n2::width,n2::grouped.load(),44*done,48/n2::width,n2::cut(6144));
    if(done<=4)return;
    double local=0,cost[NB_PARTS]={},wait[NB_PARTS]={},active[2][NB_PARTS]={};
    const double scale=1.e-6/(n2::width*(done-4));
    for(int i=0;i<n2::width;i++){
        local+=scale*nb_workers[i].kv_wait;
        const int node=n2::rank(i,n2::width)/(n2::width/2);
        for(int j=0;j<NB_PARTS;j++){
            const auto& x=nb_workers[i].part[j];
            cost[j]+=scale*x.total;
            wait[j]+=scale*(x.outer+x.inner);
            active[node][j]+=2*scale*(x.total-x.outer-x.inner);
        }
    }
    const double ffn=cost[NB_UP]+cost[NB_DOWN],at=cost[NB_QO]+cost[NB_ATTN]+cost[NB_KV];
    fprintf(stderr,"BLOCK ms/t ffn=%.3f attn_path=%.3f head=%.3f rest=%.3f n=%d\n",
        ffn,at,cost[NB_HEAD],cost[NB_OTHER],done-4);
    fprintf(stderr,"SYNC included_ms/t ffn=%.3f attn_global=%.3f kv_local=%.3f other=%.3f ffn_work_A=%.3f B=%.3f\n",
        wait[NB_UP]+wait[NB_DOWN],wait[NB_QO]+wait[NB_ATTN]+wait[NB_KV],
        local,wait[NB_OTHER]+wait[NB_HEAD],active[0][NB_UP]+active[0][NB_DOWN],active[1][NB_UP]+active[1][NB_DOWN]);
}
}
