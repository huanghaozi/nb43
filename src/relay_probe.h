// Runs only after the last decode timer, reusing the pinned 24-worker pool.
#pragma once
#include "relay.h"
namespace relay {
struct Replay {
    State &state;
    std::vector<float> single,paired;
    int mode=0;
    std::atomic<unsigned> visits{0};
    explicit Replay(State &s):state(s),single(2*s.rows),paired(2*s.rows){}
    // No layer barriers or KV work. These are independent projection
    // replays with recorded inputs, not end-to-end speculative decode.
    static void project(ggml_tensor*,const ggml_tensor*,int ith,int nth,void *data){
        auto &p=*(Replay*)data;
        if(nth!=24)return;
        const int slot=n2::rank(ith,nth);
        for(const auto &op:p.state.layers){
            const auto r=n2::rows(slot,nth,op.m);
            auto *w=op.w+r.start/8*(op.n/32);
            const int u=op.offset+r.start;
            if(p.mode<2)
                tfast::dot(op.n,r.len,w,op.in[p.mode],p.single.data()+u+p.mode*p.state.rows);
            else (p.mode==2?tpair::dot:tpair::mm)(op.n,r.len,w,op.in[0],op.in[1],
                            p.paired.data()+u,p.paired.data()+p.state.rows+u);
        }
        p.visits.fetch_add(1,std::memory_order_relaxed);
    }
};
struct Graph {
    ggml_cgraph *graph;
    ggml_cplan plan;
    std::vector<uint8_t> work;
    Graph(ggml_context *ctx,ggml_tensor *out,ggml_threadpool_t pool){
        graph=ggml_new_graph_custom(ctx,16,false);
        ggml_build_forward_expand(graph,out);
        plan=ggml_graph_plan(graph,24,pool);
        work.resize(plan.work_size);
        plan.work_data=work.data();
    }
    bool execute(){return ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS;}
};
static bool probe(ggml_threadpool_t pool,double base,int calls){
    State &r=*run;
    size_t bytes=0;
    for(const auto &op:r.layers)bytes+=t32::bytes(op.n,op.m);
    fprintf(stderr,"CAPTURE mid=%d final=%d shared=%d rows=%d MB=%.2f\n",
        r.mid_count,r.end_count,r.stored/2,r.rows,bytes*1.e-6);
    if(r.mid_count!=calls||r.end_count!=calls||r.bad||r.stored!=2*count||
       !r.weight.data||bytes!=1377632256u||base<=0)return false;
    auto ctx=ggml_init({4u<<20,nullptr,false});
    if(!ctx)return false;
    struct Owner{ggml_context *ctx;~Owner(){ggml_free(ctx);}} owner{ctx};
    auto input=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,dim);
    auto output=ggml_mul_mat(ctx,&r.weight,input);
    Graph head(ctx,output,pool);
    auto logits=(float*)output->data;
    // Re-run a complete final state first to check weight packing, the
    // original head path and exact raw logits before trusting mid states.
    memcpy(input->data,r.last,sizeof(r.last));
    if(!head.execute()||memcmp(logits,r.reference,sizeof(r.reference))){
        fprintf(stderr,"PROPOSE reference_mismatch\n");return false;
    }
    Penalty pen;
    uint64_t total=0;
    int hit=0,steady=0;
    const int tries=calls-1;
    for(int i=0;i<tries;i++){
        memcpy(input->data,r.mid[i],sizeof(r.mid[i]));
        const auto start=nb_now();
        if(!head.execute())return false;
        pen.apply(logits,{});
        const int prediction=max_neon(logits,vocab);
        total+=nb_now()-start;
        if(prediction<0)return false;
        hit+=prediction==r.ids[i];
        steady+=(i>=4&&prediction==r.ids[i]);
        pen.add(r.ids[i]);
    }
    const double draft=total*1.e-6/tries;
    fprintf(stderr,"PROPOSE head_same=1 top1=%d/%d warm_top1=%d/%d extra_ms=%.3f\n",hit,tries,steady,tries-4,draft);
    Replay replay(r);
    auto out=ggml_map_custom1(ctx,input,Replay::project,24,&replay);
    Graph kernels(ctx,out,pool);
    double ms[8]={};
    const int order[]={0,1,2,3,3,2,1,0};
    for(int i=0;i<8;i++){
        replay.mode=order[i];
        const auto start=nb_now();
        if(!kernels.execute())return false;
        ms[i]=(nb_now()-start)*1.e-6;
        if(replay.visits.load()!=24u*(i+1))return false;
        if(((i>=2&&i<=5)||i==7)&&memcmp(replay.single.data(),replay.paired.data(),
                sizeof(float)*replay.single.size())){
            fprintf(stderr,"SHARE mismatch sweep=%d\n",i);return false;
        }
    }
    double s=(ms[0]+ms[7])/2,f=(ms[1]+ms[6])/2;
    const double dot=(ms[2]+ms[5])/2,mm=(ms[3]+ms[4])/2,p=std::min(dot,mm);
    fprintf(stderr,"SHARE ms S=%.3f/%.3f F=%.3f/%.3f dot=%.3f/%.3f i8mm=%.3f/%.3f same=1 floats=%d\n",
        ms[0],ms[7],ms[1],ms[6],ms[2],ms[5],ms[3],ms[4],2*r.rows);
    if(f<=0||s<=0||p<=0)return false;
    // Conditional estimate with unchanged non-projection costs.
    // A miss still needs F on the true next position. Neither the
    // benefit nor the penalty of merging non-matrix stages is known.
    const double extra=p-s+draft;
    fprintf(stderr,"MODEL kernel=%s co_read_gain=%.3fx free_draft_goal40_pct=%.1f\n",
        dot<=mm?"dot":"i8mm",(f+s)/p,100*(base-25+p-s)/f);
    fprintf(stderr,"MODEL base_ms=%.3f proj_saved_ms=%.3f break_pct=%.1f goal40_pct=%.1f perfect_ms=%.3f\n",
        base,f+s-p,100*extra/f,100*(base-25+extra)/f,base+extra-f);
    return true;
}
}
