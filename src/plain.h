// Non-speculative control. Leave the last input position in the decode interval,
// just as in the speculative path. No candidate pruning or draft model.
#include "flat1.h"
#include "diagnose.h"
static ggml_threadpool_t attach_pool(llama_context *ctx,llama_context *draft) {
    auto cfg=ggml_threadpool_params_default(n2::width);
    cfg.strict_cpu=true;
    for(int i=0;i<n2::width;++i)cfg.cpumask[n2::cores[i]]=true;
    cfg.poll=0;
    auto pool=ggml_threadpool_new(&cfg);
    if(!pool)std::abort();
    llama_attach_threadpool(ctx,pool,nullptr);
    if(draft)llama_attach_threadpool(draft,pool,nullptr);
    n2::pool_ready.store(true,std::memory_order_release);
    return pool;
}
static int greedy_control(llama_context *ctx,const llama_vocab* vocab,Penalty& penalty,int limit){
    const char *path=getenv("NB_PROMPT");
    if(!path||limit<1)return 2;
    std::ifstream input(path);
    std::string text((std::istreambuf_iterator<char>(input)),{});
    if(text.find("<|im_start|>assistant\n<think>\n\n</think>\n\n")==std::string::npos)return 3;
    auto ids=common_tokenize(ctx,text,false,true);
    if(ids.size()<2||ids[0]!=llama_vocab_bos(vocab)||ids[1]==ids[0]||
       ids.size()+limit+8>llama_n_ctx(ctx)||ids.size()>llama_n_batch(ctx))return 4;
    if((n2::measure||n2::tuned) && (limit!=32 || n2::lane_trial || nb43_current()!=nb43_neon))return 25;
    nbdiag::Run profile;
    if(n2::lane_weights&&!nb43_current())return 20;
    if(n2::lane_trial && (limit!=32||nb43_current()!=nb43_s128)){
        fprintf(stderr,"trial requires 32 outputs and SVE2 VL=128\n");
        return 21;
    }
    auto pool=attach_pool(ctx,nullptr);
    common_batch batch(ctx);
    int64_t start=ggml_time_us();
    for(int i=0;i<(int)ids.size()-1;i++)batch.add(ids[i],i,0,false);
    if(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch.get()))return 9;
    llama_synchronize(ctx);
    // Four tokens per segment, with each ISA occupying four segments at
    // equal mean position. One sequence, one model copy, no replay.
    static constexpr int order[8]={0,1,1,0,1,0,0,1};
    int64_t slices[8]={};
    uint64_t digest=14695981039346656037ULL;
    if(n2::tuned)nbdiag::mode.store(NB_TUNE);
    int64_t generated=ggml_time_us(),mark=generated,first=0,warm=0,last=0;
    auto id=ids.back();
    bool eos=false;
    int done=0;
    for(;done<limit;done++){
        if(n2::lane_trial && done%4==0)n2::lane_neon.store(order[done/4]!=0);
        if(n2::measure)profile.begin(done);
        batch.clear();
        batch.add(id,int(ids.size())-1+done,0,true);
        if(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch.get()))return 10;
        float *logits=llama_get_logits_ith(ctx,0);
        if(!logits)return 11;
        if(n2::measure)profile.ready=nb_now();
        penalty.apply(logits,{});
        id=max_neon(logits,llama_vocab_n_tokens(vocab));
        if(id<0)return 12;
        if(llama_vocab_is_eog(vocab,id)){eos=true;break;}
        penalty.add(id);
        digest=(digest^uint32_t(id))*1099511628211ULL;
        auto s=common_token_to_piece(ctx,id);
        fwrite(s.data(),1,s.size(),stdout);fflush(stdout);
        if(n2::tuned){
            last=ggml_time_us();
            if(done==0)first=last;
            if(done==3)warm=last;
        }
        if(n2::measure)profile.end(done);
        if(n2::lane_trial && done%4==3){
            int64_t now=ggml_time_us();
            slices[done/4]=now-mark;
            mark=now;
        }
    }
    double sec=(ggml_time_us()-generated)*1.e-6;
    nbdiag::mode.store(NB_OFF);
    if(n2::measure)profile.report(done);
    if(n2::tuned){
        if(done>4&&last>warm)
            fprintf(stderr,"\nRATE first_ms=%.2f next3_ms=%.2f steady_n=%d steady_ms=%.2f steady_tps=%.3f\n",
                (first-generated)/1000.,(warm-first)/3000.,done-4,(last-warm)/(1000.*(done-4)),(done-4)*1.e6/(last-warm));
        fprintf(stderr,"FUSE ffn=%u qkv=%u add=%u up_A=%d down_A=%d\n",
            n2::full_ffn.load(),n2::qkv.load(),n2::residual.load(),n2::cut(10752),n2::cut(3072));
    }
    fprintf(stderr,"\nPLAIN n=%zu prefill=%.5f all=%.6f net=%d tps=%.4f eos=%d\n",ids.size(),
            (generated-start)*1.e-6,sec,done,done/sec,(int)eos);
    fprintf(stderr,"DIGEST %016llx\n",(unsigned long long)digest);
    if(n2::lane_trial){
        auto fallback=n2::lane_fallback.load();
        if(done==32&&!fallback&&n2::b1.load()){
            int64_t sums[2]={};
            fprintf(stderr,"PAIR ms_per_token");
            for(int i=0;i<8;i++){
                sums[order[i]]+=slices[i];
                fprintf(stderr," %c%.2f",order[i]?'N':'S',slices[i]/4000.);
            }
            fprintf(stderr,"\nLANE s128_tps=%.3f neon_tps=%.3f net_each=16\n",
                    16.e6/sums[0],16.e6/sums[1]);
        }else fprintf(stderr,"LANE incomplete net=%d fallback=%u\n",done,fallback);
    }else if(n2::lane_weights)fprintf(stderr,"LANE fixed\n");
    extern void flat_log();flat_log();metrics("decoded");n2::summary();
    llama_detach_threadpool(ctx);
    ggml_threadpool_free(pool);
    if(n2::measure&&done==32)nbdiag::scan();
    return 0;
}
