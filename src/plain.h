// Non-speculative control. Leave the last input position in the decode interval,
// just as in the speculative path. No candidate pruning or draft model.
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
    auto pool=attach_pool(ctx,nullptr);
    common_batch batch(ctx);
    int64_t start=ggml_time_us();
    for(int i=0;i<(int)ids.size()-1;i++)batch.add(ids[i],i,0,false);
    if(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch.get()))return 9;
    llama_synchronize(ctx);
    int64_t generated=ggml_time_us();
    auto id=ids.back();
    bool eos=false;
    int done=0;
    for(;done<limit;done++){
        batch.clear();
        batch.add(id,int(ids.size())-1+done,0,true);
        if(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch.get()))return 10;
        float *logits=llama_get_logits_ith(ctx,0);
        if(!logits)return 11;
        penalty.apply(logits,{});
        id=max_neon(logits,llama_vocab_n_tokens(vocab));
        if(id<0)return 12;
        if(llama_vocab_is_eog(vocab,id)){eos=true;break;}
        penalty.add(id);
        auto s=common_token_to_piece(ctx,id);
        fwrite(s.data(),1,s.size(),stdout);fflush(stdout);
    }
    double sec=(ggml_time_us()-generated)*1.e-6;
    fprintf(stderr,"\nPLAIN n=%zu prefill=%.5f all=%.6f net=%d tps=%.4f eos=%d\n",ids.size(),
            (generated-start)*1.e-6,sec,done,done/sec,(int)eos);
    extern void flat_log();flat_log();metrics("decoded");n2::summary();
    llama_detach_threadpool(ctx);
    ggml_threadpool_free(pool);
    return 0;
}
