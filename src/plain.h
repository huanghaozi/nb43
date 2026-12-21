// Non-speculative control. Leave the last input position in the decode interval,
// just as in the speculative path. No candidate pruning or draft model.
#include "flat1.h"
#include "diagnose.h"
#include "lookup.h"
#include "t32_check.h"
#include "team_time.h"
#include "relay_probe.h"
#include "mtp.h"
#include "outcome.h"
#include "pair_stats.h"
namespace n2 {
struct alignas(128) Winner { float value; int id; };
static Winner best[24];
static const Penalty *current;
// Each worker scans its own contiguous shard. The regular driver still
// independently checks the full first row, including penalties and ties.
extern "C" void nb_local_choice(const float *logits,int slot,int first,int len){
    alignas(128) float tmp[7168];
    if(len>7168||len<1||slot<0||slot>=24)std::abort();
    memcpy(tmp,logits+first,len*sizeof(float));
    current->apply(tmp,{},first,first+len);
    const int i=max_neon(tmp,len);
    best[slot]={i<0?0.f:tmp[i],i<0?-1:i+first};
}
extern "C" bool nb_reject_second(){
    Winner top=best[0];
    for(auto w:best){
        if(w.id<0)return false;
        if(w.value>top.value||(w.value==top.value&&w.id<top.id))top=w;
    }
    return top.id!=candidate;
}
}
static ggml_threadpool_t attach_pool(llama_context *ctx,llama_context *draft) {
    auto cfg=ggml_threadpool_params_default(n2::width);
    cfg.strict_cpu=true;
    for(int i=0;i<n2::width;++i)cfg.cpumask[n2::cores[i]]=true;
    cfg.poll=n2::joint?1:0;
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
    if((n2::measure||n2::tuned) && ((limit!=32&&!(n2::live&&limit==96)) || n2::lane_trial || nb43_current()!=nb43_neon))return 25;
    if(n2::three && (n2::low_count.load()!=154||n2::low_bytes.load()!=1377632256))return 26;
    nbdiag::Run profile;
    if(n2::lane_weights&&!nb43_current())return 20;
    if(n2::lane_trial && (limit!=32||nb43_current()!=nb43_s128)){
        fprintf(stderr,"trial requires 32 outputs and SVE2 VL=128\n");
        return 21;
    }
    mtp::Head future;
    mtp::Stats stats;
    outcome::Trace costs;
    joint::Trace detail;
    int committed_row=-1;
    if(n2::mtp&&!future.load())return 30;
    auto pool=attach_pool(ctx,nullptr);
    common_batch batch(ctx);
    if(n2::relay_test){
        relay::run=new relay::State{};
        relay::run->layers.resize(relay::count);
    }
    int64_t start=ggml_time_us();
    // Keep the final input token inside decode. Request the normalized
    // state preceding it for a proposal at position zero. Its logits are
    // never used to emit a token. The extra prefix work counts in prefill.
    for(int i=0;i<(int)ids.size()-1;i++)batch.add(ids[i],i,0,n2::live&&i+2==(int)ids.size());
    if(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch.get()))return 9;
    llama_synchronize(ctx);
    const bool seeded=n2::live&&mtp::state.cols==1;
    if(seeded)committed_row=0;
    // Four tokens per segment, with each ISA occupying four segments at
    // equal mean position. One sequence, one model copy, no replay.
    static constexpr int order[8]={0,1,1,0,1,0,0,1};
    int64_t slices[8]={};
    uint64_t digest=14695981039346656037ULL;
    if(n2::tuned)nbdiag::mode.store(NB_TUNE);
    llama_tokens history;
    if(n2::reuse){history=ids;history.reserve(ids.size()+limit);}
    int tries=0,hits=0,rounds=0,pair_out=0;
    int64_t pair_us=0;
    auto initial_pairs=n2::both.load();
    int64_t generated=ggml_time_us(),mark=generated,first=0,warm=0,last=0;
    auto id=ids.back();
    bool eos=false;
    int done=0,warm_count=4;
    // No restart or replay. A pair crossing a boundary stays together.
    int window_start=0,windows=0;
    int64_t window_time=generated;
    struct Window {int start,end;int64_t us;} window[3]{};
    int suffix_n=0,suffix_pairs=0;int64_t suffix_us=0;
    bool warm_recorded=false;
    nbteam::Run compare;
    while(done<limit&&!eos){
        if(n2::continuous&&!n2::joint&&done==10){
            // The preceding graph has synchronized. Save six B1 controls
            // without changing the worker stage or the barrier algorithm.
            memcpy(nb_alt,nb_workers,sizeof(nb_alt));
            memset(nb_workers,0,sizeof(nb_workers));
        }
        if(relay::run)relay::run->begin(done);
        if(n2::lane_trial && done%4==0)n2::lane_neon.store(order[done/4]!=0);
        if(n2::measure)profile.begin(done);
        if(n2::team)nbdiag::mode.store(nbteam::variant(done)?
            (done<4?NB_DUAL:NB_DUAL_TRACE):(done<4?NB_TUNE:NB_TEAM_TRACE));
        if(n2::joint||(n2::continuous&&done+1==limit))nbdiag::mode.store(NB_TUNE);
        const int pos=int(ids.size())-1+done;
        const int64_t tick=n2::reuse?ggml_time_us():0;
        int guess=-1;
        int proposal=-1;
        bool high=false;
        int64_t model_begin=tick;
        if(n2::mtp){
            // Four warm tokens, six consecutive B1 controls, then a
            // continuous run of B2 until fewer than two outputs remain.
            if((n2::live?committed_row>=0:done>=(n2::continuous?10:4))&&done+1<limit){
                proposal=future.predict(committed_row,id,high);
                if(proposal<0||llama_vocab_is_eog(vocab,proposal))return 31;
                // One pair every three calls in diagnostic mode. In live
                // mode an uncertain proposal leaves the original graph intact.
                if(n2::continuous||(n2::trial_mtp?((rounds-4)%3==1):high))guess=proposal;
                model_begin=ggml_time_us();
                stats.propose+=model_begin-tick;
            }
            mtp::state.cols=0;
        }else if(n2::reuse&&done>=4&&done+1<limit&&tries-hits<4){
            guess=nbguess::next(history);
            if(guess>=0&&llama_vocab_is_eog(vocab,guess))guess=-1;
        }
        if(n2::continuous){
            n2::current=&penalty;
            n2::candidate=guess;
            n2::skipped_head=false;
        }
        const int before=done,old_hits=hits;
        ++rounds;
        batch.clear();
        batch.add(id,pos,0,true);
        if(guess>=0){batch.add(guess,pos+1,0,true);++tries;}
        if(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch.get()))return 10;
        int64_t logits_ready=0;
        for(int j=0;j<(guess>=0?2:1);j++){
            float *logits=llama_get_logits_ith(ctx,j);
            if(!logits)return 11;
            if(n2::live&&!j)logits_ready=ggml_time_us();
            if(n2::measure)profile.ready=nb_now();
            if(relay::run&&!done)memcpy(relay::run->reference,logits,sizeof(relay::run->reference));
            penalty.apply(logits,{});
            id=max_neon(logits,llama_vocab_n_tokens(vocab));
            if(id<0)return 12;
            if(n2::mtp){
                if(mtp::state.cols!=(guess>=0?2:1))return 32;
                if(!j&&n2::skipped_head&&id==guess)return 33;
                if(!j)stats.record(proposal,id,high);
                committed_row=j;
            }
            if(llama_vocab_is_eog(vocab,id)){eos=true;break;}
            if(n2::reuse)history.push_back(id);
            if(relay::run)relay::run->ids[done]=id;
            penalty.add(id);
            digest=(digest^uint32_t(id))*1099511628211ULL;
            auto s=common_token_to_piece(ctx,id);
            fwrite(s.data(),1,s.size(),stdout);fflush(stdout);
            if(n2::tuned){
                const int64_t prev=last;
                last=ggml_time_us();
                if(n2::team)compare.finish(done,last-prev);
                if(done==0)first=last;
                if(done==3&&!n2::live)warm=last;
            }
            if(n2::measure)profile.end(done);
            if(n2::lane_trial && done%4==3){
                int64_t now=ggml_time_us();
                slices[done/4]=now-mark;
                mark=now;
            }
            ++done;
            if(guess>=0&&!j){
                if(id!=guess){
                    // pos is consumed. Discard only the unaccepted candidate
                    // before processing the real next token at pos+1.
                    if(n2::mtp)++stats.rollback;
                    if(!llama_memory_seq_rm(llama_get_memory(ctx),0,pos+1,-1))return 27;
                    break;
                }
                ++hits;
            }
        }
        if(guess>=0){pair_us+=ggml_time_us()-tick;pair_out+=done-before;}
        // A paired round belongs entirely to warmup or entirely to the
        // steady interval. Never count a free second token at the boundary.
        if(n2::live&&!warm_recorded&&done>=4){
            warm_count=done;warm_recorded=true;warm=ggml_time_us();
        }
        if(n2::mtp&&(n2::live||before>=4)){
            const int64_t finish=ggml_time_us();
            if(guess>=0){
                if(n2::run18&&before>=10){
                    suffix_n+=done-before;suffix_pairs++;suffix_us+=finish-tick;
                }
                stats.verified(finish-tick,done-before,hits!=old_hits,eos);
                if(n2::joint)detail.record(finish-tick,hits!=old_hits,eos,tick,model_begin,logits_ready);
                else if(n2::native_pair)costs.record(finish-tick,hits!=old_hits,eos);
            }
            else if(!eos&&(n2::live||!n2::continuous||before<10)){stats.singles++;stats.single+=finish-model_begin;}
        }
        if(n2::run18&&(done>=32*(windows+1)||done==limit||eos)&&done>window_start){
            const int64_t now=ggml_time_us();
            window[windows++]={window_start,done,now-window_time};
            window_time=now;window_start=done;
        }
    }
    n2::candidate=-1;
    n2::current=nullptr;
    double sec=(ggml_time_us()-generated)*1.e-6;
    nbdiag::mode.store(NB_OFF);
    if(n2::measure)profile.report(done);
    if(n2::tuned){
        fprintf(stderr,"\nWEIGHT type=%s layer_MB=%.2f head_MB=287.10\n",
             n2::three?"T32":"G256",n2::three?n2::low_bytes.load()*2.e-6:3198.07488);
        if(n2::mtp){
            stats.report(hits,n2::both.load()-initial_pairs,future.gate);
            if(n2::native_pair){
                fprintf(stderr,"NATIVE weights=%u/154 mv=%u/%d mm=%u/%d\n",
                    n2::native_count.load(),n2::native_mv.load(),308*(rounds-tries),
                    n2::native_mm.load(),308*tries);
                if(n2::joint)detail.report(stats.net);
                else costs.report();
            }
        }else if(n2::reuse){
            const auto shared=n2::both.load()-initial_pairs;
            // A conservative logical budget counts both vocabulary scans.
            const double body=n2::three?n2::low_bytes.load()*2.:3198074880.;
            const double est=done&&shared==308ul*tries?
                (body*rounds+287096832.*(rounds+tries))/done/1.e6:-1;
            fprintf(stderr,"REUSE rounds=%d tried=%d hit=%d shared=%lu pair_net=%d pair_ms=%.2f est_MB_t=%.2f\n",
                rounds,tries,hits,shared,pair_out,tries?pair_us*.001/tries:0.,est);
        }
        if(n2::live){
            fprintf(stderr,"LIVE seed=%d controls=0 rounds=%d pairs=%d single=%d early=%u/%d assist=%u warm_n=%d\n",
                int(seeded),rounds,tries,rounds-tries,n2::early.load(),88*rounds,n2::helper_q.load(),
                warm_recorded?warm_count:done);
            fprintf(stderr,"END2END prompt_ms=%.3f decode_ms=%.3f total_ms=%.3f first_out_ms=%.3f budget_ms=%.3f over_ms=%.3f\n",
                (generated-start)*.001,sec*1000.,(generated-start)*.001+sec*1000.,
                first?(first-start)*.001:-1.,25.*done,sec*1000.-25.*done);
            if(n2::run18){
                if(suffix_us>0)fprintf(stderr,"SUFFIX after=10 pairs=%d net=%d mean_ms=%.3f tps=%.3f\n",
                    suffix_pairs,suffix_n,suffix_us*.001/suffix_pairs,1.e6*suffix_n/suffix_us);
                for(int i=0;i<windows;i++){
                    auto w=window[i];
                    fprintf(stderr,"SPAN first=%d last=%d ms=%.3f tps=%.3f\n",
                       w.start+1,w.end,w.us*.001,1.e6*(w.end-w.start)/std::max<int64_t>(w.us,1));
                }
            }
            if(warm_recorded&&done>warm_count&&last>warm)
                fprintf(stderr,"RATE first_ms=%.2f warm_ms=%.2f steady_n=%d steady_ms=%.2f steady_tps=%.3f\n",
                  (first-generated)/1000.,(warm-generated)/1000.,done-warm_count,
                  (last-warm)/(1000.*(done-warm_count)),(done-warm_count)*1.e6/(last-warm));
        }else if(done>4&&last>warm)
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
    bool relay_ok=true;
    if(relay::run){
        if(done<=4)fprintf(stderr,"CAPTURE skipped short output net=%d\n",done);
        else relay_ok=n2::grouped==44u*rounds&&relay::probe(pool,(last-warm)/(1000.*(done-4)),rounds);
        delete relay::run;
        relay::run=nullptr;
        if(!relay_ok)fprintf(stderr,"CAPTURE incomplete or failed validation\n");
    }
    llama_detach_threadpool(ctx);
    ggml_threadpool_free(pool);
    if(!relay_ok)return 29;
    if(n2::measure&&done==32)nbdiag::scan();
    if(n2::team)nbteam::report(rounds,done,compare,stats.pairs);
    if(n2::fast3&&!n2::team&&done==32&&!tcheck::report())return 28;
    return 0;
}
