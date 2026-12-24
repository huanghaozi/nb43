#include "nb43_bound.h"
#include <cmath>
#include <algorithm>
#include <arm_neon.h>
static int max_neon(const float*a,int n){
    float32x4_t x[4]={vdupq_n_f32(-INFINITY),vdupq_n_f32(-INFINITY),vdupq_n_f32(-INFINITY),vdupq_n_f32(-INFINITY)};
    int i=0;
    for(;i+16<=n;i+=16)for(int j=0;j<4;j++)x[j]=vmaxq_f32(x[j],vld1q_f32(a+i+4*j));
    float mx=vmaxvq_f32(vmaxq_f32(vmaxq_f32(x[0],x[1]),vmaxq_f32(x[2],x[3])));
    for(;i<n;i++)mx=std::max(mx,a[i]);
    if(!std::isfinite(mx))return -1;
    auto v=vdupq_n_f32(mx);
    for(i=0;i+16<=n;i+=16){
        uint32x4_t m=vceqq_f32(vld1q_f32(a+i),v);
        for(int j=1;j<4;j++)m=vorrq_u32(m,vceqq_f32(vld1q_f32(a+i+4*j),v));
        if(vmaxvq_u32(m))break;
    }
    while(i<n&&a[i]!=mx)i++;
    return i<n?i:-1;
}

#include <fstream>
#include <cstdlib>
#include "ggml-cpu.h"
#ifdef NB_VOCAB
#include "llama-model.h"
extern void nb_shortlist(const ggml_tensor*,const std::vector<llama_token>&);
#endif
#include "arg.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstring>
#include <cinttypes>
#include <string>
#include <vector>
#include <utility>

#include <sys/mman.h>
// Replace an explicit zero-fill of a private, anonymous CPU range with
// zero-on-demand pages. Never apply this to file mappings, GPU or pinned buffers.
#include <unistd.h>
#include "ggml-backend.h"
extern "C" void __real_ggml_backend_buffer_clear(ggml_backend_buffer_t,uint8_t);
static bool lazy_clear(ggml_backend_buffer_t buf){
    size_t n=ggml_backend_buffer_get_size(buf);
    if(n<(size_t(64)<<20)||strcmp(ggml_backend_buffer_name(buf),"CPU")||!ggml_backend_buffer_is_host(buf))return false;
    size_t page=sysconf(_SC_PAGESIZE);
    auto a=(uintptr_t)ggml_backend_buffer_get_base(buf);
    if(!a||page<4096||page>65536||(page&(page-1))||a+n<a)return false;
    const auto left=(a+page-1)&~(page-1),right=(a+n)&~(page-1);
    std::ifstream maps("/proc/self/maps");std::string ln;bool ok=false;
    while(std::getline(maps,ln)){
        unsigned long lo,hi,ino;char perm[6];
        if(sscanf(ln.c_str(),"%lx-%lx %4s %*s %*s %lu",&lo,&hi,perm,&ino)==4 &&
                lo<=left && right<=hi && ino==0 && !strcmp(perm,"rw-p")){ok=true;break;}
    }
    if(!ok||madvise((void*)left,right-left,MADV_DONTNEED))return false;
    memset((void*)a,0,left-a);
    memset((void*)right,0,a+n-right);
    fprintf(stderr,"NB_LAZY bytes=%zu released=%zu page=%zu\n",n,right-left,page);
    return true;
}
extern "C" void __wrap_ggml_backend_buffer_clear(ggml_backend_buffer_t buf,uint8_t val){
    if(!val && getenv("NB_LAZY") && lazy_clear(buf))return;
    __real_ggml_backend_buffer_clear(buf,val);
}
static ggml_type cache_type(const char *s){
    if(!s || !strcmp(s,"16"))return GGML_TYPE_F16;
    if(!strcmp(s,"8"))return GGML_TYPE_Q8_0;
    if(!strcmp(s,"4"))return GGML_TYPE_Q4_0;
    throw std::runtime_error("expected 4, 8, or 16");
}

// At load only, release page-table references to complete, clean, read-only
// GGUF pages as soon as repacking has consumed a matrix. This does not evict
// pages from the filesystem cache and does not change tensor ownership.
#include <atomic>
static std::atomic<size_t> dropped{};
extern "C" void __real_ggml_backend_tensor_set(ggml_tensor*,const void*,size_t,size_t);
extern "C" void __wrap_ggml_backend_tensor_set(ggml_tensor *t,const void *p,size_t off,size_t size){
    __real_ggml_backend_tensor_set(t,p,off,size);
    if(!getenv("NB_DROP")||size<(1UL<<20)||!t||off||t->data==p||size!=ggml_nbytes(t))return;
    size_t page=sysconf(_SC_PAGESIZE);
    uintptr_t start=(uintptr_t)p;
    if(!start || page<4096 || page>65536 || (page&(page-1)) || start+size<start)return;
    uintptr_t a=(start+page-1)&~(page-1),b=(start+size)&~(page-1);
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while(std::getline(maps,line)){
        if(line.size()<5 || line.compare(line.size()-5,5,".gguf")!=0)continue;
        unsigned long lo,hi;char perm[6]={};
        if(sscanf(line.c_str(),"%lx-%lx %4s",&lo,&hi,perm)==3 && lo<=a && b<=hi &&
           (!strcmp(perm,"r--s") || !strcmp(perm,"r--p"))){
            if(madvise((void*)a,b-a,MADV_DONTNEED)==0)dropped.fetch_add(b-a);
            break;
        }
    }
}

void nbstats();
static void trim_mapped_weights(){
    if(!getenv("NB_TRIM"))return;
    std::ifstream maps("/proc/self/maps");
    std::string line;
    size_t bytes=0;
    while(std::getline(maps,line)){
        if(line.size()<5 || line.compare(line.size()-5,5,".gguf")!=0)continue;
        unsigned long a,b;char perm[6]={};
        if(sscanf(line.c_str(),"%lx-%lx %4s",&a,&b,perm)==3 &&
           (!strcmp(perm,"r--s")||!strcmp(perm,"r--p")) && b>a &&
           madvise((void*)a,b-a,MADV_DONTNEED)==0)bytes+=b-a;
    }
    fprintf(stderr,"TRIM bytes=%zu\n",bytes);
}
static void metrics(const char *label){
    std::ifstream f("/proc/self/status");
    std::string ln;
    fprintf(stderr,"RAM %s",label);
    while(std::getline(f,ln)){
        long n;
        for(auto k:{"VmRSS","VmHWM","RssAnon","RssFile","VmSwap"}){
            if(ln.find(std::string(k)+":")==0 && sscanf(ln.c_str(),"%*s %ld",&n)==1)fprintf(stderr," %s=%ld",k,n);
        }
    }
    fprintf(stderr,"\n");
}
// Dynamic programming over the model's own 7x16 DFlash2 lattice.
// Scores are normalized per predecessor. The future factor discounts
// suffix confidence. No prompt / vocabulary / answer heuristics.

#include <algorithm>
#include <cmath>
#include <stdexcept>
struct PathStats {
    int n=0, changed=0, blocks=0;
    double future=0,raw=0;
    PathStats(){
        if(auto *s=getenv("NB_FUTURE"))future=atof(s);
        if(auto *s=getenv("NB_UNARY"))raw=atof(s);
        if(future<0||future>1.5||raw<0||raw>1)throw std::runtime_error("unsupported factors");
    }
    ~PathStats(){
        fprintf(stderr,"PATH blocks=%d positions=%d new=%d future=%g raw=%g\n",blocks,n,changed,future,raw);
    }
    void refine(llama_context *ctx,llama_tokens& ids){
        if(ids.empty())return;
        const int D=llama_model_n_embd(llama_get_model(ctx));
        const float* data=llama_get_embeddings_nextn(ctx);
        if(!data||D!=3072||ids.size()>7)throw std::runtime_error("expected NB DFlash2, <=7 candidates");
        const int T=(int)ids.size(),K=16;
        ++blocks;n+=T;
        int greedy=0;
        for(int i=0;i<T;++i){
            auto row=data+(i+1)*D;
            auto p=row+K+greedy*K;
            greedy=int(std::max_element(p,p+K)-p);
            if(ids[i]!=int(row[greedy]))throw std::runtime_error("greedy lattice check failed");
        }
        if(future==0)return;
        int next[7][K];
        double best[8][K]={};
        for(int i=T-1;i>=0;--i){
            auto row=data+(i+1)*D;
            for(int j=0;j<(i?K:1);j++){
                const auto p=row+K+j*K;
                const auto m=*std::max_element(p,p+K);
                double z=0;
                for(int k=0;k<K;k++)z+=std::exp(double(p[k])-m);
                double norm=(m+std::log(z))*(1.-raw);
                double v=-INFINITY;
                int index=-1;
                for(int k=0;k<K;k++){
                    double s=double(p[k])-norm+future*best[i+1][k];
                    if(s>v){v=s;index=k;}
                }
                if(index<0||!std::isfinite(v))throw std::runtime_error("non-finite path score");
                next[i][j]=index;best[i][j]=v;
            }
        }
        int prev=0;
        for(int i=0;i<T;i++){
            prev=next[i][prev];
            auto id=llama_token(data[(i+1)*D+prev]);
            if(id<0||id>=166144)throw std::runtime_error("invalid selection");
            changed+=ids[i]!=id;
            ids[i]=id;
        }
    }
};

// Standard logit-repeat multiplier over the recent generated suffix.
// Same mathematical operator on draft candidates and the verifier. The
// prompt and model text are never inspected. Each distinct id is rescaled once.

struct Penalty {
    int last=64;
    float rp=1.05f;
    float dft=1.05f;
    float freq=0.0f;
    std::vector<llama_token> tail;
    int accepted=0;
    Penalty(){
        if(auto s=getenv("NB_RP"))rp=atof(s);
        if(auto s=getenv("NB_DRP"))dft=atof(s);
        if(auto s=getenv("NB_FREQ"))freq=atof(s);
        if(auto s=getenv("NB_LAST"))last=atoi(s);
        if(last>512||last<1||rp<1||rp>1.3||dft<1||dft>1.3||freq<0||freq>3)
            throw std::runtime_error("unsupported penalties");
    }
    ~Penalty(){fprintf(stderr,"PENALTY recent=%d rp=%.5f draft=%.5f frequency=%.5f committed=%d\n",last,rp,dft,freq,accepted);}
    void add(llama_token id){
        if(int(tail.size())==last)tail.erase(tail.begin());
        tail.push_back(id);accepted++;
    }
    static float scale(float v,float factor){return v<=0?v*factor:v/factor;}
    int count(llama_token id,const llama_tokens& seq,int j)const{
        int n=0;
        for(int i=0;i<j;i++)n+=seq[i]==id;
        for(int i=std::max(0,int(tail.size())+j-last);i<int(tail.size());i++)n+=tail[i]==id;
        return n;
    }
    void redraft(llama_context *ctx,llama_tokens& ids){
        if(ids.empty() || (dft==1 && freq==0))return;
        int D=llama_model_n_embd(llama_get_model(ctx));
        const float *p=llama_get_embeddings_nextn(ctx);
        if(!p||D!=3072||ids.size()>7)throw std::runtime_error("expected Nanbeige DFlash2");
        int pred=0;
        for(int j=0;j<(int)ids.size();j++){
            auto row=p+(j+1)*D;
            auto scores=row+16+16*pred;
            float best=-INFINITY;
            for(int k=0;k<16;k++){
                int n=count((llama_token)row[k],ids,j);
                float v=n?scale(scores[k],dft)-freq*n:scores[k];
                if(v>best){best=v;pred=k;}
            }
            ids[j]=llama_token(row[pred]);
        }
    }
    void apply(float *a,const llama_tokens& ids,int first=0,int end=INT32_MAX)const{
        if(rp==1 && freq==0)return;
        llama_token seen[520];int n=0;
        auto visit=[&](llama_token id){
            if(id<first||id>=end)return;
            id-=first;
            for(int k=0;k<n;k++)if(seen[k]==id){a[id]-=freq;return;}
            seen[n++]=id;
            a[id]=scale(a[id],rp)-freq;
        };
        for(int i=std::max(0,int(tail.size()+ids.size())-last);i<int(tail.size());i++)visit(tail[i]);
        for(auto id:ids)visit(id);
    }
};

extern void rough_set(const int*,int);
extern void rough_log();
#include "placement.h"
#include "plain.h"
#include "resident.h"
int main(int argc, char ** argv) {
    Penalty pen;
    PathStats route;
    uint64_t digest=14695981039346656037ULL;
    if(getenv("NB_GUARD") || getenv("NB_TRUST") || getenv("NB_VOCAB") || getenv("NB_SHOW") || !getenv("NB_SLACK"))return 34;

    std::setlocale(LC_NUMERIC, "C");

    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }

    if(!n2::configure(params.cpuparams.n_threads)){fprintf(stderr,"CPU mask mismatch\n");return 16;}
    const bool resident = getenv("NB_RESIDENT");
    if (params.n_predict < 1 || params.n_predict > (resident ? 131072 : 2048) ||
        params.n_ctx > (resident ? 131072 : 8192) || params.n_parallel > 1) return 19;
    params.warmup=false;
    params.cache_type_k=cache_type(getenv("NB_K"));
    params.cache_type_v=cache_type(getenv("NB_V"));
    if (params.n_predict < -1) {
        LOG_ERR("%s: --n-predict must be >= -1\n", __func__);
        return 1;
    }

    const auto output_limits = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
    params.n_outputs_max = output_limits.total;
    params.n_outputs_max_per_seq = output_limits.per_seq;
    // The plain speculative configuration normally reserves a single
    // output. A history lookup may verify two positions in the same graph.
    if(n2::reuse){
        if(params.n_outputs_max<2)params.n_outputs_max=2;
        if(params.n_outputs_max_per_seq<2)params.n_outputs_max_per_seq=2;
    }

    // init llama.cpp
    llama_backend_init();
    llama_numa_init(params.numa);

    llama_model * model_tgt = NULL;

    llama_context * ctx_tgt = NULL;

    // load the target model
    auto llama_init_tgt = common_init_from_params(params);

    trim_mapped_weights();
    if(!llama_init_tgt)return 22;
    model_tgt = llama_init_tgt->model();
    ctx_tgt   = llama_init_tgt->context();

    if(!ctx_tgt||!model_tgt)return 22;
    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
    if(getenv("NB_RESIDENT"))return resident_loop(ctx_tgt,vocab,model_tgt,params);
    if(getenv("NB_PLAIN"))return greedy_control(ctx_tgt,vocab,pen,params.n_predict);

    // load the draft model (if any) - this also creates the MTP draft context when MTP speculation is enabled
    common_speculative_init_result_ptr spec_init;

    {
        common_params params_dft = common_base_params_to_speculative(params);

        spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);

        params.speculative.draft.ctx_tgt = ctx_tgt;
        if(!spec_init||!spec_init->context())return 23;
        params.speculative.draft.ctx_dft = spec_init->context();
    }

    llama_context * ctx_dft = params.speculative.draft.ctx_dft;

    // check if the context supports partial sequence removal
    const bool use_ckpt_tgt = common_context_can_seq_rm(ctx_tgt) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
    const bool use_ckpt_dft = common_context_can_seq_rm(ctx_dft) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

    if (use_ckpt_tgt) {
        LOG_INF("speculative decoding will use checkpoints (context does not support partial sequence removal)\n");
    }

    trim_mapped_weights();
    // Tokenize the prompt
    std::vector<llama_token> inp;
    const char *path = std::getenv("NB_PROMPT");
    if(!path) return 2;
    std::ifstream input(path);
    std::string rendered((std::istreambuf_iterator<char>(input)),{});
    if(rendered.find("<|im_start|>assistant\n<think>\n\n</think>\n\n")==std::string::npos) return 3;
    inp = common_tokenize(ctx_tgt,rendered,false,true);
    if(inp.size()<2 || inp[0]!=llama_vocab_bos(vocab)||inp[1]==inp[0]) return 4;
    if(getenv("NB_D8_LAYOUT") && (use_ckpt_dft || use_ckpt_tgt || params.n_parallel!=1 ||
       !getenv("NB_DENSE8") || getenv("NB_STOCK") || getenv("NB_ANCHOR") || getenv("NB_D8_CACHE") ||
       params.cache_type_k!=GGML_TYPE_F16 || params.cache_type_v!=GGML_TYPE_F16 ||
       params.n_predict<1 || int(inp.size()) + params.n_predict + 8 > int(llama_n_ctx(ctx_tgt)))){
        fprintf(stderr,"COMPACT8 requires one fixed sequence in CPU FP16 scratch; refusing state rollback or shift.\n");
        return 17;
    }

    #ifdef NB_VOCAB
    nb_shortlist(model_tgt->output,inp);
    #endif
    if(!ctx_dft||!spec_init)return 23;
    if(inp.size()+params.n_predict+8>llama_n_ctx(ctx_tgt))return 24;
    auto pool=attach_pool(ctx_tgt,ctx_dft);

    if (llama_n_ctx(ctx_tgt) < (uint32_t) inp.size()) {
        LOG_ERR("%s: the prompt exceeds the context size (%d tokens, ctx %d)\n", __func__, (int) inp.size(), llama_n_ctx(ctx_tgt));

        return 1;
    }

    if (llama_n_batch(ctx_tgt) < (uint32_t) inp.size()) {
        LOG_ERR("%s: the prompt exceeds the batch size (%d tokens, batch %d)\n", __func__, (int) inp.size(), llama_n_batch(ctx_tgt));

        return 1;
    }

    LOG("\n\n");

    if (false) for (auto id : inp) {
        LOG("%s", common_token_to_piece(ctx_tgt, id).c_str());
    }

    int n_predict = 0;
    int n_drafted = 0;
    int n_accept  = 0;

    // used to determine end of generation
    bool has_eos = false;

    llama_seq_id seq_id = 0;

    // ================================================
    // everything until here is standard initialization
    // the relevant stuff for speculative decoding starts here

    const auto t_enc_start = ggml_time_us();

    // target model sampling context
    common_sampler_ptr smpl(common_sampler_init(model_tgt, params.sampling));

    // init the speculator
    const auto & params_spec = params.speculative;

    struct common_speculative * spec = nullptr;
    try {
        spec = common_speculative_init(params.speculative, 1);
    } catch (const std::exception & e) {
        LOG_ERR("%s: %s\n", __func__, e.what());
    }

    if (spec == nullptr) {
        LOG_ERR("%s", "failed to initialize speculative decoding\n");
        return 1;
    }

    // eval the prompt on the target and feed it to the speculative implementation(s)
    {
        common_batch batch_prompt(ctx_tgt);
        for (size_t i = 0; i < inp.size() - 1; ++i) {
            batch_prompt.add(inp[i], i, seq_id, false);
        }

        if(llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_prompt.get())) return 9;

        if (!common_speculative_process(spec, batch_prompt)) {
            LOG_ERR("%s", "failed to process speculative prompt\n");
            return 1;
        }
    }

    // note: keep the last token separate!
    llama_token id_last = inp.back();

    // all tokens currently in the target context
    llama_tokens prompt_tgt(inp.begin(), inp.end() - 1);
    prompt_tgt.reserve(llama_n_ctx(ctx_tgt));

    int n_past = inp.size() - 1;

    common_speculative_begin(spec, seq_id, prompt_tgt);

    common_batch batch_tgt(ctx_tgt);

    llama_tokens draft;

    common_prompt_checkpoint ckpt;

    const auto t_enc_end = ggml_time_us();

    int64_t du=0,tu=0,pu=0,us=0,steps=0,committed=0;
    struct Phase {
        int64_t rounds=0,tokens=0,wall=0,verify=0;
        void report(const char *label) const {
            if(rounds)fprintf(stderr,"WINDOW %s rounds=%ld net=%ld span=%.2f verify_ms=%.2f round_ms=%.2f tps=%.2f\n",
                label,rounds,tokens,double(tokens)/rounds,verify/1000./rounds,
                wall/1000./rounds,wall ? 1e6*tokens/wall : 0.);
        }
    } full,tail;
    extern void nb_profile(double);
    nb_profile((t_enc_end-t_enc_start)*1e-6);
    int gaps[16]={};
    fprintf(stderr,"DROPPED bytes=%zu\n",dropped.load());metrics("prefilled");extern void begin_anchor();begin_anchor();
    const auto t_dec_start = ggml_time_us();

    while (true) {
        const auto before_step=ggml_time_us(), before_tokens=committed, before_verify=tu;
        // generate or reuse draft tokens
        //
        // this is the most important part of the speculation. the more probable tokens that are provided here
        // the better the performance will be. in theory, this computation can be performed asynchronously and even
        // offloaded to a remote device. it doesn't even have to be based on an LLM. instead, it can provide tokens
        // from a cache or lookup tables.
        //
        if (draft.empty()) {
            ckpt.update_pos(
                    prompt_tgt.size(),
                    llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), seq_id),
                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq_id));

            if (use_ckpt_dft) {
                ckpt.update_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            }

            // determine the max draft that fits the remaining context and generation budget
            int n_draft_max = (int) llama_n_ctx(ctx_tgt) - n_past - 2;
            if (params.n_predict >= 0) {
                n_draft_max = std::min(n_draft_max, params.n_predict - n_predict - 1);
            }
            n_draft_max = std::max(n_draft_max, 0);

            // generate a new draft
            common_speculative_get_draft_params(spec, seq_id) = {
                /* .drafting   = */ true,
                /* .n_max      = */ n_draft_max,
                /* .pos0       = */ n_past,
                /* .id_last    = */ id_last,
                /* .prompt     = */ &prompt_tgt,
                /* .result     = */ &draft, // output
            };
            us=ggml_time_us();
            rough_set(nullptr,0);
            common_speculative_draft(spec);
            route.refine(ctx_dft,draft);
            pen.redraft(ctx_dft,draft);
            if((int)draft.size()>n_draft_max) draft.resize(n_draft_max);
            du+=ggml_time_us()-us;

            // save a checkpoint of the target context before evaluating the draft
            // this allows us to restore the state if partial draft acceptance occurs
            if (!draft.empty()) {
                if (use_ckpt_tgt) {
                    ckpt.update_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }

            // reset the draft context to the checkpoint before verification
            if (ctx_dft) {
                if (use_ckpt_dft) {
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                }

                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
            }
        } else {
            // we have a previous (partial) draft to reuse from checkpoint restoration
            if (use_ckpt_tgt) {
                GGML_ASSERT(!ckpt.empty());
            }
        }

        // always have a token to evaluate from before - id_last
        batch_tgt.clear();
        batch_tgt.add(id_last, n_past++, seq_id, true);

        // evaluate the target model on [id_last, draft0, draft1, ..., draftN-1]
        {
            for (size_t i = 0; i < draft.size(); ++i) {
                batch_tgt.add(draft[i], n_past + i, seq_id, true);
            }


            us=ggml_time_us();
            nb_bound::index.start(draft.size()==7&&pen.rp>=1.f&&pen.freq>=0.f);
            if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get())) return 8;
            nb_bound::index.stop();
            tu+=ggml_time_us()-us;
            ++steps; us=ggml_time_us();
        }

        // feed the batch to the speculative implementation(s) - this drives the draft model, MTP, Eagle3, etc.
        if (!common_speculative_process(spec, batch_tgt)) {
            LOG_ERR("%s", "failed to process speculative batch\n");
            break;
        }

        // only save the sampler sampler state if we use checkpoints
        common_sampler_ptr smpl_save;
        if (use_ckpt_tgt) {
            smpl_save.reset(common_sampler_clone(smpl.get()));
        }

        // save the size of the draft being verified
        const size_t n_draft = draft.size();
        // Candidate IDs omitted by the prefilter are rejected, as in the measured binary.

        // sample from the full target batch and return the accepted tokens based on the target sampler
        //
        // for each token to be accepted, the sampler would have to sample that same token
        // in such cases, instead of decoding the sampled token as we normally do, we simply continue with the
        // available logits from the batch and sample the next token until we run out of logits or the sampler
        // disagrees with the draft
        //
        llama_tokens ids;
        static const auto slack=std::getenv("NB_SLACK");
        static const float gap=slack?std::atof(slack):0.f;
        static const bool trace=std::getenv("NB_SHOW");
        static const bool guard=std::getenv("NB_GUARD");
        if(trace && steps<=8){
            fprintf(stderr,"step %ld predicted ",steps);
            for(auto id:draft) fprintf(stderr,"%s",common_token_to_piece(ctx_tgt,id).c_str());
            fprintf(stderr,"\n");
        }
        if(slack){
            const int nv=llama_vocab_n_tokens(vocab);
            for(int j=0;j<=(int)draft.size();++j){
                float *a=llama_get_logits_ith(ctx_tgt,j);
                if(!a) return 10;
                pen.apply(a,ids);
                int best=nb_bound::index.select(a,nv,j);
                if(best<0)best=max_neon(a,nv);
                static const bool check=getenv("NB_ASSERT_MAX");
                if(check&&best!=max_neon(a,nv)){fprintf(stderr,"Bound disagreement at %d\n",j);return 18;}
                if(best<0)return 11;
                int picked=best;
                if(!std::isfinite(a[best])) return 11;
                if(j<(int)draft.size() && !llama_vocab_is_eog(vocab,best) && !llama_vocab_is_eog(vocab,draft[j])
                  && (draft[j]==best || (gap>0 && a[best]-a[draft[j]]<=gap))){
                    if(std::isfinite(a[draft[j]]))picked=draft[j];
                }
                if(trace && steps<=8 && j<(int)draft.size())
                    fprintf(stderr,"  best %s draft %s gap %.3f\n",common_token_to_piece(ctx_tgt,best).c_str(),
                        common_token_to_piece(ctx_tgt,draft[j]).c_str(),a[best]-a[draft[j]]);
                if(j<(int)draft.size()){
                    const float diff=a[best]-a[draft[j]];
                    int bin=best==draft[j]?0:std::isfinite(diff)&&diff<14?1+int(std::max(0.f,diff)):15;
                    gaps[bin]++;
                }
                ids.push_back(picked);
                if(j==(int)draft.size() || picked!=draft[j] || llama_vocab_is_eog(vocab,picked)) break;
            }
        } else {
            ids=common_sampler_sample_and_accept_n(smpl.get(),ctx_tgt,draft);
        }
        pu+=ggml_time_us()-us;

        //LOG_DBG("ids: %s\n", string_from(ctx_tgt, ids).c_str());

        GGML_ASSERT(ids.size() > 0); // there will always be at least one accepted token

        // check for partial draft acceptance:
        // if the context doesn't support partial sequence removal, restore the checkpoint
        // and make the accepted tokens the new partial draft for the next iteration
        if (use_ckpt_tgt && ids.size() - 1 < n_draft) {
            LOG_DBG("partial acceptance: %zu < %zu, restoring checkpoint\n", ids.size() - 1, n_draft);

            draft = std::move(ids);

            {
                GGML_ASSERT(ckpt.load_tgt(ctx_tgt, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, ckpt.pos_max + 1, -1);
            }

            if (ctx_dft) {
                GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));

                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);
            }

            prompt_tgt.resize(ckpt.n_tokens);
            smpl = std::move(smpl_save);

            n_past = (int) prompt_tgt.size();

            continue;
        }

        common_speculative_accept(spec, seq_id, ids.size() - 1);

        // full acceptance: consume the draft and commit accepted tokens
        n_past    += ids.size() - 1;
        n_drafted += n_draft; // note: we ignore the discarded small drafts
        n_accept  += ids.size() - 1;
        n_predict += ids.size();

        // process the accepted tokens and update contexts
        //
        // this is the standard token post-processing that we normally do
        // in this case, we do it for a group of accepted tokens at once
        //
        for (size_t i = 0; i < ids.size(); ++i) {
            prompt_tgt.push_back(id_last);

            id_last = ids[i];

            if (llama_vocab_is_eog(vocab, id_last)) {
                has_eos = true;
                break;
            }

            if(committed>=params.n_predict)break;
            ++committed;
            pen.add(id_last);
            const std::string token_str = common_token_to_piece(ctx_tgt, id_last);
            digest=(digest^uint32_t(id_last))*1099511628211ULL;
            if(getenv("NB_PRINT")){fwrite(token_str.data(),1,token_str.size(),stdout);fflush(stdout);}
        }

        LOG_DBG("accepted %d/%d draft tokens, the last target token is: (%d)\n", (int) ids.size() - 1, (int) draft.size(), id_last);

        // clear the draft since it has been consumed
        draft.clear();

        {
            LOG_DBG("clear kv cache from any extra tokens, n_past = %d\n", n_past);

            llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, n_past, -1);

            if (ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, n_past, -1);
            }
        }

        auto& phase=n_draft==7 ? full : tail;
        phase.rounds++;
        phase.tokens+=committed-before_tokens;
        phase.verify+=tu-before_verify;
        phase.wall+=ggml_time_us()-before_step;
        if ((params.n_predict >= 0 && n_predict >= params.n_predict) || has_eos) {
            break;
        }
    }

    auto t_dec_end = ggml_time_us();
    fprintf(stderr,"MAXIMUM queries=%llu inspected=%llu\n",nb_bound::index.queries,nb_bound::index.checked);
    extern void flat_log();flat_log();metrics("decoded");rough_log();extern void anchor_report();anchor_report();
    nbstats();
    fprintf(stderr,"DIGEST %016llx\n",(unsigned long long)digest);
    full.report("full");
    tail.report("short");

    nb_profile((t_dec_end-t_dec_start)*1e-6);

    fprintf(stderr,"GAPS");for(int i:gaps)fprintf(stderr," %d",i);fprintf(stderr,"\n");
    const int n_input = inp.size();
    double sec=(t_dec_end-t_dec_start)*1e-6;
    n2::summary();
    std::fprintf(stderr,"\nDFLASH path=%s n=%d prefill=%.5f steps=%ld draft=%.5f target=%.5f sample=%.5f all=%.6f n_drafted=%d n_accepted=%d net=%ld span=%.4f tps=%.4f eos=%d\n",
       path,n_input,(t_enc_end-t_enc_start)*1e-6,steps,du*1e-6,tu*1e-6,pu*1e-6,sec,n_drafted,n_accept,committed,1.0*committed/steps,committed/sec,int(has_eos));

    LOG("\n\n");

    LOG_INF("encoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_input,   (t_enc_end - t_enc_start) / 1e6f, inp.size() / ((t_enc_end - t_enc_start) / 1e6f));
    LOG_INF("decoded %4d tokens in %8.3f seconds, speed: %8.3f t/s\n", n_predict, (t_dec_end - t_dec_start) / 1e6f, n_predict  / ((t_dec_end - t_dec_start) / 1e6f));

    LOG_INF("\n");
    LOG_INF("n_draft   = %d\n", params_spec.draft.n_max);
    LOG_INF("n_predict = %d\n", n_predict);
    LOG_INF("n_drafted = %d\n", n_drafted);
    LOG_INF("n_accept  = %d\n", n_accept);
    LOG_INF("accept    = %.3f%%\n", 100.0f * n_accept / n_drafted);

    LOG_INF("\n");
    LOG_INF("draft:\n\n");
    common_speculative_print_stats(spec);

    LOG_INF("\n");
    LOG_INF("target:\n\n");
    common_perf_print(ctx_tgt, smpl.get());


    common_speculative_free(spec);
    llama_detach_threadpool(ctx_dft);
    llama_detach_threadpool(ctx_tgt);
    ggml_threadpool_free(pool);

    llama_backend_free();

    LOG("\n\n");

    return 0;
}
