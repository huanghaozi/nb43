// CPU-only runtime for a pinned llama.cpp without OpenMP.
// The pthread pool assigns selected CPUs to workers 1..n-1, then 0.
#pragma once
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <sched.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <sys/mman.h>
#include <cerrno>
#include <atomic>
#include "region_pages.h"
namespace n2 {
inline int cores[24], width, dual, nodes[2];
inline std::atomic<unsigned long> matrices{}, samples{}, local{}, b1{}, b8{};
enum Region { WEIGHTS, SCALES, HEAD };
struct Counts { unsigned long local=0, sampled=0; };
inline Counts placed[3];
inline unsigned long advice_ok, advice_calls;
inline int advice_error;
inline bool small_pages,run18,run19,no_policy,run20,fast_pair;
inline nbpages::Plan pages;
inline std::atomic<unsigned> reduced{},norm_pack{},paired_kv{},angle_reuse{},angle_build{};
inline unsigned policy_ok,policy_calls;
inline int policy_error;
inline std::atomic<unsigned> pair_gate{},packed_pair{};
inline std::atomic<unsigned> pin_seen{}, pin_ok{};
// common_context_can_seq_rm() may execute a two-token graph on temporary
// workers. Its main thread survives and must not consume our one-shot check.
inline std::atomic<bool> pool_ready{false};
inline std::atomic<unsigned long> prep1{},prep8{},verified8{},paired{};
inline bool parallel_prep,paired_head,lane_weights,lane_trial,measure;
inline bool tuned,skew;
inline const char *three;
inline bool mtp,trial_mtp,continuous,native_pair,joint,live,front;
inline std::atomic<unsigned> joint_calls{};
inline std::atomic<unsigned> native_count{},native_mm{},native_mv{};
// For an active two-row verification graph only. Negative IDs disable
// the shortcut during prefill, warmup and ordinary one-row decoding.
inline int candidate=-1;
inline bool skipped_head;
extern "C" void nb_local_choice(const float *logits,int slot,int first,int len);
extern "C" bool nb_reject_second();
inline bool relay_test,reuse,fast3,team,dual_opt,crosscheck,stream,flow;
inline std::atomic<unsigned> prefix_ffn{},helper_q{},fast_norm{},guard_norm{};
inline std::atomic<unsigned> early{},priv_ffn{};
inline std::atomic<unsigned> grouped{};
inline const void *gate[22];
inline unsigned gate_count;
alignas(128) inline unsigned char gate_q[96*34];
inline std::atomic<unsigned long> both{};
inline std::atomic<unsigned long> low_count{},low_bytes{};
inline std::atomic<unsigned> joins{},full_ffn{},qkv{},residual{};
// The same cut governs first touch and computation. Preserve complete 8-row
// tiles, complete Q8 blocks for SwiGLU, and equal work within each node.
inline int cut(int m){
    if(team){
        // Equal head ownership. Keep the slightly faster node's share of
        // FFN rows larger, with integral 32-value blocks at all boundaries.
        if(m==6144)return 3072;
        if(width==24&&skew){
            if(m==10752)return 4992;
            if(m==3072)return 1440;
        }
    }
    if(skew){
        if(m==10752)return 4864;
        if(m==3072)return 1408;
        if(m==6144)return 2816;
    }
    return m/2;
}
struct Rows { int start,len; };
inline Rows rows(int slot,int nth,int m){
    if(nth==24){
        const int unit=m==10752?32:8;
        const int half=cut(m),offset=slot<12?0:half;
        const int blocks=(slot<12?half:m-half)/unit,j=slot%12;
        const int l=blocks*j/12,h=blocks*(j+1)/12;
        return {offset+l*unit,(h-l)*unit};
    }
    if(!skew||nth!=16)return {slot*(m/nth),m/nth};
    int mid=cut(m),size=slot<8 ? mid/8 : (m-mid)/8;
    return {(slot<8?0:mid)+(slot%8)*size,size};
}
struct FfnSlice {const uint8_t *data; size_t bytes;};
inline FfnSlice ff[132];
inline unsigned ff_count;
inline std::atomic<bool> lane_neon{};
inline std::atomic<unsigned> lane_fallback{};
inline int rank(int ith,int nth){return (ith+nth-1)%nth;}
inline bool configure(int n){
    if(n!=2&&n!=4&&n!=8&&n!=16&&n!=24)return false;
    cpu_set_t cp;
    if(sched_getaffinity(0,sizeof(cp),&cp))return false;
    for(int i=0;i<CPU_SETSIZE;i++)if(CPU_ISSET(i,&cp)){
        if(width>=n||i>=GGML_MAX_N_THREADS)return false;
        cores[width++]=i;
    }
    if(width!=n)return false;
    const char *value=getenv("NB_NODES");
    dual=value&&sscanf(value,"%d,%d",&nodes[0],&nodes[1])==2&&nodes[0]!=nodes[1];
    small_pages=dual&&getenv("NB_BASE_PAGES");
    parallel_prep=!getenv("NB_REF_PREP");
    paired_head=!getenv("NB_REF_HEAD");
    measure=getenv("NB_METER")!=nullptr;
    lane_weights=getenv("NB_LANE")!=nullptr;
    tuned=getenv("NB_TUNE")!=nullptr;
    skew=tuned&&!getenv("NB_EQUAL");
    three=getenv("NB_T32");
    mtp=getenv("NB_MTP")!=nullptr;
    trial_mtp=mtp&&getenv("NB_MTP_TRIAL")!=nullptr;
    continuous=mtp&&getenv("NB_CONTINUOUS")!=nullptr;
    native_pair=getenv("NB_NATIVE_PAIR")!=nullptr;
    joint=getenv("NB_JOINT")!=nullptr;
    live=getenv("NB_LIVE")!=nullptr;
    front=live&&!getenv("NB_NO_FRONT");
    run18=getenv("NB_RUN18")!=nullptr;
    run19=getenv("NB_RUN19")!=nullptr;
    run20=getenv("NB_RUN20")!=nullptr;
    if((run20&&!run19)||(run19&&!run18))return false;
    fast_pair=run20&&!getenv("NB_OLD_PAIR");
    no_policy=getenv("NB_NO_POLICY")!=nullptr;
    if(run18&&(!front||!joint||width!=24))return false;
    if((joint&&!native_pair)||(live&&!joint))return false;
    if((continuous&&trial_mtp)||(native_pair&&!continuous))return false;
    reuse=mtp||getenv("NB_REUSE")!=nullptr;
    fast3=getenv("NB_FAST3")!=nullptr;
    team=getenv("NB_TEAM")!=nullptr;
    if(team&&(!fast3||!tuned||!dual||(width!=16&&width!=24)))return false;
    dual_opt=getenv("NB_DUAL_OPT")!=nullptr;
    crosscheck=getenv("NB_CROSS")!=nullptr;
    stream=getenv("NB_STREAM")!=nullptr;
    flow=getenv("NB_PREFIX")!=nullptr;
    if(((stream||flow)&&!dual_opt)||(stream&&flow))return false;
    if((width==24&&!team)||(dual_opt&&(!team||width!=24))||(crosscheck&&!dual_opt))return false;
    relay_test=getenv("NB_RELAY")!=nullptr;
    if(relay_test&&(!team||width!=24||dual_opt))return false;
    if(mtp&&(!team||width!=24||dual_opt||relay_test||getenv("NB_REUSE")))return false;
    if(fast3&&(!three||(reuse&&!mtp)))return false;
    if((three||reuse) && !tuned)return false;
    if((measure||tuned) && (!lane_weights||!dual||(width!=16&&!team)||!parallel_prep))return false;
    if(tuned && (measure||strcmp(getenv("NB_LANE"),"fixed")||getenv("NB_FLAT_ASSERT")))return false;
    lane_trial=lane_weights&&!strcmp(getenv("NB_LANE"),"trial");
    if(lane_weights&&(!getenv("NB_PLAIN")||!getenv("NB_FLAT")))return false;
    if(run20&&!getenv("NB_OLD_PAGES"))pages.setup(!no_policy,small_pages);
    fprintf(stderr,"PLAN workers=%d split=%d first=%d mid=%d\n",width,dual,cores[0],cores[width/2]);
    return true;
}
// A hint on the interior of a newly allocated private CPU repack buffer only.
// No global THP change, memory migration, prefault or extra copy. Do this
// before any first touch so neighbouring shards can fault independently.
inline void prepare_mapping(void *buffer,size_t bytes){
    if(!small_pages||!buffer||bytes<65536)return;
    const long page=sysconf(_SC_PAGESIZE);
    if(page<=0||page>65536||(page&(page-1)))return;
    const uintptr_t base=(uintptr_t)buffer, mask=(uintptr_t)page-1;
    if(base>UINTPTR_MAX-bytes)return;
    const uintptr_t lo=(base+mask)&~mask, hi=(base+bytes)&~mask;
    if(hi<=lo)return;
    // Explicit local allocation on private repack pages. Retain first
    // touch and fallback nodes. No migration, no process-wide policy.
    if(run18&&!no_policy){
        ++policy_calls;
#if defined(SYS_mbind)
        constexpr int local_mode=4; // Linux MPOL_LOCAL
        if(!syscall(SYS_mbind,(void*)lo,hi-lo,local_mode,nullptr,0UL,0UL))++policy_ok;
        else policy_error=errno;
#else
        policy_error=ENOSYS;
#endif
    }
    ++advice_calls;
    if(!madvise((void*)lo,hi-lo,MADV_NOHUGEPAGE))++advice_ok;
    else advice_error=errno;
}
// Check each worker's effective mask once in a full-width row-split operation.
// A matching bit means pinning agrees with which half this worker reads.
inline void observe_slot(int slot,int nth){
    static thread_local bool done=false;
    if(done||nth!=width||!pool_ready.load(std::memory_order_acquire))return;
    done=true;
    cpu_set_t cp;
    const unsigned bit=1u<<slot;
    if(!sched_getaffinity(0,sizeof(cp),&cp)&&CPU_COUNT(&cp)==1&&CPU_ISSET(cores[slot],&cp))
        pin_ok.fetch_or(bit,std::memory_order_relaxed);
    pin_seen.fetch_or(bit,std::memory_order_relaxed);
}
inline void bind(int cpu){
    cpu_set_t m;
    CPU_ZERO(&m);
    CPU_SET(cpu,&m);
    if(sched_setaffinity(0,sizeof(m),&m))std::abort();
}
// Only for private, uninitialized destination bytes immediately overwritten by repack.
// A pre-existing resident page may not follow first touch. Never force migration.
inline void touch(void *buffer,size_t bytes,Region kind,int m=0){
    if(!dual||bytes<65536||!buffer)return;
    cpu_set_t saved;
    if(sched_getaffinity(0,sizeof(saved),&saved))std::abort();
    size_t page=(size_t)sysconf(_SC_PAGESIZE);
    uintptr_t base=(uintptr_t)buffer;
    const size_t split=m ? (bytes/m)*cut(m) : bytes/2;
    for(int g=0;g<2;g++){
        bind(cores[g*(width/2)]);
        uintptr_t l=base+(g?split:0),r=base+(g?bytes:split);
        // The parent buffer is MADV_NOHUGEPAGE. Re-enable only complete
        // aligned spans whose first writer and readers share one node.
        if(run20&&kind!=SCALES)pages.advise(l,r);
        for(uintptr_t q=(l+page-1)&~(page-1);q<r;q+=page)
            *reinterpret_cast<volatile uint8_t*>(q)=0;
    }
    if(sched_setaffinity(0,sizeof(saved),&saved))std::abort();
    matrices++;
#if defined(SYS_move_pages)
    void *ptr[8];int status[8]={};
    for(int i=0;i<8;i++){
        size_t off=i<4?0:split, span=i<4?split:bytes-split;
        ptr[i]=(void*)((base+off+span*(2*(i%4)+1)/8)&~(page-1));
    }
    if(bytes>=page*16&&!syscall(SYS_move_pages,0,8,ptr,nullptr,status,0)){
        for(int i=0;i<8;i++)if(status[i]>=0){
            samples++; placed[kind].sampled++;
            if(status[i]==nodes[i/4]){local++;placed[kind].local++;}
        }
    }
#endif
}
inline void summary(){
    if(run20)fprintf(stderr,"REGION task_local=%d errno=%d pmd_KiB=%zu hint_MiB=%zu/%zu hint_errno=%d fast_pair=%d\n",
        pages.policy,pages.policy_error,pages.granule>>10,pages.hinted>>20,pages.requested>>20,pages.hint_error,int(fast_pair));
    if(run19)fprintf(stderr,"FOLD distributed=%u packed=%u shared_kv=%u rope_reuse=%u rope_build=%u\n",
        reduced.load(),norm_pack.load(),paired_kv.load(),angle_reuse.load(),angle_build.load());
    if(run18)fprintf(stderr,"POLICY local=%u/%u errno=%d joint_pack=%u private_ffn=%u\n",
        policy_ok,policy_calls,policy_error,packed_pair.load(),pair_gate.load());
    fprintf(stderr,"WORK pack1=%lu pack8=%lu checked=%lu head16=%lu pin_bad=0x%x\n",
            prep1.load(),prep8.load(),verified8.load(),paired.load(),pin_seen.load()&~pin_ok.load());
    fprintf(stderr,"NUMA touched=%lu local=%lu sampled=%lu direct_b1=%lu flat_b8=%lu\n",
        matrices.load(),local.load(),samples.load(),b1.load(),b8.load());
    long huge=-1;
    if(FILE *f=fopen("/proc/self/smaps_rollup","r")){
        char line[256];
        while(fgets(line,sizeof(line),f))
            if(sscanf(line,"AnonHugePages: %ld",&huge)==1)break;
        fclose(f);
    }
    fprintf(stderr,"PAGES mode=%s advice=%lu/%lu errno=%d huge_KiB=%ld pins=%d/%d workers=%d\n",
            small_pages?"base":"system",advice_ok,advice_calls,advice_error,huge,
            __builtin_popcount(pin_ok.load()),__builtin_popcount(pin_seen.load()),width);
    if(dual)fprintf(stderr,"LOCAL data=%lu/%lu scale=%lu/%lu head=%lu/%lu\n",
            placed[WEIGHTS].local,placed[WEIGHTS].sampled,placed[SCALES].local,
            placed[SCALES].sampled,placed[HEAD].local,placed[HEAD].sampled);
}
}
