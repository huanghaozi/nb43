#include "nb43_dense8_core.h"
#include <memory>
#include <unordered_map>
#include <unistd.h>
#include <sys/mman.h>
#include <new>
namespace d8 {
static std::atomic<unsigned long long> released{},discard_failed{};
static void sync8(const ggml_compute_params *p){
#ifdef NB_UNIT
    extern void test_sync();
    test_sync();
#else
    ggml_barrier(p->threadpool);
#endif
}
static constexpr size_t chunk=128*2048;
static_assert(sizeof(Tile)*8+63<chunk);
static Tile *located(uint8_t *b,int g){
    auto a=((uintptr_t)b+63)&~uintptr_t(63);
    return (Tile*)(a+g*sizeof(Tile));
}
static void trim(uint8_t *base){
    static const size_t page=sysconf(_SC_PAGESIZE);
    if(page<4096||page>65536||(page&(page-1)))return;
    auto first=((uintptr_t)located(base,8)+page-1)&~(page-1);
    auto last=((uintptr_t)base+chunk)&~(page-1);
    if(first>=last)return;
    // No file-backed buffers are passed by this driver. Do not touch boundary pages.
    if(!madvise((void*)first,last-first,MADV_DONTNEED))released+=last-first;
    else discard_failed++;
}
struct Pair {Tile k,v;};
struct Store {int used=0;int end=0; const void *v=nullptr; std::vector<std::unique_ptr<Pair>> saved;};
static std::atomic<unsigned long long> groups{},tiles{},packs{},retained{},masked{};
static std::unordered_map<const void*,Store> per_worker[16];
static bool changed(const ggml_tensor *k,int worker){
    if(worker<0||worker>=16)return true;
    auto &states=per_worker[worker];
    auto i=states.find(k->data);
    return i!=states.end()&&i->second.used>0;
}
static bool attention(const ggml_compute_params *worker,ggml_tensor *d,float scale){
    auto *q=d->src[0],*k=d->src[1],*v=d->src[2],*m=d->src[3];
    static const bool compact=std::getenv("NB_D8_LAYOUT")!=nullptr;
    int nq=int(q->ne[1]);
    if(nq<1||nq>8||(!compact&&nq!=8)||k->type!=GGML_TYPE_F16||v->type!=GGML_TYPE_F16||
       k->nb[0]!=2||v->nb[0]!=2||q->nb[0]!=4||d->nb[0]!=4||m->nb[0]!=2||
       k->nb[1]!=v->nb[1]||k->nb[1]%2||k->nb[1]>131072||k->ne[1]>32768||
       (worker->nth!=8 && (worker->nth!=16 || compact))||!nb_decoding.load(std::memory_order_acquire))return false;
    static const bool persist=std::getenv("NB_D8_CACHE")!=nullptr;
    static const int prefix=[](){auto z=getenv("NB_D8_PREFIX");return z?std::clamp(atoi(z),0,16):0;}();
    const int nk=k->ne[1],stride=k->nb[1]/2;
    if(compact&&(stride!=1024||k->nb[2]!=256||v->nb[2]!=256||k->ne[3]!=1||v->ne[3]!=1))return false;
    auto &h=per_worker[worker->ith][k->data];
    if(h.used&&h.v!=v->data)std::abort();

    const F16 *masks[8];
    for(int t=0;t<8;t++)masks[t]=(const F16*)((char*)m->data+std::min(t,nq-1)*m->nb[1]);
    int end=nk;while(end&&masks[0][end-1]==-INFINITY)--end;
    if((!h.used&&end<136+prefix)||(!compact&&end+7>nk))return false;
    if(h.used&&end<=prefix+128*h.used)std::abort();
    int count=std::max(h.used,(end-8-prefix)/128),stop=prefix+count*128;
    int last=stop;
    for(int t=0;t<8;t++){
        // A non-zero bias / masked key in a tile requires the original operator.
        const F16 *a=masks[t];
        int j=0;uint16x8_t any={};
        for(;j+8<=stop;j+=8)any=vorrq_u16(any,vreinterpretq_u16_f16(vld1q_f16(a+j)));
        if(vmaxvq_u16(any))return false;
        for(;j<stop;j++)if(a[j]!=0)return false;
        int n=nk;while(n>stop&&a[n-1]==-INFINITY)--n;
        last=std::max(last,n);
    }
    const int suffix=last-stop+prefix;
    if(suffix<1||suffix>160)return false;
    const int lane=(worker->ith+worker->nth-1)%worker->nth;
    const int g=worker->nth==16?lane/2:lane;
    const int lo=worker->nth==16?3*(lane%2):0, hi=lo+(worker->nth==16?3:6);
    auto key=(const F16*)((char*)k->data+g*k->nb[2]);
    auto val=(const F16*)((char*)v->data+g*v->nb[2]);


    if(h.end>=end || h.end+8<end || h.v!=v->data || int(h.saved.size())>count){
        retained.fetch_sub(h.saved.size(),std::memory_order_relaxed);
        h.saved.clear();
    }
    h.end=end;h.v=v->data;
    static thread_local Query qs[6];
    const float *rows[48];float *dst[48];const F16 *causal[48];
    alignas(64) F16 compact_mask[8][160];
    for(int j=0;j<48;j++){
        const int t=std::min(j/6,nq-1),r=g*6+j%6;
        rows[j]=(const float*)((char*)q->data+t*q->nb[1]+r*q->nb[2]);
        dst[j]=(float*)((char*)d->data+t*d->nb[2]+r*d->nb[1]);
        causal[j]=prefix?compact_mask[t]:masks[t]+stop;
    }
    for(int j=lo;j<hi;j++)start(qs[j],rows+8*j,scale);
    static thread_local Pair scratch;
    unsigned newtiles=0;
    if(compact){
        // Only the retired, contiguous FP16 cache prefix owned by this run is repurposed.
        // The 8 rows at risk of speculative rollback, plus any remainder, are excluded.
        auto block=[&](void *base,int i){return (uint8_t*)base+size_t(prefix)*2048+size_t(i)*chunk;};
        for(int i=h.used;i<count;i++){
            auto k0=block(k->data,i),v0=block(v->data,i);
            pack((const F16*)k0+128*g,(const F16*)v0+128*g,1024,scratch.k,scratch.v);
            sync8(worker);
            ::new ((void*)located(k0,g)) Tile(scratch.k);
            ::new ((void*)located(v0,g)) Tile(scratch.v);
            sync8(worker);
            if(!g){trim(k0);trim(v0);}
            newtiles++;
        }
        h.used=count;
        for(int i=0;i<count;i++){
            auto kt=located(block(k->data,i),g),vt=located(block(v->data,i),g);
            for(int j=lo;j<hi;j++)accumulate(qs[j],*kt,*vt);
        }
    }else
    for(int i=0;i<count;i++){
        Pair *data=&scratch;
        if(i<int(h.saved.size()))data=h.saved[i].get();
        else{
            if(persist){
                h.saved.emplace_back(new Pair);
                data=h.saved.back().get();
                retained.fetch_add(1,std::memory_order_relaxed);
            }
            size_t offset=size_t(prefix+128*i)*stride;
            pack(key+offset,val+offset,stride,data->k,data->v);newtiles++;
        }
        for(int j=lo;j<hi;j++)accumulate(qs[j],data->k,data->v);
    }
    const auto *kt=key+stop*stride,*vt=val+stop*stride;
    int pitch=stride;
    if(prefix){
        static thread_local F16 tk[160*128],tv[160*128];
        for(int j=0;j<suffix;j++){
            int off=j<prefix?j:j-prefix+stop;
            memcpy(tk+128*j,key+off*stride,256);memcpy(tv+128*j,val+off*stride,256);
            for(int t=0;t<8;t++)compact_mask[t][j]=masks[t][off];
        }
        kt=tk;vt=tv;pitch=128;
    }
    for(int j=lo;j<hi;j++)finish(qs[j],rows+8*j,kt,vt,pitch,suffix,causal+8*j,scale,dst+8*j);
    groups.fetch_add(1,std::memory_order_relaxed);
    tiles.fetch_add(count,std::memory_order_relaxed);
    packs.fetch_add(newtiles,std::memory_order_relaxed);
    masked.fetch_add(suffix,std::memory_order_relaxed);
    return true;
}
static void report(){
    fprintf(stderr,"COMPACT8 released=%llu failed=%llu\n",released.load(),discard_failed.load());
    fprintf(stderr,"DENSE8 groups=%llu tiles=%llu packed=%llu retained_bytes=%llu suffix=%llu\n",
        groups.load(),tiles.load(),packs.load(),retained.load()*sizeof(Pair),masked.load());
}
}
