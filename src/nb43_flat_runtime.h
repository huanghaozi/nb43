// Single-sequence CPU repack extension. In this standalone process both
// models remain allocated through exit. No shared state across processes.
#pragma once
#include "flat_core.h"
#include "flat1.h"
#include <atomic>
#include <unistd.h>
#include <sys/mman.h>
namespace nbflat {
static std::atomic<uintptr_t> key[2048]{};
static std::atomic<long long> packed{},saved{},errors{},uses{},narrow{},compared{};
static int hash(uintptr_t a){return int(((a>>6)*0x9e3779b97f4a7c15ULL)>>53);}
static bool contains(const void *p){
    uintptr_t a=(uintptr_t)p;
    for(int i=hash(a);;i=(i+1)&2047){
        auto v=key[i].load(std::memory_order_acquire);
        if(!v||v==a)return v==a;
    }
}
static bool convert(ggml_tensor *t,const void *data,size_t sz){
    if(!getenv("NB_FLAT")||strncmp(t->name,"blk.",4)||t->ne[2]!=1||t->ne[3]!=1||
       !eligible(t->ne[0],t->ne[1])||data==t->data)return false;
    int n=t->ne[0],m=t->ne[1];
    uintptr_t a=(uintptr_t)t->data,b=(uintptr_t)data;
    if(a+sz>b&&b+sz>a)return false;
    if(sz!=count(n,m)*1152)return false;
    n2::touch(t->data,count(n,m)*sizeof(Payload),n2::WEIGHTS);
    n2::touch((uint8_t*)t->data+count(n,m)*sizeof(Payload),count(n,m)*sizeof(Scales),n2::SCALES);
    if(!pack(n,m,data,t->data,sz))return false;
    unsigned long page=sysconf(_SC_PAGESIZE);
    if(page>=4096&&page<=65536&&!(page&(page-1))){
        uintptr_t l=(a+physical(n,m)+page-1)&~(page-1),r=(a+sz)&~(page-1);
        if(l<r && madvise((void*)l,r-l,MADV_DONTNEED))errors++;
    }
    for(int i=hash(a),z=0;z<2048;z++,i=(i+1)&2047){
        uintptr_t empty=0;
        if(key[i].compare_exchange_strong(empty,a)){
            packed++;saved+=sz-physical(n,m);return true;
        }
        if(empty==a)std::abort();
    }
    std::abort();
}
static nb8::Panel<256> A[10752/256];
static inline void prepare(int n,const void* v,int g){
    const auto *y=(const nb8::B8*)v;
    for(int k=0;k<n/256;k++)halfpack<nb8::B8,256>(A[k],y+k*8,n/32,g);
}
static void dot(int n,int m,int first,int len,const void *base,float *out,int bs,const void *q,int nr,int pitch){
    if(first%8||len%8||len<32||first+len>m||n>10752||nr<1)std::abort();
    auto w=(const Payload*)base;
    auto d=(const Scales*)(w+count(n,m));
    int begin=(first/8)*(n/256);
    w+=begin;d+=begin;
    if(nr==1){
        if(auto kernel=nb43_current()){
            kernel(n,len,w,d,q,out);
            if(first==0)n2::b1++;
            return;
        }
    }
    if(nr==8&&first==0)n2::b8++;
    const bool fast=(nr/4==2);
    if(fast){
        for(int c=0;c<len;c+=8){
            auto offset=c/8*(n/256);
            for(int k=0;k<n/256;k++){
                auto z=offset+k;
                block(A[k],w[z],d[z],out+c,bs,k==0);
            }
        }
        if(first==0)uses.fetch_add(1,std::memory_order_relaxed);
    }
    static const bool verify=std::getenv("NB_FLAT_ASSERT")!=nullptr;
    const bool test=verify && fast && first==0;
    if(nr==8&&!test)return;
    if(first==0)narrow.fetch_add(1,std::memory_order_relaxed);
    alignas(64) uint8_t scratch[16*10752/32*18];
    for(int c=0;c<len;c+=16){
        int nc=std::min(16,len-c);
        for(int j=0;j<nc;j+=8){
            int off=(c+j)/8*(n/256);
            expand(n,w+off,d+off,scratch+j*(n/32)*18);
        }
        if(test&&c==0){
            alignas(64) float ref[8*16];
            stream8::verify(n,ref,nc,(const nb8::B4*)scratch,(const nb8::B8*)q,nc);
            for(int row=0;row<8;row++)if(memcmp(out+row*bs,ref+row*nc,nc*sizeof(float))){
                fprintf(stderr,"FLAT disagrees n=%d row=%d\n",n,row);std::abort();
            }
            compared.fetch_add(1,std::memory_order_relaxed);
        }
        if(!fast&&nr>=4)ggml_gemm_q4_0_4x8_q8_0(n,out+c,bs,scratch,q,nr-nr%4,nc);
        for(int row=nr-nr%4;row<nr;row++){
            ggml_gemv_q4_0_4x8_q8_0(n,out+row*bs+c,m,scratch,(const char*)q+size_t(pitch)*row,1,nc);
        }
        if(test&&nr==8)return;
    }
}
}
void flat_log(){
    using namespace nbflat;
    fprintf(stderr,"FLAT weights=%lld saved=%lld errors=%lld used=%lld narrow_or_test=%lld compared=%lld\n",
        packed.load(),saved.load(),errors.load(),uses.load(),narrow.load(),compared.load());
}
