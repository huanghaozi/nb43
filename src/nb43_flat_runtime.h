// Single-sequence CPU repack extension. In this standalone process both
// models remain allocated through exit. No shared state across processes.
#pragma once
#include "flat_core.h"
#include "flat1.h"
#include "t32.h"
#include "two.h"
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
    const size_t resident=n2::three?t32::bytes(n,m):physical(n,m);
    if(n2::three){
        static t32::Reader reader(n2::three);
        if(resident>sz)std::abort();
        n2::touch(t->data,resident,n2::WEIGHTS,m);
        reader.read(t->name,n,m,t->data);
        if(n2::native_pair){
            t32::zip_weights((t32::Panel*)t->data,resident/sizeof(t32::Panel));
            n2::native_count++;
        }
        n2::low_count++;
        n2::low_bytes+=resident;
    }else{
        n2::touch(t->data,count(n,m)*sizeof(Payload),n2::WEIGHTS,m);
        n2::touch((uint8_t*)t->data+count(n,m)*sizeof(Payload),count(n,m)*sizeof(Scales),n2::SCALES,m);
        if(!pack(n,m,data,t->data,sz,n2::lane_weights))return false;
    }
    if(n2::measure && (n==10752||m==10752) && n2::ff_count<132){
        n2::ff[n2::ff_count++]={(const uint8_t*)t->data,physical(n,m)};
    }
    unsigned long page=sysconf(_SC_PAGESIZE);
    if(page>=4096&&page<=65536&&!(page&(page-1))){
        uintptr_t l=(a+resident+page-1)&~(page-1),r=(a+sz)&~(page-1);
        if(l<r && madvise((void*)l,r-l,MADV_DONTNEED))errors++;
    }
    for(int i=hash(a),z=0;z<2048;z++,i=(i+1)&2047){
        uintptr_t empty=0;
        if(key[i].compare_exchange_strong(empty,a)){
            packed++;saved+=sz-resident;return true;
        }
        if(empty==a)std::abort();
    }
    std::abort();
}
static nb8::Panel<256> A[10752/256];
// Quantize one contiguous 32-value slice, preserving upstream's two FP32
// divisions, fp16 scale storage and nearest-even integer conversion.
static inline void quant32(const float *p,B8& dst,int row){
    float32x4_t v[8];
    float32x4_t mx=vdupq_n_f32(0);
    #pragma clang loop unroll(full)
    for(int j=0;j<8;j++){
        v[j]=vld1q_f32(p+4*j);
        mx=vmaxq_f32(mx,vabsq_f32(v[j]));
    }
    const float d=vmaxvq_f32(mx)/127.f;
    dst.d[row]=(float16_t)d;
    const float id=d?1.f/d:0.f;
    #pragma clang loop unroll(full)
    for(int j=0;j<4;j++){
        auto lo=vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v[2*j],id)));
        auto hi=vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(v[2*j+1],id)));
        vst1_s8(dst.x+j*32+row*8,vmovn_s16(vcombine_s16(lo,hi)));
    }
}
// Assign entire K panels, including both halves, to a single worker. The
// previous two producers wrote different bytes in the same cache lines.
static inline void pack_columns(const float *x,int n,int ith,int nth){
    const int panels=n/256;
    for(int k=ith;k<panels;k+=nth){
        alignas(64) B8 tmp[16];
        for(int g=0;g<2;g++){
            for(int row=0;row<4;row++){
                auto p=x+(4*g+row)*n+k*256;
                for(int j=0;j<8;j++)quant32(p+32*j,tmp[g*8+j],row);
            }
            halfpack<B8,256>(A[k],tmp,8,g);
        }
    }
}
// Diagnostic only. The normal path never materializes the reference panel.
static void check_columns(const void *q,int n,int ith,int nth){
    for(int k=ith;k<n/256;k+=nth){
        Panel<256> ref;
        for(int g=0;g<2;g++)halfpack<B8,256>(ref,(const B8*)q+k*8,n/32,g);
        if(memcmp(ref.d,A[k].d,sizeof(ref.d))||memcmp(ref.data,A[k].data,sizeof(ref.data))){
            fprintf(stderr,"panel mismatch n=%d k=%d\n",n,k);
            std::abort();
        }
        n2::verified8.fetch_add(1,std::memory_order_relaxed);
    }
}
static inline void prepare(int n,const void* v,int g){
    const auto *y=(const nb8::B8*)v;
    for(int k=0;k<n/256;k++)halfpack<nb8::B8,256>(A[k],y+k*8,n/32,g);
}
static void dot(int n,int m,int first,int len,const void *base,float *out,int bs,const void *q,int nr,int pitch){
    if(first%8||len%8||len<32||first+len>m||n>10752||nr<1)std::abort();
    if(n2::three&&nr<=2){
        const auto *start=(const t32::Panel*)base+(first/8)*(n/32);
        if(nr==1)t32::dot<1>(n,len,start,q,pitch,out,bs,n2::native_pair);
        else t32::dot<2>(n,len,start,q,pitch,out,bs,n2::native_pair);
        if(first==0){if(nr==2)n2::both++;else n2::b1++;}
        return;
    }
    auto w=(const Payload*)base;
    auto d=(const Scales*)(w+count(n,m));
    int begin=(first/8)*(n/256);
    w+=begin;d+=begin;
    if(nr==2&&n2::reuse){
        pair4(n,len,w,d,q,pitch,out,bs);
        if(first==0)n2::both++;
        return;
    }
    if(nr==1){
        if(n2::lane_weights){
            auto fn=nb43_current();
            if(n2::lane_neon.load(std::memory_order_relaxed)||fn==nb43_neon){
                if(n2::lane_trial&&!n2::lane_neon.load(std::memory_order_relaxed))
                    n2::lane_fallback.fetch_add(1,std::memory_order_relaxed);
                nb43_lane_neon(n,len,w,d,q,out);
            }else if(fn==nb43_s128)nb43_lane_s128(n,len,w,d,q,out);
            else std::abort();
            if(first==0)n2::b1++;
            return;
        }
        if(auto kernel=nb43_current()){
            kernel(n,len,w,d,q,out);
            if(first==0)n2::b1++;
            return;
        }
    }
    if(nr==8&&first==0)n2::b8++;
    const bool fast=!n2::three&&(nr/4==2);
    if(fast){
        for(int c=0;c<len;c+=8){
            auto offset=c/8*(n/256);
            for(int k=0;k<n/256;k++){
                auto z=offset+k;
                if(n2::lane_weights)block<true>(A[k],w[z],d[z],out+c,bs,k==0);
                else block(A[k],w[z],d[z],out+c,bs,k==0);
            }
        }
        if(first==0)uses.fetch_add(1,std::memory_order_relaxed);
    }
    static const bool verify=std::getenv("NB_FLAT_ASSERT")!=nullptr;
    const bool test=verify && fast && first==0;
    if(fast&&nr==8&&!test)return;
    if(first==0)narrow.fetch_add(1,std::memory_order_relaxed);
    alignas(64) uint8_t scratch[16*10752/32*18];
    for(int c=0;c<len;c+=16){
        int nc=std::min(16,len-c);
        for(int j=0;j<nc;j+=8){
            int off=(c+j)/8*(n/256);
            if(n2::three)t32::expand(n,(const t32::Panel*)base+((first+c+j)/8)*(n/32),scratch+j*(n/32)*18,n2::native_pair);
            else expand(n,w+off,d+off,scratch+j*(n/32)*18,n2::lane_weights);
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
