// Packed 8-position I8MM verification. Input from ggml Q4_0x4/Q8_0x4.
// Pack weights once. Keep the Q4_0 nibble scale constant across K=128 or
// 256. For ordinary (non-uniform) files approximate via bounded multipliers.
#pragma once
#include "nb43_i8mm.h"
#include <cstring>
#include <atomic>
#include <memory>
namespace nbv {
using namespace nb8;
template<int K,bool fine> struct Tile {
    float d[8];
    int8_t w[K/16][64];
    int8_t scale[fine?K/32:1][8];
};
template<int K,bool fine> static void pack(Tile<K,fine> &b,const B4 *p,int pitch){
    for(int h=0;h<8;h++){
        auto x=p+(h/4)*pitch;
        float mx=1e-15f;
        for(int k=0;k<K/32;k++) mx=std::max(mx,std::abs(float(x[k].d[h%4])));
        b.d[h]=fine?mx/15.f:float(x[0].d[h%4])/16.f;
        if constexpr (fine)for(int k=0;k<K/32;k++) b.scale[k][h]=int8_t(lrintf(float(x[k].d[h%4])/b.d[h]));
        for(int k=0;k<K/32;k++)for(int l=0;l<2;l++)
            memcpy(b.w[2*k+l]+8*h,x[k].x+32*l+(h%4)*8,8);
    }
}
template<int K,bool fine>
static inline void block(const Panel<K>& a,const Tile<K,fine>& b,float *dst,size_t bs,bool first){
    int32x4_t acc[4][4]={};
    #pragma clang loop unroll_count(1)
    for(int j=0;j<K/32;j++){
        int8x16_t scales[4];
        if constexpr(fine){
            int8x16_t ids = vcombine_s8(vdup_n_s8(0),vdup_n_s8(1));
            auto r=vld1_s8(b.scale[j]);
            #pragma clang loop unroll(full)
            for(int i=0;i<4;i++) scales[i]=vqtbl1q_s8(vcombine_s8(r,r),vaddq_s8(ids,vdupq_n_s8(2*i)));
        }
        #pragma clang loop unroll(full)
        for(int s=0;s<2;s++){
            int8x16_t raw[4];
            #pragma clang loop unroll(full)
            for(int c=0;c<4;c++) raw[c]=vld1q_s8(b.w[j*2+s]+16*c);
            #pragma clang loop unroll(full)
            for(int part=0;part<2;part++){
                int8x16_t aa[4];
                #pragma clang loop unroll(full)
                for(int r=0;r<4;r++)aa[r]=vld1q_s8(a.data[4*j+s+part*2][2*r]);
                #pragma clang loop unroll(full)
                for(int c=0;c<4;c++){
                    auto v=part?vandq_s8(raw[c],vdupq_n_s8(-16)):vshlq_n_s8(raw[c],4);
                    if constexpr(fine) v=vmulq_s8(vshrq_n_s8(v,4),scales[c]);
                    #pragma clang loop unroll(full)
                    for(int r=0;r<4;r++)acc[r][c]=vmmlaq_s32(acc[r][c],aa[r],v);
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for(int r=0;r<4;r++) {
        #pragma clang loop unroll(full)
        for(int c=0;c<2;c++){
            auto p=vreinterpretq_s64_s32(acc[r][c*2]),q=vreinterpretq_s64_s32(acc[r][c*2+1]);
            auto top=vcvtq_f32_s32(vreinterpretq_s32_s64(vuzp1q_s64(p,q)));
            auto bot=vcvtq_f32_s32(vreinterpretq_s32_s64(vuzp2q_s64(p,q)));
            auto sd=vld1q_f32(b.d+4*c);
            float *s=dst+r*2*bs+4*c;
            vst1q_f32(s,vfmaq_f32(first?vdupq_n_f32(0):vld1q_f32(s),top,vmulq_n_f32(sd,a.d[2*r])));
            vst1q_f32(s+bs,vfmaq_f32(first?vdupq_n_f32(0):vld1q_f32(s+bs),bot,vmulq_n_f32(sd,a.d[2*r+1])));
        }
    }
}
template<int K,bool fine>
static void arrange(Tile<K,fine>* b, const B4 *x,int n,int nc){
    for(int i=0;i<nc;i+=8)for(int k=0;k<n;k+=K)
        pack(*b++,x+i/4*(n/32)+k/32,n/32);
}
template<int K,bool fine>
static void verify(int n,float *s,size_t bs,const Tile<K,fine>* b,const B8* y,int nc){
    alignas(64) Panel<K> a[16384/K];
    for(int k=0;k<n;k+=K) pack8(a[k/K],y+k/32,n/32);
    for(int i=0;i<nc;i+=8){
        for(int k=0;k<n;k+=K){
            if(k+2*K<n) __builtin_prefetch(b+2,0,0);
            block(a[k/K],*b++,s+i,bs,k==0);
        }
    }
}
}

// Process-local cache for this single pair of immutable GGUF models only.
// Entries are not reused after freeing a model. The driver exits on unload.
namespace nbv {
#ifdef NB_G256
using Grid=Tile<256,false>;
#else
using Grid=Tile<256,true>;
#endif
struct Entry {
    std::atomic<uintptr_t> key{0};
    std::unique_ptr<Grid[]> w;
    int n=0,nc=0;
    std::atomic<bool> ready{false};
};
static const Grid *weights(const void *base,int n,int nc){
    static Entry table[32768];
    auto addr=(uintptr_t)base;
    uint64_t hash=(addr>>4)*0x9e3779b97f4a7c15ULL;
    for(unsigned i=0;i<48;i++){
        auto &e=table[((hash>>49)+i)&32767];
        auto key=e.key.load(std::memory_order_acquire);
        if(!key && e.key.compare_exchange_strong(key,addr)){
            e.n=n;e.nc=nc;
#ifdef NB_G256
            // In a mixed model the output head and draft may still have
            // independent scales. Always use the original kernel for them.
            auto p=static_cast<const B4*>(base);
            for(int i=0;i<(nc/4)*(n/32);i+=8)
                for(int j=1;j<8;++j)if(memcmp(p[i].d,p[i+j].d,sizeof(p[i].d))){
                    e.ready.store(true,std::memory_order_release);
                    return nullptr;
                }
#endif
            e.w.reset(new Grid[(nc/8)*(n/256)]);
            arrange(e.w.get(),(const B4*)base,n,nc);
            e.ready.store(true,std::memory_order_release);
            return e.w.get();
        }
        if(key==addr){
            if(!e.ready.load(std::memory_order_acquire)||e.n!=n||e.nc!=nc) return nullptr;
            return e.w.get();
        }
    }
    return nullptr;
}
}
