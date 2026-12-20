// Original 8x8x256 scale rule. Consume the two interleaved 4-row
// panels directly. No persistent weight transform, even at prefill.
#pragma once
#include "nb43_v8.h"
namespace stream8 {
using namespace nb8;
static std::atomic<unsigned long long> bytes{},fallback{};
static inline void block(const Panel<256>& a,const B4 *lo,const B4 *hi,float *dst,size_t bs,bool first){
    int32x4_t acc[4][4]={};
    #pragma clang loop unroll_count(1)
    for(int j=0;j<8;j++){
        #pragma clang loop unroll(full)
        for(int s=0;s<2;s++){
            int8x16_t raw[4]={vld1q_s8(lo[j].x+32*s),vld1q_s8(lo[j].x+32*s+16),
                              vld1q_s8(hi[j].x+32*s),vld1q_s8(hi[j].x+32*s+16)};
            #pragma clang loop unroll(full)
            for(int part=0;part<2;part++){
                int8x16_t aa[4];
                #pragma clang loop unroll(full)
                for(int r=0;r<4;r++)aa[r]=vld1q_s8(a.data[4*j+s+part*2][2*r]);
                #pragma clang loop unroll(full)
                for(int c=0;c<4;c++){
                    auto v=part?vandq_s8(raw[c],vdupq_n_s8(-16)):vshlq_n_s8(raw[c],4);
                    #pragma clang loop unroll(full)
                    for(int r=0;r<4;r++)acc[r][c]=vmmlaq_s32(acc[r][c],aa[r],v);
                }
            }
        }
    }
    float32x4_t scales[2]={vmulq_n_f32(vcvt_f32_f16(vld1_f16(lo->d)),1.f/16),
                           vmulq_n_f32(vcvt_f32_f16(vld1_f16(hi->d)),1.f/16)};
    #pragma clang loop unroll(full)
    for(int r=0;r<4;r++){
        #pragma clang loop unroll(full)
        for(int c=0;c<2;c++){
            auto p=vreinterpretq_s64_s32(acc[r][c*2]),q=vreinterpretq_s64_s32(acc[r][c*2+1]);
            auto top=vcvtq_f32_s32(vreinterpretq_s32_s64(vuzp1q_s64(p,q)));
            auto bot=vcvtq_f32_s32(vreinterpretq_s32_s64(vuzp2q_s64(p,q)));
            float *s=dst+r*2*bs+4*c;
            vst1q_f32(s,vfmaq_f32(first?vdupq_n_f32(0):vld1q_f32(s),top,vmulq_n_f32(scales[c],a.d[2*r])));
            vst1q_f32(s+bs,vfmaq_f32(first?vdupq_n_f32(0):vld1q_f32(s+bs),bot,vmulq_n_f32(scales[c],a.d[2*r+1])));
        }
    }
}
// Immutable GGUFs during one process. Cache validity only, no tensor data.
static bool uniform(const B4 *p,int n,int nc){
    struct Entry{std::atomic<uintptr_t> key{0};std::atomic<int> good{0};int n,nc;};
    static Entry table[65536];
    uintptr_t key=(uintptr_t)p;
    unsigned hash=((key>>4)*0x9e3779b97f4a7c15ULL)>>48;
    for(unsigned i=0;i<64;i++){
        auto &e=table[(hash+i)&65535];
        auto cur=e.key.load(std::memory_order_acquire);
        if(!cur && e.key.compare_exchange_strong(cur,key)){
            e.n=n;e.nc=nc;
            for(int j=0;j<(nc/4)*(n/32);j+=8){
                uint64_t d;memcpy(&d,p[j].d,8);
                for(int l=1;l<8;l++)if(memcmp(p[j+l].d,&d,8)){e.good.store(-1,std::memory_order_release);return false;}
            }
            bytes.fetch_add(size_t(n)*nc/2048*sizeof(nbv::Grid),std::memory_order_relaxed);
            e.good.store(1,std::memory_order_release);
            return true;
        }
        if(cur==key){
            auto good=e.good.load(std::memory_order_acquire);
            while(!good)good=e.good.load(std::memory_order_acquire);
            if(e.n==n && e.nc==nc)return good>0;
            if(e.n==n && e.nc>nc)return good>0;
        }
    }
    fallback.fetch_add(1,std::memory_order_relaxed);
    return false;
}
static void verify(int n,float *s,size_t bs,const B4* b,const B8* y,int nc){
    alignas(64) Panel<256> a[16384/256];
    int pitch=n/32;
    for(int k=0;k<n;k+=256)pack8(a[k/256],y+k/32,pitch);
    for(int i=0;i<nc;i+=8){
        auto lo=b+i/4*pitch,hi=lo+pitch;
        for(int k=0;k<pitch;k+=8){
            block(a[k/8],lo+k,hi+k,s+i,bs,k==0);
        }
    }
}
}
