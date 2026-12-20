// Single-position T32, with the same panel format, code values, Q8
// rounding and accumulation order as tfast::dot.  No expanded weights.
#pragma once
#include "t32_fast.h"
namespace tstream {
// Reconstruct the two remaining shifted codes independently, without
// materializing their concatenation.  Bits 3 and 4 contain the fragments.
static inline int8x16_t last_lo(uint8x16_t a,uint8x16_t b){
    auto lo=vshlq_n_u8(a,2);
    auto hi=vshlq_n_u8(b,4);
    asm("bit %0.16b, %1.16b, %2.16b" : "+w"(lo) : "w"(hi), "w"(vdupq_n_u8(128)));
    return t32::hi(lo);
}
static inline int8x16_t last_hi(uint8x16_t b,uint8x16_t c){
    auto lo=vshlq_n_u8(b,1);
    auto hi=vshlq_n_u8(c,3);
    asm("bit %0.16b, %1.16b, %2.16b" : "+w"(hi) : "w"(lo), "w"(vdupq_n_u8(32)));
    return t32::hi(hi);
}
// Use the same vcvtn rounding and FP16 scale as the pinned ARM Q8_0.
// Write the two 16-byte vectors directly to the final input layout.
static inline void pack(const float *x,tfast::Input &in,int start,int n){
    for(int k=start/32;k<(start+n)/32;k++,x+=32){
        float32x4_t a[8],hi[4];
        #pragma clang loop unroll(full)
        for(int j=0;j<8;j++)a[j]=vld1q_f32(x+4*j);
        #pragma clang loop unroll(full)
        for(int j=0;j<4;j++)hi[j]=vmaxq_f32(vabsq_f32(a[2*j]),vabsq_f32(a[2*j+1]));
        const float d=vmaxvq_f32(vmaxq_f32(vmaxq_f32(hi[0],hi[1]),vmaxq_f32(hi[2],hi[3])))/127.f;
        const float inv=d?1.f/d:0.f;
        in.d[k]=float((__fp16)d)*(1.f/32);
        #pragma clang loop unroll(full)
        for(int j=0;j<2;j++){
            int16x4_t v[4];
            #pragma clang loop unroll(full)
            for(int i=0;i<4;i++)v[i]=vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(a[4*j+i],inv)));
            vst1q_s8(in.x[k]+16*j,vcombine_s8(vmovn_s16(vcombine_s16(v[0],v[1])),
                                              vmovn_s16(vcombine_s16(v[2],v[3]))));
        }
    }
}
template<int N> __attribute__((noinline))
static void dot(int rows,const t32::Panel *src,const tfast::Input& in,float *out){
    static_assert(N==3072||N==6144||N==10752);
    for(int r=0;r<rows;r+=8){
        // Bound prefetch addresses at tile granularity, outside the hot loop.
        const auto *ahead=src+(r+8<rows?12:0);
        float32x4_t acc[2]={};
        #pragma clang loop unroll(disable)
        for(int k=0;k<N/32;++k,++src){
            const auto *future=ahead+k;
            __builtin_prefetch(future,0,3);
            __builtin_prefetch(&future->x[1],0,3);
            auto lx=vld1q_s8(in.x[k]),hx=vld1q_s8(in.x[k]+16);
            const float dx=in.d[k];
            auto s=vreinterpretq_f16_u16(vld1q_u16(src->scale));
            float32x4_t scale[2]={vcvt_f32_f16(vget_low_f16(s)),vcvt_f32_f16(vget_high_f16(s))};
            #pragma clang loop unroll(full)
            for(int g=0;g<2;g++){
                auto p=src->x[g];
                auto a=vld1q_u8(p[0]),b=vld1q_u8(p[1]),c=vld1q_u8(p[2]);
                int8x16_t u=last_lo(a,b),v=last_hi(b,c);
                // Both halves fit the same signed accumulator. Even the
                // largest absolute 32-term sum is at most 32 * 128 * 128.
                auto l=vdotq_laneq_s32(vdupq_n_s32(0),t32::lo(a),lx,0);
                l=vdotq_laneq_s32(l,t32::hi(a),hx,0);
                l=vdotq_laneq_s32(l,t32::lo(b),lx,1); l=vdotq_laneq_s32(l,t32::hi(b),hx,1);
                l=vdotq_laneq_s32(l,t32::lo(c),lx,2); l=vdotq_laneq_s32(l,t32::hi(c),hx,2);
                l=vdotq_laneq_s32(l,u,lx,3); l=vdotq_laneq_s32(l,v,hx,3);
                acc[g]=vfmaq_f32(acc[g],vcvtq_f32_s32(l),vmulq_n_f32(scale[g],dx));
            }
        }
        vst1q_f32(out+r,acc[0]);vst1q_f32(out+r+4,acc[1]);
    }
}
}
