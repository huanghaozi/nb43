// T32 B=1. The model stays in its original 112-byte encoding throughout.
// Only the optional post-run hot control expands a single 8-row tile.
#pragma once
#include "t32.h"
namespace tfast {
struct alignas(128) Input {
    int8_t x[10752/32][32];
    float d[10752/32];
};
// Disjoint Q8_0 blocks written by the existing quantization workers.
// Fold the same exact power of two into dx before reusing it across rows.
static inline void prepare(Input& a,const void *q,int start,int len,int base=0){
    for(int k=start/32;k<(start+len)/32;k++){
        auto p=(const int8_t*)q+34*(k-base);
        __fp16 h;
        memcpy(&h,p,2);
        a.d[k]=(float)h*(1.f/32);
        memcpy(a.x[k],p+2,32);
    }
}
// Keep the two insertions. LLVM otherwise distributes the shifts through
// vbsl and duplicates part of the masking work on the final pair.
static inline uint8x16_t gather(uint8x16_t a,uint8x16_t b,uint8x16_t c){
    uint8x16_t d=vshrq_n_u8(a,3);
    asm("bit %0.16b, %1.16b, %2.16b" : "+w"(d) : "w"(vshrq_n_u8(b,1)), "w"(vdupq_n_u8(12)));
    asm("bit %0.16b, %1.16b, %2.16b" : "+w"(d) : "w"(vshlq_n_u8(c,1)), "w"(vdupq_n_u8(48)));
    return d;
}
struct Open { uint16_t scale[8]; int8_t x[2][8][16]; };
static inline void open_tile(const t32::Panel *src,Open *dst,int count){
    for(int k=0;k<count;k++){
        memcpy(dst[k].scale,src[k].scale,16);
        for(int g=0;g<2;g++){
            auto p=src[k].x[g];
            auto a=vld1q_u8(p[0]),b=vld1q_u8(p[1]),c=vld1q_u8(p[2]);
            auto d=t32::fourth(a,b,c);
            uint8x16_t u[4]={a,b,c,d};
            for(int j=0;j<4;j++){
                vst1q_s8(dst[k].x[g][2*j],t32::lo(u[j]));
                vst1q_s8(dst[k].x[g][2*j+1],t32::hi(j==3?vshlq_n_u8(d,2):u[j]));
            }
        }
    }
}
// Resume each row in exactly the same k order as an uninterrupted dot.
// The FP32 prefix is never rounded to a lower precision or re-associated.
template<bool Resume,class P>
static inline __attribute__((always_inline)) void tile(int first,int last,
              const P *src,const Input& in,float *out){
        float32x4_t acc[2]={};
        if constexpr(Resume){acc[0]=vld1q_f32(out);acc[1]=vld1q_f32(out+4);}
        for(int k=first;k<last;++k,++src){
            auto lx=vld1q_s8(in.x[k]),hx=vld1q_s8(in.x[k]+16);
            const float dx=in.d[k];
            auto s=vreinterpretq_f16_u16(vld1q_u16(src->scale));
            float32x4_t scale[2]={vcvt_f32_f16(vget_low_f16(s)),vcvt_f32_f16(vget_high_f16(s))};
            #pragma clang loop unroll(full)
            for(int g=0;g<2;g++){
                auto p=src->x[g];
                int8x16_t w[8];
                if constexpr(sizeof(P)==sizeof(t32::Panel)){
                    auto a=vld1q_u8(p[0]),b=vld1q_u8(p[1]),c=vld1q_u8(p[2]);
                    auto d=gather(a,b,c);
                    w[0]=t32::lo(a);w[1]=t32::hi(a);
                    w[2]=t32::lo(b);w[3]=t32::hi(b);
                    w[4]=t32::lo(c);w[5]=t32::hi(c);
                    w[6]=t32::lo(d);w[7]=t32::hi(vshlq_n_u8(d,2));
                }else{
                    #pragma clang loop unroll(full)
                    for(int j=0;j<8;j++)w[j]=vld1q_s8(p[j]);
                }
                auto l=vdotq_laneq_s32(vdupq_n_s32(0),w[0],lx,0);
                auto h=vdotq_laneq_s32(vdupq_n_s32(0),w[1],hx,0);
                l=vdotq_laneq_s32(l,w[2],lx,1); h=vdotq_laneq_s32(h,w[3],hx,1);
                l=vdotq_laneq_s32(l,w[4],lx,2); h=vdotq_laneq_s32(h,w[5],hx,2);
                l=vdotq_laneq_s32(l,w[6],lx,3); h=vdotq_laneq_s32(h,w[7],hx,3);
                acc[g]=vfmaq_f32(acc[g],vcvtq_f32_s32(vaddq_s32(l,h)),vmulq_n_f32(scale[g],dx));
            }
        }
        vst1q_f32(out,acc[0]);vst1q_f32(out+4,acc[1]);
}
template<class P> __attribute__((noinline))
static void dot(int n,int rows,const P *src,const Input& in,float *out){
    for(int r=0;r<rows;r+=8,src+=n/32)tile<false>(0,n/32,src,in,out+r);
}
}
