// Two independent input vectors per 8-row panel. Unpack each byte once,
// preserving both lanes' Q8 scales and left-to-right FP32 accumulations.
#pragma once
#include "t32_fast.h"
namespace tpair {
inline __attribute__((always_inline)) float32x4_t update(float32x4_t acc,
        const int8x16_t *w,const tfast::Input &x,int k,float32x4_t scale){
    auto l=vld1q_s8(x.x[k]),h=vld1q_s8(x.x[k]+16);
    auto a=vdotq_laneq_s32(vdupq_n_s32(0),w[0],l,0);
    auto b=vdotq_laneq_s32(vdupq_n_s32(0),w[1],h,0);
    a=vdotq_laneq_s32(a,w[2],l,1); b=vdotq_laneq_s32(b,w[3],h,1);
    a=vdotq_laneq_s32(a,w[4],l,2); b=vdotq_laneq_s32(b,w[5],h,2);
    a=vdotq_laneq_s32(a,w[6],l,3); b=vdotq_laneq_s32(b,w[7],h,3);
    return vfmaq_f32(acc,vcvtq_f32_s32(vaddq_s32(a,b)),vmulq_n_f32(scale,x.d[k]));
}
static __attribute__((noinline)) void dot(int n,int m,const t32::Panel *p,
        const tfast::Input &first,const tfast::Input &second,float *f,float *s){
    for(int i=0;i<m;i+=8){
        float32x4_t af[2]={},as[2]={};
        for(int k=0;k<n/32;k++,p++){
            auto half=vreinterpretq_f16_u16(vld1q_u16(p->scale));
            float32x4_t scale[2]={vcvt_f32_f16(vget_low_f16(half)),vcvt_f32_f16(vget_high_f16(half))};
            #pragma clang loop unroll(full)
            for(int g=0;g<2;g++){
                auto src=p->x[g];
                auto a=vld1q_u8(src[0]),b=vld1q_u8(src[1]),c=vld1q_u8(src[2]);
                auto d=tfast::gather(a,b,c);
                int8x16_t w[]={t32::lo(a),t32::hi(a),t32::lo(b),t32::hi(b),
                    t32::lo(c),t32::hi(c),t32::lo(d),t32::hi(vshlq_n_u8(d,2))};
                af[g]=update(af[g],w,first,k,scale[g]);
                as[g]=update(as[g],w,second,k,scale[g]);
            }
        }
        vst1q_f32(f+i,af[0]);vst1q_f32(f+i+4,af[1]);
        vst1q_f32(s+i,as[0]);vst1q_f32(s+i+4,as[1]);
    }
}

// Pair contiguous groups of eight input channels before applying SMMLA.
// Interleave the still-packed 32-bit fragments, sharing each ZIP across
// both nibble extractions. No second copy or reordering of model weights.
struct alignas(128) Zipped {
    int8x16_t x[10752/32][4];
    void pack(const tfast::Input &a,const tfast::Input &b,int start,int len){
        for(int k=start/32;k<(start+len)/32;k++)
            for(int j=0;j<4;j++)
                x[k][j]=vcombine_s8(vld1_s8(a.x[k]+j*8),vld1_s8(b.x[k]+j*8));
    }
};
static __attribute__((noinline)) void packed(int n,int m,const t32::Panel *p,
        const tfast::Input &first,const tfast::Input &second,float *f,float *s,const Zipped &in){
    const auto &x=in.x;
    for(int i=0;i<m;i+=8){
        float32x4_t af[2]={},as[2]={};
        for(int k=0;k<n/32;k++,p++){
            auto half=vreinterpretq_f16_u16(vld1q_u16(p->scale));
            float32x4_t scale[2]={vcvt_f32_f16(vget_low_f16(half)),vcvt_f32_f16(vget_high_f16(half))};
            #pragma clang loop unroll(full)
            for(int g=0;g<2;g++){
                auto src=p->x[g];
                auto a=vld1q_u8(src[0]),b=vld1q_u8(src[1]),c=vld1q_u8(src[2]);
                auto d=tfast::gather(a,b,c);
                d=vbslq_u8(vdupq_n_u8(224),vshlq_n_u8(d,2),d);
                uint8x16_t w[4]={
                    vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(a),vreinterpretq_u32_u8(b))),
                    vreinterpretq_u8_u32(vzip2q_u32(vreinterpretq_u32_u8(a),vreinterpretq_u32_u8(b))),
                    vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(c),vreinterpretq_u32_u8(d))),
                    vreinterpretq_u8_u32(vzip2q_u32(vreinterpretq_u32_u8(c),vreinterpretq_u32_u8(d)))};
                int32x4_t sums[2];
                #pragma clang loop unroll(full)
                for(int r=0;r<2;r++){
                    auto v=vmmlaq_s32(vdupq_n_s32(0),t32::lo(w[r]),x[k][0]);
                    v=vmmlaq_s32(v,t32::lo(w[r+2]),x[k][1]);
                    v=vmmlaq_s32(v,t32::hi(w[r]),x[k][2]);
                    sums[r]=vmmlaq_s32(v,t32::hi(w[r+2]),x[k][3]);
                }
                auto u=vuzp1q_s32(sums[0],sums[1]),v=vuzp2q_s32(sums[0],sums[1]);
                af[g]=vfmaq_f32(af[g],vcvtq_f32_s32(u),vmulq_n_f32(scale[g],first.d[k]));
                as[g]=vfmaq_f32(as[g],vcvtq_f32_s32(v),vmulq_n_f32(scale[g],second.d[k]));
            }
        }
        vst1q_f32(f+i,af[0]);vst1q_f32(f+i+4,af[1]);
        vst1q_f32(s+i,as[0]);vst1q_f32(s+i+4,as[1]);
    }
}
static void mm(int n,int m,const t32::Panel *p,const tfast::Input &a,const tfast::Input &b,float *f,float *s){
    Zipped in;
    in.pack(a,b,0,n);
    packed(n,m,p,a,b,f,s,in);
}
}
