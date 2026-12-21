// Dual-position Q8. One writer per contiguous strip owns the bytes of
// both positions, including the two scales used by the same SMMLA loop.
#pragma once
#include "t32_fast.h"
namespace strip {
struct alignas(16) Block {
    int8_t x[4][16];
    float d[4];
};
static_assert(sizeof(Block)==80);
struct alignas(128) Input { Block block[10752/32]; };
static inline void quant(const float *x,int8x16_t *bytes,float &scale){
    float32x4_t a[8],hi[4];
    #pragma clang loop unroll(full)
    for(int j=0;j<8;j++)a[j]=vld1q_f32(x+4*j);
    #pragma clang loop unroll(full)
    for(int j=0;j<4;j++)hi[j]=vmaxq_f32(vabsq_f32(a[2*j]),vabsq_f32(a[2*j+1]));
    const float d=vmaxvq_f32(vmaxq_f32(vmaxq_f32(hi[0],hi[1]),vmaxq_f32(hi[2],hi[3])))/127.f;
    const float inv=d?1.f/d:0.f;
    scale=float((__fp16)d)*(1.f/32);
    #pragma clang loop unroll(full)
    for(int j=0;j<2;j++){
        int16x4_t v[4];
        #pragma clang loop unroll(full)
        for(int i=0;i<4;i++)v[i]=vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(a[4*j+i],inv)));
        bytes[j]=vcombine_s8(vmovn_s16(vcombine_s16(v[0],v[1])),
                                          vmovn_s16(vcombine_s16(v[2],v[3])));
    }
}
static inline void pack(Input& dst,int start,int n,const float *a,const float *b){
    for(int i=0;i<n;i+=32){
        Block& t=dst.block[(start+i)/32];
        int8x16_t u[2],v[2];
        quant(a+i,u,t.d[0]);quant(b+i,v,t.d[1]);
        t.d[2]=t.d[3]=0;
        #pragma clang loop unroll(full)
        for(int j=0;j<2;j++){
            vst1q_s8(t.x[j*2],vcombine_s8(vget_low_s8(u[j]),vget_low_s8(v[j])));
            vst1q_s8(t.x[j*2+1],vcombine_s8(vget_high_s8(u[j]),vget_high_s8(v[j])));
        }
    }
}
// Load the activation from a single advancing pointer. Keep four
// independent row-pair accumulators and the original block order.
template<int N> static __attribute__((noinline))
void dual(int rows,const t32::Panel *w,const Input& in,float *f,float *s){
    static_assert(N==3072||N==6144||N==10752);
    for(int i=0;i<rows;i+=8){
        auto ahead=w+(i+8<rows?8:0);
        float32x4_t left[2]={},right[2]={};
        #pragma clang loop unroll(disable)
        for(int k=0;k<N/32;++k,++w){
            __builtin_prefetch(ahead+k,0,3);
            __builtin_prefetch(&ahead[k].x[1],0,3);
            auto &act=in.block[k];
            auto h=vreinterpretq_f16_u16(vld1q_u16(w->scale));
            float32x4_t sc[2]={vcvt_f32_f16(vget_low_f16(h)),vcvt_f32_f16(vget_high_f16(h))};
            auto dx=vld1_f32(act.d);
            int8x16_t x[4];
            #pragma clang loop unroll(full)
            for(int j=0;j<4;j++)x[j]=vld1q_s8(act.x[j]);
            #pragma clang loop unroll(full)
            for(int g=0;g<2;g++){
                auto a=vld1q_u8(w->x[g][0]),b=vld1q_u8(w->x[g][1]),c=vld1q_u8(w->x[g][2]);
                auto d=tfast::gather(a,b,c);
                auto p=vmmlaq_s32(vdupq_n_s32(0),t32::lo(a),x[0]);
                auto q=vmmlaq_s32(vdupq_n_s32(0),t32::lo(b),x[0]);
                p=vmmlaq_s32(p,t32::lo(c),x[1]);
                q=vmmlaq_s32(q,t32::lo(d),x[1]);
                p=vmmlaq_s32(p,t32::hi(a),x[2]);
                q=vmmlaq_s32(q,t32::hi(b),x[2]);
                p=vmmlaq_s32(p,t32::hi(c),x[3]);
                q=vmmlaq_s32(q,t32::hi(vshlq_n_u8(d,2)),x[3]);
                left[g]=vfmaq_f32(left[g],vcvtq_f32_s32(vuzp1q_s32(p,q)),vmulq_lane_f32(sc[g],dx,0));
                right[g]=vfmaq_f32(right[g],vcvtq_f32_s32(vuzp2q_s32(p,q)),vmulq_lane_f32(sc[g],dx,1));
            }
        }
        vst1q_f32(f+i,left[0]);vst1q_f32(f+i+4,left[1]);
        vst1q_f32(s+i,right[0]);vst1q_f32(s+i+4,right[1]);
    }
}
static inline void run(int n,int rows,const t32::Panel *w,const Input& in,float *f,float *s){
    if(n==3072)dual<3072>(rows,w,in,f,s);
    else if(n==6144)dual<6144>(rows,w,in,f,s);
    else if(n==10752)dual<10752>(rows,w,in,f,s);
    else std::abort();
}
}
