// One pass over a worker's Q4_0x4x8 output shard. Each SMMLA produces
// two vocabulary rows times two positions. Keep the DOT kernel's exact
// integer sum, FP16 scales, per-block FP32 multiplication and FMA order.
#pragma once
#include <arm_neon.h>
#include <cstdint>
namespace nbhead {
struct alignas(64) Pair {
    int8x16_t x[96][4];
    float scale[96][2];
    void prepare(const void *a,const void *b){
        const auto *p=static_cast<const int8_t *>(a);
        const auto *q=static_cast<const int8_t *>(b);
        for(int k=0;k<96;k++,p+=34,q+=34){
            __fp16 f,s;
            __builtin_memcpy(&f,p,2);
            __builtin_memcpy(&s,q,2);
            scale[k][0]=f;scale[k][1]=s;
            for(int j=0;j<4;j++)
                x[k][j]=vcombine_s8(vld1_s8(p+2+8*j),vld1_s8(q+2+8*j));
        }
    }
};
static __attribute__((noinline)) void both(int rows,const void *weights,
        const Pair &in,float *first,float *second){
    const auto *p=static_cast<const int8_t *>(weights);
    const auto mask=vdupq_n_s8(-16);
    for(int i=0;i<rows;i+=4){
        float32x4_t a={},b={};
        for(int k=0;k<96;k++,p+=72){
            const auto *x=in.x[k];
            float16x4_t d;
            __builtin_memcpy(&d,p,8);
            const auto w=vcvt_f32_f16(d);
            const auto r=vld1q_s8(p+8),s=vld1q_s8(p+24);
            const auto t=vld1q_s8(p+40),u=vld1q_s8(p+56);
            auto l=vmmlaq_s32(vdupq_n_s32(0),vshlq_n_s8(r,4),x[0]);
            auto h=vmmlaq_s32(vdupq_n_s32(0),vshlq_n_s8(s,4),x[0]);
            l=vmmlaq_s32(l,vshlq_n_s8(t,4),x[1]);
            h=vmmlaq_s32(h,vshlq_n_s8(u,4),x[1]);
            l=vmmlaq_s32(l,vandq_s8(r,mask),x[2]);
            h=vmmlaq_s32(h,vandq_s8(s,mask),x[2]);
            l=vmmlaq_s32(l,vandq_s8(t,mask),x[3]);
            h=vmmlaq_s32(h,vandq_s8(u,mask),x[3]);
            a=vfmaq_f32(a,vcvtq_n_f32_s32(vuzp1q_s32(l,h),4),vmulq_n_f32(w,in.scale[k][0]));
            b=vfmaq_f32(b,vcvtq_n_f32_s32(vuzp2q_s32(l,h),4),vmulq_n_f32(w,in.scale[k][1]));
        }
        vst1q_f32(first+i,a);vst1q_f32(second+i,b);
    }
}
}
