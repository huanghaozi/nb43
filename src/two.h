// Two independent Q8_0 rows share each load of a G256 four-byte tile.
// Each FP32 accumulator retains its original sequence of 32-element blocks.
#pragma once
#include <arm_neon.h>
#include <cstring>
namespace nbflat {
static inline void pair4(int n,int rows,const Payload *w,const Scales *d,const void *q,int pitch,float *out,int bs){
    for(int r=0;r<rows;r+=8){
        float32x4_t f[2][2]={};
        for(int k=0;k<n/256;k++,w++,d++){
            auto s=vreinterpretq_f16_u16(vld1q_u16(d->d));
            float32x4_t sc[2]={vcvt_f32_f16(vget_low_f16(s)),vcvt_f32_f16(vget_high_f16(s))};
            for(int j=0;j<8;j++){
                int8x16_t a[2],b[2];
                float dx[2];
                for(int i=0;i<2;i++){
                    auto x=(const int8_t*)q+i*pitch+(8*k+j)*34;
                    __fp16 h;
                    memcpy(&h,x,2);
                    dx[i]=(float)h*(1.f/16);
                    a[i]=vld1q_s8(x+2); b[i]=vld1q_s8(x+18);
                }
                #pragma clang loop unroll(full)
                for(int g=0;g<2;g++){
                    int32x4_t z[2][2]={};
#define NB43_PAIR_STEP(L) do { \
                    auto raw=vld1q_s8(w->x[2*j+(L)/2]+32*g+16*((L)%2)); \
                    auto low=vshlq_n_s8(raw,4),high=vandq_s8(raw,vdupq_n_s8(-16)); \
                    for(int i=0;i<2;i++){ \
                        z[i][0]=vdotq_laneq_s32(z[i][0],low,a[i],L); \
                        z[i][1]=vdotq_laneq_s32(z[i][1],high,b[i],L); \
                    } \
} while(0)
                    NB43_PAIR_STEP(0); NB43_PAIR_STEP(1); NB43_PAIR_STEP(2); NB43_PAIR_STEP(3);
#undef NB43_PAIR_STEP
                    for(int i=0;i<2;i++){
                        auto u=vcvtq_f32_s32(vaddq_s32(z[i][0],z[i][1]));
                        f[i][g]=vfmaq_f32(f[i][g],u,vmulq_n_f32(sc[g],dx[i]));
                    }
                }
            }
        }
        for(int i=0;i<2;i++)for(int g=0;g<2;g++)vst1q_f32(out+r+i*bs+4*g,f[i][g]);
    }
}
}
