#pragma once
#include <arm_neon.h>
#include <cmath>
namespace norm32 {
// Match the pinned RMS kernel: products are rounded to FP32 before
// promotion to FP64. All terms are nonnegative. Even two reductions
// of depth 3072 differ by less than 2^-38 relatively in round-to-nearest
// (each relative summation error <= 3072*u/(1-3072*u), u=2^-53).
// Only use the SIMD result when the entire interval rounds to one float.
static inline bool unambiguous(double m,float& y){
    if(!std::isfinite(m))return false;
    const double guard=m*0x1p-38;
    y=float(m-guard);
    return y==float(m+guard);
}
static inline float mean(const float *x,bool &fallback){
    float64x2_t a[8]={};
    for(int i=0;i<3072;i+=16){
        #pragma clang loop unroll(full)
        for(int j=0;j<4;j++){
            float32x4_t z=vld1q_f32(x+i+j*4);
            z=vmulq_f32(z,z);
            a[j*2]=vaddq_f64(a[j*2],vcvt_f64_f32(vget_low_f32(z)));
            a[j*2+1]=vaddq_f64(a[j*2+1],vcvt_high_f64_f32(z));
        }
    }
    for(int stride=4;stride;stride/=2)for(int i=0;i<stride;i++)a[i]=vaddq_f64(a[i],a[i+stride]);
    float value;
    fallback=!unambiguous(vaddvq_f64(a[0])/3072.,value);
    if(fallback){
        double sum=0;
        for(int i=0;i<3072;i++)sum+=double(x[i]*x[i]);
        value=float(sum/3072.);
    }
    return value;
}
static inline bool run(float *out,const float *x,const float *w,float eps){
    bool fallback;
    const float scale=1.f/sqrtf(mean(x,fallback)+eps);
    for(int i=0;i<3072;i+=4){
        auto t=vmulq_n_f32(vld1q_f32(x+i),scale);
        vst1q_f32(out+i,vmulq_f32(t,vld1q_f32(w+i)));
    }
    return fallback;
}
}
