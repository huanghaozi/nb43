// Collect the two squared norms at the residual producer. The existing
// graph barrier publishes the 24 disjoint row ranges to every consumer.
#pragma once
#include "norm32.h"
namespace resnorm {
struct alignas(128) Partial { double sum[2]; };
struct Sums {
    Partial worker[24];
    static inline double squares(const float *x,int n){
        float64x2_t total[4]={};
        for(int i=0;i<n;i+=8){
            #pragma clang loop unroll(full)
            for(int j=0;j<2;j++){
                auto v=vld1q_f32(x+i+4*j);
                v=vmulq_f32(v,v);
                total[2*j]=vaddq_f64(total[2*j],vcvt_f64_f32(vget_low_f32(v)));
                total[2*j+1]=vaddq_f64(total[2*j+1],vcvt_high_f64_f32(v));
            }
        }
        return vaddvq_f64(vaddq_f64(vaddq_f64(total[0],total[1]),vaddq_f64(total[2],total[3])));
    }
    // Called only for a distinct output. On ambiguous rounding every
    // reader can safely revisit the original, unmodified residual.
    inline int normalize(float *out,const float *x,const float *w,int slot,float eps) const {
        float64x2_t sum[4]={};
        for(int k=0;k<24;k+=4){
            #pragma clang loop unroll(full)
            for(int j=0;j<4;j++)sum[j]=vaddq_f64(sum[j],vld1q_f64(worker[k+j].sum));
        }
        double s[2];
        vst1q_f64(s,vaddq_f64(vaddq_f64(sum[0],sum[1]),vaddq_f64(sum[2],sum[3])));
        int slow=0;
        for(int col=0;col<2;col++){
            float m;
            if(!norm32::unambiguous(s[col]/3072.,m)){
                double precise=0;
                for(int i=0;i<3072;i++)precise+=double(x[3072*col+i]*x[3072*col+i]);
                m=float(precise/3072.);
                ++slow;
            }
            const float scale=1.f/sqrtf(m+eps);
            for(int i=128*slot;i<128*slot+128;i+=4){
                const int k=3072*col+i;
                const auto v=vmulq_n_f32(vld1q_f32(x+k),scale);
                vst1q_f32(out+k,vmulq_f32(v,vld1q_f32(w+i)));
            }
        }
        return slow;
    }
};
}
