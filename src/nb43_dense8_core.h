// Nanbeige 8-position all-history attention. Stand-alone, no heap, no libc.
// Packed blocks contain strictly committed history. The current and recently
// committed suffix is handled separately against the original causal mask.
#pragma once
#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>
namespace d8 {
using F16=float16_t;
struct alignas(64) Tile {
    float scale[128];
    int8_t data[16][16][64];
};
struct alignas(64) Row8 {
    uint8_t data[16][64];
};
struct alignas(64) Query {
    Row8 q;
    float dq[8],high[8],sum[8];
    float out[8][128];
};
static inline float32x4_t exp4(float32x4_t x) {
    x=vmaxq_f32(x,vdupq_n_f32(-86.f));
    auto n=vrndnq_f32(vmulq_n_f32(x,1.44269504089f));
    auto r=vfmsq_n_f32(x,n,.693145751953125f);
    r=vfmsq_n_f32(r,n,1.42860676533e-6f);
    auto a=vfmaq_n_f32(vdupq_n_f32(.0083333333f),r,.00138888889f);
    a=vfmaq_f32(vdupq_n_f32(.041666667f),a,r);
    a=vfmaq_f32(vdupq_n_f32(.16666667f),a,r);
    a=vfmaq_f32(vdupq_n_f32(.5f),a,r);
    a=vfmaq_f32(vdupq_n_f32(1.f),a,r);
    a=vfmaq_f32(vdupq_n_f32(1.f),a,r);
    auto scale=vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n),vdupq_n_s32(127)),23));
    return vmulq_f32(a,scale);
}
static inline void transpose8(const F16 *s,size_t stride,F16 *d,size_t pitch) {
    uint16x8_t a[8],b[8]; uint32x4_t c[8]; uint64x2_t z[8];
    #pragma clang loop unroll(full)
    for(int j=0;j<8;j++) a[j]=vreinterpretq_u16_f16(vld1q_f16(s+j*stride));
    #pragma clang loop unroll(full)
    for(int i=0;i<8;i+=2){
        b[i]=vtrn1q_u16(a[i],a[i+1]);b[i+1]=vtrn2q_u16(a[i],a[i+1]);
    }
    #pragma clang loop unroll(full)
    for(int i=0;i<8;i++) {
        const int j=i&~2;
        auto l=vreinterpretq_u32_u16(b[j]),r=vreinterpretq_u32_u16(b[j+2]);
        c[i]=(i&2)?vtrn2q_u32(l,r):vtrn1q_u32(l,r);
    }
    #pragma clang loop unroll(full)
    for(int i=0;i<8;i++) {
        auto l=vreinterpretq_u64_u32(c[i%4]),r=vreinterpretq_u64_u32(c[i%4+4]);
        z[i]=(i&4)?vtrn2q_u64(l,r):vtrn1q_u64(l,r);
        vst1q_f16(d+i*pitch,vreinterpretq_f16_u64(z[i]));
    }
}

static inline float safe(float x){return x<1e-12f?1e-12f:x;}
static inline float expone(float x){return vgetq_lane_f32(exp4(vdupq_n_f32(x)),0);}
static inline int8x8_t encode(float32x4_t x,float32x4_t y,float mult){
    auto a=vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(x,mult)));
    auto b=vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(y,mult)));
    return vqmovn_s16(vcombine_s16(a,b));
}
static inline void packrow(const F16 *x,Tile &t,int r){
    auto peak=vdupq_n_f16(0);
    for(int j=0;j<128;j+=8)peak=vmaxq_f16(peak,vabsq_f16(vld1q_f16(x+j)));
    float m=safe(float(vmaxvq_f16(peak)));
    t.scale[r]=m/127.f;
    for(int j=0;j<128;j+=8){
        auto a=vld1q_f16(x+j);
        auto q=encode(vcvt_f32_f16(vget_low_f16(a)),vcvt_high_f32_f16(a),127.f/m);
        vst1_s8(t.data[r/8][j/8]+8*(r%8),q);
    }
}
static inline void pack(const F16 *k,const F16 *v,int stride,Tile &kt,Tile &vt){
    alignas(64) F16 tmp[8][128];
    for(int i=0;i<128;i+=8){
        for(int j=0;j<128;j+=8)transpose8(v+j*stride+i,stride,tmp[0]+j,128);
        for(int a=0;a<8;a++){
            packrow(k+(i+a)*stride,kt,i+a);
            packrow(tmp[a],vt,i+a);
        }
    }
}
static inline void start(Query &s,const float *const *rows,float scale){
    for(int i=0;i<8;i++){
        const auto x=rows[i];
        auto peak=vdupq_n_f32(1.e-12f);
        for(int z=0;z<128;z+=4)peak=vmaxq_f32(peak,vabsq_f32(vld1q_f32(x+z)));
        float m=vmaxvq_f32(peak);
        s.dq[i]=(m/127.f)*scale;
        for(int j=0;j<16;j++){
            auto v=encode(vld1q_f32(x+8*j),vld1q_f32(x+8*j+4),127.f/m);
            vst1_u8(s.q.data[j]+8*i,vreinterpret_u8_s8(v));
        }
        s.high[i]=-__builtin_inff();s.sum[i]=0;
        for(int j=0;j<128;j+=4)vst1q_f32(s.out[i]+j,vdupq_n_f32(0));
    }
}
template<bool probability>
static inline __attribute__((always_inline)) void product(const Row8 &a,const Tile &b,int j,const float *dq,
                                    float dst[8][128],const float *alpha){
    int32x4_t t[4][4]={};
    #pragma clang loop unroll_count(2)
    for(int z=0;z<16;z++){
        int8x16_t w[4];
        #pragma clang loop unroll(full)
        for(int c=0;c<4;c++)w[c]=vld1q_s8(b.data[j/8][z]+16*c);
        #pragma clang loop unroll(full)
        for(int r=0;r<4;r++){
            auto v=vld1q_u8(a.data[z]+r*16);
            #pragma clang loop unroll(full)
            for(int c=0;c<4;c++){
                if constexpr(probability)t[r][c]=vusmmlaq_s32(t[r][c],v,w[c]);
                else t[r][c]=vmmlaq_s32(t[r][c],vreinterpretq_s8_u8(v),w[c]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for(int r=0;r<4;r++)for(int c=0;c<2;c++){
        auto l=vreinterpretq_s64_s32(t[r][2*c]),h=vreinterpretq_s64_s32(t[r][2*c+1]);
        auto x=vcvtq_f32_s32(vreinterpretq_s32_s64(vuzp1q_s64(l,h)));
        auto y=vcvtq_f32_s32(vreinterpretq_s32_s64(vuzp2q_s64(l,h)));
        auto m=vld1q_f32(b.scale+j+c*4);
        auto p=dst[2*r]+j+c*4,q=dst[2*r+1]+j+c*4;
        if constexpr(probability){
            vst1q_f32(p,vfmaq_f32(vmulq_n_f32(vld1q_f32(p),alpha[2*r]),x,vmulq_n_f32(m,dq[2*r])));
            vst1q_f32(q,vfmaq_f32(vmulq_n_f32(vld1q_f32(q),alpha[2*r+1]),y,vmulq_n_f32(m,dq[2*r+1])));
        }else{
            vst1q_f32(p,vmulq_f32(x,vmulq_n_f32(m,dq[2*r])));
            vst1q_f32(q,vmulq_f32(y,vmulq_n_f32(m,dq[2*r+1])));
        }
    }
}
static inline void accumulate(Query &s,const Tile &k,const Tile &v){
    alignas(64) float score[8][128];
    Row8 weights;float alpha[8],beta[8];
    for(int j=0;j<128;j+=8)product<false>(s.q,k,j,s.dq,score,nullptr);
    for(int i=0;i<8;i++){
        auto x=score[i];
        auto mx=vld1q_f32(x);
        for(int z=4;z<128;z+=4)mx=vmaxq_f32(mx,vld1q_f32(x+z));
        float m=vmaxvq_f32(mx);
        float next=s.high[i]>m?s.high[i]:m;
        float left=expone(s.high[i]-next),right=expone(m-next);
        auto norm=vdupq_n_f32(0);
        for(int z=0;z<128;z+=8){
            auto l=exp4(vsubq_f32(vld1q_f32(x+z),vdupq_n_f32(m)));
            auto h=exp4(vsubq_f32(vld1q_f32(x+z+4),vdupq_n_f32(m)));
            norm=vaddq_f32(norm,vaddq_f32(l,h));
            auto lo=vmovn_u32(vcvtnq_u32_f32(vmulq_n_f32(l,255.f)));
            auto hi=vmovn_u32(vcvtnq_u32_f32(vmulq_n_f32(h,255.f)));
            vst1_u8(weights.data[z/8]+i*8,vqmovn_u16(vcombine_u16(lo,hi)));
        }
        s.sum[i]=left*s.sum[i]+right*vaddvq_f32(norm);s.high[i]=next;
        alpha[i]=left;beta[i]=right/255.f;
    }
    for(int j=0;j<128;j+=8)product<true>(weights,v,j,beta,s.out,alpha);
}
// Include the masked partial suffix exactly as represented in FP16.
// Packed scores use tilewise unnormalised probabilities, accumulated with
// the softmax sum before quantisation so there is no division by a rounded zero.
static inline void finish(Query &s,const float *const *rows,const F16 *k,const F16 *v,int stride,
                          int n,const F16 *const *mask,float scale,float *const *result){
    for(int i=0;i<8;i++){
        alignas(64) float score[160];const auto x=rows[i];
        float peak=s.high[i];
        for(int t=0;t<n;t++){
            float m=mask[i][t];
            if(m==-__builtin_inff()){score[t]=m;continue;}
            float32x4_t a[4]={};
            for(int z=0;z<128;z+=16){
                #pragma clang loop unroll(full)
                for(int b=0;b<4;b++){
                    auto y=vcvt_f32_f16(vld1_f16(k+t*stride+z+4*b));
                    a[b]=vfmaq_f32(a[b],y,vld1q_f32(x+z+4*b));
                }
            }
            float q=vaddvq_f32(vaddq_f32(vaddq_f32(a[0],a[1]),vaddq_f32(a[2],a[3])))*scale+m;
            score[t]=q;peak=q>peak?q:peak;
        }
        float left=expone(s.high[i]-peak);
        float mass=s.sum[i]*left;
        for(int j=0;j<128;j+=4)vst1q_f32(s.out[i]+j,vmulq_n_f32(vld1q_f32(s.out[i]+j),left));
        for(int t=0;t<n;t++){
            if(score[t]==-__builtin_inff())continue;
            float w=expone(score[t]-peak);
            mass+=w;
            for(int z=0;z<128;z+=4){
                auto dst=s.out[i]+z;
                vst1q_f32(dst,vfmaq_n_f32(vld1q_f32(dst),vcvt_f32_f16(vld1_f16(v+t*stride+z)),w));
            }
        }
        for(int z=0;z<128;z+=4)vst1q_f32(result[i]+z,vmulq_n_f32(vld1q_f32(s.out[i]+z),1.f/mass));
    }
}
}
