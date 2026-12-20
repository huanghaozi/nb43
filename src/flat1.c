// Compile twice. Each call processes a contiguous shard of whole 8-row panels.
// The scale on the weight side is shared by eight blocks, but the activation
// has a *different* scale in every block of 32. Never collapse those blocks.
#include "flat1.h"
#include <stdint.h>
#ifdef NB_S128
#include <arm_sve.h>
typedef svint8_t V __attribute__((arm_sve_vector_bits(128)));
typedef svint32_t I __attribute__((arm_sve_vector_bits(128)));
typedef svfloat32_t F __attribute__((arm_sve_vector_bits(128)));
#define FN nb43_s128
#define LANE_FN nb43_lane_s128
#define LANE(a,w,x,j) svdot_lane_s32((a),(w),(x),(j))
#define PLUS(a,b) svadd_s32_x(P,(a),(b))
#define MAC(y,z,sc,d) svmla_f32_x(P,(y),svcvt_f32_s32_x(P,(z)),svmul_n_f32_x(P,(sc),(d)))
#define P svptrue_b32()
#define LD(x) svld1_s8(svptrue_b8(),(x))
#define LOW(v) svlsl_n_s8_x(svptrue_b8(),(v),4)
#define HIGH(v) svand_n_s8_x(svptrue_b8(),(v),-16)
#define DOT(a,w,v) svdot_s32((a),(w),(v))
#define STORE(d,v) svst1_f32(P,(d),(v))
unsigned nb43_vl(void){
    // svcntb() would be constant folded with -msve-vector-bits=128.
    unsigned long bytes;
    __asm__ volatile("cntb %0":"=r"(bytes));
    return (unsigned)bytes;
}
static inline V dup8(const int8_t *ptr){
    int64_t t;
    memcpy(&t,ptr,8);
    return svreinterpret_s8_s64(svdup_s64(t));
}
static inline F accumulate(F y,I a,I b,F scale,float dx){
    // SVE2 ADDP interleaves the input pairs. Restore natural output order.
    const uint32_t ix[4]={0,2,1,3};
    I z=svtbl_s32(svaddp_s32_x(P,a,b),svld1_u32(P,ix));
    return svmla_f32_x(P,y,svcvt_f32_s32_x(P,z),svmul_n_f32_x(P,scale,dx));
}
#else
#include <arm_neon.h>
typedef int8x16_t V;
typedef int32x4_t I;
typedef float32x4_t F;
#define FN nb43_neon
#define LANE_FN nb43_lane_neon
#define LANE(a,w,x,j) vdotq_laneq_s32((a),(w),(x),(j))
#define PLUS(a,b) vaddq_s32((a),(b))
#define MAC(y,z,sc,d) vfmaq_f32((y),vcvtq_f32_s32(z),vmulq_n_f32((sc),(d)))
#define LD(x) vld1q_s8(x)
#define LOW(v) vshlq_n_s8((v),4)
#define HIGH(v) vandq_s8((v),vdupq_n_s8(-16))
#define DOT(a,w,v) vdotq_s32((a),(w),(v))
#define STORE(d,v) vst1q_f32((d),(v))
static inline V dup8(const int8_t *ptr){
    int8x8_t t=vld1_s8(ptr);
    return vcombine_s8(t,t);
}
static inline F accumulate(F y,I a,I b,F scale,float dx){
    return vfmaq_f32(y,vcvtq_f32_s32(vpaddq_s32(a,b)),vmulq_n_f32(scale,dx));
}
#endif

void FN(int n,int rows,const void *weights,const void *scales,const void *q,float *out){
    const int8_t *w=weights;
    const uint8_t *d=scales;
    for(int row=0;row<rows;row+=8){
        F left={0},right={0};
        const int8_t *x=q;
        for(int k=0;k<n;k+=256,w+=1024,d+=16){
            F s0,s1;
#ifdef NB_S128
            svfloat16_t sc=svreinterpret_f16_u8(svld1_u8(svptrue_b8(),d));
            s0=svcvt_f32_f16_x(P,svzip1_f16(sc,sc));
            s1=svcvt_f32_f16_x(P,svzip2_f16(sc,sc));
#else
            float16x8_t sc=vreinterpretq_f16_u8(vld1q_u8(d));
            s0=vcvt_f32_f16(vget_low_f16(sc));
            s1=vcvt_f32_f16(vget_high_f16(sc));
#endif
            for(int i=0;i<8;i++,x+=34){
                __fp16 h;
                memcpy(&h,x,2);
                // Both original scale factors are fp16, so this binary shift
                // is exact in float. The dot products retain the factor of 16.
                float dx=(float)h*(1.f/16);
                I sums[4]={{0}};
                #pragma GCC unroll 2
                for(int t=0;t<2;t++){
                    V a=dup8(x+2+t*8),b=dup8(x+18+t*8);
                    #pragma GCC unroll 4
                    for(int p=0;p<4;p++){
                        V u=LD(w+128*i+64*t+16*p);
                        sums[p]=DOT(sums[p],LOW(u),a);
                        sums[p]=DOT(sums[p],HIGH(u),b);
                    }
                }
                left=accumulate(left,sums[0],sums[1],s0,dx);
                right=accumulate(right,sums[2],sums[3],s1,dx);
            }
        }
        STORE(out+row,left);
        STORE(out+row+4,right);
    }
}

// In the four-byte layout, each 32-bit accumulator lane is already one
// output row. Use the indexed form of SDOT with two 16-byte Q8 loads.
// Split the dot dependency chains; finish each integer sum before scaling.
void LANE_FN(int n,int rows,const void *weights,const void *scales,const void *q,float *out){
    const int8_t *w=weights;
    const uint8_t *d=scales;
    for(int row=0;row<rows;row+=8){
        F left={0},right={0};
        const int8_t *x=q;
        for(int k=0;k<n;k+=256,w+=1024,d+=16){
            F s0,s1;
#ifdef NB_S128
            svfloat16_t sc=svreinterpret_f16_u8(svld1_u8(svptrue_b8(),d));
            s0=svcvt_f32_f16_x(P,svzip1_f16(sc,sc));
            s1=svcvt_f32_f16_x(P,svzip2_f16(sc,sc));
#else
            float16x8_t sc=vreinterpretq_f16_u8(vld1q_u8(d));
            s0=vcvt_f32_f16(vget_low_f16(sc));
            s1=vcvt_f32_f16(vget_high_f16(sc));
#endif
            for(int i=0;i<8;i++,x+=34){
                __fp16 h;
                memcpy(&h,x,2);
                float dx=(float)h*(1.f/16);
                V a=LD(x+2),b=LD(x+18);
                I z[2][2]={0};
                // Lane operands are immediates, even in non-optimized builds.
#define STEP(j) do { \
                for(int g=0;g<2;g++){ \
                    V u=LD(w+128*i+64*((j)/2)+32*g+16*((j)%2)); \
                    z[g][(j)%2]=LANE(z[g][(j)%2],LOW(u),a,j); \
                    z[g][(j)%2]=LANE(z[g][(j)%2],HIGH(u),b,j); \
                } \
            } while(0)
                STEP(0); STEP(1); STEP(2); STEP(3);
#undef STEP
                left=MAC(left,PLUS(z[0][0],z[0][1]),s0,dx);
                right=MAC(right,PLUS(z[1][0],z[1][1]),s1,dx);
            }
        }
        STORE(out+row,left);
        STORE(out+row+4,right);
    }
}
