#pragma once
// Experimental 8x8x256 I8MM microkernel. The GGUF stays intact. For large
// batches only, re-encode its Q4 blocks and Q8 activations per superblock.
// Always compare this approximation against stock and check actual outputs.
#include <arm_neon.h>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>

namespace nb8 {
struct B4 {float16_t d[4]; int8_t x[64];};
struct B8 {float16_t d[4]; int8_t x[128];};
template<int K> struct alignas(64) Panel {float d[8]; int8_t data[K/8][8][8];};
template<class B,int K> static void pack8(Panel<K>& tile,const B *b,int pitch){
    constexpr bool weights=sizeof(B)==72;
    constexpr int z=K/32;
    for(int g=0;g<2;g++){
        auto p=b+g*pitch;
        float32x4_t maxval=vdupq_n_f32(1e-20f);
        float32x4_t scales[z];
        for(int j=0;j<z;j++){
            scales[j]=vcvt_f32_f16(vld1_f16(p[j].d));
            maxval=vmaxq_f32(maxval,vabsq_f32(scales[j]));
        }
        float lim=weights?15.875f:1.f;
        float factor=weights?1.f/16:1.f;
        vst1q_f32(tile.d+4*g,vmulq_n_f32(maxval,1.f/lim));
        auto ratio=vdivq_f32(vdupq_n_f32(lim*factor*32760),maxval);
        for(int j=0;j<z;j++){
            int16x4_t r=vmovn_s32(vcvtnq_s32_f32(vmulq_f32(scales[j],ratio)));
            int16x8_t mult[4]={vdupq_lane_s16(r,0),vdupq_lane_s16(r,1),vdupq_lane_s16(r,2),vdupq_lane_s16(r,3)};
            #pragma clang loop unroll(full)
            for(int s=0;s<4;s++){
                #pragma clang loop unroll(full)
                for(int pair=0;pair<2;pair++){
                    auto w=vld1q_s8(p[j].x+(weights?s%2:s)*32+16*pair);
                    if constexpr(weights) w=s<2?vshlq_n_s8(w,4):vandq_s8(w,vdupq_n_s8(-16));
                    auto left=vqrdmulhq_s16(vmovl_s8(vget_low_s8(w)),mult[pair*2]);
                    auto right=vqrdmulhq_s16(vmovl_high_s8(w),mult[pair*2+1]);
                    vst1q_s8(tile.data[j*4+s][g*4+pair*2],vcombine_s8(vqmovn_s16(left),vqmovn_s16(right)));
                }
            }
        }
    }
}
template<int K>
static inline void kernel(const Panel<K>& a,const Panel<K>& b,float *dst,size_t bs,bool first){
    int32x4_t acc[4][4]={};
    #pragma clang loop unroll_count(2)
    for(int i=0;i<K/8;i++){
        int8x16_t v[4];
        #pragma clang loop unroll(full)
        for(int c=0;c<4;c++)v[c]=vld1q_s8(b.data[i][c*2]);
        #pragma clang loop unroll(full)
        for(int r=0;r<4;r++){
            auto x=vld1q_s8(a.data[i][r*2]);
            #pragma clang loop unroll(full)
            for(int c=0;c<4;c++)acc[r][c]=vmmlaq_s32(acc[r][c],x,v[c]);
        }
    }
    #pragma clang loop unroll(full)
    for(int r=0;r<4;r++) {
        #pragma clang loop unroll(full)
        for(int c=0;c<2;c++){
            auto p=vreinterpretq_s64_s32(acc[r][c*2]),q=vreinterpretq_s64_s32(acc[r][c*2+1]);
            auto top=vcvtq_f32_s32(vreinterpretq_s32_s64(vuzp1q_s64(p,q)));
            auto bot=vcvtq_f32_s32(vreinterpretq_s32_s64(vuzp2q_s64(p,q)));
            auto sd=vld1q_f32(b.d+4*c);
            float *s=dst+r*2*bs+4*c;
            vst1q_f32(s,vfmaq_f32(first?vdupq_n_f32(0):vld1q_f32(s),top,vmulq_n_f32(sd,a.d[2*r])));
            vst1q_f32(s+bs,vfmaq_f32(first?vdupq_n_f32(0):vld1q_f32(s+bs),bot,vmulq_n_f32(sd,a.d[2*r+1])));
        }
    }
}
template<int K>
static void mult(int n,float *s,size_t bs,const void* vx,const void* vy,int nr,int nc) {
    const B4 *x=(const B4*)vx;
    const B8 *y=(const B8*)vy;
    alignas(64) Panel<K> a[32];
    const int pitch=n/32;
    for(int u=0;u<n;u+=K){
        for(int i=0;i<nr;i+=8)pack8(a[i/8],y+i/4*pitch+u/32,pitch);
        for(int j=0;j<nc;j+=8){
            Panel<K> b;
            pack8(b,x+j/4*pitch+u/32,pitch);
            for(int i=0;i<nr;i+=8)kernel(a[i/8],b,s+i*bs+j,bs,u==0);
        }
    }
}
} // namespace nb8
