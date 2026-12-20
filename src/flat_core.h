#pragma once
#include "nb43_stream.h"
#include "nb43_flat.h"
namespace nbflat {
using namespace nb8;
template<class B,int K> static void halfpack(Panel<K>& tile,const B *b,int pitch,int g){
    constexpr bool weights=sizeof(B)==72;
    constexpr int z=K/32;
    {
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
template<bool lane=false> static inline void block(const Panel<256>& a,const Payload& b,const Scales& sc,float *dst,size_t bs,bool first){
    int32x4_t acc[4][4]={};
    #pragma clang loop unroll_count(1)
    for(int j=0;j<8;j++){
        #pragma clang loop unroll(full)
        for(int s=0;s<2;s++){
            int8x16_t raw[4];
            #pragma clang loop unroll(full)
            for(int c=0;c<4;c++) raw[c]=vld1q_s8(b.x[j*2+s]+16*c);
            if constexpr(lane){
                // An 8-position prefill must consume the I8MM order even
                // when subsequent single-position decoding uses indexed SDOT.
                for(int g=0;g<4;g+=2){
                    auto l=vreinterpretq_s32_s8(raw[g]),h=vreinterpretq_s32_s8(raw[g+1]);
                    raw[g]=vreinterpretq_s8_s32(vzip1q_s32(l,h));
                    raw[g+1]=vreinterpretq_s8_s32(vzip2q_s32(l,h));
                }
            }
            #pragma clang loop unroll(full)
            for(int part=0;part<2;part++){
                int8x16_t aa[4];
                #pragma clang loop unroll(full)
                for(int r=0;r<4;r++)aa[r]=vld1q_s8(a.data[4*j+s+part*2][2*r]);
                #pragma clang loop unroll(full)
                for(int c=0;c<4;c++){
                    auto v=part?vandq_s8(raw[c],vdupq_n_s8(-16)):vshlq_n_s8(raw[c],4);

                    #pragma clang loop unroll(full)
                    for(int r=0;r<4;r++)acc[r][c]=vmmlaq_s32(acc[r][c],aa[r],v);
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for(int r=0;r<4;r++) {
        #pragma clang loop unroll(full)
        for(int c=0;c<2;c++){
            auto p=vreinterpretq_s64_s32(acc[r][c*2]),q=vreinterpretq_s64_s32(acc[r][c*2+1]);
            auto top=vcvtq_f32_s32(vreinterpretq_s32_s64(vuzp1q_s64(p,q)));
            auto bot=vcvtq_f32_s32(vreinterpretq_s32_s64(vuzp2q_s64(p,q)));
            auto sd=vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(sc.d+4*c))),1.f/16);
            float *s=dst+r*2*bs+4*c;
            vst1q_f32(s,vfmaq_f32(first?vdupq_n_f32(0):vld1q_f32(s),top,vmulq_n_f32(sd,a.d[2*r])));
            vst1q_f32(s+bs,vfmaq_f32(first?vdupq_n_f32(0):vld1q_f32(s+bs),bot,vmulq_n_f32(sd,a.d[2*r+1])));
        }
    }
}
}
