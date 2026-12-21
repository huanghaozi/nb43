// Private little-endian panels, 8 rows x 32 signed 3-bit weights.
// One half scale per row. Each 3-byte tuple holds 8 weights. The spare
// middle bits of the first three pairs hold both codes of the fourth.
#pragma once
#include <arm_neon.h>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
namespace t32 {
struct Panel { uint16_t scale[8]; uint8_t x[2][3][16]; };
struct Entry { char name[64]; uint32_t n,m; uint64_t offset; };
static_assert(sizeof(Panel)==112 && sizeof(Entry)==80);
inline size_t bytes(int n,int m){return size_t(n)*m/256*sizeof(Panel);}
struct Reader {
    Entry entries[154];
    FILE *fp;
    explicit Reader(const char *path):fp(std::fopen(path,"rb")){
        uint32_t header[16];
        if(!fp||fread(header,1,64,fp)!=64||memcmp(header,"NB43T32",8)||
           header[2]!=1||header[3]!=154||fread(entries,sizeof(Entry),154,fp)!=154)std::abort();
        uint64_t off=64+sizeof(entries);
        for(auto &e:entries){
            if(e.offset!=off||e.name[63]||!e.n||!e.m||e.n>10752||e.m>10752||
               e.n%256||e.m%8)std::abort();
            off+=bytes(e.n,e.m);
        }
        if(fseek(fp,0,SEEK_END)||ftell(fp)!=long(off))std::abort();
    }
    ~Reader(){if(fp)fclose(fp);}
    void read(const char *name,int n,int m,void *data){
        for(auto &e:entries)if(!strcmp(name,e.name)){
            if(e.n!=unsigned(n)||e.m!=unsigned(m)||fseek(fp,long(e.offset),SEEK_SET)||
               fread(data,1,bytes(n,m),fp)!=bytes(n,m))std::abort();
            return;
        }
        std::abort();
    }
};
inline uint8x16_t fourth(uint8x16_t a,uint8x16_t b,uint8x16_t c){
    // The low six bits are the concatenation of the three 2-bit fragments.
    auto d=vbslq_u8(vdupq_n_u8(12),vshrq_n_u8(b,1),vshrq_n_u8(a,3));
    return vbslq_u8(vdupq_n_u8(48),vshlq_n_u8(c,1),d);
}
inline int8x16_t lo(uint8x16_t x){return vreinterpretq_s8_u8(vshlq_n_u8(x,5));}
inline int8x16_t hi(uint8x16_t x){return vreinterpretq_s8_u8(vandq_u8(x,vdupq_n_u8(224)));}

// Convert four independent 4-byte rows to two 8-channel fragments per
// vector in the private CPU copy. Keep all eight 3-bit codes per tuple.
// Each fragment still has two free bits per byte for the fourth vector.
inline void zip_weights(Panel *p,size_t count){
    for(size_t i=0;i<count;i++)for(int g=0;g<2;g++){
        auto r=p[i].x[g];
        auto a=vld1q_u8(r[0]),b=vld1q_u8(r[1]),c=vld1q_u8(r[2]);
        auto d=fourth(a,b,c);
        d=vbslq_u8(vdupq_n_u8(224),vshlq_n_u8(d,2),d);
        auto ab=vzipq_u32(vreinterpretq_u32_u8(a),vreinterpretq_u32_u8(b));
        auto cd=vzipq_u32(vreinterpretq_u32_u8(c),vreinterpretq_u32_u8(d));
        auto last=vreinterpretq_u8_u32(cd.val[1]);
        auto bits=vbslq_u8(vdupq_n_u8(7),last,vshrq_n_u8(last,2));
        const auto mask=vdupq_n_u8(24);
        vst1q_u8(r[0],vbslq_u8(mask,vshlq_n_u8(bits,3),vreinterpretq_u8_u32(ab.val[0])));
        vst1q_u8(r[1],vbslq_u8(mask,vshlq_n_u8(bits,1),vreinterpretq_u8_u32(ab.val[1])));
        vst1q_u8(r[2],vbslq_u8(mask,vshrq_n_u8(bits,1),vreinterpretq_u8_u32(cd.val[0])));
    }
}
// Only for fallback SDOT shapes. Restore the logical order in registers.
inline void unzip(uint8x16_t& a,uint8x16_t& b,uint8x16_t& c,uint8x16_t& d){
    auto ab=vuzpq_u32(vreinterpretq_u32_u8(a),vreinterpretq_u32_u8(b));
    d=vbslq_u8(vdupq_n_u8(224),vshlq_n_u8(d,2),d);
    auto cd=vuzpq_u32(vreinterpretq_u32_u8(c),vreinterpretq_u32_u8(d));
    a=vreinterpretq_u8_u32(ab.val[0]);b=vreinterpretq_u8_u32(ab.val[1]);
    c=vreinterpretq_u8_u32(cd.val[0]);d=vreinterpretq_u8_u32(cd.val[1]);
    d=vbslq_u8(vdupq_n_u8(7),d,vshrq_n_u8(d,2));
}
template<int B> static inline void dot(int n,int rows,const Panel *src,const void *q,int pitch,float *out,int bs,bool zipped=false){
    for(int r=0;r<rows;r+=8){
        float32x4_t f[B][2]={};
        for(int k=0;k<n/32;k++,src++){
            auto s=vreinterpretq_f16_u16(vld1q_u16(src->scale));
            float32x4_t scale[2]={vcvt_f32_f16(vget_low_f16(s)),vcvt_f32_f16(vget_high_f16(s))};
            int8x16_t lx[B],hx[B];
            float dx[B];
            #pragma clang loop unroll(full)
            for(int i=0;i<B;i++){
                const auto x=(const int8_t*)q+i*pitch+34*k;
                __fp16 h;
                memcpy(&h,x,2);
                dx[i]=(float)h*(1.f/32);
                lx[i]=vld1q_s8(x+2); hx[i]=vld1q_s8(x+18);
            }
            #pragma clang loop unroll(full)
            for(int g=0;g<2;g++){
                auto a=vld1q_u8(src->x[g][0]),b=vld1q_u8(src->x[g][1]),c=vld1q_u8(src->x[g][2]);
                auto d=fourth(a,b,c);
                if(zipped)unzip(a,b,c,d);
                const int8x16_t w[8]={lo(a),hi(a),lo(b),hi(b),lo(c),hi(c),lo(d),hi(vshlq_n_u8(d,2))};
                #pragma clang loop unroll(full)
                for(int i=0;i<B;i++){
                    auto l=vdotq_laneq_s32(vdupq_n_s32(0),w[0],lx[i],0);
                    auto h=vdotq_laneq_s32(vdupq_n_s32(0),w[1],hx[i],0);
                    l=vdotq_laneq_s32(l,w[2],lx[i],1); h=vdotq_laneq_s32(h,w[3],hx[i],1);
                    l=vdotq_laneq_s32(l,w[4],lx[i],2); h=vdotq_laneq_s32(h,w[5],hx[i],2);
                    l=vdotq_laneq_s32(l,w[6],lx[i],3); h=vdotq_laneq_s32(h,w[7],hx[i],3);
                    f[i][g]=vfmaq_f32(f[i][g],vcvtq_f32_s32(vaddq_s32(l,h)),vmulq_n_f32(scale[g],dx[i]));
                }
            }
        }
        for(int i=0;i<B;i++)for(int g=0;g<2;g++)vst1q_f32(out+r+bs*i+4*g,f[i][g]);
    }
}
// For multi-token prefill only. Reconstruct at most one row tile at a time,
// sign-extending the 3-bit codes into the ordinary interleaved Q4_0 kernel.
inline void expand(int n,const Panel *src,uint8_t *dst,bool zipped=false){
    for(int k=0;k<n/32;k++)for(int g=0;g<2;g++){
        auto z=dst+72*(g*(n/32)+k);
        memcpy(z,src[k].scale+g*4,8);
        auto a=vld1q_u8(src[k].x[g][0]),b=vld1q_u8(src[k].x[g][1]),c=vld1q_u8(src[k].x[g][2]);
        auto d=fourth(a,b,c);
        uint8x16_t v[4]={a,b,c,d};
        uint32x4_t packed[4];
        #pragma clang loop unroll(full)
        for(int j=0;j<4;j++){
            auto l=vreinterpretq_u8_s8(vshrq_n_s8(lo(v[j]),5));
            auto h=vreinterpretq_u8_s8(vshrq_n_s8(hi(j==3?vshlq_n_u8(d,2):v[j]),1));
            packed[j]=vreinterpretq_u32_u8(vbslq_u8(vdupq_n_u8(15),l,h));
        }
        if(zipped){
            for(int j=0;j<4;j++)vst1q_u8(z+8+16*j,vreinterpretq_u8_u32(packed[j]));
            continue;
        }
        for(int p=0;p<2;p++){
            auto u=packed[2*p],w=packed[2*p+1];
            vst1q_u8(z+8+32*p,vreinterpretq_u8_u32(vzip1q_u32(u,w)));
            vst1q_u8(z+24+32*p,vreinterpretq_u8_u32(vzip2q_u32(u,w)));
        }
    }
}
}
