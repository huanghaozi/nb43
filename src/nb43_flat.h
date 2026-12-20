// Reversible Q4_0(G256) -> transposed 8x256 panels. One binary16
// scale for each group of 8 identical scale bit patterns, including -0.
// The input GGUF mapping is read-only. Only write into the private repack buffer.
#pragma once
#include <cstdint>
#include <cstring>
#include <cstddef>
namespace nbflat {
struct Payload {int8_t x[16][64];};
struct Scales {uint16_t d[8];};
static_assert(sizeof(Payload)==1024&&sizeof(Scales)==16);
inline bool eligible(int n,int m){
    return (n==3072||n==6144||n==10752) && (m==1024||m==3072||m==6144||m==10752);
}
inline size_t count(int n,int m){return size_t(m/8)*(n/256);}
inline size_t physical(int n,int m){return count(n,m)*(sizeof(Payload)+sizeof(Scales));}
inline bool pack(int n,int m,const void* source,void* memory,size_t bytes,bool lane=false){
    if(!eligible(n,m)||bytes!=count(n,m)*1152||!source||!memory||source==memory)return false;
    const auto src=(const uint8_t*)source;
    auto W=(Payload*)memory;
    auto S=(Scales*)(W+count(n,m));
    for(int row=0;row<m;row+=8)for(int col=0;col<n/256;col++){
        int t=row/8*(n/256)+col;
        for(int r=0;r<8;r++){
            const auto z=src+size_t((row+r)*(n/32)+col*8)*18;
            uint16_t h;
            memcpy(&h,z,2);S[t].d[r]=h;
            for(int j=0;j<8;j++){
                auto q=z+18*j;
                uint16_t v;memcpy(&v,q,2);
                if(v!=h)return false;
                for(int a=0;a<2;a++){
                    uint64_t tmp;memcpy(&tmp,q+2+a*8,8);
                    tmp^=0x8888888888888888ULL;
                    auto dest=W[t].x[2*j+a];
                    if(lane){
                        int off=(r/4)*32+(r%4)*4;
                        memcpy(dest+off,&tmp,4);
                        memcpy(dest+off+16,(const uint8_t*)&tmp+4,4);
                    }else memcpy(dest+r*8,&tmp,8);
                }
            }
        }
    }
    return true;
}
// Restore standard interleaved Q4_0x4 blocks just for prefill and narrow tails.
inline void expand(int n,const Payload *W,const Scales *S,uint8_t* dst,bool lane=false){
    for(int k=0;k<n/256;k++)for(int g=0;g<2;g++)for(int j=0;j<8;j++){
        uint8_t *z=dst+72*(g*(n/32)+k*8+j);
        memcpy(z,S[k].d+4*g,8);
        for(int a=0;a<2;a++){
            const int8_t *p=W[k].x[2*j+a]+32*g;
            auto out=z+8+32*a;
            if(!lane)memcpy(out,p,32);
            else for(int r=0;r<4;r++){
                memcpy(out+8*r,p+4*r,4);
                memcpy(out+8*r+4,p+4*r+16,4);
            }
        }
    }
}
}
