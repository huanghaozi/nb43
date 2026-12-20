// Exact post-penalty argmax for a single 8-position verifier.
// The baseline repetition transform can only decrease individual scores.
// Pre-penalty tile maxima are therefore upper bounds even on the later rows.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#ifdef __aarch64__
#include <arm_neon.h>
#endif
namespace nb_bound {
constexpr int Width=166144,Shards=8,Rows=8,Stride=Width/Shards,Span=512,Blocks=(Stride+Span-1)/Span;
static_assert(Stride%16==0 && Width%Shards==0);
struct alignas(64) Part {float mx[Rows][Blocks];};
struct Index {
    Part part[Shards];
    std::atomic<unsigned> complete{0};
    std::atomic<bool> active{false};
    unsigned long long queries=0,checked=0;
    void start(bool on){complete.store(0);active.store(on);}
    void stop(){active.store(false);}
    static inline float maximum(const float *x,int len){
#ifdef __aarch64__
        auto a=vdupq_n_f32(-INFINITY),b=a,c=a,d=a;
        for(int i=0;i<len;i+=16){
            a=vmaxq_f32(a,vld1q_f32(x+i));b=vmaxq_f32(b,vld1q_f32(x+i+4));
            c=vmaxq_f32(c,vld1q_f32(x+i+8));d=vmaxq_f32(d,vld1q_f32(x+i+12));
        }
        return vmaxvq_f32(vmaxq_f32(vmaxq_f32(a,b),vmaxq_f32(c,d)));
#else
        float mx=-INFINITY;
        for(int i=0;i<len;i++)mx=std::max(mx,x[i]);
        return mx;
#endif
    }
    void record(int r,const float *x){
        if(!active.load(std::memory_order_acquire))return;
        for(int row=0;row<Rows;row++)for(int b=0;b<Blocks;b++){
            int off=b*Span,len=std::min(Span,Stride-off);
            float m=maximum(x+row*Width+off,len);
            if(std::isnan(m)||m==INFINITY)return;
            part[r].mx[row][b]=m;
        }
        complete.fetch_or(1u<<r,std::memory_order_release);
    }
    // Returns -1 for a partial block, unsupported transform or absent index.
    int select(const float *x,int n,int row){
        if(row<0||row>=Rows||n!=Width||complete.load(std::memory_order_acquire)!=255)return -1;
        int offset=-1;
        float top=-INFINITY;
        for(int i=0;i<Shards;i++)for(int b=0;b<Blocks;b++){
            auto z=part[i].mx[row][b];if(z>top){top=z;offset=i*Stride+b*Span;}
        }
        if(offset<0)return -1;
        int best=-1;float score=-INFINITY;
        auto inspect=[&](int pos){
            int len=std::min(Span,Stride-pos%Stride);
            auto m=maximum(x+pos,len);
            checked+=len;
            if(m>score||(m==score&&pos<best)){
                int i=0;while(i<len&&x[pos+i]!=m)i++;
                if(i<len){best=pos+i;score=m;}
            }
        };
        queries++;
        inspect(offset);
        if(score==top&&best>=0)return best;
        for(int i=0;i<Shards;i++)for(int b=0;b<Blocks;b++){
            int p=i*Stride+b*Span;
            auto z=part[i].mx[row][b];
            if(p!=offset&&(z>score||(z==score&&p<best)))inspect(p);
        }
        return best;
    }
};
// One shared index in the repack object. The driver only opens the index
// immediately around the synchronous target evaluation.
extern Index index;
}
