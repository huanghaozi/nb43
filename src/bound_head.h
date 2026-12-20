// One sequence, Q4_0x4x8, eight logical shards. Re-score the selected four-row groups with the original Q4 head.
// The prefilter only looks at the current hidden state. No text, whitelist or other prompt input.
#pragma once
#include "nb43_bound.h"
namespace nb_bound {Index index;}
#include <arm_neon.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <algorithm>
#include <atomic>
#include <chrono>
namespace rough {
constexpr int D=3072,V=166144,K=384,H=8,N=V/H;
static int must[8],nm=0;
static std::atomic<long long> rows{},elapsed{},calls{};
struct Head {
    std::vector<float> A,d;
    std::vector<int8_t> B;
    alignas(64) int8_t Q[K/8][8][8];
    alignas(64) float h[8];
    int keep=0;
    Head(){
        const char *path=std::getenv("NB_COARSE");
        if(!path)return;
        keep=std::clamp(std::getenv("NB_KEEP")?std::atoi(std::getenv("NB_KEEP")):4096,512,16384);
        FILE *f=std::fopen(path,"rb");
        A.resize(K*D);d.resize(V);B.resize(V*K);
        if(!f||std::fread(A.data(),4,K*D,f)!=K*D||std::fread(d.data(),4,V,f)!=V||
           std::fread(B.data(),1,V*K,f)!=V*K||fgetc(f)!=EOF)std::abort();
        std::fclose(f);
    }
    void reduce(int r,const float* x){
        alignas(64) float y[K];
        float top=1e-15f;
        for(int i=0;i<K;i++){
            auto w=A.data()+i*D;
            float32x4_t t[4]={};
            for(int j=0;j<D;j+=16){
                #pragma clang loop unroll(full)
                for(int a=0;a<4;a++)t[a]=vfmaq_f32(t[a],vld1q_f32(x+j+a*4),vld1q_f32(w+j+a*4));
            }
            y[i]=vaddvq_f32(vaddq_f32(vaddq_f32(t[0],t[1]),vaddq_f32(t[2],t[3])));
            top=std::max(top,std::fabs(y[i]));
        }
        h[r]=top/127.f;
        for(int i=0;i<K;i+=8){
            auto s=vdupq_n_f32(127.f/top);
            auto a=vcvtnq_s32_f32(vmulq_f32(s,vld1q_f32(y+i)));
            auto b=vcvtnq_s32_f32(vmulq_f32(s,vld1q_f32(y+i+4)));
            vst1_s8(Q[i/8][r],vqmovn_s16(vcombine_s16(vmovn_s32(a),vmovn_s32(b))));
        }
    }
    void score(int j,float* scores){
        auto ptr=B.data()+j*K;
        int32x4_t t[4][4]={};
        #pragma clang loop unroll_count(2)
        for(int z=0;z<K/8;z++){
            int8x16_t w[4];
            #pragma clang loop unroll(full)
            for(int c=0;c<4;c++)w[c]=vld1q_s8(ptr+z*64+c*16);
            #pragma clang loop unroll(full)
            for(int r=0;r<4;r++){
                auto x=vld1q_s8(Q[z][r*2]);
                #pragma clang loop unroll(full)
                for(int c=0;c<4;c++)t[r][c]=vmmlaq_s32(t[r][c],x,w[c]);
            }
        }
        #pragma clang loop unroll(full)
        for(int r=0;r<4;r++)for(int c=0;c<2;c++){
            auto a=vreinterpretq_s64_s32(t[r][c*2]),b=vreinterpretq_s64_s32(t[r][c*2+1]);
            auto lo=vcvtq_f32_s32(vreinterpretq_s32_s64(vuzp1q_s64(a,b)));
            auto hi=vcvtq_f32_s32(vreinterpretq_s32_s64(vuzp2q_s64(a,b)));
            auto scale=vld1q_f32(d.data()+j+c*4);
            vst1q_f32(scores+2*r*N+c*4,vmulq_f32(scale,lo));
            vst1q_f32(scores+(2*r+1)*N+c*4,vmulq_f32(scale,hi));
        }
    }
};
static Head & head(){static Head x;return x;}
// Keep the *same* eight populations for threshold selection. In a pair,
// split the GEMM by vocabulary, the order statistics by row, then rescore
// disjoint four-token tiles from the union. Both peers stay on one node.
struct alignas(64) Scores16 {
    float data[8*N];
    uint32_t mask[2][N/4];
};
static Scores16 scratch[8];
static bool run(ggml_compute_params* p,ggml_tensor* op,const void* quant){
    auto w=op->src[0],a=op->src[1];
    if(w->ne[0]!=D||w->ne[1]!=V||(p->nth!=2&&p->nth!=4&&p->nth!=8&&p->nth!=16)||a->ne[1]!=8||a->ne[2]!=1||a->ne[3]!=1||
       a->type!=GGML_TYPE_F32||op->nb[1]!=4*V||w->nb[1]!=D/32*18||!head().keep)return false;
    auto &m=head();
    const int rank=n2::rank(p->ith,p->nth);
    const int begin=rank*8/p->nth, end=(rank+1)*8/p->nth;
    auto start=std::chrono::steady_clock::now();
    for(int r=begin;r<end;r++)m.reduce(r,(const float*)((const char*)a->data+r*a->nb[1]));
    ggml_barrier(p->threadpool);
    const bool pair=n2::paired_head && p->nth==16;
    const int peer=pair ? rank%2 : 0;
    const int lo=pair ? peer*(N/2) : 0, hi=pair ? lo+N/2 : N;
    static_assert(N%16==0);
    for(int r=pair ? rank/2 : begin;r<(pair ? rank/2+1 : end);r++){
    const int first=r*N;
    static thread_local std::vector<float> local;
    if(!pair && local.empty())local.resize(8*N);
    float *data=pair ? scratch[r].data : local.data();
    for(int i=lo;i<hi;i+=8)m.score(first+i,data+i);
    if(pair)ggml_barrier(p->threadpool);
    auto out=(float*)op->data+first;
    alignas(64) uint32_t mask[N/4];
    auto hit=pair ? scratch[r].mask[peer] : mask;
    const int first_row=4*peer;
    for(int row=first_row;row<(pair ? first_row+4 : 8);row++){
        const float* x=data+row*N;
        alignas(64) float part[N/8];
        for(int i=0;i<N/8;i++)part[i]=x[i*8+(i%8)];
        // Local order statistic on an interleaved 1/8 sample. Keep whole four-row tiles.
        int n=m.keep/64;
        std::nth_element(part,part+n,part+N/8,std::greater<float>());
        auto cut=vdupq_n_f32(part[n]);
        for(int j=0;j<N;j+=4){
            auto val=vmaxvq_u32(vcgeq_f32(vld1q_f32(x+j),cut));
            hit[j/4]=(row!=first_row)?(hit[j/4]|val):val;
            vst1q_f32(out+row*V+j,vdupq_n_f32(-INFINITY));
        }
    }
    for(int i=0;i<nm;i++){
        int j=must[i]-first;
        if(j>=0&&j<N)hit[j/4]=1;
    }
    if(pair){
        ggml_barrier(p->threadpool);
        for(int i=lo/4;i<hi/4;i++)
            mask[i]=scratch[r].mask[0][i]|scratch[r].mask[1][i];
        hit=mask;
    }
    int touched=0;
    for(int i=lo/4;i<hi/4;){
        if(!hit[i]){i++;continue;}
        int b=i;
        do{i++;}while(i<hi/4&&hit[i]);
        auto block=(const char*)w->data+size_t(first+b*4)*w->nb[1];
        ggml_gemm_q4_0_4x8_q8_0(D,out+4*b,V,block,quant,8,4*(i-b));
        touched+=4*(i-b);
    }
    if(pair)ggml_barrier(p->threadpool);
    if(!peer)nb_bound::index.record(r,out);
    rows.fetch_add(touched,std::memory_order_relaxed);
    }
    ggml_barrier(p->threadpool);
    if(!rank){
        if(pair)n2::paired.fetch_add(1,std::memory_order_relaxed);
        calls++;
        elapsed+=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-start).count();
    }
    return true;
}
}
void rough_set(const int *ids,int n){
    rough::nm=n;
    if(n>8)std::abort();
    if(n>0)std::copy_n(ids,n,rough::must);
}
void rough_log(){
    using namespace rough;
    fprintf(stderr,"COARSE rank=%d keep=%d calls=%lld exact=%lld us=%lld\n",K,head().keep,calls.load(),rows.load(),elapsed.load());
}
