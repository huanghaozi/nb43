// Narrow, opt-in CPU kernels and a timing breakdown. Falls back for other layouts.
#include "ggml-cpu/ggml-cpu-impl.h"
#include <arm_neon.h>
#include <chrono>
#include <atomic>
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <vector>


#include "nb43_stream.h"
static std::atomic<long long> calls{},stock{},us{};
void nbstats(){
    fprintf(stderr,"KERNEL hits=%lld stock=%lld fallback=%llu pack_bytes=%llu elapsed_cpu_us=%lld\n",calls.load(),stock.load(),stream8::fallback.load(),stream8::bytes.load(),us.load());
}
void nb_profile(double){}
#define ARGS int n,float *s,size_t bs,const void* vx,const void* vy,int nr,int nc
extern "C" void __real_ggml_gemm_q4_0_4x8_q8_0(ARGS);
extern "C" void __wrap_ggml_gemm_q4_0_4x8_q8_0(ARGS){
    static const bool legacy=getenv("NB_COPY")!=nullptr;
    static const bool wide=getenv("NB_WIDE")!=nullptr;
    if((nr==8 || (wide && nr<=256 && nr%8==0)) && n<=16384 && n%256==0 && nc%8==0 && nc>=32
      && (n==3072 || n==6144 || n==8192 || n==9472 || n==10752)){
        const auto *p=(const nb8::B4*)vx;
        auto t=std::chrono::steady_clock::now();
        if(stream8::uniform(p,n,nc)){
            auto w=legacy?nbv::weights(vx,n,nc):nullptr;
            for(int i=0;i<nr;i+=8){
                const auto *a=(const nb8::B8*)vy+i/4*(n/32);
                if(w) nbv::verify(n,s+i*bs,bs,w,a,nc);
                else stream8::verify(n,s+i*bs,bs,p,a,nc);
            }
            calls.fetch_add(1,std::memory_order_relaxed);
            us.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-t).count(),std::memory_order_relaxed);
            return;
        }
    }
    stock.fetch_add(1,std::memory_order_relaxed);
    __real_ggml_gemm_q4_0_4x8_q8_0(n,s,bs,vx,vy,nr,nc);
}
#undef ARGS
#include <cstdint>
// Fused grouped-query attention (one sequence), 4 queries x 4 keys.
// Accumulate KQ across eight lanes, reduce to float, then stable FP32 softmax.
// Accumulate V in 32-key chunks, widening partial results to float32.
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
static inline float32x4_t dot_reduce(float16x8_t a,float16x8_t b,float16x8_t c,float16x8_t d) {
    auto ab=vpaddq_f16(a,b),cd=vpaddq_f16(c,d);
    auto t=vpaddq_f16(ab,cd);
    return vpaddq_f32(vcvt_f32_f16(vget_low_f16(t)),vcvt_high_f32_f16(t));
}
using F16=float16_t;
// Read 32 cache elements directly from an independent Q4_0 or Q8_0 block.
// Each KV row is read once per group of six query heads during single-step decode.
static inline bool kv_kind(ggml_type t){
    return t==GGML_TYPE_F16 || t==GGML_TYPE_Q4_0 || t==GGML_TYPE_Q8_0;
}
static inline float16x8_t expand8(int8x8_t b,F16 d){
    return vmulq_n_f16(vcvtq_f16_s16(vmovl_s8(b)),d);
}
static inline void un32(ggml_type t,const char *x,int offset,F16 *dst){
    if(t==GGML_TYPE_F16){memcpy(dst,x+offset*2,64);return;}
    const char* p=x+(offset/32)*(t==GGML_TYPE_Q4_0?18:34);
    F16 scale;memcpy(&scale,p,2);
    int8x16_t a,b;
    if(t==GGML_TYPE_Q4_0){
        auto packed=vld1q_u8((const uint8_t*)p+2);
        a=vreinterpretq_s8_u8(vsubq_u8(vandq_u8(packed,vdupq_n_u8(15)),vdupq_n_u8(8)));
        b=vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8(packed,4),vdupq_n_u8(8)));
    }else{
        a=vld1q_s8((const int8_t*)p+2);b=vld1q_s8((const int8_t*)p+18);
    }
    vst1q_f16(dst,expand8(vget_low_s8(a),scale));vst1q_f16(dst+8,expand8(vget_high_s8(a),scale));
    vst1q_f16(dst+16,expand8(vget_low_s8(b),scale));vst1q_f16(dst+24,expand8(vget_high_s8(b),scale));
}
static inline void un128(ggml_type t,const char *src,F16 *row) {
    for(int z=0;z<128;z+=32)un32(t,src,z,row+z);
}

// K and V are reused for every query in a group. Transpose and pack them once.
// An 8x16 outer-product kernel uses 16 half-vector accumulators. Partial sums
// widen to FP32 every 32 dimensions. Softmax has its own FP32 reduction.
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
template<int step>
static inline void product8x16(const F16* __restrict A,const F16* __restrict B,
                               int depth,float * __restrict C,int stride) {
    for(int u=0;u<depth;u+=step){
        float16x8_t acc[8][2]={};
        #pragma clang loop unroll_count(2)
        for(int t=u;t<u+step;t++){
            auto a=vld1q_f16(A+t*8);
            auto b0=vld1q_f16(B+t*16), b1=vld1q_f16(B+t*16+8);
            #define MAC(i) acc[i][0]=vfmaq_laneq_f16(acc[i][0],b0,a,i); acc[i][1]=vfmaq_laneq_f16(acc[i][1],b1,a,i)
            MAC(0); MAC(1); MAC(2); MAC(3); MAC(4); MAC(5); MAC(6); MAC(7);
            #undef MAC
        }
        #pragma clang loop unroll(full)
        for(int j=0;j<8;j++) for(int x=0;x<2;x++){
            auto dst=C+j*stride+x*8;
            auto f=vcvt_f32_f16(vget_low_f16(acc[j][x])),h=vcvt_high_f32_f16(acc[j][x]);
            if(u){ f=vaddq_f32(f,vld1q_f32(dst)); h=vaddq_f32(h,vld1q_f32(dst+4)); }
            vst1q_f32(dst,f);vst1q_f32(dst+4,h);
        }
    }
}
#ifdef NB_EXP8
// Optional dynamically quantized key and query tile with independent row scales.
// Values, causal mask, softmax and output normalization retain floating point.
static inline void pack_attn_8(nb8::Panel<128>& panel,const F16 *base,size_t pitch) {
    for(int a=0;a<8;a++){
        const auto *src=base+pitch*a;
        auto peak=vdupq_n_f16(0);
        for(int z=0;z<128;z+=8) peak=vmaxq_f16(peak,vabsq_f16(vld1q_f16(src+z)));
        float scale=std::max(float(vmaxvq_f16(peak)),0.003f)/127.f;
        panel.d[a]=scale;
        auto factor=vdupq_n_f16(1.f/scale);
        for(int z=0;z<128;z+=8){
            auto q=vcvtnq_s16_f16(vmulq_f16(vld1q_f16(src+z),factor));
            vst1_s8(panel.data[z/8][a],vqmovn_s16(q));
        }
    }
}
#endif
#include "refresh.h"
#include "compact_dispatch.h"
void anchor_report(){d8::report();fprintf(stderr,"ANCHOR groups=%llu refreshed=%llu shorter=%llu\n",(unsigned long long)nb_selected.load(),(unsigned long long)updates.load(),(unsigned long long)compact_count.load());}
// Worker 0 records one dispatch per attention graph, not one per CPU.
static std::atomic<unsigned long> prefill_packed{}, paired_cache{}, single_cache{}, fallback_cache{};
extern "C" void nb_attention_counts(unsigned long *out) {
    out[0]=prefill_packed.load(); out[1]=paired_cache.load();
    out[2]=single_cache.load(); out[3]=fallback_cache.load();
}
static void packed_fa(const ggml_compute_params* p,ggml_tensor* d,float scale) {
    auto *q=d->src[0],*k=d->src[1],*v=d->src[2],*m=d->src[3];
    const int nq=q->ne[1],full=k->ne[1];
    int nk=full;
    static const int budget=[](){const char*p=getenv("NB_ANCHOR");return p?std::clamp(atoi(p)/32*32,192,1024):0;}();
    static thread_local std::vector<F16> cache;
    static thread_local std::vector<float> scores;
    // A resident worker executes one graph at a time. Share the expanded
    // K/V per group across its three query workers (512 MiB at 128K).
    // Scores and softmax buffers are always private to the writer.
    const bool split=p->nth==24 && !budget && getenv("NB_RESIDENT");
    static std::vector<F16> group[8];
    const int teams=split?3:1;
    if(split) {
        if(p->ith%3==0) {
            auto &buf=group[p->ith/3];
            if(buf.size()<size_t(nk)*256)buf.resize(size_t(nk)*256);
        }
        ggml_barrier(p->threadpool);
    }
    const size_t local=size_t(nk)*(split?16:272);
    if(cache.size()<local)cache.resize(local);
    if(scores.size()<size_t(nk)*8) scores.resize(size_t(nk)*8);
    F16 *K=split?group[p->ith/3].data():cache.data(),*V=K+128*nk;
    F16 *P=split?cache.data():V+128*nk,*PT=P+8*nk;
    float *S=scores.data();
#ifdef NB_EXP8
    static const bool q8=std::getenv("NB_KQ8");
    static thread_local std::vector<nb8::Panel<128>> tmp;
    if(q8 && tmp.size()<size_t(nk/8)) tmp.resize(nk/8);
#endif
    for(int task=p->ith;task<8*teams;task+=p->nth) {
        const int g=task/teams, lane=task%teams;
        const char *keys=(char*)k->data+g*k->nb[2], *vals=(char*)v->data+g*v->nb[2];
        alignas(64) int index[1024];
        alignas(64) F16 small[8*1024];
        int used=nq==8 ? anchor_select(q,k,m,keys,g,full,budget,scale,index,small) : 0;
        bool compact=used!=0;
        nk=compact?used:full;
        // Disjoint contiguous bands of 16 keys, then publish to all lanes.
        const int begin=(nk/16*lane/teams)*16, end=(nk/16*(lane+1)/teams)*16;
        for(int j=begin;j<end;j+=8) {
            alignas(64) F16 rows[8][128];
            for(int a=0;a<8;a++){
                int i=j+a,at=compact?index[i]:i;
                un128(k->type,keys+at*k->nb[1],rows[a]);
                alignas(64) F16 src[128];un128(v->type,vals+at*v->nb[1],src);
                for(int z=0;z<128;z+=16){
                    F16 *dest=V+nk*z+i*16;
                    vst1q_f16(dest,vld1q_f16(src+z));vst1q_f16(dest+8,vld1q_f16(src+z+8));
                }
            }
            for(int z=0;z<128;z+=8)
                transpose8(rows[0]+z,128,K+(j&~15)*128+z*16+(j&8),16);
        }
        if(split)ggml_barrier(p->threadpool);
        for(int row=lane*8;row<nq*6;row+=8*teams){
            alignas(64) F16 Q[8][128],QT[128*8];
            alignas(64) float out[8][128];
            const F16 *mask[8]; float *result[8],inv[8];
            for(int a=0;a<8;a++){
                int index_q=std::min(row+a,nq*6-1);
                int i=index_q/6,h=g*6+index_q%6;
                const float *src=(const float*)((char*)q->data+i*q->nb[1]+h*q->nb[2]);
                mask[a]=compact?small+i*nk:(const F16*)((char*)m->data+i*m->nb[1]);
                result[a]=(float*)((char*)d->data+i*d->nb[2]+h*d->nb[1]);
                for(int j=0;j<128;j+=8) vst1q_f16(Q[a]+j,vcombine_f16(vcvt_f16_f32(vld1q_f32(src+j)),vcvt_f16_f32(vld1q_f32(src+j+4))));
            }
#ifdef NB_EXP8
            nb8::Panel<128> query;
            if(q8)pack_attn_8(query,Q[0],128);
            else
#endif
            for(int z=0;z<128;z+=8) transpose8(Q[0]+z,128,QT+8*z,8);
            int n=nk;
            while(n>32){
                bool empty=true;
                for(int a=0;a<8 && empty;a++){
                    if(a && mask[a]==mask[a-1])continue;
                    for(int j=n-32;j<n;j+=8) empty &= vmaxvq_f16(vld1q_f16(mask[a]+j)) == -INFINITY;
                }
                if(!empty)break;
                n-=32;
            }
#ifdef NB_EXP8
            if(q8){
                for(int j=0;j<n;j+=8)nb8::kernel(query,tmp[j/8],S+j,nk,true);
            }else
#endif
            for(int j=0;j<n;j+=16) product8x16<32>(QT,K+j*128,128,S+j,nk);
            for(int a=0;a<8;a++){
                float* r=S+nk*a;
                auto mx=vdupq_n_f32(-INFINITY);
                for(int j=0;j<n;j+=4){
                    auto v0=vfmaq_n_f32(vcvt_f32_f16(vld1_f16(mask[a]+j)),vld1q_f32(r+j),scale);
                    mx=vmaxq_f32(mx,v0);
                    vst1q_f32(r+j,v0);
                }
                auto peak=vdupq_n_f32(vmaxvq_f32(mx)),sum=vdupq_n_f32(0);
                for(int j=0;j<n;j+=8){
                    auto x=exp4(vsubq_f32(vld1q_f32(r+j),peak)),y=exp4(vsubq_f32(vld1q_f32(r+j+4),peak));
                    sum=vaddq_f32(sum,vaddq_f32(x,y));
                    vst1q_f16(P+nk*a+j,vcombine_f16(vcvt_f16_f32(x),vcvt_f16_f32(y)));
                }
                inv[a]=1.f/vaddvq_f32(sum);
            }
            for(int j=0;j<n;j+=8) transpose8(P+j,nk,PT+8*j,8);
#ifdef NB_EXP8
            if(q8 && n%64==0){
                for(int z=0;z<128;z+=16) product8x16<64>(PT,V+z*nk,n,out[0]+z,128);
            }else
#endif
            for(int z=0;z<128;z+=16) product8x16<32>(PT,V+z*nk,n,out[0]+z,128);
            for(int a=0;a<8 && row+a<nq*6;a++) for(int j=0;j<128;j+=4) vst1q_f32(result[a]+j,vmulq_n_f32(vld1q_f32(out[a]+j),inv[a]));
        }
    }
}
// One KV group has exactly six Q heads. Decode each key only once.
// Pair two keys and accumulate twelve dot products together.
static int active_rows(const F16 *mask,int n){
    while(n>32){
        bool empty=true;
        for(int j=n-32;j<n;j+=8)empty&=vmaxvq_f16(vld1q_f16(mask+j))==-INFINITY;
        if(!empty)break;
        n-=32;
    }
    return n;
}
// A paired worker owns two heads at two positions with independent masks.
// Keep the original reduction order for each of the four attention rows.
template<int H,bool Pair=false,bool Packed=false> static void grouped_heads(const ggml_compute_params* p,ggml_tensor* d,float scale,int valid=0){
    constexpr int heads=Pair?H/2:H;
    auto *q=d->src[0],*k=d->src[1],*v=d->src[2],*m=d->src[3];
    const int nk=k->ne[1];
    for(int block=p->ith;block<48/heads;block+=p->nth){
        int g=block/(6/heads);
        alignas(64) F16 Q[H][128];
        alignas(64) float O[H][128]={};
        static thread_local std::vector<float> scores;
        static thread_local std::vector<F16> weights;
        if(scores.size()<unsigned(H)*nk){scores.resize(unsigned(H)*nk);weights.resize(unsigned(H)*nk);}
        F16 *P[H];float *S[H];
        for(int r=0;r<H;r++){P[r]=weights.data()+r*nk;S[r]=scores.data()+r*nk;}
        const F16 *mask=(const F16*)m->data;
        auto mask2=Pair?(const F16*)((char*)m->data+m->nb[1]):mask;
        const auto keys=(char*)k->data+g*k->nb[2],vals=(char*)v->data+g*v->nb[2];
        for(int a=0;a<H;a++){
            auto src=(float*)((char*)q->data+(heads*block+a%heads)*q->nb[2]+(a/heads)*q->nb[1]);
            for(int j=0;j<128;j+=8) vst1q_f16(Q[a]+j,vcombine_f16(vcvt_f16_f32(vld1q_f32(src+j)),vcvt_f16_f32(vld1q_f32(src+j+4))));
        }
        const int n=Pair?valid:active_rows(mask,nk);
        float32x4_t mx[H];
        for(auto &z:mx)z=vdupq_n_f32(-INFINITY);
        for(int j=0;j<n;j+=4){
            float32x2_t r[H][2];
            #pragma clang loop unroll(disable)
            for(int b=0;b<2;b++){
                float16x8_t lo[H]={},hi[H]={};
                alignas(64) F16 k0[128],k1[128];
                auto key0=keys+(j+b*2)*k->nb[1],key1=key0+k->nb[1];
                if constexpr(!Pair || Packed){
                    un128(k->type,key0,k0);
                    un128(k->type,key1,k1);
                }
                for(int z=0;z<128;z+=8){
                    auto x=vld1q_f16((Pair&&!Packed?(const F16*)key0:k0)+z);
                    auto y=vld1q_f16((Pair&&!Packed?(const F16*)key1:k1)+z);
                    #pragma clang loop unroll(full)
                    for(int a=0;a<H;a++){
                        auto h=vld1q_f16(Q[a]+z);
                        lo[a]=vfmaq_f16(lo[a],x,h);hi[a]=vfmaq_f16(hi[a],y,h);
                    }
                }
                #pragma clang loop unroll(full)
                for(int a=0;a<H;a++){
                    auto s=vpaddq_f16(lo[a],hi[a]);
                    auto z=vcvt_f32_f16(vpadd_f16(vget_low_f16(s),vget_high_f16(s)));
                    r[a][b]=vpadd_f32(vget_low_f32(z),vget_high_f32(z));
                }
            }
            for(int a=0;a<H;a++){
                auto add=vcvt_f32_f16(vld1_f16((a>=heads?mask2:mask)+j));
                auto w=vfmaq_n_f32(add,vcombine_f32(r[a][0],r[a][1]),scale);
                mx[a]=vmaxq_f32(mx[a],w);
                vst1q_f32(S[a]+j,w);
            }
        }
        float inv[H];
        for(int a=0;a<H;a++){
            auto peak=vdupq_n_f32(vmaxvq_f32(mx[a])),sum=vdupq_n_f32(0);
            for(int j=0;j<n;j+=8){
                auto x=exp4(vsubq_f32(vld1q_f32(S[a]+j),peak)),y=exp4(vsubq_f32(vld1q_f32(S[a]+j+4),peak));
                sum=vaddq_f32(sum,vaddq_f32(x,y));
                vst1q_f16(P[a]+j,vcombine_f16(vcvt_f16_f32(x),vcvt_f16_f32(y)));
            }
            inv[a]=1.f/vaddvq_f32(sum);
        }
        for(int u=0;u<n;u+=32)for(int z=0;z<128;z+=32){
            float16x8_t acc[H][4]={};
            #pragma clang loop unroll(disable)
            for(int j=u;j<u+32;j++){
                alignas(64) F16 temp[32];
                if constexpr(!Pair || Packed)un32(v->type,vals+j*v->nb[1],z,temp);
                const F16 *src=Pair&&!Packed?(const F16*)(vals+j*v->nb[1])+z:temp;
                auto v0=vld1q_f16(src),v1=vld1q_f16(src+8),v2=vld1q_f16(src+16),v3=vld1q_f16(src+24);
                #pragma clang loop unroll(full)
                for(int a=0;a<H;a++){
                    auto w=P[a][j];
                    acc[a][0]=vfmaq_n_f16(acc[a][0],v0,w); acc[a][1]=vfmaq_n_f16(acc[a][1],v1,w);
                    acc[a][2]=vfmaq_n_f16(acc[a][2],v2,w); acc[a][3]=vfmaq_n_f16(acc[a][3],v3,w);
                }
            }
            for(int a=0;a<H;a++)for(int b=0;b<4;b++){
                float *dst=O[a]+z+8*b;
                auto val=acc[a][b];
                vst1q_f32(dst,vaddq_f32(vld1q_f32(dst),vcvt_f32_f16(vget_low_f16(val))));
                vst1q_f32(dst+4,vaddq_f32(vld1q_f32(dst+4),vcvt_high_f32_f16(val)));
            }
        }
        for(int a=0;a<H;a++){
            auto dst=(float*)((char*)d->data+(heads*block+a%heads)*d->nb[1]+(a/heads)*d->nb[2]);
            for(int z=0;z<128;z+=4)vst1q_f32(dst+z,vmulq_n_f32(vld1q_f32(O[a]+z),inv[a]));
        }
    }
}
// Each member of a KV team owns a disjoint contiguous set of queries.
// Caller has already checked F16 K/V, mask and contiguous position strides.
// A boundary pair with different active extents keeps the two original calls.
extern "C" bool nb_four_heads(const ggml_compute_params *p,ggml_tensor *d){
    auto m=d->src[3];
    const int nk=d->src[1]->ne[1];
    const int n=active_rows((const F16*)m->data,nk);
    if(n!=active_rows((const F16*)((char*)m->data+m->nb[1]),nk))return false;
    float scale;
    memcpy(&scale,d->op_params,sizeof(scale));
    grouped_heads<4,true>(p,d,scale,n);
    return true;
}
extern "C" void nb_team_heads(const ggml_compute_params* p,ggml_tensor* d){
    float scale;
    memcpy(&scale,d->op_params,sizeof(scale));
    if(p->nth==24)grouped_heads<2>(p,d,scale);
    else grouped_heads<3>(p,d,scale);
}
static bool arm_fa(const ggml_compute_params* p, ggml_tensor* d){
    const auto *q=d->src[0],*k=d->src[1],*v=d->src[2],*m=d->src[3];
    float par[3];
    memcpy(par,d->op_params,sizeof(par));
    const int nq=q->ne[1], nk=k->ne[1];
    if(q->type!=GGML_TYPE_F32||!kv_kind(k->type)||!kv_kind(v->type)||!m||
       m->type!=GGML_TYPE_F16||m->ne[2]!=1||m->ne[3]!=1||m->ne[0]<nk||m->ne[1]<nq||
       q->ne[0]!=128||q->ne[2]!=48||q->ne[3]!=1||k->ne[0]!=128||k->ne[2]!=8||k->ne[3]!=1||
       v->ne[0]!=128||v->ne[1]!=nk||v->ne[2]!=8||v->ne[3]!=1||d->type!=GGML_TYPE_F32||
       d->src[4]||d->src[5]||d->src[6]||par[1]||par[2]||nk>131072||nk%32||!nk) return false;
    static const bool newop=std::getenv("NB_DENSE8")!=nullptr;
    if(newop&&d8::attention(p,d,par[0]))return true;
    if(newop&&d8::changed(k,p->ith))std::abort();
    static const bool service=getenv("NB_RESIDENT")!=nullptr;
    if (service && nq==2 && p->nth==24 && k->type==v->type && q->nb[0]==4 &&
        k->nb[0]==ggml_type_size(k->type) && v->nb[0]==ggml_type_size(v->type) &&
        m->nb[0]==2 && m->nb[1]>=2*size_t(nk) && d->nb[0]==4) {
        // Both positions read one unpacked K/V row, with separate masks.
        // On a 32-row boundary use the larger extent for both softmaxes.
        const int n=std::max(active_rows((const F16*)m->data,nk),
            active_rows((const F16*)((const char*)m->data+m->nb[1]),nk));
        if(!p->ith)paired_cache++;
        grouped_heads<4,true,true>(p,d,par[0],n);
        return true;
    }
    if(nq==1){
        if(!p->ith)single_cache++;
        if(service && p->nth==24){grouped_heads<2>(p,d,par[0]);return true;}
        static const bool banner=[](){fprintf(stderr,"NB_KV_SIX active\n");return true;}();
        grouped_heads<6>(p,d,par[0]);return true;
    }
    if(((nq>=8 && nq%4==0) || (service && nq>=3)) && (nk<=32768 || (service && p->nth==24 && !getenv("NB_ANCHOR")))){
        if(!p->ith)prefill_packed++;
        static const bool banner=[](){fprintf(stderr,"NB_KV_PREFILL active\n");return true;}();
        packed_fa(p,d,par[0]);return true;
    }
    return false;
}
extern "C" void __real_ggml_compute_forward_flash_attn_ext(const ggml_compute_params*,ggml_tensor*);
extern "C" void __wrap_ggml_compute_forward_flash_attn_ext(const ggml_compute_params* p,ggml_tensor* d){
    static const bool stock=std::getenv("NB_STOCK")!=nullptr;
    if(!stock && arm_fa(p,d))return;
    if(getenv("NB_D8_LAYOUT")&&d8::changed(d->src[1],p->ith))std::abort();
    if(!p->ith)fallback_cache++;
    __real_ggml_compute_forward_flash_attn_ext(p,d);
}
