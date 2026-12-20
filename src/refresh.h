// Causal attention approximation. Only the known anchor may influence ranking.
// Re-score every KV key periodically. Summarize the past using anchors only.
// The unmodified KV cache remains available on all subsequent steps.
#include <unordered_map>
#include <numeric>
#include <utility>
struct AnchorState {
    std::vector<float> mean;
    int past=0,age=0;
    std::vector<int> saved;
};
static std::atomic<uint64_t> nb_selected{};
static std::atomic<bool> nb_decoding{false};
void begin_anchor(){nb_decoding.store(true,std::memory_order_release);}
static std::atomic<uint64_t> updates{},compact_count{};
static int anchor_select(const ggml_tensor *q,const ggml_tensor *k,const ggml_tensor *mask,
        const char *keys,int g,int nk,int cap,float scale,int *index,F16 *small){
    if(!cap || nk<=cap+64 || !nb_decoding.load(std::memory_order_acquire))return false;
    const F16 *m=(const F16*)mask->data;
    int end=nk;
    while(end && m[end-1]==-INFINITY)--end;
    if(end<=cap+64 || end+7>nk)return false;
    const int head=24,tail=cap/4,count=cap-tail-head,last=end+7-tail;
    static thread_local std::unordered_map<const char*,AnchorState> mem;
    static thread_local std::vector<float> scratch,weights;
    static thread_local std::vector<int> choose;
    auto &h=mem[keys];
    static const int period=[](){auto *z=getenv("NB_PERIOD");return z?std::clamp(atoi(z),1,8):1;}();
    static const float minmass=[](){auto *z=getenv("NB_MASS");return z?std::clamp(float(atof(z)),.70f,1.1f):1.1f;}();
    if(h.past>=end || h.past+8<end){h.mean.clear();h.saved.clear();h.age=0;}
    h.past=end;
    auto fill=[&](){
        int sz=int(h.saved.size())+head+tail;
        std::iota(index,index+head,0);
        std::copy(h.saved.begin(),h.saved.end(),index+head);
        std::iota(index+sz-tail,index+sz,last);
        for(int a=0;a<8;a++){
            auto src=(const F16*)((const char*)mask->data+a*mask->nb[1]);
            for(int i=0;i<sz;i++)small[a*sz+i]=src[index[i]];
        }
        nb_selected.fetch_add(1,std::memory_order_relaxed);
        if(sz<cap)compact_count.fetch_add(1,std::memory_order_relaxed);
        return sz;
    };
    if(h.age<period && !h.saved.empty()){h.age++;return fill();}
    h.saved.clear();h.age=1;
    updates.fetch_add(1,std::memory_order_relaxed);
    h.mean.resize(nk);
    scratch.resize(nk*6);weights.assign(nk,0);
    alignas(64) F16 Q[6][128];
    for(int a=0;a<6;a++){
        auto src=(const float*)((const char*)q->data+(g*6+a)*q->nb[2]);
        for(int l=0;l<128;l+=8)
            vst1q_f16(Q[a]+l,vcombine_f16(vcvt_f16_f32(vld1q_f32(src+l)),vcvt_f16_f32(vld1q_f32(src+l+4))));
    }
    int n=(end+3)&~3;
    float32x4_t mx[6];for(auto &v:mx)v=vdupq_n_f32(-INFINITY);
    for(int j=0;j<n;j+=4){
        float16x8_t acc[6][4]={};
        alignas(64) F16 row[4][128];
        for(int b=0;b<4;b++)un128(k->type,keys+(j+b)*k->nb[1],row[b]);
        for(int z=0;z<128;z+=8){
            float16x8_t x[4];for(int b=0;b<4;b++)x[b]=vld1q_f16(row[b]+z);
            #pragma clang loop unroll(full)
            for(int a=0;a<6;a++){
                auto qa=vld1q_f16(Q[a]+z);
                #pragma clang loop unroll(full)
                for(int b=0;b<4;b++)acc[a][b]=vfmaq_f16(acc[a][b],qa,x[b]);
            }
        }
        for(int a=0;a<6;a++){
            auto r=dot_reduce(acc[a][0],acc[a][1],acc[a][2],acc[a][3]);
            auto v=vfmaq_n_f32(vcvt_f32_f16(vld1_f16(m+j)),r,scale);
            mx[a]=vmaxq_f32(mx[a],v);
            vst1q_f32(scratch.data()+nk*a+j,v);
        }
    }
    for(int a=0;a<6;a++){
        auto ptr=scratch.data()+nk*a;
        float peak=vmaxvq_f32(mx[a]);if(!std::isfinite(peak))return false;
        auto sum=vdupq_n_f32(0);
        for(int j=0;j<n;j+=4){
            auto v=exp4(vsubq_f32(vld1q_f32(ptr+j),vdupq_n_f32(peak)));
            vst1q_f32(ptr+j,v);sum=vaddq_f32(sum,v);
        }
        float inv=1.f/vaddvq_f32(sum);
        for(int j=0;j<n;j+=4)
            vst1q_f32(weights.data()+j,vfmaq_n_f32(vld1q_f32(weights.data()+j),vld1q_f32(ptr+j),inv));
    }
    static thread_local std::vector<float> current;
    if(cap==512 && minmass<=1.f)current=weights;
    for(int i=head;i<last;i++){
        float v=weights[i];weights[i]=h.mean[i]+v;
        h.mean[i]=h.mean[i]*0.6f+v*0.4f;
    }
    choose.resize(last-head);std::iota(choose.begin(),choose.end(),head);
    std::nth_element(choose.begin(),choose.begin()+count,choose.end(),[&](int a,int b){
        return weights[a]!=weights[b]?weights[a]>weights[b]:a<b;
    });
    int selected=count;
    if(cap==512 && minmass<=1.f){
        constexpr int subset=104;
        std::nth_element(choose.begin(),choose.begin()+subset,choose.begin()+count,[&](int a,int b){
            return weights[a]!=weights[b]?weights[a]>weights[b]:a<b;
        });
        float sum=0;
        for(int i=0;i<head;i++)sum+=current[i];
        for(int i=last;i<end;i++)sum+=current[i];
        for(int i=0;i<subset;i++)sum+=current[choose[i]];
        if(sum>=6*minmass)selected=subset;
    }
    h.saved.assign(choose.begin(),choose.begin()+selected);
    std::sort(h.saved.begin(),h.saved.end());
    return fill();
}
