// One extra token, conditional on the preceding final state and the
// latest committed ID. Only the main model is allowed to commit output.
#pragma once
#include "placement.h"
#include "ggml.h"
#include <arm_neon.h>
#include <cmath>
#include <vector>
#include <algorithm>
namespace mtp {
constexpr int D=3072,V=4096,N=166144;
struct State {
    alignas(128) float row[2][D];
    int cols=0;
};
inline State state;
// Called by the main worker before the original output projection.
// Inputs are complete, including both rows of a speculative graph.
inline void capture(ggml_tensor *node){
    auto *x=node->src[1];
    if(!x||x->type!=GGML_TYPE_F32||x->ne[0]!=D||
       !ggml_is_contiguous(x)||x->ne[1]<1||x->ne[1]>2||
       ggml_nrows(x)!=x->ne[1])return;
    state.cols=x->ne[1];
    memcpy(state.row,x->data,state.cols*D*sizeof(float));
}
// FP16 parameters, FP32 sums. The hidden units and 4096 logits
// do not replace or prune the target vocabulary.
inline float dot(const __fp16 *w,const float *x,int n){
    float32x4_t a={},b={},c={},d={};
    for(int j=0;j<n;j+=16){
        auto lo=vld1q_f16(w+j),hi=vld1q_f16(w+j+8);
        a=vfmaq_f32(a,vcvt_f32_f16(vget_low_f16(lo)),vld1q_f32(x+j));
        b=vfmaq_f32(b,vcvt_f32_f16(vget_high_f16(lo)),vld1q_f32(x+j+4));
        c=vfmaq_f32(c,vcvt_f32_f16(vget_low_f16(hi)),vld1q_f32(x+j+8));
        d=vfmaq_f32(d,vcvt_f32_f16(vget_high_f16(hi)),vld1q_f32(x+j+12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a,b),vaddq_f32(c,d)));
}
struct Head {
    std::vector<__fp16> w;
    std::vector<int> ids,lookup;
    float gate=0;
    int H=192;
    bool residual=false;
    bool load(){
        auto *file=fopen(getenv("NB_MTP"),"rb");
        if(!file)return false;
        char magic[8];uint32_t h[3];
        ids.resize(V);lookup.assign(N,V);
        H=n2::continuous?384:192;
        // With the layout control, only the T32 storage order changes.
        residual=n2::native_pair||(n2::continuous&&getenv("NB_MTP3"));
        w.resize(D*H+H+(V+1)*H*2+(V+1)+(residual?H*H+H:0));
        bool ok=fread(magic,1,8,file)==8&&!memcmp(magic,residual?"NB43MT3":"NB43MTP",8)&&
            fread(h,4,3,file)==3&&h[0]==D&&h[1]==uint32_t(H)&&h[2]==V&&
            fread(&gate,4,1,file)==1&&gate>0&&gate<100&&
            fread(ids.data(),4,V,file)==V&&fread(w.data(),2,w.size(),file)==w.size()&&
            fgetc(file)==EOF;
        fclose(file);
        if(!ok)return false;
        for(int i=0;i<V;i++){
            if(ids[i]<0||ids[i]>=166100||lookup[ids[i]]!=V)return false;
            lookup[ids[i]]=i;
        }
        return true;
    }
    int predict(int row,int id,bool &strong) const {
        if(row<0||row>=state.cols||id<0||id>=N)return -1;
        alignas(128) float z[384];
        const __fp16 *a=w.data(),*bias=a+H*D,*emb=bias+H,*out=emb+(V+1)*H,*b=out+(V+1)*H;
        const auto *token=emb+lookup[id]*H;
        if(residual){
            // Normalize the previous final state projection and the token
            // projection separately. The MLP only proposes, never commits.
            alignas(128) float u[384];
            float su=0,se=0;
            for(int i=0;i<H;i++){
                u[i]=dot(a+i*D,state.row[row],D)+float(bias[i]);
                su+=u[i]*u[i];se+=float(token[i])*float(token[i]);
            }
            const float ru=1.f/std::sqrt(su/H+0x1p-23f),re=1.f/std::sqrt(se/H+0x1p-23f);
            for(int i=0;i<H;i++)u[i]=u[i]*ru+float(token[i])*re;
            const auto *ff=b+V+1,*fb=ff+H*H;
            for(int i=0;i<H;i++)z[i]=u[i]+std::max(0.f,dot(ff+i*H,u,H)+float(fb[i]));
        }else for(int i=0;i<H;i++)
            z[i]=std::max(0.f,dot(a+i*D,state.row[row],D)+float(bias[i])+float(token[i]));
        int winner=-1;
        float first=-INFINITY,second=-INFINITY;
        for(int i=0;i<V;i++){
            float v=dot(out+i*H,z,H)+float(b[i]);
            if(v>first){second=first;first=v;winner=i;}
            else if(v>second)second=v;
        }
        const float other=dot(out+V*H,z,H)+float(b[V]);
        strong=first-std::max(second,other)>=gate;
        return winner>=0?ids[winner]:-1;
    }
};
struct Stats {
    int evaluated=0,right=0,confident=0,correct=0,rollback=0;
    int singles=0,pairs=0;
    int64_t propose=0,single=0,pair=0;
    int net=0,skips=0,complete=0,accepted=0;
    int64_t first=0,accepted_us=0,rejected_us=0;
    void verified(int64_t us,int count,bool accepted_pair,bool eos){
        if(!pairs)first=us;
        pairs++;pair+=us;net+=count;skips+=n2::skipped_head;
        if(eos)return;
        complete++;
        if(accepted_pair){accepted++;accepted_us+=us;}
        else rejected_us+=us;
    }
    void record(int pred,int id,bool strong){
        if(pred<0)return;
        evaluated++;right+=pred==id;
        confident+=strong;correct+=strong&&pred==id;
    }
    void report(int hits,unsigned long shared,float gate){
        const double overhead=propose*.001/std::max(1,evaluated);
        fprintf(stderr,"MTP mode=%s top1=%d/%d high=%d/%d margin=%.3f head_ms=%.3f rollback=%d\n",
            n2::live?"live":n2::continuous?"continuous":n2::trial_mtp?"probe":"gated",right,evaluated,correct,confident,gate,overhead,rollback);
        const double base=.001*single/std::max(1,singles),cost=.001*pair/std::max(1,pairs);
        fprintf(stderr,"VERIFY single=%d single_ms=%.3f pairs=%d pair_ms=%.3f hit=%d mm=%lu/%d\n",
            singles,base,pairs,cost,hits,shared,308*pairs);
        if(n2::continuous&&pairs&&pair>0){
            const int misses=complete-accepted;
            const double yes=.001*accepted_us/std::max(1,accepted);
            const double no=.001*rejected_us/std::max(1,misses);
            fprintf(stderr,"PAIRED net=%d tps=%.3f first_ms=%.3f next_ms=%.3f skip=%d saved_MB=%.2f\n",
                net,1.e6*net/pair,first*.001,(pair-first)*.001/std::max(1,pairs-1),skips,(skips+n2::joint_calls.load())*287.096832);
            fprintf(stderr,"OUTCOME hit_n=%d hit_ms=%.3f miss_n=%d miss_ms=%.3f eos_n=%d\n",
                accepted,yes,misses,no,pairs-complete);
            // Fit observed outcome costs, including any scheduling outliers. Solve
            // no + p*(yes-no) <= (1+p)*target rather than fixing mean cost.
            if(accepted&&misses&&complete==pairs&&(singles||n2::live)&&yes>0){
                fprintf(stderr,"BUDGET ");
                for(int i=n2::live?1:0;i<2;i++){
                    const double target=i?25.:base;
                    fprintf(stderr,"%s=",i?"goal40_pct":"break_pct");
                    if(target<=yes-no)fprintf(stderr,"%s ",no>=target?"unreachable":"unstable");
                    else fprintf(stderr,"%.1f ",100*(no-target)/(target-yes+no));
                }
                fprintf(stderr,"perfect_tps=%.2f by_outcome=1\n",2000/yes);
            }else fprintf(stderr,"BUDGET incomplete (need both outcomes without EOS)\n");
            return;
        }
        if(pairs&&singles&&cost>0&&base>0){
            fprintf(stderr,"BUDGET break_pct=%.1f goal40_pct=%.1f perfect_tps=%.2f\n",
                100*(cost/base-1),100*(cost/25-1),2000/cost);
        }
    }
};
}
