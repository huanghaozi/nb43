// Capture only two warm-up positions and the two loop boundaries. No
// provisional KV writes, extra model or alternative sampling in generation.
#pragma once
#include "t32_pair.h"
#include "placement.h"
#include "ggml.h"
#include <vector>
namespace relay {
constexpr int count=22*7,dim=3072,vocab=166144;
struct Layer {
    const t32::Panel *w=nullptr;
    int n=0,m=0,offset=0;
    tfast::Input in[2]; // S(t), F(t+1)
};
struct State {
    alignas(128) float mid[32][dim],last[dim],reference[vocab];
    ggml_tensor weight{};
    int ids[32]={},step=-1,seen=0,stored=0,rows=0,mid_count=0,end_count=0;
    bool bad=false;
    std::vector<Layer> layers;
    void begin(int index){
        step=index;seen=0;
    }
    // Exactly one caller, the first row owner. Inputs are published by
    // the ordinary prepare or pre-DOWN/O barrier and are read-only here.
    void save(ggml_tensor *op,const tfast::Input &x){
        if(step!=2&&step!=3)return;
        const int i=seen++;
        if(i>=2*count){bad=true;return;}
        if((i<count)!=(step==3))return;
        auto &dst=layers[i%count];
        auto w=(const t32::Panel*)op->src[0]->data;
        int n=op->src[0]->ne[0],m=op->ne[0];
        if(step==2){
            dst.w=w;dst.n=n;dst.m=m;dst.offset=rows;rows+=m;
        }else if(dst.w!=w||dst.n!=n||dst.m!=m){bad=true;return;}
        auto &in=dst.in[step-2];
        memcpy(in.x,x.x,n);
        memcpy(in.d,x.d,n/32*sizeof(float));
        ++stored;
    }
};
inline State *run=nullptr;
}
