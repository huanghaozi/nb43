// Included in the private, pinned CPU ops translation unit after its own
// ggml_rope_cache_init. Do not share mutable angle storage between workers.
#pragma once
#include "placement.h"
namespace nbangle {
struct Entry {
    bool valid=false;
    int64_t position;
    float params[7];
    alignas(64) float values[128];
};
inline float *get(int64_t pos,float freq,const float *factors,float corr[2],
                  int64_t n,float ext,float multiplier,float *scratch,
                  float sign,float step,int ith){
    if(!n2::run19||factors||n!=128){
        ggml_rope_cache_init(pos,freq,factors,corr,n,ext,multiplier,scratch,sign,step);
        return scratch;
    }
    static thread_local Entry recent[2]{};
    auto &slot=recent[uint64_t(pos)&1];
    const float args[]={freq,corr[0],corr[1],ext,multiplier,sign,step};
    if(!slot.valid||slot.position!=pos||memcmp(slot.params,args,sizeof(args))){
        ggml_rope_cache_init(pos,freq,nullptr,corr,n,ext,multiplier,slot.values,sign,step);
        memcpy(slot.params,args,sizeof(args));
        slot.position=pos;
        slot.valid=true;
        if(!ith)++n2::angle_build;
    }else if(!ith)++n2::angle_reuse;
    memcpy(scratch,slot.values,sizeof(slot.values));
    return scratch;
}
}
