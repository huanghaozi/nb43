#pragma once
#include "meter.h"
#include "decode_group.h"
// The second matrix must consume the identical input. The two outputs
// remain distinct. No dependency may be crossed or activation reordered.
extern "C" int nb_join_ffn(ggml_compute_params *p,ggml_tensor *a,ggml_tensor *b){
    if(!n2::measure||p->nth!=16||a->op!=GGML_OP_MUL_MAT||b->op!=GGML_OP_MUL_MAT||
       !(b->flags&GGML_TENSOR_FLAG_COMPUTE)||a->src[1]!=b->src[1]||
       !p->wdata||p->wsize<96*34)return 0;
    auto x=a->src[1];
    if(!x||x->type!=GGML_TYPE_F32||x->ne[0]!=3072||ggml_nrows(x)!=1||!ggml_is_contiguous(x))return 0;
    auto good=[](ggml_tensor *y){
        auto w=y->src[0];
        return w && w->type==GGML_TYPE_Q4_0 && w->ne[0]==3072 && w->ne[1]==10752 &&
               ggml_nrows(w)==10752 && y->ne[0]==10752 && ggml_nrows(y)==1 &&
               y->type==GGML_TYPE_F32 && ggml_is_contiguous(y) && nbflat::contains(w->data);
    };
    if(!good(a)||!good(b))return 0;
    const auto left=(uintptr_t)a->data, right=(uintptr_t)b->data;
    if(left<right+10752*4 && right<left+10752*4)return 0;
    const int lo=(12*p->ith/16)*256,hi=(12*(p->ith+1)/16)*256;
    if(hi>lo){
        auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
        quant((const float*)x->data+lo,(char*)p->wdata+(lo/32)*34,hi-lo);
    }
    ggml_barrier(p->threadpool);
    constexpr int len=10752/16;
    const int start=n2::rank(p->ith,16)*len;
    for(auto y:{a,b}){
        nbflat::dot(3072,10752,start,len,y->src[0]->data,(float*)y->data+start,
                    10752,p->wdata,1,96*34);
    }
    if(!p->ith){
        n2::joins.fetch_add(1,std::memory_order_relaxed);
        n2::prep1.fetch_add(1,std::memory_order_relaxed);
    }
    return 1;
}
