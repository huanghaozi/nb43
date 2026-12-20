// One- or two-position single-sequence decode on one fixed pool. A return of zero leaves
// every tensor untouched and lets ggml execute the original graph.
#pragma once
#include "vec.h"
#include "ops.h"
#include "t32_fast.h"
namespace nbgroup {
using Tensor=ggml_tensor;
using Params=ggml_compute_params;
static bool active(Tensor *t,ggml_op op){
    return t && t->op==op && (t->flags&GGML_TENSOR_FLAG_COMPUTE);
}
static bool vec(Tensor *x,int n){
    return x && x->data && x->type==GGML_TYPE_F32 && x->ne[0]==n &&
           ggml_nrows(x)==x->ne[1] && (x->ne[1]==1||(n2::reuse&&x->ne[1]==2)) &&
           ggml_is_contiguous(x);
}
static bool matrix(Tensor *y,Tensor *x,int n,int m){
    if(!active(y,GGML_OP_MUL_MAT)||y->src[1]!=x||!vec(y,m)||y->ne[1]!=x->ne[1])return false;
    auto w=y->src[0];
    return w && w->data && w->type==GGML_TYPE_Q4_0 && w->ne[0]==n && w->ne[1]==m &&
           ggml_nrows(w)==m && nbflat::contains(w->data);
}
static bool apart(Tensor *a,Tensor *b){
    auto x=(uintptr_t)a->data,y=(uintptr_t)b->data;
    return x<y ? y-x>=ggml_nbytes(a) : x-y>=ggml_nbytes(b);
}
static bool add_ok(Tensor *y,Tensor *z){
    return active(z,GGML_OP_ADD)&&z->src[0]==y&&vec(z,3072)&&z->data==y->data&&
           vec(z->src[1],3072)&&z->ne[1]==y->ne[1]&&z->src[1]->ne[1]==y->ne[1]&&apart(y,z->src[1]);
}
static void add(Params *p,Tensor *z,n2::Rows r){
    for(int i=0;i<z->ne[1];i++){
        int off=r.start+i*3072;
        auto dst=(float*)z->data+off;
        ggml_vec_add_f32(r.len,dst,dst,(const float*)z->src[1]->data+off);
    }
    if(!p->ith)n2::residual.fetch_add(1,std::memory_order_relaxed);
}
// One graph executor, two lifetimes. A worker can start packing DOWN
// before other workers finish reading the gate activation.
static tfast::Input main_in,down_in;
alignas(128) static unsigned char down[2*10752/32*34];
static void pack(Tensor *x,void *q,n2::Rows r,tfast::Input& input){
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    if(n2::team){
        // Avoid all cores writing adjacent unaligned 34-byte intermediates.
        alignas(128) unsigned char tmp[34*24];
        if(r.len>768||r.len%32||r.start%32||x->ne[1]!=1)std::abort();
        quant((const float*)x->data+r.start,tmp,r.len);
        tfast::prepare(input,tmp,r.start,r.len,r.start/32);
        return;
    }
    for(int i=0;i<x->ne[1];i++){
        int off=r.start+i*x->ne[0];
        quant((const float*)x->data+off,(char*)q+(off/32)*34,r.len);
    }
    if(n2::fast3)tfast::prepare(input,q,r.start,r.len);
}
static void prepare(Params *p,Tensor *x){
    const int len=x->ne[0]/p->nth;
    const int slot=n2::team?n2::rank(p->ith,p->nth):p->ith;
    pack(x,p->wdata,{slot*len,len},main_in);
    if(!p->ith)n2::prep1.fetch_add(1,std::memory_order_relaxed);
    ggml_barrier(p->threadpool);
}
static n2::Rows project(Params *p,Tensor *y,const void *q){
    const int n=y->src[0]->ne[0],m=y->ne[0];
    auto r=n2::rows(n2::rank(p->ith,p->nth),p->nth,m);
    if(n2::fast3){
        const auto *w=(const t32::Panel*)y->src[0]->data+(r.start/8)*(n/32);
        tfast::dot(n,r.len,w,q==p->wdata?main_in:down_in,(float*)y->data+r.start);
        if(!r.start)n2::b1++;
    }else nbflat::dot(n,m,r.start,r.len,y->src[0]->data,(float*)y->data+r.start,m,q,y->ne[1],(n/32)*34);
    return r;
}
// Start a small prefix of the next local shard while producing its input.
// Only use this for large FFN projections. Leave the long stream to the CPU.
static inline void hint_ffn(Params *p,Tensor *y){
    if(!n2::team)return;
    const auto r=n2::rows(n2::rank(p->ith,p->nth),p->nth,y->ne[0]);
    const auto *w=(const char*)y->src[0]->data+t32::bytes(y->src[0]->ne[0],r.start);
    for(int j=0;j<2048;j+=64)__builtin_prefetch(w+j,0,2);
}
static int ffn(Params *p,Tensor **v,int left){
    if(left<4)return 0;
    Tensor *a=v[0],*b=v[1],*s=v[2],*d=v[3],*x=a->src[1];
    if(!vec(x,3072)||!matrix(a,x,3072,10752)||!matrix(b,x,3072,10752)||
       !active(s,GGML_OP_GLU)||ggml_get_glu_op(s)!=GGML_GLU_OP_SWIGLU||
       s->src[0]!=a||s->src[1]!=b||!vec(s,10752)||s->ne[1]!=x->ne[1]||!matrix(d,s,10752,3072)||
       !apart(a,b)||!apart(a,s)||!apart(b,s)||!apart(s,d))return 0;
    const bool residual=left>=5 && add_ok(d,v[4]);
    // Private to this single graph executor. The gate input remains live
    // until every worker has finished both reads. Never pack over it.
    hint_ffn(p,a);
    prepare(p,x);
    if(n2::fast3&&!n2::team&&!p->ith&&n2::gate_count<22){
        // Capture one real activation and non-owning pointers for a bounded
        // post-run check. No extra work on the weights in the timed path.
        if(!n2::gate_count)memcpy(n2::gate_q,p->wdata,sizeof(n2::gate_q));
        n2::gate[n2::gate_count++]=a->src[0]->data;
    }
    const auto r=project(p,a,p->wdata);
    project(p,b,p->wdata);
    hint_ffn(p,d);
    for(int i=0;i<x->ne[1];i++){
        int off=r.start+i*10752;
        ggml_vec_swiglu_f32(r.len,(float*)s->data+off,(float*)a->data+off,(float*)b->data+off);
    }
    pack(s,down,r,down_in);
    ggml_barrier(p->threadpool);
    const auto out=project(p,d,down);
    if(residual)add(p,v[4],out);
    if(!p->ith){
        n2::prep1.fetch_add(1,std::memory_order_relaxed);
        n2::full_ffn.fetch_add(1,std::memory_order_relaxed);
    }
    return residual?4:3;
}
static bool rope(Tensor *x,Tensor *view,Tensor *r){
    return ggml_op_is_empty(view->op)&&view->src[0]==x&&view->data==x->data&&
           active(r,GGML_OP_ROPE)&&r->src[0]==view&&r->data==x->data&&
           r->type==GGML_TYPE_F32&&r->ne[0]==128&&ggml_is_contiguous(r)&&
           ggml_nbytes(r)==ggml_nbytes(x)&&r->src[1]&&!r->src[2];
}
#include "kv_team.h"
static int attention(Params *p,Tensor **v,int left){
    if(left<8)return 0;
    Tensor *q=v[0],*val=v[3],*k=v[5],*x=q->src[1];
    if(!vec(x,3072)||!matrix(q,x,3072,6144)||!matrix(val,x,3072,1024)||
       !matrix(k,x,3072,1024)||!ggml_op_is_empty(v[4]->op)||
       !rope(q,v[1],v[2])||!rope(k,v[6],v[7])||v[2]->src[1]!=v[7]->src[1]||
       !apart(q,val)||!apart(q,k)||!apart(val,k))return 0;
    // The short fallback leaves both cache updates in the upstream graph.
    for(auto t:{q,val,k})if(!apart(t,x)||!apart(t,v[2]->src[1]))return 0;
    prepare(p,x);
    if(n2::team&&team_ok(v,left))return kv_team(p,v,left);
    project(p,q,p->wdata);
    project(p,val,p->wdata);
    project(p,k,p->wdata);
    ggml_barrier(p->threadpool);
    // The pinned RoPE kernel uses per-worker scratch with the same
    // 128-element head stride in both calls.
    ggml_compute_forward_rope(p,v[2]);
    ggml_compute_forward_rope(p,v[7]);
    if(!p->ith)n2::qkv.fetch_add(1,std::memory_order_relaxed);
    return 7;
}
static int output(Params *p,Tensor **v,int left){
    auto x=v[0]->src[1];
    if(left<2||!vec(x,6144)||!matrix(v[0],x,6144,3072)||!add_ok(v[0],v[1]))return 0;
    prepare(p,x);
    auto r=project(p,v[0],p->wdata);
    add(p,v[1],r);
    return 1;
}
}
extern "C" int nb_decode_group(ggml_compute_params *p,ggml_tensor **v,int left){
    if(!n2::tuned||p->nth!=n2::width||!p->wdata||p->wsize<192*34*(n2::reuse?2u:1u)||left<2)return 0;
    switch(v[0]->ne[0]){
        case 10752:return nbgroup::ffn(p,v,left);
        case 6144:return nbgroup::attention(p,v,left);
        case 3072:return nbgroup::output(p,v,left);
        default:return 0;
    }
}
