// One- or two-position single-sequence decode on one fixed pool. A return of zero leaves
// every tensor untouched and lets ggml execute the original graph.
#pragma once
#include "vec.h"
#include "ops.h"
#include "t32_fast.h"
#include "dual_barrier.h"
#include "prefix.h"
#include "relay.h"
#include "mtp.h"
// With one row the pinned fused norm has only one writer, worker 0.
extern "C" void nb_relay_capture(ggml_tensor *v){
    if(n2::mtp&&v->op==GGML_OP_MUL_MAT)mtp::capture(v);
    auto r=relay::run;
    if(!r||r->step<0||r->step>=32)return;
    if(v->op==GGML_OP_MUL_MAT){
        if(v->src[0]->ne[0]==relay::dim&&v->src[0]->ne[1]==relay::vocab&&v->ne[1]==1)
            r->weight=*v->src[0];
    }else if(v->type==GGML_TYPE_F32&&ggml_is_contiguous(v)&&ggml_nelements(v)==relay::dim){
        if(!strncmp(v->name,"loop_norm",9)){
            memcpy(r->mid[r->step],v->data,sizeof(r->mid[0]));
            r->mid_count++;
        }else if(!strncmp(v->name,"result_norm",11)){
            if(!r->step)memcpy(r->last,v->data,sizeof(r->last));
            r->end_count++;
        }
    }
}
#include "norm32.h"
#include "residual_norm.h"
extern "C" int nb_live_enabled(void){return n2::live;}
extern "C" int nb_route_enabled(void){return n2::run20;}
extern "C" int nb_joint_enabled(void){return n2::joint;}
extern "C" int nb_prefix_enabled(void){return n2::flow;}
#include "shard_jobs.h"
#include "t32_stream.h"
#include "pair_strip.h"
extern "C" int nb_stream_enabled(void){return n2::stream;}
static nbdual::Barrier node_sync;
extern "C" void nb_dual_wait(int ith){node_sync.wait(n2::rank(ith,24));}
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
static bool apart(Tensor *a,Tensor *b);
// Threads 0 and 23 occupy neighbouring slots of one NUMA node.
static thread_local const Tensor *normalized;
static thread_local const Tensor *residual_next,*distributed;
static resnorm::Sums partials;
static int norm_row(int ith){
    return n2::front?(ith==0?0:ith==23?1:2):ith;
}
extern "C" int nb_norm(const Params *p,Tensor *rms,Tensor *mul){
    const bool recent=rms==residual_next;
    residual_next=normalized=distributed=nullptr;
    if((!n2::flow&&!n2::joint)||p->nth!=24)return 0;
    const int mode=nb_stage_now();
    if(n2::joint?mode!=NB_TUNE:(mode!=NB_DUAL&&mode!=NB_DUAL_TRACE))return 0;
    auto *x=rms->src[0],*w=mul->src[0]==rms?mul->src[1]:mul->src[0];
    if(!vec(x,3072)||!vec(w,3072)||!vec(mul,3072)||w->ne[1]!=1||
       (!n2::joint&&x->ne[1]!=1)||x->ne[1]!=mul->ne[1]||
       (!apart(mul,x)&&mul->data!=x->data)||!apart(mul,w))return 0;
    normalized=mul;
    if(n2::run19&&recent&&x->ne[1]==2&&apart(mul,x)){
        float eps;
        memcpy(&eps,rms->op_params,sizeof(eps));
        int slow=partials.normalize((float*)mul->data,(const float*)x->data,
            (const float*)w->data,n2::rank(p->ith,24),eps);
        distributed=mul;
        if(!p->ith){n2::reduced++;n2::fast_norm+=2;if(slow)n2::guard_norm+=slow;}
        return 1;
    }
    const int row=norm_row(p->ith);
    if(row<x->ne[1]){
        const int offset=3072*row;
        float eps;
        memcpy(&eps,rms->op_params,sizeof(eps));
        const bool slow=norm32::run((float*)mul->data+offset,(const float*)x->data+offset,(const float*)w->data,eps);
        n2::fast_norm++;
        if(slow)n2::guard_norm++;
    }
    return 1;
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
        if(n2::run19&&z->ne[1]==2)
            partials.worker[p->ith].sum[i]=resnorm::Sums::squares(dst,r.len);
    }
    if(!p->ith)n2::residual.fetch_add(1,std::memory_order_relaxed);
}
// One graph executor, two lifetimes. A worker can start packing DOWN
// before other workers finish reading the gate activation.
static tfast::Input main_in,down_in,main_second,down_second;
static tpair::Zipped main_zip,down_zip;
static strip::Input strip_main,strip_down;
static shard::Jobs gate_jobs,down_jobs,output_jobs;
alignas(128) static unsigned char down[2*10752/32*34];
static void pack(Tensor *x,void *q,n2::Rows r,tfast::Input& input){
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    if(n2::team){
        // Avoid all cores writing adjacent unaligned 34-byte intermediates.
        alignas(128) unsigned char tmp[34*24];
        if(r.len>768||r.len%32||r.start%32||x->ne[1]>(n2::mtp?2:1))std::abort();
        if(n2::run18&&x->ne[1]==2){
            const auto *src=(const float*)x->data+r.start;
            strip::pack(&input==&main_in?strip_main:strip_down,r.start,r.len,src,src+x->ne[0]);
            if(!r.start)++n2::packed_pair;
            return;
        }
        for(int i=0;i<x->ne[1];i++){
            auto &dst=i==0?input:(&input==&main_in?main_second:down_second);
            const auto *src=(const float*)x->data+r.start+i*x->ne[0];
            if(n2::joint)tstream::pack(src,dst,r.start,r.len);
            else{
                quant(src,tmp,r.len);
                tfast::prepare(dst,tmp,r.start,r.len,r.start/32);
            }
        }
        // Pack each pair once in disjoint Q8 blocks. The existing prepare
        // and down barriers publish these for every projection on that input.
        if(n2::continuous&&x->ne[1]==2){
            const bool main=&input==&main_in;
            (main?main_zip:down_zip).pack(input,main?main_second:down_second,r.start,r.len);
        }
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
        auto &x=q==p->wdata?main_in:down_in;
        auto *out=(float*)y->data+r.start;
        if(y->ne[1]==2){
            const bool main=q==p->wdata;
            auto &y2=main?main_second:down_second;
            if(n2::native_pair){
                if(n2::run18)strip::run(n,r.len,w,main?strip_main:strip_down,out,out+m,n2::fast_pair);
                else tpair::packed<true>(n,r.len,w,x,y2,out,out+m,main?main_zip:down_zip);
                if(!r.start)n2::native_mm++;
            }else if(n2::continuous)tpair::packed(n,r.len,w,x,y2,out,out+m,main?main_zip:down_zip);
            else tpair::mm(n,r.len,w,x,y2,out,out+m);
            if(!r.start)n2::both++;
        }else{
            if(n2::native_pair){
                tpair::single(n,r.len,w,x,out);
                if(!r.start)n2::native_mv++;
            }else tfast::dot(n,r.len,w,x,out);
            if(!r.start)n2::b1++;
        }
    }else nbflat::dot(n,m,r.start,r.len,y->src[0]->data,(float*)y->data+r.start,m,q,y->ne[1],(n/32)*34);
    return r;
}
// Start a small prefix of the next local shard while producing its input.
// Only use this for large FFN projections. Leave the long stream to the CPU.
static inline void hint_ffn(Params *p,Tensor *y,bool tail=false){
    if(!n2::team)return;
    const int slot=n2::rank(p->ith,p->nth);
    auto r=n2::rows(slot,p->nth,y->ne[0]);
    if(n2::flow&&y->ne[0]==10752&&slot<12&&
       (nb_stage_now()==NB_DUAL||nb_stage_now()==NB_DUAL_TRACE))r.start=prefix::gate(slot,n2::cut(10752),true).first;
    if(tail)r.start-=3*(y->ne[0]==10752?32:8)*(slot%12);
    const auto *w=(const char*)y->src[0]->data+t32::bytes(y->src[0]->ne[0],r.start);
    for(int j=0;j<2048;j+=64)__builtin_prefetch(w+j,0,2);
}
// The pinned single-row RMS+MUL writes the full row on worker 0.
// Other workers can start pulling their local shard while it is produced.
// The graph's existing RMS barrier publishes both the FP32 and Q8 rows.
extern "C" int nb_early_pack(Params *p,Tensor *x,Tensor *next){
    if(n2::front){
        // A pair gets its own 24-way pack. Two writers no longer update
        // the same 96 cache lines or own a full column of Q8 conversions.
        if(n2::run18&&x->ne[1]==2&&distributed!=x)return 0;
        if(normalized!=x||p->nth!=24||!vec(x,3072)||
           (next->ne[0]!=10752&&next->ne[0]!=6144)||!matrix(next,x,3072,next->ne[0]))return 0;
        if(n2::run19&&distributed==x){
            const int slot=n2::rank(p->ith,24);
            pack(x,p->wdata,{128*slot,128},main_in);
            if(!p->ith){n2::norm_pack++;n2::early++;n2::prep1++;}
            hint_ffn(p,next);
            return 1;
        }
        const int row=norm_row(p->ith);
        if(row<x->ne[1]){
            auto &in=row?main_second:main_in;
            tstream::pack((const float*)x->data+3072*row,in,0,3072);
            if(x->ne[1]==2)main_zip.side(in,row);
        }
        if(!p->ith){n2::early++;n2::prep1++;}
        hint_ffn(p,next);
        return 1;
    }
    if(!n2::dual_opt||p->nth!=24||!vec(x,3072)||x->ne[1]!=1||
       (next->ne[0]!=10752&&next->ne[0]!=6144)||!matrix(next,x,3072,next->ne[0]))return 0;
    if(p->ith==0){
        if(n2::stream||n2::flow)tstream::pack((const float*)x->data,main_in,0,3072);
        else{
            alignas(128) unsigned char tmp[96*34];
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float((const float*)x->data,tmp,3072);
            tfast::prepare(main_in,tmp,0,3072);
        }
        n2::early++;n2::prep1++;
    }
    hint_ffn(p,next,n2::stream&&next->ne[0]==10752);
    return 1;
}
// Only called for three single-use, non-output tensors. The full-width
// hidden vectors don't need to be materialized in shared graph storage.
static void local_gate(Params *p,Tensor *gate,Tensor *up,Tensor *d){
    const auto r=n2::rows(n2::rank(p->ith,24),24,10752);
    alignas(128) float a[480],b[480],s[480];
    alignas(128) unsigned char tmp[15*34];
    if(r.len>480||r.len%32||r.start%32)std::abort();
    const int offset=r.start/8*96;
    const auto *w=(const t32::Panel*)gate->src[0]->data+offset;
    const auto *u=(const t32::Panel*)up->src[0]->data+offset;
    tfast::dot(3072,r.len,w,main_in,a);
    tfast::dot(3072,r.len,u,main_in,b);
    hint_ffn(p,d);
    ggml_vec_swiglu_f32(r.len,s,a,b);
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(s,tmp,r.len);
    tfast::prepare(down_in,tmp,r.start,r.len,r.start/32);
    if(!r.start){n2::b1+=2;n2::priv_ffn++;}
}
// Static prefix per worker, then 36 small jobs from this node only.
// The final Q8 buffer is published by the existing pre-DOWN barrier.
static void stream_gate(Params *p,Tensor *gate,Tensor *up,Tensor *d){
    const int slot=n2::rank(p->ith,24);
    alignas(128) float a[384],b[384],s[384];
    gate_jobs.run<32>(slot,10752,[&](int start,int len){
        const int offset=start/8*96;
        const auto *w=(const t32::Panel*)gate->src[0]->data+offset;
        const auto *u=(const t32::Panel*)up->src[0]->data+offset;
        tstream::dot<3072>(len,w,main_in,a);
        tstream::dot<3072>(len,u,main_in,b);
        ggml_vec_swiglu_f32(len,s,a,b);
        tstream::pack(s,down_in,start,len);
    });
    hint_ffn(p,d,true);
    if(!slot){n2::b1+=2;n2::priv_ffn++;}
}
// Only project groups with verified disjoint residual and output tensors.
template<int N>
static void stream_out(shard::Jobs& jobs,Params *p,Tensor *y,Tensor *residual){
    const int slot=n2::rank(p->ith,24);
    jobs.run<8>(slot,3072,[&](int start,int len){
        const auto *w=(const t32::Panel*)y->src[0]->data+start/8*(N/32);
        auto *out=(float*)y->data+start;
        tstream::dot<N>(len,w,down_in,out);
        if(residual)ggml_vec_add_f32(len,out,out,(const float*)residual->src[1]->data+start);
    });
    if(!slot){n2::b1++;if(residual)n2::residual++;}
}
// Only for single-use gate/up/SwiGLU. Both positions stay on the
// producer's stack until the complete 32-channel Q8 block is published.
static void private_pair(Params *p,Tensor *gate,Tensor *up,Tensor *d){
    auto r=n2::rows(n2::rank(p->ith,24),24,10752);
    if(r.len>480||r.start%32||r.len%32)std::abort();
    alignas(128) float a[2][480],b[2][480],s[2][480];
    auto g=(const t32::Panel*)gate->src[0]->data+r.start/8*96;
    auto u=(const t32::Panel*)up->src[0]->data+r.start/8*96;
    strip::select<3072>(n2::fast_pair,r.len,g,strip_main,a[0],a[1]);
    strip::select<3072>(n2::fast_pair,r.len,u,strip_main,b[0],b[1]);
    hint_ffn(p,d);
    for(int j=0;j<2;j++)ggml_vec_swiglu_f32(r.len,s[j],a[j],b[j]);
    strip::pack(strip_down,r.start,r.len,s[0],s[1]);
    if(!r.start){n2::both+=2;n2::native_mm+=2;++n2::pair_gate;++n2::packed_pair;}
}
#include "ffn_prefix.h"
static int ffn(Params *p,Tensor **v,int left,int flags){
    if(left<4)return 0;
    Tensor *a=v[0],*b=v[1],*s=v[2],*d=v[3],*x=a->src[1];
    if(!vec(x,3072)||!matrix(a,x,3072,10752)||!matrix(b,x,3072,10752)||
       !active(s,GGML_OP_GLU)||ggml_get_glu_op(s)!=GGML_GLU_OP_SWIGLU||
       s->src[0]!=a||s->src[1]!=b||!vec(s,10752)||s->ne[1]!=x->ne[1]||!matrix(d,s,10752,3072)||
       !apart(a,b)||!apart(a,s)||!apart(b,s)||!apart(s,d))return 0;
    const bool residual=left>=5 && add_ok(d,v[4]);
    // Private to this single graph executor. The gate input remains live
    // until every worker has finished both reads. Never pack over it.
    if(!(flags&1)){
        hint_ffn(p,a);
        prepare(p,x);
    }
    if(n2::fast3&&!n2::team&&!p->ith&&n2::gate_count<22){
        // Capture one real activation and non-owning pointers for a bounded
        // post-run check. No extra work on the weights in the timed path.
        if(!n2::gate_count)memcpy(n2::gate_q,p->wdata,sizeof(n2::gate_q));
        n2::gate[n2::gate_count++]=a->src[0]->data;
    }
    if((flags&10)==10){
        prefix_ffn(p,a,b,d,residual?v[4]:nullptr);
        if(!p->ith){n2::prep1++;n2::full_ffn++;}
        return residual?4:3;
    }
    if((flags&16)&&n2::run18&&x->ne[1]==2)private_pair(p,a,b,d);
    else if((flags&6)==6)stream_gate(p,a,b,d);
    else if(flags&2)local_gate(p,a,b,d);
    else{
        if(relay::run&&p->ith==1){
            relay::run->save(a,main_in);
            relay::run->save(b,main_in);
        }
        const auto r=project(p,a,p->wdata);
        project(p,b,p->wdata);
        hint_ffn(p,d);
        for(int i=0;i<x->ne[1];i++){
            int off=r.start+i*10752;
            ggml_vec_swiglu_f32(r.len,(float*)s->data+off,(float*)a->data+off,(float*)b->data+off);
        }
        pack(s,down,r,down_in);
    }
    ggml_barrier(p->threadpool);
    if(flags&4)stream_out<10752>(down_jobs,p,d,residual?v[4]:nullptr);
    else{
        if(relay::run&&p->ith==1)relay::run->save(d,down_in);
        const auto out=project(p,d,down);
        if(residual)add(p,v[4],out);
    }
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
static int attention(Params *p,Tensor **v,int left,int flags){
    if(left<8)return 0;
    Tensor *q=v[0],*val=v[3],*k=v[5],*x=q->src[1];
    if(!vec(x,3072)||!matrix(q,x,3072,6144)||!matrix(val,x,3072,1024)||
       !matrix(k,x,3072,1024)||!ggml_op_is_empty(v[4]->op)||
       !rope(q,v[1],v[2])||!rope(k,v[6],v[7])||v[2]->src[1]!=v[7]->src[1]||
       !apart(q,val)||!apart(q,k)||!apart(val,k))return 0;
    // The short fallback leaves both cache updates in the upstream graph.
    for(auto t:{q,val,k})if(!apart(t,x)||!apart(t,v[2]->src[1]))return 0;
    if(!(flags&1))prepare(p,x);
    if(n2::team&&team_ok(v,left))return kv_team(p,v,left,flags&4,flags&8);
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
extern "C" int nb_decode_group(ggml_compute_params *p,ggml_tensor **v,int left,int flags){
    if(!n2::tuned||p->nth!=n2::width||!p->wdata||p->wsize<192*34*(n2::reuse?2u:1u)||left<2)return 0;
    int used=0;
    switch(v[0]->ne[0]){
        case 10752:used=nbgroup::ffn(p,v,left,flags);break;
        case 6144:used=nbgroup::attention(p,v,left,flags);break;
        case 3072:used=nbgroup::output(p,v,left);break;
    }
    // Only a fused ADD with an immediately following dependent norm can
    // publish partials. Clear the marker at every graph entry as well.
    nbgroup::residual_next=nullptr;
    if(n2::run19&&used&&used+1<left&&v[used]->op==GGML_OP_ADD&&v[used]->ne[1]==2&&
       v[used+1]->op==GGML_OP_RMS_NORM&&v[used+1]->src[0]==v[used])
        nbgroup::residual_next=v[used+1];
    return used;
}
extern "C" void nb_clear_partial(void){
    nbgroup::residual_next=nullptr;
}
