// Included inside nbgroup. Specialized for the pinned one- and two-position,
// contiguous F16 cache graph. Check the complete region before any writes.
extern "C" void nb_team_heads(const Params*,Tensor*);
static bool cache_ok(Tensor *src,Tensor *view,Tensor *set,Tensor *read){
    if(!view||view->op!=GGML_OP_VIEW||view->data!=src->data||!vec(view,1024)||
       !active(set,GGML_OP_SET_ROWS)||set->src[0]!=view||!set->data||
       set->type!=GGML_TYPE_F16||set->ne[0]!=1024||set->ne[1]<1||
       ggml_nrows(set)!=set->ne[1]||!ggml_is_contiguous(set))return false;
    auto idx=set->src[1];
    return idx&&idx->data&&(idx->type==GGML_TYPE_I32||idx->type==GGML_TYPE_I64)&&
           ggml_nelements(idx)>=view->ne[1]&&ggml_is_contiguous(idx)&&read&&read->type==GGML_TYPE_F16&&
           read->data==set->data&&read->ne[0]==128&&read->ne[1]>=32&&
           read->ne[1]<=set->ne[1]&&read->ne[1]%32==0&&read->ne[2]==8&&read->ne[3]==1&&
           read->nb[0]==2&&read->nb[1]==set->nb[1]&&read->nb[2]==256;
}
static bool team_ok(Tensor **v,int left){
    const int cols=v[0]->ne[1];
    if(left<21||!active(v[18],GGML_OP_FLASH_ATTN_EXT)||(cols!=1&&!(cols==2&&n2::mtp))||
       !vec(v[19],6144)||v[19]->op!=GGML_OP_RESHAPE||v[19]->src[0]!=v[18]||
       v[19]->data!=v[18]->data||!matrix(v[20],v[19],6144,3072))return false;
    for(int i=12;i<=17;i++)if(!ggml_op_is_empty(v[i]->op))return false;
    Tensor *d=v[18],*q=d->src[0],*k=d->src[1],*val=d->src[2],*mask=d->src[3];
    if(!v[8]||!v[10])return false;
    if(cols==2&&(v[2]->src[1]->type!=GGML_TYPE_I32||ggml_nelements(v[2]->src[1])!=2||
                !ggml_is_contiguous(v[2]->src[1])))return false;
    if(!q||q->data!=v[2]->data||q->type!=GGML_TYPE_F32||q->ne[0]!=128||q->ne[1]!=cols||
       q->ne[2]!=48||q->ne[3]!=1||q->nb[0]!=4||q->nb[2]!=512||q->nb[1]!=48*512||
       d->type!=GGML_TYPE_F32||!ggml_is_contiguous(d)||d->ne[0]!=128||d->ne[1]!=48||
       d->ne[2]!=cols||ggml_nrows(d)!=48*cols||v[19]->ne[1]!=cols||
       v[2]->ne[2]!=cols||v[7]->ne[2]!=cols||v[8]->ne[1]!=cols||
       v[10]->ne[1]!=cols||d->src[4]||d->src[5]||d->src[6]||
       !cache_ok(v[7],v[8],v[9],k)||!cache_ok(v[3],v[10],v[11],val)||
       k->ne[1]!=val->ne[1]||!mask||!mask->data||mask->type!=GGML_TYPE_F16||
       mask->ne[0]<k->ne[1]||mask->nb[0]!=2||mask->ne[1]<cols||mask->ne[2]!=1||mask->ne[3]!=1||
       v[2]->ne[1]!=48||v[7]->ne[1]!=8||!apart(v[9],v[11]))return false;
    float par[3];memcpy(par,d->op_params,sizeof(par));
    if(par[1]||par[2])return false;
    for(auto src:{v[0],v[3],v[5],mask,v[2]->src[1],v[9]->src[1],v[11]->src[1]})
        if(!apart(d,src)||!apart(v[9],src)||!apart(v[11],src))return false;
    return apart(d,v[9])&&apart(d,v[11]);
}
// Both positions have the same per-head owner. Keep the original row
// kernel, changing only the activation, mask and position offsets.
static void rotate_columns(Params *p,Tensor *t){
    if(t->ne[2]==1){ggml_compute_forward_rope(p,t);return;}
    for(int i=0;i<2;i++){
        Tensor dst=*t,x=*t->src[0],pos=*t->src[1];
        dst.src[0]=&x;dst.src[1]=&pos;
        for(Tensor *a:{&dst,&x}){
            a->data=(char*)a->data+i*a->nb[2];
            a->ne[2]=1;a->nb[3]=a->nb[2];
        }
        pos.data=(char*)pos.data+i*pos.nb[0];pos.ne[0]=1;
        ggml_compute_forward_rope(p,&dst);
    }
}
extern "C" bool nb_four_heads(const Params*,Tensor*);
static void attend_columns(Params *p,Tensor *t){
    if(t->ne[2]==1){nb_team_heads(p,t);return;}
    if(n2::run19&&nb_four_heads(p,t)){
        if(!p->ith)n2::paired_kv++;
        return;
    }
    for(int i=0;i<2;i++){
        Tensor dst=*t,q=*t->src[0],mask=*t->src[3];
        dst.src[0]=&q;dst.src[3]=&mask;
        dst.data=(char*)dst.data+i*dst.nb[2];dst.ne[2]=1;
        q.data=(char*)q.data+i*q.nb[1];q.ne[1]=1;
        mask.data=(char*)mask.data+i*mask.nb[1];mask.ne[1]=1;
        nb_team_heads(p,&dst);
    }
}
static void write_head(Tensor *cache,int head){
    const auto *idx=cache->src[1];
    for(int i=0;i<cache->src[0]->ne[1];i++){
        int64_t pos=idx->type==GGML_TYPE_I64?((const int64_t*)idx->data)[i]:((const int32_t*)idx->data)[i];
        if(pos<0||pos>=cache->ne[1])std::abort();
        auto *dst=(char*)cache->data+pos*cache->nb[1]+256*head;
        ggml_get_type_traits_cpu(GGML_TYPE_F16)->from_float(
            (const float*)cache->src[0]->data+1024*i+128*head,dst,128);
    }
}
struct alignas(128) Signal {std::atomic<unsigned> seq{0};};
static Signal ready[24];
static void piece(Tensor *y,int row,int len,bool stream){
    const auto *w=(const t32::Panel*)y->src[0]->data+(row/8)*96;
    if(y->ne[1]==2){
        float *dst=(float*)y->data+row;
        if(n2::native_pair){
            if(n2::run18)strip::select<3072>(n2::fast_pair,len,w,strip_main,dst,dst+y->ne[0]);
            else tpair::packed<true>(3072,len,w,main_in,main_second,dst,dst+y->ne[0],main_zip);
            if(!row)n2::native_mm++;
        }else if(n2::continuous)tpair::packed(3072,len,w,main_in,main_second,dst,dst+y->ne[0],main_zip);
        else tpair::mm(3072,len,w,main_in,main_second,dst,dst+y->ne[0]);
        if(!row)n2::both++;
        return;
    }
    if(n2::native_pair){
        tpair::single(3072,len,w,main_in,(float*)y->data+row);
        if(!row)n2::native_mv++;
    }else if(stream)tstream::dot<3072>(len,w,main_in,(float*)y->data+row);
    else tfast::dot(3072,len,w,main_in,(float*)y->data+row);
    if(!row)n2::b1++;
}
static int kv_team(Params *p,Tensor **v,int left,bool stream,bool flow){
    const int slot=n2::rank(p->ith,p->nth),team=p->nth/8,group=slot/team;
    const int first=team*group,len=6144/p->nth;
    // The mask, IDs and input are immutable. Members 0/1 own the entire
    // K/V head respectively, sharing it only with their own local group.
    Params own=*p;
    own.ith=stream?shard::owner(slot):slot;
    const unsigned epoch=ready[slot].seq.load(std::memory_order_relaxed)+1;
    if(relay::run&&!slot){
        for(int j:{0,5,3})relay::run->save(v[j],main_in);
    }
    if(slot==first){
        piece(v[5],128*group,128,stream);
        alignas(128) static float key_workspace[8*256];
        Params kp=*p;kp.nth=8;kp.ith=group;kp.wdata=key_workspace;kp.wsize=sizeof(key_workspace);
        rotate_columns(&kp,v[7]);
        write_head(v[9],group);
    }else if(slot==first+1){
        piece(v[3],128*group,128,stream);
        write_head(v[11],group);
    }
    // On 24 workers, the middle Q fragment includes both neighbours'
    // boundary rows. Publish it before the two outer RoPE slices use it.
    // Each of those outer slices still owns exactly two complete heads.
    // Distribute 768 Q rows plus 128 K and 128 V as 344/344/336.
    // Each worker still rotates and attends exactly its own two heads.
    const bool assist=flow||n2::front;
    if(assist&&slot==first+2){
        // Help both K/V producers before processing our own two heads.
        // No peer consumes these boundary rows until the release below.
        piece(v[0],first*256+216,80,false);
        if(!first)n2::helper_q++;
    }
    if(stream){
        const auto q=shard::query(slot);
        piece(v[0],q.start,q.len,true);
    }
    ready[slot].seq.store(epoch,std::memory_order_release);
    if(assist){
        auto r=prefix::query(slot);
        piece(v[0],r.first,r.n,false);
    }else if(!stream){
        piece(v[0],slot*len,len,false);
        rotate_columns(&own,v[2]);
    }
    const int mode=nb_stage_now();
    const uint64_t before=(mode==NB_TEAM_TRACE||mode==NB_DUAL_TRACE)?nb_now():0;
    // Each outer worker needs only the middle fragment and its peer's KV
    // publication. No producer reaches a later epoch before the O barrier.
    for(int peer=first;peer<first+((stream||assist)?3:2);peer++)
        while(ready[peer].seq.load(std::memory_order_acquire)!=epoch)asm volatile("yield");
    if(before)(mode==NB_DUAL_TRACE?nb_alt:nb_workers)[p->ith].kv_wait+=nb_now()-before;
    if(stream||assist)rotate_columns(&own,v[2]);
    attend_columns(&own,v[18]);
    if(stream){
        const int start=own.ith*len;
        tstream::pack((const float*)v[19]->data+start,down_in,start,len);
        hint_ffn(p,v[20],true);
    }else if(flow){
        tstream::pack((const float*)v[19]->data+slot*len,down_in,slot*len,len);
        hint_ffn(p,v[20]);
    }else pack(v[19],down,{slot*len,len},down_in);
    ggml_barrier(p->threadpool);
    if(relay::run&&!slot)relay::run->save(v[20],down_in);
    const bool residual=left>21&&add_ok(v[20],v[21]);
    if(stream)stream_out<6144>(output_jobs,p,v[20],residual?v[21]:nullptr);
    else{
        const auto r=project(p,v[20],down);
        if(residual)add(p,v[21],r);
    }
    if(!p->ith){
        n2::qkv++;n2::grouped++;n2::prep1++;
    }
    return residual?21:20;
}
