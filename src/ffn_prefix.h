// Included in nbgroup. The graph barrier after this fused block separates
// generations. Before it, no thread may write any graph output until all
// workers have finished producing the gate and up activations.
static prefix::Phase phase;
static void gate_piece(Tensor *a,Tensor *b,prefix::Slice r){
    alignas(128) float gate[480],up[480],hidden[480];
    const int offset=r.first/8*96;
    tfast::dot(3072,r.n,(const t32::Panel*)a->src[0]->data+offset,main_in,gate);
    tfast::dot(3072,r.n,(const t32::Panel*)b->src[0]->data+offset,main_in,up);
    ggml_vec_swiglu_f32(r.n,hidden,gate,up);
    tstream::pack(hidden,down_in,r.first,r.n);
}
static void prefix_ffn(Params *p,Tensor *a,Tensor *b,Tensor *d,Tensor *res){
    const int slot=n2::rank(p->ith,24);
    const unsigned g=phase.start(slot);
    const int cut=n2::cut(10752);
    const auto r=n2::rows(slot,24,3072);
    if(slot<12){
        gate_piece(a,b,prefix::gate(slot,cut,true));
        phase.first.publish();
    }
    gate_piece(a,b,prefix::gate(slot,cut,false));
    hint_ffn(p,d);
    constexpr int blocks=10752/32,front=prefix::K/32;
    const auto *w=(const t32::Panel*)d->src[0]->data+r.start/8*blocks;
    alignas(128) float part[136];
    const bool timed=nb_stage_now()==NB_DUAL_TRACE;
    const uint64_t begin=timed?nb_now():0;
    phase.all[slot/12].publish();
    phase.first.wait(g);
    const uint64_t first=timed?nb_now():0;
    // For early finishers, do only the prefix of as many 8-row tiles as
    // necessary. If all inputs are ready, take the straight-through kernel.
    int row=0;
    for(;row<r.len&&!phase.ready(g);row+=8)
        tfast::tile<false>(0,front,w+row/8*blocks,down_in,part+row);
    const uint64_t last=timed?nb_now():0;
    phase.wait(g);
    if(timed){
        const uint64_t end=nb_now();
        const uint64_t idle=(first-begin)+(end-last);
        nb_prefix_time(begin+idle,idle);
        auto &stats=nb_alt[p->ith];
        stats.issued+=row;
        stats.possible+=r.len;
        stats.paused+=end-last;
    }
    auto *out=(float*)d->data+r.start;
    for(int i=0;i<row;i+=8)
        tfast::tile<true>(front,blocks,w+i/8*blocks+front,down_in,part+i);
    if(row)memcpy(out,part,sizeof(float)*row);
    if(row<r.len)tfast::dot(10752,r.len-row,w+row/8*blocks,down_in,out+row);
    if(res)add(p,res,r);
    if(!slot){n2::prefix_ffn++;n2::priv_ffn++;n2::b1+=3;}
}
