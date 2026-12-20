// Compare the original six-query GQA computation with both KV team sizes.
// Build as a standalone test with function sections and link-time GC.
#include "../src/compact_ops.cpp"
#include <cassert>
int main(){
    constexpr int Q=48*128;
    auto rnd=[](){return (int(rand()%1024)-512)*0.0008f;};
    float input[Q],reference[Q],output[Q];
    for(float &x:input)x=rnd();
    ggml_tensor q={},k={},v={},m={},d={};
    q.data=input;q.nb[2]=128*4;q.type=GGML_TYPE_F32;
    d.src[0]=&q;d.src[1]=&k;d.src[2]=&v;d.src[3]=&m;d.nb[1]=128*4;
    k.type=v.type=GGML_TYPE_F16;
    k.nb[2]=v.nb[2]=256;k.nb[1]=v.nb[1]=256*8;
    float scale=1.f/sqrtf(128.f);
    memcpy(d.op_params,&scale,4);
    for(int n:{32,256,512,4096}){
        std::vector<F16> key(n*1024),val(n*1024),mask(n);
        for(auto& x:key)x=rnd();
        for(auto& x:val)x=rnd();
        k.data=key.data();v.data=val.data();m.data=mask.data();k.ne[1]=v.ne[1]=n;
        for(int used:{1,n-11,n}){
            for(int j=0;j<n;j++)mask[j]=j<used?0:-INFINITY;
            ggml_compute_params p={};
            p.nth=8;d.data=reference;
            for(p.ith=0;p.ith<8;p.ith++)grouped_heads<6>(&p,&d,scale);
            for(int nth:{16,24}){
                p.nth=nth;d.data=output;memset(output,0xff,sizeof(output));
                for(p.ith=0;p.ith<nth;p.ith++)nb_team_heads(&p,&d);
                assert(!memcmp(output,reference,sizeof(output)));
                for(float x:output)assert(std::isfinite(x));
            }
        }
    }
    puts("PASS GQA 16/24 vs 8 workers, 4 KV capacities x 3 masks x 6144 floats each");
}
