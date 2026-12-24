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
    float inputs[2][Q],paired[2][Q],separate[2][Q];
    for(auto &row:inputs)for(auto &x:row)x=rnd();
    q.nb[1]=d.nb[2]=4*Q;
    ggml_compute_params p={};
    p.nth=24;
    for(int n:{32,64,256,1024}){
        std::vector<F16> key(n*1024),val(n*1024),mask(2*(n+16));
        for(auto& x:key)x=rnd();
        for(auto& x:val)x=rnd();
        k.data=key.data();v.data=val.data();k.ne[1]=v.ne[1]=n;
        m.nb[1]=(n+16)*sizeof(F16);
        for(int used:{1,17,31,n-2,n-1,n/2}){
            for(int col=0;col<2;col++){
                q.data=inputs[col];d.data=separate[col];m.data=mask.data()+col*(n+16);
                for(int j=0;j<n;j++)((F16*)m.data)[j]=j<used+col?0:-INFINITY;
                for(p.ith=0;p.ith<24;p.ith++)nb_team_heads(&p,&d);
            }
            q.data=inputs;d.data=paired;m.data=mask.data();
            memset(paired,0xff,sizeof(paired));
            for(p.ith=0;p.ith<24;p.ith++){
                bool ok=nb_four_heads(&p,&d);
                assert(ok==(used%32!=0));
            }
            if(used%32)assert(!memcmp(paired,separate,sizeof(paired)));
        }
    }
    // Packed service path, including a pair that straddles a 32-key
    // boundary. Exercise the last group at full context, all groups at 96.
    for(auto type:{GGML_TYPE_Q4_0,GGML_TYPE_Q8_0})for(int n:{96,131072}){
        const int size=type==GGML_TYPE_Q4_0?18:34;
        k.type=v.type=type;
        k.nb[2]=v.nb[2]=4*size;
        k.nb[1]=v.nb[1]=8*4*size;
        std::vector<unsigned char> key(n*k.nb[1]),value(n*v.nb[1]);
        const int first=n==96?0:23;
        for(int j=0;j<n;j++)for(int b=(first/3)*4;b<32;b++){
            const int off=(32*j+b)*size;
            F16 scale16=0.002f;
            memcpy(key.data()+off,&scale16,2);memcpy(value.data()+off,&scale16,2);
            for(int i=2;i<size;i++){
                key[off+i]=(i*7+j*17+b*3)&255;
                value[off+i]=(i*19+j*23+b*5)&255;
            }
        }
        k.data=key.data();v.data=value.data();k.ne[1]=v.ne[1]=n;
        m.nb[1]=(n+16)*sizeof(F16);
        std::vector<F16> mask(2*(n+16));
        for(int col=0;col<2;col++){
            q.data=inputs[col];d.data=separate[col];m.data=mask.data()+col*(n+16);
            for(int j=n-32+col;j<n;j++)((F16*)m.data)[j]=-INFINITY;
            for(p.ith=first;p.ith<24;p.ith++)grouped_heads<2>(&p,&d,scale);
        }
        q.data=inputs;d.data=paired;m.data=mask.data();
        for(p.ith=first;p.ith<24;p.ith++)grouped_heads<4,true,true>(&p,&d,scale,n);
        for(int col=0;col<2;col++)for(int i=first*256;i<Q;i++){
            assert(std::isfinite(paired[col][i]));
            assert(paired[col][i]==separate[col][i]);
        }
    }
    puts("PASS Q4/Q8 grouped pairs vs individual positions up to 131072 keys");
    puts("PASS 2x2 attention, padded causal masks, separate paths at tile boundaries");
    puts("PASS GQA 16/24 vs 8 workers, 4 KV capacities x 3 masks x 6144 floats each");
}
