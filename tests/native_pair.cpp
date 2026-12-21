// Compile for ARM64 with dot product, FP16 and I8MM. No model required.
#include "t32_pair.h"
#include <cassert>
#include <vector>
#include <thread>
#include <cstdio>
int main(){
    unsigned seed=74;
    auto rnd=[&](){return seed=seed*1664525u+1013904223u;};
    int tested=0;
    for(int n:{3072,6144,10752}){
        constexpr int rows=32;
        int k=n/32,pitch=34*k;
        std::vector<t32::Panel> a(rows/8*k);
        for(auto &p:a){
            for(auto &d:p.scale)d=uint16_t((rnd()&0x83ff)|0x2800);
            for(auto &g:p.x)for(auto &col:g)for(auto &b:col)b=rnd()>>24;
        }
        auto b=a;t32::zip_weights(b.data(),b.size());
        std::vector<unsigned char> x(2*pitch);
        for(auto &v:x)v=rnd()>>24;
        for(int j=0;j<k*2;j++){
            uint16_t scale=0x2500+(rnd()&255);
            memcpy(x.data()+j*34,&scale,2);
        }
        tfast::Input u,v;
        tfast::prepare(u,x.data(),0,n);
        tfast::prepare(v,x.data()+pitch,0,n);
        tpair::Zipped z;z.pack(u,v,0,n);
        float ref[2*rows],out[2*rows];
        tpair::packed(n,rows,a.data(),u,v,ref,ref+rows,z);
        if(n==3072){
            tpair::Zipped split;
            memset(&split,0xa5,sizeof(split));
            std::thread peer([&]{split.side(v,1);});
            split.side(u,0);
            peer.join();
            assert(!memcmp(split.x,z.x,96*64));
            for(int k=96;k<10752/32;k++)for(auto &g:split.x[k])
                for(int8_t val:g)assert(uint8_t(val)==0xa5);
            tpair::packed<true>(n,rows,b.data(),u,v,out,out+rows,split);
            assert(!memcmp(ref,out,sizeof(ref)));
        }
        tpair::packed<true>(n,rows,b.data(),u,v,out,out+rows,z);
        assert(!memcmp(ref,out,sizeof(ref)));
        tfast::dot(n,rows,a.data(),u,ref);
        tpair::single(n,rows,b.data(),u,out);
        assert(!memcmp(ref,out,rows*sizeof(float)));
        t32::dot<2>(n,rows,a.data(),x.data(),pitch,ref,rows);
        t32::dot<2>(n,rows,b.data(),x.data(),pitch,out,rows,true);
        assert(!memcmp(ref,out,sizeof(ref)));
        std::vector<uint8_t> f(8*k*18),g(f.size());
        for(int j=0;j<rows/8;j++){
            t32::expand(n,a.data()+j*k,f.data());
            t32::expand(n,b.data()+j*k,g.data(),true);
            assert(f==g);
        }
        tested+=rows*n;
    }
    printf("PASS %d weights. SDOT, I8MM, short fallback and prefill match.\n",tested);
}
