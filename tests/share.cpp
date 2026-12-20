// Linux AArch64. Arguments: packed T32, the transient Q4 container from
// which it was made, and five byte offsets printed by offsets.py --t32.
#include "flat1.h"
#include "nb43_flat.h"
#include "t32.h"
#include "t32_fast.h"
#include "t32_pair.h"
#include "t32_stream.h"
#include "two.h"
#include "lookup.h"
#include <vector>
#include <cmath>
#include <cassert>
#include <cstdio>
using namespace std;
int main(int argc,char **argv){
    assert(argc==8);
    assert(nbguess::next(vector<int>{1,2,3,1,2})==3);
    assert(nbguess::next(vector<int>{1,2,3,1,2,4,1,2})<0);
    assert(nbguess::next(vector<int>{1,2,3,1})<0);
    t32::Reader reader(argv[1]);
    FILE *fp=fopen(argv[2],"rb"); assert(fp);
    const char *key[]={"attn_k","attn_q","attn_output","ffn_up","ffn_down"};
    int widths[]={3072,3072,6144,3072,10752}, seen=0;
    for(int op=0;op<5;op++){
        int n=widths[op],m=256,blocks=n/32,pitch=blocks*34,bs=m+16;
        vector<unsigned char> raw(m*blocks*18),q(2*pitch),expanded(8*blocks*18);
        assert(!fseek(fp,atol(argv[op+3]),SEEK_SET));
        assert(fread(raw.data(),1,raw.size(),fp)==raw.size());
        char name[64];snprintf(name,sizeof(name),"blk.0.%s.weight",key[op]);
        bool found=false;
        vector<t32::Panel> p(m/8*blocks);
        for(auto &e:reader.entries)if(!strcmp(e.name,name)){
            assert(e.n==unsigned(n)&&!fseek(reader.fp,long(e.offset),SEEK_SET));
            assert(fread(p.data(),sizeof(p[0]),p.size(),reader.fp)==p.size());
            found=true;
        }
        assert(found);
        for(int r=0;r<m;r+=8){
            t32::expand(n,p.data()+r/8*blocks,expanded.data());
            for(int j=0;j<blocks;j++)for(int a=0;a<8;a++){
                auto z=expanded.data()+((a/4)*blocks+j)*72;
                auto src=raw.data()+((r+a)*blocks+j)*18;
                assert(!memcmp(z+2*(a%4),src,2));
                for(int l=0;l<16;l++)assert(z[8+32*(l/8)+8*(a%4)+l%8]==(src[l+2]^0x88));
            }
        }
        vector<nbflat::Payload> w(nbflat::count(n,m));
        vector<nbflat::Scales> d(w.size());
        for(auto &t:w)for(auto &row:t.x)for(auto &x:row)x=rand()%256;
        for(auto &t:d)for(auto &x:t.d)x=0x2400+rand()%1024;
        for(int trial=0;trial<3;trial++){
            for(int j=0;j<2*blocks;j++){
                auto x=q.data()+34*j;
                __fp16 h=(j%2?-1:1)*((j*13)%128+1)/1024.f;
                memcpy(x,&h,2);
                for(int i=0;i<32;i++)x[2+i]=trial==0?rand()%256:(trial==1?127:128);
            }
            vector<float> a(2*bs,-1),b=a,c=a,e=a;
            t32::dot<2>(n,m,p.data(),q.data(),pitch,a.data(),bs);
            nbflat::pair4(n,m,w.data(),d.data(),q.data(),pitch,c.data(),bs);
            for(int i=0;i<2;i++){
                auto x=q.data()+i*pitch;
                t32::dot<1>(n,m,p.data(),x,pitch,b.data()+i*bs,bs);
                tfast::Input in;
                for(int block=0;block<blocks;block+=3)tfast::prepare(in,x,block*32,96);
                vector<float> actual(m),control(m);
                vector<tfast::Open> full(p.size());
                tfast::open_tile(p.data(),full.data(),int(p.size()));
                tfast::dot(n,m,p.data(),in,actual.data());
                tfast::dot(n,m,full.data(),in,control.data());
                assert(!memcmp(actual.data(),b.data()+i*bs,4*m));
                assert(!memcmp(control.data(),actual.data(),4*m));
                // Test the exact shapes used by the node-local tail queues.
                for(int r=0;r<m;r+=8){
                    auto src=p.data()+r/8*blocks;
                    if(n==3072)tstream::dot<3072>(8,src,in,control.data()+r);
                    if(n==6144)tstream::dot<6144>(8,src,in,control.data()+r);
                    if(n==10752)tstream::dot<10752>(8,src,in,control.data()+r);
                }
                assert(!memcmp(control.data(),actual.data(),4*m));
                if(n==10752){
                    // Compare an interrupted 96+240 panel accumulation to
                    // the bitwise scalar-checked uninterrupted one.
                    for(int r=0;r<m;r+=8){
                        auto src=p.data()+r/8*blocks;
                        tfast::tile<false>(0,96,src,in,control.data()+r);
                        tfast::tile<true>(96,blocks,src+96,in,control.data()+r);
                    }
                    assert(!memcmp(control.data(),actual.data(),4*m));
                }
                nb43_lane_neon(n,m,w.data(),d.data(),x,e.data()+i*bs);
                for(int r=0;r<m;r++){
                    float y=0;
                    for(int k=0;k<blocks;k++){
                        auto t=raw.data()+(r*blocks+k)*18;
                        auto v=(const int8_t*)x+34*k;
                        __fp16 dx,dw;
                        memcpy(&dx,v,2);memcpy(&dw,t,2);
                        int dot=0;
                        for(int j=0;j<16;j++)dot+=((t[2+j]&15)-8)*v[2+j]+((t[2+j]>>4)-8)*v[18+j];
                        y=fmaf(float(dot),float(dx)*float(dw),y);
                    }
                    assert(y==a[i*bs+r]&&y==b[i*bs+r]);
                    ++seen;
                }
            }
            tfast::Input first,second;
            tfast::prepare(first,q.data(),0,n);
            tfast::prepare(second,q.data()+pitch,0,n);
            vector<float> both(2*bs,-1);
            tpair::dot(n,m,p.data(),first,second,both.data(),both.data()+bs);
            assert(!memcmp(both.data(),a.data(),both.size()*sizeof(float)));
            fill(both.begin(),both.end(),-1);
            tpair::mm(n,m,p.data(),first,second,both.data(),both.data()+bs);
            assert(!memcmp(both.data(),a.data(),both.size()*sizeof(float)));
            assert(c==e&&a==b&&a[m]==-1&&c[m]==-1);
        }
    }
    fclose(fp);
    printf("PASS %d each: T32 relay-sdot/i8mm/stream/fast/open/one/two vs scalar, G256 paired vs single, prefill unpack and lookup\n",seen);
}
