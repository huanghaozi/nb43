// Give the target GGUF and five offsets from tests/offsets.py. No inference.
#include "flat1.h"
#include "flat_core.h"
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cassert>
#include <cstring>
using namespace std;
int main(int argc,char **argv){
    if(argc!=7)return 1;
    FILE *fp=fopen(argv[1],"rb");
    assert(fp&&nb43_vl()==16);
    int widths[]={3072,3072,6144,3072,10752};
    int tests=0;
    for(int op=0;op<5;op++){
        int n=widths[op],m=1024;
        vector<unsigned char> src(m*n/32*18),packed(src.size()),x(n/32*34);
        assert(fseek(fp,atol(argv[op+2]),SEEK_SET)==0);
        assert(fread(src.data(),1,src.size(),fp)==src.size());
        assert(nbflat::pack(n,m,src.data(),packed.data(),packed.size()));
        auto *w=(nbflat::Payload*)packed.data();
        auto *s=(nbflat::Scales*)(w+nbflat::count(n,m));
        vector<unsigned char> lane(src.size());
        assert(nbflat::pack(n,m,src.data(),lane.data(),lane.size(),true));
        auto *wl=(nbflat::Payload*)lane.data();
        auto *sl=(nbflat::Scales*)(wl+nbflat::count(n,m));
        vector<unsigned char> u(8*(n/32)*18),v(u.size());
        for(int i=0;i<m/8;i++){
            int j=i*(n/256);
            nbflat::expand(n,w+j,s+j,u.data());
            nbflat::expand(n,wl+j,sl+j,v.data(),true);
            assert(u==v);
        }
        nb8::Panel<256> q8;
        for(int i=0;i<8;i++)q8.d[i]=(i+1)*.003f;
        for(auto& z:q8.data)for(auto& r:z)for(auto& t:r)t=(int8_t)(rand()%256);
        float old8[64]={},new8[64]={};
        for(int j=0;j<n/256;j++){
            nbflat::block(q8,w[j],s[j],old8,8,!j);
            nbflat::block<true>(q8,wl[j],sl[j],new8,8,!j);
            assert(!memcmp(old8,new8,sizeof(old8)));
        }
        vector<float> a(m),b(m),c(m),d(m);
        for(int trial=0;trial<3;trial++){
            for(int j=0;j<n/32;j++){
                auto *v=x.data()+34*j;
                __fp16 d=(j%2?-1:1)*((j*187+17)%151+1)/1024.f;
                memcpy(v,&d,2);
                for(int z=0;z<32;z++)v[z+2]=trial==0?rand()%256:(trial==1?127:128);
            }
            nb43_neon(n,m,w,s,x.data(),a.data());
            nb43_s128(n,m,w,s,x.data(),b.data());
            nb43_lane_neon(n,m,wl,sl,x.data(),c.data());
            nb43_lane_s128(n,m,wl,sl,x.data(),d.data());
            for(int row=0;row<m;row++){
                float y=0;
                for(int j=0;j<n/32;j++){
                    auto *q=src.data()+(row*n/32+j)*18;
                    auto *v=(const int8_t*)x.data()+34*j;
                    __fp16 dx,dw;
                    memcpy(&dx,v,2);memcpy(&dw,q,2);
                    int dot=0;
                    for(int t=0;t<16;t++){
                        dot+=((q[2+t]&15)-8)*v[2+t];
                        dot+=((q[2+t]>>4)-8)*v[18+t];
                    }
                    y=fmaf(float(dot),float(dx)*float(dw),y);
                }
                if(y!=a[row]||y!=b[row]||y!=c[row]||y!=d[row]){
                    fprintf(stderr,"op=%d row=%d expected=%g neon=%g sve=%g lane_neon=%g lane_sve=%g\n",op,row,y,a[row],b[row],c[row],d[row]);
                    return 2;
                }
                tests++;
            }
        }
    }
    fclose(fp);
    printf("%d values per backend (4 kernels) match scalar Q4_0 x Q8_0; B8 and expanded layout agree\n",tests);
}
