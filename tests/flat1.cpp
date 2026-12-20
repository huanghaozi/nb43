// Give the target GGUF and five offsets from tests/offsets.py. No inference.
#include "flat1.h"
#include "nb43_flat.h"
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
        vector<float> a(m),b(m);
        for(int trial=0;trial<3;trial++){
            for(int j=0;j<n/32;j++){
                auto *v=x.data()+34*j;
                __fp16 d=(j%2?-1:1)*((j*187+17)%151+1)/1024.f;
                memcpy(v,&d,2);
                for(int z=0;z<32;z++)v[z+2]=trial==0?rand()%256:(trial==1?127:128);
            }
            nb43_neon(n,m,w,s,x.data(),a.data());
            nb43_s128(n,m,w,s,x.data(),b.data());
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
                if(y!=a[row]||y!=b[row]){
                    fprintf(stderr,"op=%d row=%d expected=%g neon=%g sve=%g\n",op,row,y,a[row],b[row]);
                    return 2;
                }
                tests++;
            }
        }
    }
    fclose(fp);
    printf("%d values per backend match scalar Q4_0 x Q8_0\n",tests);
}
