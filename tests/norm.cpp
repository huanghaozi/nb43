#include "norm32.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <cstdlib>
int main(){
    float y;
    assert(!norm32::unambiguous(1.+0x1p-24,y));
    assert(norm32::unambiguous(1.,y)&&y==1.f);
    alignas(128) float x[3072],w[3072],a[3072],b[3072];
    int hit=0;
    for(int t=0;t<256;t++){
        double sum=0;
        for(int i=0;i<3072;i++){
            x[i]=t==0?0.f:ldexpf(float(rand()%8192-4096),int(rand()%45)-34);
            if(t==1)x[i]=i%2?1.f:0x1p-12f;
            w[i]=float(rand()%4096-2048)*0.001f;
            sum+=double(x[i]*x[i]);
        }
        float scale=1.f/sqrtf(float(sum/3072.)+1.e-5f);
        for(int i=0;i<3072;i++)a[i]=x[i]*scale*w[i];
        hit+=norm32::run(b,x,w,1.e-5f);
        assert(!memcmp(a,b,sizeof(a)));
        norm32::run(x,x,w,1.e-5f);
        assert(!memcmp(a,x,sizeof(a)));
    }
    assert(hit>0);
    printf("PASS 256 RMS rows with and without aliasing, including %d fallback rows\n",hit);
}
