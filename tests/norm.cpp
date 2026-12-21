#include "residual_norm.h"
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
    resnorm::Sums partial{};
    alignas(128) float both[6144],ref[6144],strip[6144];
    int ambiguous=0;
    for(int t=0;t<128;t++){
        for(int i=0;i<6144;i++){
            both[i]=ldexpf(float(rand()%8192-4096),int(rand()%45)-34);
            if(t==0&&i<3072)both[i]=i%2?1.f:0x1p-12f;
        }
        for(int col=0;col<2;col++){
            int k=3072*col;
            norm32::run(ref+k,both+k,w,1.e-5f);
            int a=t%2?128:120;
            for(int j=0;j<24;j++){
                int n=j<12?a:256-a;
                partial.worker[j].sum[col]=resnorm::Sums::squares(both+k,n);
                k+=n;
            }
            assert(k==3072*(col+1));
        }
        for(int slot=0;slot<24;slot++)
            ambiguous+=partial.normalize(strip,both,w,slot,1.e-5f);
        assert(!memcmp(ref,strip,sizeof(ref)));
    }
    assert(ambiguous>=24);
    puts("PASS distributed reduction over paired residuals, skew, equal and fallback");
    printf("PASS 256 RMS rows with and without aliasing, including %d fallback rows\n",hit);
}
