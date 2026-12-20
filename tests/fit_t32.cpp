// Fit one signed Q3 scale for 32 contiguous BF16 weights. Source is
// always BF16, never previous low-bit values. Loss uses the A/B input moments.
#include <cstdint>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <immintrin.h>
using namespace std;
static constexpr int K=32;
static inline float rnd(float x){return min(3.f,max(-4.f,nearbyintf(x)));}
extern "C"
#ifdef _WIN32
__declspec(dllexport)
#endif
int encode(const uint16_t* bf,uint8_t* out,const float* moments,int rows,int cols,int nt){
    if(cols%K || rows<1 || cols<=0 || nt<1) return -1;
    #pragma omp parallel for num_threads(nt) schedule(static)
    for(int i=0;i<rows*cols/K;i++){
        alignas(64) float x[K],w[K];
        float lo=0,hi=0;
        #pragma omp simd reduction(min:lo) reduction(max:hi)
        for(int j=0;j<K;j++){
            uint32_t bits=uint32_t(bf[i*K+j])<<16;
            float a;memcpy(&a,&bits,4);
            x[j]=a;
            lo=min(lo,a);
            hi=max(hi,a);
        }
        float mx=max(-lo,hi);
        auto m=moments+(i*K)%cols;
        #pragma omp simd
        for(int j=0;j<K;j++) w[j]=(0.08f*mx*mx+x[j]*x[j])*m[j];
        float best=-1,scale=0;
        if(mx>0){
            float seed=(hi>-lo?-mx:mx)/4.f;
            for(int z=0;z<14;z++){
                float inv=1.f/(seed*(.56f+.050f*z));
                float num=0,den=0;
                #pragma omp simd reduction(+:num,den)
                for(int j=0;j<K;j++){
                    float q=rnd(x[j]*inv);
                    num+=w[j]*q*x[j];den+=w[j]*q*q;
                }
                float score=num*num/max(den,1e-25f);
                if(score>best){best=score;scale=num/max(den,1e-25f);}
            }
        }
        uint16_t bits=_cvtss_sh(scale,0);
        float d=_cvtsh_ss(bits);
        float inv=d!=0?1.f/d:0;
        auto ptr=out+i*(K/32)*18;
        for(int k=0;k<K;k+=32,ptr+=18){
            memcpy(ptr,&bits,2);
            #pragma omp simd
            for(int j=0;j<16;j++){
                int a=(int)rnd(x[k+j]*inv)+8;
                int b=(int)rnd(x[k+j+16]*inv)+8;
                ptr[2+j]=uint8_t(a|(b<<4));
            }
        }
    }
    return 0;
}
