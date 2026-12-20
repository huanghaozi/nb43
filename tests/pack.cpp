// Link against the actual ARM quantizer from the pinned ggml build.
#include "t32_stream.h"
#include <cassert>
#include <cmath>
extern "C" void quantize_row_q8_0(const float *,void *,int64_t);
int main(){
    alignas(128) float data[10752];
    alignas(128) unsigned char intermediate[336*34];
    for(int t=0;t<32;t++){
        tfast::Input old{},now{};
        for(int j=0;j<10752;j++){
            if(t==0)data[j]=0;
            else if(t==1)data[j]=j%32==0?127.f:float(j%32)-15.5f;
            else if(t==2)data[j]=j%2?0.00000001f:-0.00000001f;
            else data[j]=ldexpf((int(rand()%65535)-32767)*0.0001f,t-18);
        }
        quantize_row_q8_0(data,intermediate,10752);
        tfast::prepare(old,intermediate,0,10752);
        for(int k=0;k<10752;k+=384)tstream::pack(data+k,now,k,384);
        assert(!memcmp(old.x,now.x,sizeof(old.x)));
        assert(!memcmp(old.d,now.d,sizeof(old.d)));
    }
    puts("PASS 10752 Q8 blocks including zeros, half-way cases and FP16 scale underflow");
}
