// Link against the unmodified ARM repack kernel from the pinned ggml.
#include "head_pair.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>
extern "C" void ggml_gemv_q4_0_4x8_q8_0(int,float*,size_t,const void*,const void*,int,int);
static uint32_t state=243;
static uint32_t draw(){
    state^=state<<13;state^=state>>17;state^=state<<5;
    return state;
}
static void fill(int8_t *p,int blocks,int rows){
    for(int k=0;k<blocks;k++){
        for(int j=0;j<rows;j++){
            __fp16 d=(int(draw()%1001)-500)/8192.f;
            memcpy(p,&d,2);
            p+=2;
        }
        for(int j=0;j<(rows==4?64:32);j++)*p++=int8_t(draw());
    }
}
int main(){
    int count=0;
    for(int rows:{4,8,40,6912,6920,6928}){
        std::vector<int8_t> w(rows*1728);
        fill(w.data(),rows/4*96,4);
        alignas(64) int8_t a[34*96],b[34*96];
        fill(a,96,1);fill(b,96,1);
        a[2]=-128;b[2]=127;
        std::vector<float> f(rows+1),s(rows+1),ref(rows);
        nbhead::Pair in;
        in.prepare(a,b);
        nbhead::both(rows,w.data(),in,f.data(),s.data());
        for(int j=0;j<2;j++){
            ggml_gemv_q4_0_4x8_q8_0(3072,ref.data(),rows,w.data(),j?b:a,1,rows);
            if(memcmp(ref.data(),j?s.data():f.data(),rows*sizeof(float)))return 1;
            count+=rows;
        }
        if(f[rows]!=0||s[rows]!=0)return 2;
    }
    printf("OK %d FP32 logits matched two upstream ARM DOT passes bitwise\n",count);
}
