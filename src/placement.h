// CPU-only runtime for a pinned llama.cpp without OpenMP.
// The pthread pool assigns selected CPUs to workers 1..n-1, then 0.
#pragma once
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <sched.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <atomic>
namespace n2 {
inline int cores[16], width, dual, nodes[2];
inline std::atomic<unsigned long> matrices{}, samples{}, local{}, b1{}, b8{};
inline int rank(int ith,int nth){return (ith+nth-1)%nth;}
inline bool configure(int n){
    if(n!=2&&n!=4&&n!=8&&n!=16)return false;
    cpu_set_t cp;
    if(sched_getaffinity(0,sizeof(cp),&cp))return false;
    for(int i=0;i<CPU_SETSIZE;i++)if(CPU_ISSET(i,&cp)){
        if(width>=n||i>=GGML_MAX_N_THREADS)return false;
        cores[width++]=i;
    }
    if(width!=n)return false;
    const char *value=getenv("NB_NODES");
    dual=value&&sscanf(value,"%d,%d",&nodes[0],&nodes[1])==2&&nodes[0]!=nodes[1];
    fprintf(stderr,"PLAN workers=%d split=%d first=%d mid=%d\n",width,dual,cores[0],cores[width/2]);
    return true;
}
inline void bind(int cpu){
    cpu_set_t m;
    CPU_ZERO(&m);
    CPU_SET(cpu,&m);
    if(sched_setaffinity(0,sizeof(m),&m))std::abort();
}
// Only for private, uninitialized destination bytes immediately overwritten by repack.
// A pre-existing resident page may not follow first touch. Never force migration.
inline void touch(void *buffer,size_t bytes){
    if(!dual||bytes<65536||!buffer)return;
    cpu_set_t saved;
    if(sched_getaffinity(0,sizeof(saved),&saved))std::abort();
    size_t page=(size_t)sysconf(_SC_PAGESIZE);
    uintptr_t base=(uintptr_t)buffer;
    for(int g=0;g<2;g++){
        bind(cores[g*(width/2)]);
        uintptr_t l=base+bytes*g/2,r=base+bytes*(g+1)/2;
        for(uintptr_t q=(l+page-1)&~(page-1);q<r;q+=page)
            *reinterpret_cast<volatile uint8_t*>(q)=0;
    }
    if(sched_setaffinity(0,sizeof(saved),&saved))std::abort();
    matrices++;
#if defined(SYS_move_pages)
    void *ptr[8];int status[8]={};
    for(int i=0;i<8;i++)ptr[i]=(void*)((base+bytes*(2*i+1)/16)&~(page-1));
    if(bytes>=page*16&&!syscall(SYS_move_pages,0,8,ptr,nullptr,status,0)){
        for(int i=0;i<8;i++)if(status[i]>=0){
            samples++; if(status[i]==nodes[i/4])local++;
        }
    }
#endif
}
inline void summary(){
    fprintf(stderr,"NUMA touched=%lu local=%lu sampled=%lu direct_b1=%lu flat_b8=%lu\n",
        matrices.load(),local.load(),samples.load(),b1.load(),b8.load());
}
}
