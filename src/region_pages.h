// Page policy for the one-shot decoder. Never migrate pages or change a
// system setting. A hint cannot extend into another shard or unused slack.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cerrno>
#include <cstdio>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace nbpages {
struct Span { uintptr_t lo,hi; };
inline Span interior(uintptr_t base,size_t bytes,size_t granule){
    if(!granule||(granule&(granule-1))||bytes<granule||bytes>UINTPTR_MAX-base)
        return {};
    const uintptr_t mask=granule-1;
    uintptr_t lo=(base+mask)&~mask,hi=(base+bytes)&~mask;
    return hi>lo?Span{lo,hi}:Span{};
}
struct Plan {
    size_t granule=0,requested=0,hinted=0;
    int policy=0,policy_error=0,hint_error=0;
    void setup(bool local,bool large){
        // Preserve any explicit task policy inherited from the launcher.
        // Only the child and its subsequently created workers are affected.
        if(local){
#if defined(SYS_get_mempolicy) && defined(SYS_set_mempolicy)
            int mode=-1;
            if(syscall(SYS_get_mempolicy,&mode,nullptr,0UL,nullptr,0UL))
                policy_error=errno;
            else if(mode!=0)policy=-1;
            else if(!syscall(SYS_set_mempolicy,4 /* MPOL_LOCAL */,nullptr,0UL))policy=1;
            else policy_error=errno;
#else
            policy_error=ENOSYS;
#endif
        }
        if(!large)return;
        FILE *f=fopen("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size","r");
        if(!f)return;
        unsigned long bytes=0;
        if(fscanf(f,"%lu",&bytes)==1&&bytes>=65536&&bytes<=(32UL<<20)&&
           bytes>(unsigned long)sysconf(_SC_PAGESIZE)&&!(bytes&(bytes-1)))granule=bytes;
        fclose(f);
    }
    void advise(uintptr_t lo,uintptr_t hi){
        if(!granule||hi<=lo)return;
        Span s=interior(lo,hi-lo,granule);
        if(!s.lo)return;
        requested+=s.hi-s.lo;
        if(!madvise((void*)s.lo,s.hi-s.lo,MADV_HUGEPAGE))hinted+=s.hi-s.lo;
        else hint_error=errno;
    }
};
}
