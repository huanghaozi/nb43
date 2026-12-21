// Linux only. Uses a private scratch mapping, no model or NUMA hardware required.
#include <cassert>
#include <initializer_list>
#include <cstring>
#include <cstdio>
#define GGML_MAX_N_THREADS 512
#include "placement.h"

static bool no_huge(void *p){
    FILE *f=fopen("/proc/self/smaps","r");
    assert(f);
    unsigned long lo,hi;
    char buf[512];
    bool selected=false, result=false;
    while(fgets(buf,sizeof(buf),f)){
        if(sscanf(buf,"%lx-%lx",&lo,&hi)==2)
            selected=lo<=(uintptr_t)p && (uintptr_t)p<hi;
        if(selected&&!strncmp(buf,"VmFlags:",8)){
            result=strstr(buf," nh ")!=nullptr;
            break;
        }
    }
    fclose(f);
    return result;
}

int main(){
    constexpr size_t chunk=2UL<<20;
    assert(!nbpages::interior(UINTPTR_MAX-9,chunk,chunk).hi);
    assert(!nbpages::interior(1,chunk,0).hi);
    assert(!nbpages::interior(1,chunk,123).hi);
    for(size_t offset:{0UL,64UL,4096UL,chunk-64}){
        const uintptr_t begin=chunk+offset;
        for(size_t n:{1UL,chunk-1,chunk,chunk+1,7*chunk+128}){
            const auto r=nbpages::interior(begin,n,chunk);
            if(!r.hi)assert((begin+chunk-1)/chunk>=(begin+n)/chunk);
            else{
                assert(r.lo>=begin&&r.hi<=begin+n&&r.lo<r.hi);
                assert(!(r.lo%chunk||r.hi%chunk));
                assert(r.lo-begin<chunk&&begin+n-r.hi<chunk);
            }
        }
    }
    nbpages::Plan local;
    local.setup(false,false);
    assert(!local.granule&&!local.policy&&!local.policy_error);
    local.setup(true,true);
    assert(local.policy||local.policy_error);
    printf("task_local=%d errno=%d pmd=%zu\n",local.policy,local.policy_error,local.granule);
    if(local.policy==1){
        nbpages::Plan again;
        again.setup(true,false);
        assert(again.policy==-1);
    }
    const size_t page=sysconf(_SC_PAGESIZE),size=page*32;
    auto *p=(unsigned char*)mmap(nullptr,size,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);
    assert(p!=MAP_FAILED);
    const bool was_left=no_huge(p), was_right=no_huge(p+size-1);
    p[1]=9; p[size-1]=11; p[4*page]=13;
    n2::prepare_mapping(p+64,size-128);
    assert(!n2::advice_calls);
    n2::small_pages=true;
    n2::run18=true;
    n2::prepare_mapping(p+64,size-128);
    assert(n2::advice_calls==1 && n2::advice_ok==1);
    assert(n2::policy_calls==1 && (n2::policy_ok==1 || n2::policy_error));
    n2::no_policy=true;
    n2::prepare_mapping(p+64,size-128);
    assert(n2::policy_calls==1);
    printf("MPOL_LOCAL %u/%u errno %d\n",n2::policy_ok,n2::policy_calls,n2::policy_error);
    assert(no_huge(p+page) && no_huge(p+size-2*page));
    assert(no_huge(p)==was_left && no_huge(p+size-1)==was_right);
    // Use a smaller synthetic granule here to exercise an unaligned
    // shard boundary without actually asking for a large allocation.
    nbpages::Plan hint;
    hint.granule=4*page;
    uintptr_t start=(uintptr_t)p+page,end=(uintptr_t)p+size-page;
    uintptr_t split=(uintptr_t)p+15*page+55;
    hint.advise(start,split);hint.advise(split,end);
    assert(hint.requested&&hint.hinted==hint.requested);
    assert(no_huge((void*)split));
    assert(!no_huge((void*)nbpages::interior(start,split-start,hint.granule).lo));
    assert(!no_huge((void*)nbpages::interior(split,end-split,hint.granule).lo));
    assert(p[1]==9 && p[size-1]==11 && p[4*page]==13);
    for(int n:{2,4,8,16}){
        for(int i=0;i<n;i++)assert(n2::rank((i+1)%n,n)==i);
    }
    for(bool bias:{false,true}){
        n2::skew=bias;
        for(int m:{1024,3072,6144,10752,166144}){
            int next=0;
            for(int i=0;i<16;i++){
                const auto r=n2::rows(i,16,m);
                assert(r.start==next && r.len>=32 && r.len%8==0);
                if(i==8)assert(next==n2::cut(m));
                if(m==10752)assert(r.len%32==0);
                next+=r.len;
            }
            assert(next==m);
        }
        assert(n2::cut(10752)==(bias?4864:5376));
        assert(n2::cut(3072)==(bias?1408:1536));
        assert(n2::cut(6144)==(bias?2816:3072));
        assert(n2::cut(166144)==83072);
    }
    n2::team=true;
    for(int n:{16,24})for(bool bias:{false,true}){
        n2::width=n;n2::skew=bias;
        for(int m:{1024,3072,6144,10752,166144}){
            int next=0;
            for(int i=0;i<n;i++){
                const auto r=n2::rows(i,n,m);
                assert(r.start==next && r.len>=32 && r.len%8==0);
                if(i==n/2)assert(next==n2::cut(m));
                if(m==10752)assert(r.len%32==0&&r.len<=768);
                if(n==24&&m==166144)assert(r.len<=7168);
                if(m==6144)assert(r.len==6144/n&&r.start/768==i/(n/8));
                next+=r.len;
            }
            assert(next==m);
        }
    }
    n2::team=false;
    n2::skew=false;
    cpu_set_t saved;
    assert(!sched_getaffinity(0,sizeof(saved),&saved));
    n2::width=4;
    n2::cores[3]=sched_getcpu();
    n2::observe_slot(3,4);
    assert(!n2::pin_seen.load());
    n2::bind(n2::cores[3]);
    n2::pool_ready.store(true);
    n2::observe_slot(3,4);
    assert(n2::pin_seen.load()==8u && n2::pin_ok.load()==8u);
    assert(!sched_setaffinity(0,sizeof(saved),&saved));
    assert(munmap(p,size)==0);
    puts("PASS private base pages, edge protection, data and slot mapping");
}
