// Exercise the queues with 24 actual workers. Reuse counters across
// phases, including skewed worker arrival, on a non-NUMA host as well.
#define GGML_MAX_N_THREADS 512
#include <cstdlib>
#include <cassert>
#include <thread>
#include "shard_jobs.h"
#include "dual_barrier.h"
static nbdual::Barrier fence;
static shard::Jobs gate,down;
static std::atomic<int> a[10752/32],b[3072/8];
template<int Tile> void mark(int slot,shard::Jobs& jobs,std::atomic<int> *seen,int n){
    jobs.run<Tile>(slot,n,[&](int row,int len){
        assert(len>0&&row>=0&&row+len<=n&&row%Tile==0&&len%Tile==0);
        if(Tile==32)assert(len<=384);
        assert(slot<12 ? row+len<=n2::cut(n) : row>=n2::cut(n));
        for(int i=row;i<row+len;i+=Tile)seen[i/Tile]++;
    });
}
static void check(bool skew){
    n2::width=24;n2::team=true;n2::skew=skew;
    std::thread workers[24];
    for(int s=0;s<24;s++)workers[s]=std::thread([s](){
        for(int j=0;j<64;j++){
            if((7*j)%24==s)std::this_thread::yield();
            mark<32>(s,gate,a,10752);
            fence.wait(s);
            mark<8>(s,down,b,3072);
            fence.wait(s);
            for(unsigned i=s;i<10752/32;i+=24)assert(a[i].exchange(0)==1);
            for(unsigned i=s;i<3072/8;i+=24)assert(b[i].exchange(0)==1);
            fence.wait(s);
        }
    });
    for(auto& t:workers)t.join();
}
int main(){
    int cover[6144]={},owners[24]={};
    for(int s=0;s<24;s++){
        auto r=shard::query(s);
        assert(r.start%8==0&&r.start>=0&&r.len%8==0&&r.start+r.len<=6144);
        assert(r.start/768==s/3&&(r.start+r.len-1)/768==s/3);
        assert(r.len+(s%3==2?0:128)==(s%3==2?336:344));
        for(int j=r.start;j<r.start+r.len;j++)cover[j]++;
        assert(shard::owner(s)/3==s/3);
        owners[shard::owner(s)]++;
    }
    for(int n:cover)assert(n==1);
    for(int n:owners)assert(n==1);
    check(true);check(false);
    puts("PASS Q fragments, RoPE owners, 128 rounds of 24-worker FFN and O row assignments");
}
