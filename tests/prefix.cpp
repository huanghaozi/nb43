// Check both NUMA cuts and reusable release/acquire events. 24 workers,
// one generation barrier per completed output as in single-token decode.
#include "prefix.h"
#include "dual_barrier.h"
#include <cassert>
#include <cstdio>
#include <thread>
#include <algorithm>
static prefix::Phase ph;
static nbdual::Barrier barrier;
static int x[10752/32];
int main(){
    int q[6144]={};
    for(int s=0;s<24;s++){
        auto a=prefix::query(s);
        int extra=s%3==2?80:128;
        assert(a.n+extra>=336&&a.n+extra<=344);
        for(int i=0;i<a.n;i++)++q[a.first+i];
        if(s%3==2)for(int i=0;i<80;i++)++q[(s-2)*256+216+i];
    }
    for(int n:q)assert(n==1);
    for(int c:{4992,5376}){
        int hits[10752]={};
        for(int s=0;s<24;s++)for(bool a:{false,true}){
            auto r=prefix::gate(s,c,a);
            assert(r.first%32==0&&r.n%32==0&&r.n<=480);
            for(int j=r.first;j<r.first+r.n;j++){
                assert((j<c)==(s<12));
                assert((j<prefix::K)==a);
                hits[j]++;
            }
        }
        for(int n:hits)assert(n==1);
    }
    std::thread pool[24];
    for(int s=0;s<24;s++)pool[s]=std::thread([s](){
        for(int i=1;i<=128;i++){
            int c=i%2?4992:5376;
            auto write=[i,c,s](bool front){
                const auto r=prefix::gate(s,c,front);
                for(int j=r.first/32;j<(r.first+r.n)/32;j++)x[j]=i;
            };
            const unsigned g=ph.start(s);
            if(s<12){
                write(true);
                ph.first.publish();
            }
            if(i%24==s)std::this_thread::yield();
            write(false);
            ph.all[s/12].publish();
            ph.first.wait(g);
            for(int j=0;j<prefix::K/32;j++)assert(x[j]==i);
            ph.wait(g);
            for(int j=prefix::K/32;j<10752/32;j++)assert(x[j]==i);
            barrier.wait(s);
        }
    });
    for(auto &t:pool)t.join();
    puts("PASS 24 workers, 128 epochs, both NUMA cuts, Q rows, prefix and full publication");
}
