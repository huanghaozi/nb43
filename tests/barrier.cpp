// 24 real pthreads, independent publishers and delayed leaders.
#include "dual_barrier.h"
#include <cassert>
#include <cstdio>
#include <thread>
#include <sched.h>
int main(){
    nbdual::Barrier barrier;
    struct alignas(128) Cell {int value;};
    Cell cells[24]={};
    std::thread workers[24];
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    assert(!sched_getaffinity(0,sizeof(cpus),&cpus));
    const int rounds=CPU_COUNT(&cpus)>=24?512:8;
    for(int i=0;i<24;i++)workers[i]=std::thread([&,i](){
        for(int r=1;r<=rounds;r++){
            if((r*7)%24==i)std::this_thread::yield();
            cells[i].value=r*24+i;
            barrier.wait(i);
            for(int j=0;j<24;j++)assert(cells[j].value==r*24+j);
            barrier.wait(i);
        }
    });
    for(auto& w:workers)w.join();
    for(auto& n:barrier.nodes)assert(n.released.value==2u*rounds);
    printf("PASS dual barrier: 24 workers, %d rendezvous\n",rounds*2);
}
