#pragma once
#include <cstddef>
// Only use the current request. Look up a suffix of 2..12 committed tokens.
// Abstain on ambiguous ties. The main model checks every proposed ID.
namespace nbguess {
template<class T> int next(const T &history){
    const int n=int(history.size());
    int best=1,id=-1;
    for(int end=n-1;end>=2;--end){
        int len=0;
        while(len<12&&len<end&&history[end-len-1]==history[n-len-1])++len;
        if(len>best){best=len;id=history[end];}
        else if(len==best&&history[end]!=id)id=-1;
    }
    return id;
}
}
