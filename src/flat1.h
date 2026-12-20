// Flat8 G256 direct GEMV. Linux AArch64, only for an existing Flat8 buffer.
// Input q is a row of Q8_0 blocks (binary16 delta, 32 signed bytes).
#pragma once
#include <sys/auxv.h>
#include <asm/hwcap.h>
#include <stdlib.h>
#include <string.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef void (*nb43_gemv)(int,int,const void *,const void *,const void *,float *);
void nb43_neon(int width,int rows,const void *weights,const void *scales,const void *q,float *out);
void nb43_s128(int width,int rows,const void *weights,const void *scales,const void *q,float *out);
void nb43_lane_neon(int,int,const void*,const void*,const void*,float*);
void nb43_lane_s128(int,int,const void*,const void*,const void*,float*);
unsigned nb43_vl(void);
#ifdef __cplusplus
}
#endif

// Query actual VL for each worker, including after per-thread changes. Do not
// query SVE registers on a host lacking SVE. No dynamic calibration at startup.
static inline nb43_gemv nb43_select(const char *mode,unsigned long hw,unsigned long hw2){
    if (!mode) return NULL;
    int automatic = !strcmp(mode,"auto");
    if ((automatic||!strcmp(mode,"s128")) && (hw&HWCAP_SVE) &&
        (hw2&HWCAP2_SVE2) && nb43_vl()==16) return nb43_s128;
    if ((automatic||!strcmp(mode,"neon")) && (hw&HWCAP_ASIMDDP)) return nb43_neon;
    return NULL;
}

#ifdef __cplusplus
static inline nb43_gemv nb43_current(){
    static const char *const mode=getenv("NB_N2_B1");
    static const auto hw=getauxval(AT_HWCAP),hw2=getauxval(AT_HWCAP2);
    return nb43_select(mode,hw,hw2);
}
#endif
