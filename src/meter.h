// Included by the private ggml-cpu translation unit and the single-shot driver.
#pragma once
#include <stdint.h>
#include <time.h>
#include <sys/resource.h>
// Written only by worker ith and published by the final graph barrier.
struct __attribute__((aligned(128))) nb_span {
    uint64_t start,stop,head_start,head_end,used;
    uint64_t ffn,attention,norm;
    int stages;
    long involuntary,minor,major,system_us;
    int valid;
};
enum nb_part { NB_UP,NB_DOWN,NB_QO,NB_KV,NB_HEAD,NB_ATTN,NB_OTHER,NB_PARTS };
enum nb_stage { NB_OFF, NB_TRACE, NB_JOIN, NB_TUNE, NB_TEAM_TRACE, NB_DUAL, NB_DUAL_TRACE };
struct nb_times { uint64_t total,outer,inner,calls,tail,mid; };
struct __attribute__((aligned(128))) nb_worker { struct nb_times part[NB_PARTS]; uint64_t kv_wait,issued,possible,paused; };
#ifdef __cplusplus
extern "C" {
#endif
extern struct nb_worker nb_workers[24],nb_alt[24];
extern struct nb_span nb_spans[24];
int nb_joint_enabled(void);
int nb_live_enabled(void);
int nb_route_enabled(void);
void nb_clear_partial(void);
void nb_dual_wait(int ith);
int nb_stage_now(void);
int nb_stream_enabled(void);
int nb_prefix_enabled(void);
void nb_prefix_time(uint64_t end,uint64_t wait);
struct ggml_compute_params;
struct ggml_tensor;
void nb_relay_capture(struct ggml_tensor *);
int nb_norm(const struct ggml_compute_params *,struct ggml_tensor *,struct ggml_tensor *);
int nb_decode_group(struct ggml_compute_params *,struct ggml_tensor **,int,int);
int nb_early_pack(struct ggml_compute_params *,struct ggml_tensor *,struct ggml_tensor *);
int nb_join_ffn(struct ggml_compute_params *,struct ggml_tensor *,struct ggml_tensor *);
#ifdef __cplusplus
}
#endif
static inline uint64_t nb_now(void){
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (uint64_t)t.tv_sec*1000000000u+t.tv_nsec;
}
#ifndef __cplusplus
static inline void nb_span_begin(struct nb_span *s){
    struct timespec t;
    struct rusage u;
    s->head_start=s->head_end=0;
    s->ffn=s->attention=s->norm=0;
    s->stages=0;
    s->valid=!getrusage(RUSAGE_THREAD,&u)&&!clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);
    if(s->valid){
        s->used=(uint64_t)t.tv_sec*1000000000u+t.tv_nsec;
        s->involuntary=u.ru_nivcsw;
        s->minor=u.ru_minflt;s->major=u.ru_majflt;
        s->system_us=u.ru_stime.tv_sec*1000000L+u.ru_stime.tv_usec;
    }
    s->start=nb_now();
}
static inline void nb_span_end(struct nb_span *s){
    struct timespec t;
    struct rusage u;
    s->stop=nb_now();
    s->valid=s->valid&&!clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t)&&!getrusage(RUSAGE_THREAD,&u);
    if(s->valid){
        s->used=(uint64_t)t.tv_sec*1000000000u+t.tv_nsec-s->used;
        s->involuntary=u.ru_nivcsw-s->involuntary;
        s->minor=u.ru_minflt-s->minor;s->major=u.ru_majflt-s->major;
        s->system_us=u.ru_stime.tv_sec*1000000L+u.ru_stime.tv_usec-s->system_us;
    }
}
static _Thread_local struct nb_times *nb_current;
static _Thread_local uint64_t nb_last_end, nb_last_wait;
static int nb_class(const struct ggml_tensor *node){
    if(node->op==GGML_OP_FLASH_ATTN_EXT)return NB_ATTN;
    if(node->op!=GGML_OP_MUL_MAT || !node->src[0])return NB_OTHER;
    const int64_t n=node->src[0]->ne[0],m=node->src[0]->ne[1];
    if(n==3072 && m==10752)return NB_UP;
    if(n==10752 && m==3072)return NB_DOWN;
    if((n==3072 && m==6144)||(n==6144 && m==3072))return NB_QO;
    if(n==3072 && m==1024)return NB_KV;
    if(n==3072 && m==166144)return NB_HEAD;
    return NB_OTHER;
}
#endif
