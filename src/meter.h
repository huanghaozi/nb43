// Included by the private ggml-cpu translation unit and the single-shot driver.
#pragma once
#include <stdint.h>
#include <time.h>
enum nb_part { NB_UP,NB_DOWN,NB_QO,NB_KV,NB_HEAD,NB_ATTN,NB_OTHER,NB_PARTS };
enum nb_stage { NB_OFF, NB_TRACE, NB_JOIN, NB_TUNE, NB_TEAM_TRACE, NB_DUAL, NB_DUAL_TRACE };
struct nb_times { uint64_t total,outer,inner,calls,tail,mid; };
struct __attribute__((aligned(128))) nb_worker { struct nb_times part[NB_PARTS]; uint64_t kv_wait,issued,possible,paused; };
#ifdef __cplusplus
extern "C" {
#endif
extern struct nb_worker nb_workers[24],nb_alt[24];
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
