"""Make an instrumentable private object from the pinned upstream C file."""
from pathlib import Path

source = Path("llama/ggml/src/ggml-cpu/ggml-cpu.c").read_text()
def replace(old, new):
    global source
    if source.count(old) != 1:
        raise RuntimeError("unsupported ggml-cpu anchor " + old[:72])
    source = source.replace(old, new)

# Time only internal synchronization here. The worker loop times the outer
# barrier itself. No extra synchronization, timer or output on unmeasured ops.
replace("void ggml_barrier(struct ggml_threadpool * tp) {",
        '''#include "meter.h"
static void nb_orig_barrier(struct ggml_threadpool * tp) {''')
at = source.index("\n}", source.index("static void nb_orig_barrier(")) + 2
source = source[:at] + """
static _Thread_local int nb_dual_ith = -1;
void nb_prefix_time(uint64_t split,uint64_t wait) {
    if (nb_current) {
        nb_last_end=split;
        nb_last_wait=wait;
        nb_current->inner+=wait;
    }
}
void ggml_barrier(struct ggml_threadpool * tp) {
    uint64_t t = nb_current ? nb_now() : 0;
    if (nb_dual_ith >= 0) nb_dual_wait(nb_dual_ith);
    else nb_orig_barrier(tp);
    if (nb_current) {
        nb_last_end=nb_now();
        nb_last_wait=nb_last_end-t;
        nb_current->inner += nb_last_wait;
    }
}
""" + source[at:]
loop = "    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort,"
replace(loop, """    const int nb_mode = (params.nth == 16 || params.nth == 24) ? nb_stage_now() : NB_OFF;
    const bool nb_dual = params.nth == 24 && (nb_mode == NB_DUAL || nb_mode == NB_DUAL_TRACE);
    const bool nb_stream = nb_dual && nb_stream_enabled();
    const bool nb_prefix = nb_dual && nb_prefix_enabled();
    nb_dual_ith = nb_dual && !nb_stream && !nb_prefix ? state->ith : -1;
    const bool nb_live = params.nth == 24 && nb_live_enabled();
    struct nb_span *nb_span = nb_mode == NB_TUNE && params.nth == 24 && nb_joint_enabled()
        ? &nb_spans[state->ith] : NULL;
    if (nb_span) { nb_clear_partial(); nb_span_begin(nb_span); }
    // Sample one lane from graph entry through each publishing barrier.
    // No worker timer on the critical path of individual dot products.
    const bool nb_route = nb_span && !state->ith && nb_route_enabled();
    int nb_packed_idx = -1;
""" + loop)
# Restore the pool's own final rendezvous, including no-op/abort paths.
finish = "    ggml_barrier(state->threadpool);"
idx = source.index("\n" + finish + "\n", source.index(loop))
source = source[:idx] + "\n    if (nb_span) nb_span_end(nb_span);\n    nb_dual_ith = -1;" + source[idx:]
replace("        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);",
        """        bool nb_head = nb_span && node->op == GGML_OP_MUL_MAT && node->ne[0] == 166144;
        if (nb_head) nb_span->head_start = nb_now();
        const int nb_part_id = nb_route ? nb_class(node) : NB_OTHER;
        const bool nb_read_stage = nb_route && (nb_part_id == NB_UP || nb_part_id == NB_QO ||
                node->op == GGML_OP_RMS_NORM);
        const uint64_t nb_mark = nb_read_stage ? nb_now() : 0;
        uint64_t begin = 0;
        if (nb_mode == NB_TRACE || nb_mode == NB_TEAM_TRACE || nb_mode == NB_DUAL_TRACE) {
            nb_current = &(nb_dual ? nb_alt : nb_workers)[state->ith].part[nb_class(node)];
            nb_last_end=0;
            begin = nb_now();
        }
        int n_fused = 0;
        if (nb_mode == NB_JOIN && !params.use_ref && node->op == GGML_OP_MUL_MAT &&
            node_n+1 < cgraph->n_nodes && !cplan->abort_callback) {
            n_fused = nb_join_ffn(&params,node,cgraph->nodes[node_n+1]);
        }
        if ((nb_mode == NB_TUNE || nb_mode == NB_TEAM_TRACE || nb_dual) && !params.use_ref && node->op == GGML_OP_MUL_MAT &&
            !cplan->abort_callback) {
            int flags = (nb_packed_idx == node_n ? 1 : 0) | (nb_stream ? 4 : 0) | (nb_prefix ? 8 : 0);
            if ((nb_dual || (nb_live && node->ne[1] == 2)) && node->ne[0] == 10752 && node_n+3 < cgraph->n_nodes &&
                ggml_node_has_n_uses(cgraph,node_n,1) && ggml_node_has_n_uses(cgraph,node_n+1,1) &&
                ggml_node_has_n_uses(cgraph,node_n+2,1)) flags |= nb_dual ? 2 : 16;
            n_fused = nb_decode_group(&params,cgraph->nodes+node_n,cgraph->n_nodes-node_n,flags);
        }
        if (!n_fused) n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
        if (!state->ith && (nb_mode == NB_TUNE || nb_mode == NB_TEAM_TRACE)) {
            if (n_fused == 1 && node->op == GGML_OP_RMS_NORM)
                nb_relay_capture(cgraph->nodes[node_n+1]);
            else if (node->op == GGML_OP_MUL_MAT && node->ne[0] == 166144)
                nb_relay_capture(node);
        }
        // Prefill may supply the first predictor state. No generation or sampling here.
        if (nb_live && nb_mode == NB_OFF && !state->ith &&
            node->op == GGML_OP_MUL_MAT && node->ne[0] == 166144)
            nb_relay_capture(node);
        // Complete the Q8 rows on their original writers before publication.
        if ((nb_dual || (nb_live && nb_mode == NB_TUNE)) && n_fused == 1 && node->op == GGML_OP_RMS_NORM &&
            !params.use_ref && !cplan->abort_callback && node_n+2 < cgraph->n_nodes &&
            nb_early_pack(&params,cgraph->nodes[node_n+1],cgraph->nodes[node_n+2]))
            nb_packed_idx = node_n+2;""")
edge = """        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }"""
replace(edge, """        if (nb_head) nb_span->head_end = nb_now();
        struct nb_times *record = nb_current;
        nb_current = NULL;
        const uint64_t before_sync = record ? nb_now() : 0;
""" + edge + """
        if (nb_read_stage) {
            uint64_t ns = nb_now() - nb_mark;
            if (nb_part_id == NB_UP) nb_span->ffn += ns;
            else if (nb_part_id == NB_QO) nb_span->attention += ns;
            else nb_span->norm += ns;
            if (nb_part_id == NB_UP || nb_part_id == NB_QO) nb_span->stages++;
        }
        if (record) {
            const uint64_t finish = nb_now();
            record->total += finish - begin;
            record->outer += finish - before_sync;
            if (nb_last_end) {
                record->tail += before_sync - nb_last_end;
                record->mid += nb_last_wait;
            }
            record->calls++;
        }""")
replace("                ggml_compute_forward_rms_norm_mul_fused(params, node, mul_node);", """
                if (!nb_norm(params,node,mul_node))
                    ggml_compute_forward_rms_norm_mul_fused(params,node,mul_node);""")
Path("rt/cpu_meter.c").write_text(source)


# Retain the upstream cache initializer and rotate_pairs arithmetic. The
# two-entry angle table is worker-local and never replaces multi-axis RoPE.
source = Path("llama/ggml/src/ggml-cpu/ops.cpp").read_text()
replace("static void ggml_mrope_cache_init(", '#include "angle.h"\n\nstatic void ggml_mrope_cache_init(')
replace("ggml_rope_cache_init(p, freq_scale, freq_factors, corr_dims, ne0, ext_factor, attn_factor, cache, sin_sign, theta_scale);",
        "cache = nbangle::get(p, freq_scale, freq_factors, corr_dims, ne0, ext_factor, attn_factor, cache, sin_sign, theta_scale, ith);")
Path("rt/ops_angles.cpp").write_text(source)
