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
void ggml_barrier(struct ggml_threadpool * tp) {
    if (!nb_current) { nb_orig_barrier(tp); return; }
    uint64_t t = nb_now();
    nb_orig_barrier(tp);
    nb_current->inner += nb_now() - t;
}
""" + source[at:]
loop = "    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort,"
replace(loop, """    const int nb_mode = (params.nth == 16 || params.nth == 24) ? nb_stage_now() : NB_OFF;
""" + loop)
replace("        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);",
        """        uint64_t begin = 0;
        if (nb_mode == NB_TRACE || nb_mode == NB_TEAM_TRACE) {
            nb_current = &nb_workers[state->ith].part[nb_class(node)];
            begin = nb_now();
        }
        int n_fused = 0;
        if (nb_mode == NB_JOIN && !params.use_ref && node->op == GGML_OP_MUL_MAT &&
            node_n+1 < cgraph->n_nodes && !cplan->abort_callback) {
            n_fused = nb_join_ffn(&params,node,cgraph->nodes[node_n+1]);
        }
        if ((nb_mode == NB_TUNE || nb_mode == NB_TEAM_TRACE) && !params.use_ref && node->op == GGML_OP_MUL_MAT &&
            !cplan->abort_callback) {
            n_fused = nb_decode_group(&params,cgraph->nodes+node_n,cgraph->n_nodes-node_n);
        }
        if (!n_fused) n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);""")
edge = """        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }"""
replace(edge, """        struct nb_times *record = nb_current;
        nb_current = NULL;
        const uint64_t before_sync = record ? nb_now() : 0;
""" + edge + """
        if (record) {
            const uint64_t finish = nb_now();
            record->total += finish - begin;
            record->outer += finish - before_sync;
            record->calls++;
        }""")
Path("rt/cpu_meter.c").write_text(source)
