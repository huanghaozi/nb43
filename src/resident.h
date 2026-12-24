// One model, pool and MTP head per worker. Only the local HTTP parent can
// write this pipe. Body and pieces are byte-counted (a token can split UTF-8).
#pragma once
#include <sys/resource.h>
extern "C" void nb_attention_counts(unsigned long *out);

static int resident_request(llama_context *ctx, llama_context *brief, const llama_vocab *vocab, mtp::Head &future,
                            const std::string &text, int limit, float temp, float top_p, unsigned seed, int top_k) {
    const int64_t start = ggml_time_us();
    auto ids = common_tokenize(ctx, text, false, true);
    if (ids.size() < 2 || ids[0] != llama_vocab_bos(vocab) || ids[1] == ids[0] ||
        ids.size() >= llama_n_ctx(ctx) || ids.size() + limit > llama_n_ctx(ctx)) {
        printf("CONTEXT %zu\n", ids.size());
        fflush(stdout);
        return 0;
    }
    if (!limit) limit = int(llama_n_ctx(ctx) - ids.size());
    // Choose once, after tokenization. Never truncate an unbounded request
    // or switch KV precision in the middle of a sequence.
    if (brief && ids.size() + limit <= llama_n_ctx(brief)) ctx = brief;
    const char *kv = brief == ctx ? "16" : getenv("NB_K");
    printf("BEGIN %zu\n", ids.size());
    fflush(stdout);

    // All previous graphs have completed. Invalidate every sequence and
    // start at position zero, without re-allocating the KV buffers.
    llama_memory_clear(llama_get_memory(ctx), false);
    mtp::state.cols = 0;
    Penalty penalty;
    common_batch batch(ctx);
    unsigned long before[4], after[4];
    nb_attention_counts(before);
    const auto b2 = n2::native_mm.load(), kv2 = n2::paired_kv.load(), ffn = n2::full_ffn.load();
    const auto head = n2::joint_calls.load(), pack = n2::packed_pair.load();
    // Bound both the batch and attention scratch even for very long prompts.
    // Keep global positions increasing across batches. Only the final batch
    // supplies the proposal seed. Intermediate outputs are discarded.
    const int end = int(ids.size()) - 1;
    int chunks = 0;
    for (int first = 0; first < end;) {
        const int next = std::min(first + int(llama_n_batch(ctx)), end);
        batch.clear();
        for (int i = first; i < next; ++i)
            batch.add(ids[i], i, 0, i + 1 == next);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) return 9;
        llama_synchronize(ctx);
        ++chunks;
        if (next < end) {
            printf("PROMPT %d\n", next);
            fflush(stdout);
            int ack = getchar();
            if (ack == '-') {
                printf("END stop %lld 0 0 0\n", (long long)(ggml_time_us()-start));
                fflush(stdout);
                return 0;
            }
            if (ack != '+') return 35;
        }
        first = next;
    }
    int row = mtp::state.cols == 1 ? 0 : -1;
    auto id = ids.back();
    auto *sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (temp > 0) {
        penalty.rp = 1.f;
        if (top_k) llama_sampler_chain_add(sampler, llama_sampler_init_top_k(top_k));
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(temp));
        if (top_p < 1) llama_sampler_chain_add(sampler, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(seed));
    }
    struct rusage r0{}, r1{};
    getrusage(RUSAGE_SELF, &r0);
    int64_t graph_us = 0, worst_us = 0;
    int rounds = 0, slow = 0;
    const auto mv = n2::native_mv.load(), fold = n2::reduced.load();
    const auto qkv = n2::qkv.load();
    const int64_t decode_start = ggml_time_us();
    int64_t pipe_us = 0, sample_us = 0;
    int done = 0, pairs = 0, hits = 0;
    bool stop = false;
    nbdiag::mode.store(NB_TUNE);
    n2::current = &penalty;
    while (done < limit && !stop) {
        const int pos = int(ids.size()) - 1 + done;
        int guess = -1;
        if (row >= 0 && done + 1 < limit) {
            bool high = false;
            guess = future.predict(row, id, high);
            if (guess >= 0 && llama_vocab_is_eog(vocab, guess)) guess = -1;
        }
        mtp::state.cols = 0;
        n2::candidate = guess;
        n2::skipped_head = false;
        batch.clear();
        batch.add(id, pos, 0, true);
        if (guess >= 0) { batch.add(guess, pos + 1, 0, true); ++pairs; }
        const auto graph_start = ggml_time_us();
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) return 10;
        llama_synchronize(ctx);
        const int64_t duration = ggml_time_us() - graph_start;
        graph_us += duration;
        worst_us = std::max(worst_us, duration);
        slow += duration > 40000;
        ++rounds;
        const int count = guess >= 0 ? 2 : 1;
        for (int j = 0; j < count; ++j) {
            float *logits = llama_get_logits_ith(ctx, j);
            if (!logits || mtp::state.cols != count || n2::skipped_head) return 32;
            const auto sample_start = ggml_time_us();
            penalty.apply(logits, {});
            // Draw exactly once per committed position from the full target.
            // A wrong proposal never consumes a second draw.
            id = temp > 0 ? llama_sampler_sample(sampler, ctx, j)
                          : max_neon(logits, llama_vocab_n_tokens(vocab));
            sample_us += ggml_time_us() - sample_start;
            if (id < 0) return 12;
            if (j == 0 && id == guess) ++hits;
            row = j;
            if (llama_vocab_is_eog(vocab, id)) { stop = true; break; }
            penalty.add(id);
            ++done;
            const auto s = common_token_to_piece(ctx, id);
            const auto pipe_start = ggml_time_us();
            printf("TOK %d %zu\n", int(id), s.size());
            fwrite(s.data(), 1, s.size(), stdout);
            fflush(stdout);
            // The parent can cancel on a stop string or disconnected client.
            int ack = getchar();
            pipe_us += ggml_time_us() - pipe_start;
            if (ack == '-') { stop = true; break; }
            if (ack != '+') return 35;
            if (j == 0 && guess >= 0 && id != guess) {
                if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, pos + 1, -1)) return 27;
                break;
            }
        }
    }
    llama_synchronize(ctx);
    const auto decode_us = ggml_time_us() - decode_start;
    getrusage(RUSAGE_SELF, &r1);
    const auto usec = [](timeval v){return v.tv_sec*1000000LL + v.tv_usec;};
    fprintf(stderr, "DECODE kv=%s rounds=%d graph_ms=%.2f mean_ms=%.2f worst_ms=%.2f gt40=%d "
            "minor=%ld major=%ld invol=%ld sys_cpu_ms=%.2f mv=%u rms=%u qkv=%lu pins=%d/24\n",
            kv ? kv : "16", rounds, graph_us/1e3, graph_us/1e3/std::max(rounds,1), worst_us/1e3, slow,
            r1.ru_minflt-r0.ru_minflt, r1.ru_majflt-r0.ru_majflt, r1.ru_nivcsw-r0.ru_nivcsw,
            (usec(r1.ru_stime)-usec(r0.ru_stime))/1e3, n2::native_mv.load()-mv,
            n2::reduced.load()-fold, (unsigned long)(n2::qkv.load()-qkv), __builtin_popcount(n2::pin_ok.load()));
    nb_attention_counts(after);
    fprintf(stderr, "OPS chunks=%d prefill_pack=%lu kv_pair=%lu kv_single=%lu attn_fallback=%lu "
            "mm=%u expected_mm=%d ffn=%lu pack=%u head=%u mtp=%d/%d\n",
            chunks, after[0]-before[0], after[1]-before[1]+n2::paired_kv.load()-kv2, after[2]-before[2],
            after[3]-before[3], n2::native_mm.load()-b2, pairs*308, (unsigned long)(n2::full_ffn.load()-ffn),
            n2::packed_pair.load()-pack, n2::joint_calls.load()-head, hits, pairs);
    llama_sampler_free(sampler);
    n2::current = nullptr;
    n2::candidate = -1;
    nbdiag::mode.store(NB_OFF);
    printf("END %s %lld %lld %lld %lld\n", stop ? "stop" : "length",
           (long long)(decode_start-start), (long long)decode_us, (long long)pipe_us, (long long)sample_us);
    fflush(stdout);
    return 0;
}

static int resident_loop(llama_context *ctx, const llama_vocab *vocab,
                         llama_model *model, const common_params &params) {
    mtp::Head future;
    if (!n2::run20 || !n2::mtp || !n2::joint || nb43_current() != nb43_neon ||
        n2::low_count.load() != 154 || n2::low_bytes.load() != 1377632256 ||
        !future.load()) return 30;
    llama_context_ptr brief;
    if (const char *s = getenv("NB_SHORT_CTX")) {
        int n = atoi(s);
        if (n < 1024 || n > 8192 || n % 1024 || n > int(llama_n_ctx(ctx))) return 36;
        auto cp = common_context_params_to_llama(params);
        cp.n_ctx = n;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        brief.reset(llama_init_from_model(model, cp));
        if (!brief || int(llama_n_ctx(brief.get())) != n) return 36;
    }
    auto pool = attach_pool(ctx, brief.get());
    n2::summary();
    printf("READY %u\n", unsigned(llama_n_ctx(ctx)));
    fflush(stdout);
    char line[128];
    while (fgets(line, sizeof(line), stdin)) {
        unsigned length, seed;
        int limit, top_k;
        float temp, top_p;
        if (sscanf(line, "RUN %u %d %f %f %u %d", &length, &limit, &temp, &top_p, &seed, &top_k) != 6 ||
            top_k < 0 || top_k > 166144 || !length || length > 8*1024*1024 || limit < 0 || limit > 131072 ||
            !(temp >= 0 && temp <= 2 && top_p > 0 && top_p <= 1)) return 35;
        std::string text(length, '\0');
        if (fread(text.data(), 1, length, stdin) != length) return 35;
        int rc = resident_request(ctx, brief.get(), vocab, future, text, limit, temp, top_p, seed, top_k);
        if (rc) return rc; // never reuse a failed graph
    }
    if (brief) llama_detach_threadpool(brief.get());
    llama_detach_threadpool(ctx);
    ggml_threadpool_free(pool);
    return 0;
}
