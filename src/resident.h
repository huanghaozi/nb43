// One model, pool and MTP head per worker. Only the local HTTP parent can
// write this pipe. Body and pieces are byte-counted (a token can split UTF-8).
#pragma once

static int resident_request(llama_context *ctx, const llama_vocab *vocab, mtp::Head &future,
                            const std::string &text, int limit, float temp, float top_p, unsigned seed) {
    auto ids = common_tokenize(ctx, text, false, true);
    if (ids.size() < 2 || ids[0] != llama_vocab_bos(vocab) || ids[1] == ids[0] ||
        ids.size() + 9 > llama_n_ctx(ctx) || ids.size() > llama_n_batch(ctx) ||
        ids.size() + limit + 8 > llama_n_ctx(ctx)) {
        printf("CONTEXT %zu\n", ids.size());
        fflush(stdout);
        return 0;
    }
    if (!limit) limit = std::min(512, int(llama_n_ctx(ctx) - ids.size() - 8));
    printf("BEGIN %zu\n", ids.size());
    fflush(stdout);

    // All previous graphs have completed. Invalidate every sequence and
    // start at position zero, without re-allocating the KV buffers.
    llama_memory_clear(llama_get_memory(ctx), false);
    mtp::state.cols = 0;
    Penalty penalty;
    common_batch batch(ctx);
    for (int i = 0; i < int(ids.size()) - 1; ++i)
        batch.add(ids[i], i, 0, i + 2 == int(ids.size()));
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) return 9;
    llama_synchronize(ctx);
    int row = mtp::state.cols == 1 ? 0 : -1;
    auto id = ids.back();
    auto *sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (temp > 0) {
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(temp));
        if (top_p < 1) llama_sampler_chain_add(sampler, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(seed));
    }
    int done = 0;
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
        if (guess >= 0) batch.add(guess, pos + 1, 0, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) return 10;
        const int count = guess >= 0 ? 2 : 1;
        for (int j = 0; j < count; ++j) {
            float *logits = llama_get_logits_ith(ctx, j);
            if (!logits || mtp::state.cols != count || n2::skipped_head) return 32;
            penalty.apply(logits, {});
            // Draw exactly once per committed position from the full target.
            // A wrong proposal never consumes a second draw.
            id = temp > 0 ? llama_sampler_sample(sampler, ctx, j)
                          : max_neon(logits, llama_vocab_n_tokens(vocab));
            if (id < 0) return 12;
            row = j;
            if (llama_vocab_is_eog(vocab, id)) { stop = true; break; }
            penalty.add(id);
            ++done;
            const auto s = common_token_to_piece(ctx, id);
            printf("TOK %d %zu\n", int(id), s.size());
            fwrite(s.data(), 1, s.size(), stdout);
            fflush(stdout);
            // The parent can cancel on a stop string or disconnected client.
            int ack = getchar();
            if (ack == '-') { stop = true; break; }
            if (ack != '+') return 35;
            if (j == 0 && guess >= 0 && id != guess) {
                if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, pos + 1, -1)) return 27;
                break;
            }
        }
    }
    llama_synchronize(ctx);
    llama_sampler_free(sampler);
    n2::current = nullptr;
    n2::candidate = -1;
    nbdiag::mode.store(NB_OFF);
    printf("END %s\n", stop ? "stop" : "length");
    fflush(stdout);
    return 0;
}

static int resident_loop(llama_context *ctx, const llama_vocab *vocab) {
    mtp::Head future;
    if (!n2::run20 || !n2::mtp || !n2::joint || nb43_current() != nb43_neon ||
        n2::low_count.load() != 154 || n2::low_bytes.load() != 1377632256 ||
        !future.load()) return 30;
    auto pool = attach_pool(ctx, nullptr);
    printf("READY %u\n", unsigned(llama_n_ctx(ctx)));
    fflush(stdout);
    char line[128];
    while (fgets(line, sizeof(line), stdin)) {
        unsigned length, seed;
        int limit;
        float temp, top_p;
        if (sscanf(line, "RUN %u %d %f %f %u", &length, &limit, &temp, &top_p, &seed) != 5 ||
            !length || length > 65536 || limit < 0 || limit > 2048 ||
            !(temp >= 0 && temp <= 2 && top_p > 0 && top_p <= 1)) return 35;
        std::string text(length, '\0');
        if (fread(text.data(), 1, length, stdin) != length) return 35;
        int rc = resident_request(ctx, vocab, future, text, limit, temp, top_p, seed);
        if (rc) return rc; // never reuse a failed graph
    }
    llama_detach_threadpool(ctx);
    ggml_threadpool_free(pool);
    return 0;
}
