#include "llama-kv-cache.h"
#include "llama-kv-cache-kpool.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

// [alloc-count] heap calls of a state write: the counting shim's rule, in-process
static long g_n_alloc  = 0;
static bool g_counting = false;

static void * counted_alloc(size_t n) {
    if (g_counting) {
        ++g_n_alloc;
    }
    void * p = std::malloc(n ? n : 1);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void * operator new(size_t n) { return counted_alloc(n); }
void * operator new[](size_t n) { return counted_alloc(n); }
void * operator new(size_t n, const std::nothrow_t &) noexcept { try { return counted_alloc(n); } catch (...) { return nullptr; } }
void * operator new[](size_t n, const std::nothrow_t &) noexcept { try { return counted_alloc(n); } catch (...) { return nullptr; } }
void operator delete(void * p) noexcept { std::free(p); }
void operator delete[](void * p) noexcept { std::free(p); }
void operator delete(void * p, size_t) noexcept { std::free(p); }
void operator delete[](void * p, size_t) noexcept { std::free(p); }

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

static void kv_add_tokens(llama_kv_cache & kv, llama_seq_id seq_id, llama_pos p0, uint32_t n) {
    std::vector<llama_token>    token(n, 1);
    std::vector<llama_pos>      pos(n);
    std::vector<int32_t>        n_seq_id(n, 1);
    std::vector<llama_seq_id *> seq_ids(n, &seq_id);
    std::iota(pos.begin(), pos.end(), p0);

    llama_ubatch ubatch = {};
    ubatch.n_tokens     = n;
    ubatch.n_seq_tokens = n;
    ubatch.n_seqs       = 1;
    ubatch.n_seqs_unq   = 1;
    ubatch.n_pos        = 1;
    ubatch.token        = token.data();
    ubatch.pos          = pos.data();
    ubatch.n_seq_id     = n_seq_id.data();
    ubatch.seq_id       = seq_ids.data();
    ubatch.seq_id_unq   = &seq_id;

    const auto sinfo = kv.find_slot(ubatch, false);
    GGML_ASSERT(!sinfo.empty());
    kv.apply_ubatch(sinfo, ubatch);
}

// a state write walks one cell per row of the span: it must not allocate per cell, nor per write-through pass
struct counting_io : public llama_io_write_i {
    size_t bytes = 0;

    void write(const void *, size_t size) override { bytes += size; }
    void write_tensor(ggml_tensor *, size_t, size_t size) override { bytes += size; }
    void write_tensor_as(ggml_tensor *, size_t, size_t size, ggml_type) override { bytes += size; }
    size_t n_bytes() override { return bytes; }
};

static int test_state_write_span_allocs() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 2);

    // unified: one stream, cells shared by two sequences through seq_cp
    llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
            false, false, true, 2048, 4, 0, LLAMA_SWA_TYPE_NONE,
            nullptr, nullptr, nullptr, nullptr);

    kv_add_tokens(kv, 0, 0, 1024);
    kv.seq_cp(0, 1, -1, -1);   // every cell is visible to both sequences
    kv_add_tokens(kv, 2, 0, 512);

    counting_io io;
    llama_io_write_i * ios[1] = { &io };
    const llama_state_span_rows spans[1] = { { 0, 1536, 0, UINT32_MAX } };

    // the first pass takes the thread's scratch and is not counted
    kv.state_write_span_rows(ios, spans, 1, 0);
    if (io.bytes == 0) {
        fprintf(stderr, "state write of a shared span wrote nothing\n");
        return 1;
    }

    g_n_alloc  = 0;
    g_counting = true;
    for (int i = 0; i < 8; ++i) {
        io.bytes = 0;
        kv.state_write_span_rows(ios, spans, 1, 0);
    }
    g_counting = false;

    printf("state_write_span_rows: %ld allocations over 8 passes of 1536 shared cells\n", g_n_alloc);
    if (g_n_alloc != 0) {
        return 1;
    }

    // a cache with a stream per sequence: the order walks the streams without a vector per pass
    llama_kv_cache kv2(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
            false, false, false, 512, 4, 0, LLAMA_SWA_TYPE_NONE,
            nullptr, nullptr, nullptr, nullptr);
    kv_add_tokens(kv2, 0, 0, 256);
    kv_add_tokens(kv2, 1, 0, 256);
    const llama_state_span_rows spans2[1] = { { 0, 256, 0, UINT32_MAX } };
    kv2.state_write_span_rows(ios, spans2, 1, 0);
    g_n_alloc  = 0;
    g_counting = true;
    for (int i = 0; i < 8; ++i) {
        io.bytes = 0;
        kv2.state_write_span_rows(ios, spans2, 1, 0);
    }
    g_counting = false;
    printf("state_write_span_rows: %ld allocations over 8 passes of 256 cells in a 4-stream cache\n", g_n_alloc);
    if (g_n_alloc != 0) {
        return 1;
    }
    return 0;
}

// [kv-file] a pool resize rebuilds the layout at the new cell count; the layers the constructor mapped in the
// --kv-offload-dir file must be mapped in the file again, not rebuilt on a device or the host, and the live
// rows must arrive in the new mapping unchanged
static int test_kv_file_resize() {
#if !defined(__linux__) && !defined(__APPLE__)
    printf("kv-file: skipped (no mmap file on this platform)\n");
    return 0;
#else
    char tmpl[] = "/tmp/kv-file-XXXXXX";
    char * dir = mkdtemp(tmpl);
    if (dir == nullptr) {
        fprintf(stderr, "mkdtemp failed\n");
        return 1;
    }

    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 2);

    llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
            false, false, true, 256, 4, 0, LLAMA_SWA_TYPE_NONE,
            nullptr, nullptr, nullptr, nullptr, "", false, false, dir,
            [](uint32_t) { return true; });

    if (kv.n_layers_in_file() != 2) {
        fprintf(stderr, "expected 2 file-backed layers, got %u\n", kv.n_layers_in_file());
        return 1;
    }
    for (int il = 0; il < 2; ++il) {
        if (!kv.layer_in_file(il)) {
            fprintf(stderr, "layer %d is not file-backed\n", il);
            return 1;
        }
    }

    kv_add_tokens(kv, 0, 0, 4);

    ggml_tensor * k = kv.get_k_storage(0);
    if (!llama_kv_cache::tensor_in_file(k)) {
        fprintf(stderr, "the layer tensor is not in the file before the resize\n");
        return 1;
    }
    const size_t row = k->nb[1];
    std::vector<uint8_t> pat(4*row);
    for (size_t i = 0; i < pat.size(); ++i) {
        pat[i] = (uint8_t) (i*7 + 3);
    }
    ggml_backend_tensor_set(k, pat.data(), 0, pat.size());

    for (uint32_t n_new : { 512u, 256u }) {
        if (!kv.n_ctx_resize(n_new)) {
            fprintf(stderr, "resize to %u refused\n", n_new);
            return 1;
        }
        // the file is the only storage of these layers: after a resize it still has to be the file
        if (!kv.layer_in_file(0) || !kv.layer_in_file(1) || kv.n_layers_in_file() != 2) {
            fprintf(stderr, "resize to %u lost the file-backed layers (n_layers_in_file = %u)\n", n_new, kv.n_layers_in_file());
            return 1;
        }
        ggml_tensor * kn = kv.get_k_storage(0);
        if (!llama_kv_cache::tensor_in_file(kn) || !llama_kv_cache::tensor_in_file(kv.get_k_storage(1))) {
            fprintf(stderr, "resize to %u rebuilt the file-backed tensors outside the file\n", n_new);
            return 1;
        }
        std::vector<uint8_t> got(pat.size());
        ggml_backend_tensor_get(kn, got.data(), 0, got.size());
        if (got != pat) {
            fprintf(stderr, "resize to %u changed the live rows of the file-backed layer\n", n_new);
            return 1;
        }
    }

    // clear(true) recognizes the file by the mapping it now holds and leaves it usable
    kv.clear(true);
    if (!llama_kv_cache::tensor_in_file(kv.get_k_storage(0))) {
        fprintf(stderr, "clear() lost the file backing\n");
        return 1;
    }

    printf("kv-file: the file-backed layers stay in the file across a grow and a shrink\n");
    return 0;
#endif
}

// [kpool-scan] the pooled-indexer memo of a sequence is bound to that sequence: removing the sequence, keeping
// another, clearing, a sequence-ceiling shrink and a pool resize all leave no memo behind
static int test_kpool_scans_bounded() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 2);

    llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
            false, false, true, 256, 8, 0, LLAMA_SWA_TYPE_NONE,
            nullptr, nullptr, nullptr, nullptr);

    auto set_memo = [&](llama_seq_id s) {
        auto & sc = kv.kpool_scan_for(s);
        sc.pos_at.assign(1024, 0);
        sc.pool_of.assign(1024, -1);
    };
    auto empty_memo = [&](llama_seq_id s) {
        auto & sc = kv.kpool_scan_for(s);
        return sc.pos_at.empty() && sc.pool_of.empty();
    };

    // 1. the sequence is removed: its memo goes with it
    kv_add_tokens(kv, 3, 0, 4);
    set_memo(3);
    GGML_ASSERT(kv.seq_rm(3, -1, -1));
    if (!empty_memo(3)) {
        fprintf(stderr, "seq_rm left the memo of the removed sequence behind\n");
        return 1;
    }

    // 2. seq_keep keeps only its own sequence's memo
    kv_add_tokens(kv, 4, 0, 4);
    kv_add_tokens(kv, 5, 0, 4);
    set_memo(4);
    set_memo(5);
    kv.seq_keep(4);
    if (!empty_memo(5)) {
        fprintf(stderr, "seq_keep left the memo of a sequence it dropped behind\n");
        return 1;
    }

    // 3. clear() drops every memo
    set_memo(4);
    kv.clear(false);
    if (!empty_memo(4)) {
        fprintf(stderr, "clear() left a memo behind\n");
        return 1;
    }

    // 4. a pool resize replaces the cells: every memo of the old layout is stale and dropped
    kv_add_tokens(kv, 4, 0, 4);
    set_memo(4);
    if (!kv.n_ctx_resize(512)) {
        fprintf(stderr, "resize refused\n");
        return 1;
    }
    if (!empty_memo(4)) {
        fprintf(stderr, "a pool resize left a memo behind\n");
        return 1;
    }

    // 5. a sequence-ceiling shrink drops the ids above the new ceiling
    kv.clear(false);
    set_memo(6);
    if (!kv.seq_max_resize(4)) {
        fprintf(stderr, "seq_max_resize refused\n");
        return 1;
    }
    if (!empty_memo(6)) {
        fprintf(stderr, "seq_max_resize left the memo of an id above the ceiling behind\n");
        return 1;
    }

    printf("kpool-scan: a memo lives no longer than its sequence and its cells\n");
    return 0;
}

// the k-pool input's scratch is the ubatch's: a prefill chunk or a decode step must not allocate for it
static int test_kpool_set_input_allocs() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
    init_model(*model, 2);

    const int64_t n_kv    = 256;
    const int64_t r       = 8;
    const int64_t n_pools = n_kv/r;

    llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
            false, false, true, 256, 8, 0, LLAMA_SWA_TYPE_NONE,
            nullptr, nullptr, nullptr, nullptr);

    kv_add_tokens(kv, 0, 0, 16);

    ggml_context_ptr ctx(ggml_init({ 1 << 20, nullptr, true }));
    ggml_tensor * pool_cells = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_pools*r, 1);
    ggml_tensor * pool_bias  = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_pools, 1, 1);
    ggml_tensor * sel_mask   = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, n_kv, 1, 1, 1);
    ggml_tensor * cand_mask  = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, n_kv, 1, 1, 1);

    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    ggml_backend_free(backend);

    llama_seq_id seq0 = 0;
    std::vector<llama_token>    token(1, 1);
    std::vector<llama_pos>      pos(1, 0);
    std::vector<int32_t>        n_seq_id(1, 1);
    std::vector<llama_seq_id *> seq_ids(1, &seq0);

    llama_ubatch ubatch = {};
    ubatch.n_tokens     = 1;
    ubatch.n_seq_tokens = 1;
    ubatch.n_seqs       = 1;
    ubatch.n_seqs_unq   = 1;
    ubatch.n_pos        = 1;
    ubatch.token        = token.data();
    ubatch.pos          = pos.data();
    ubatch.n_seq_id     = n_seq_id.data();
    ubatch.seq_id       = seq_ids.data();
    ubatch.seq_id_unq   = &seq0;

    auto run = [&]() {
        llama_kv_cache_set_input_kpool(&kv, nullptr, pool_cells, nullptr, pool_bias, sel_mask, cand_mask,
                nullptr, nullptr, nullptr, nullptr, 0, false, &ubatch, (uint32_t) r);
    };

    // the first call fills the sequence's memo, the next ones read it
    run();

    g_n_alloc  = 0;
    g_counting = true;
    for (int i = 0; i < 8; ++i) {
        run();
    }
    g_counting = false;

    printf("kpool set_input: %ld allocations over 8 ubatches\n", g_n_alloc);
    if (g_n_alloc != 0) {
        fprintf(stderr, "kpool set_input allocated %ld times over 8 ubatches\n", g_n_alloc);
        return 1;
    }
    return 0;
}

int main() {
    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }

    {
        llama_kv_cells cells;
        cells.resize(128);
        auto add = [&](uint32_t i, llama_pos pos, llama_seq_id seq) {
            cells.pos_set(i, pos);
            cells.seq_add(i, seq);
        };

        add(70, 10, 0);
        cells.seq_add(70, 1);
        add(71, 11, 0);
        add( 2, 12, 0);
        add( 5, 10, 1);
        add( 4, 12, 1);

        std::vector<int32_t> rows(5*5);
        cells.get_seq_cells({ {{0}, -1}, {{1}, -1}, {{0}, 11}, {{2}, -1}, {{0, 1}, -1} }, rows.data(), 5);
        const std::vector<int32_t> expected = {
            70, 71,  2, -1, -1,
             5, 70,  4, -1, -1,
            71,  2, -1, -1, -1,
            -1, -1, -1, -1, -1,
             2,  4,  5, 70, 71,
        };
        GGML_ASSERT(rows == expected);
    }

    llama_backend_init();

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM_LOOP, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    // seq_rm removes [p0, p1) of one sequence, a negative bound is open
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // returns the first cell that takes the tokens
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);

            return sinfo.head();
        };

        GGML_ASSERT(add(0, 0, 8) == 0);
        GGML_ASSERT(add(1, 0, 4) == 8);

        // the tail of sequence 0, the other sequence keeps its cells
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 4);
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);

        // the next tokens go to the lowest freed cell
        GGML_ASSERT(add(0, 5, 2) == 5);

        // p1 is not part of the range
        GGML_ASSERT(kv.seq_rm(0, -1, 2));
        GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 6);
        GGML_ASSERT(kv.seq_rm(0, 6, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 6);

        // freed cells are taken in cell order, so a higher position can sit in a lower cell
        GGML_ASSERT(add(0, 7, 3) == 0);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 1) == 0);

        // a cell shared with another sequence stays for that sequence
        kv.seq_cp(0, 1, 5, -1);
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);

        // every cell of a repeated position is removed
        add(0, 5, 1);
        add(0, 5, 1);
        GGML_ASSERT(kv.seq_rm(0, 5, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 4);
    }

    // SWA cells shared by several sequences (e.g. after seq_cp in a unified cache) must be reused once they
    // are masked for all of their sequences, otherwise they stay occupied forever
    // ref: https://github.com/ggml-org/llama.cpp/issues/32258
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        const uint32_t kv_size = 8;
        const uint32_t n_swa   = 4;

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 2, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv.get_size() == kv_size);

        auto add = [&](llama_seq_id seq_id, llama_pos pos) {
            llama_token  token    = 0;
            int32_t      n_seq_id = 1;
            llama_seq_id seq_ids[1] = { seq_id };
            llama_seq_id * seq_id_ptr = seq_ids;
            int32_t      seq_idx[LLAMA_MAX_SEQ];
            int8_t       output   = 1;
            std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
            seq_idx[seq_id] = 0;

            llama_ubatch ubatch = {};
            ubatch.b_equal_seqs = 1;
            ubatch.n_tokens     = 1;
            ubatch.n_seq_tokens = 1;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = &token;
            ubatch.pos          = &pos;
            ubatch.n_seq_id     = &n_seq_id;
            ubatch.seq_id       = &seq_id_ptr;
            ubatch.seq_id_unq   = seq_ids;
            ubatch.seq_idx      = seq_idx;
            ubatch.output       = &output;

            const auto sinfo = kv.find_slot(ubatch, false);
            if (sinfo.empty()) {
                return false;
            }
            kv.apply_ubatch(sinfo, ubatch);
            return true;
        };

        // shared prefix [0, 1] of seq 0 and seq 1
        GGML_ASSERT(add(0, 0));
        GGML_ASSERT(add(0, 1));
        kv.seq_cp(0, 1, -1, -1);

        // fill the rest of the cache with tokens of each sequence that are still inside the window
        for (llama_pos pos = 2; pos < 5; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
        }

        // the cache is full and only the shared cells are masked for both sequences
        for (llama_pos pos = 5; pos < 16; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
            GGML_ASSERT(kv.seq_pos_max(0) == pos && kv.seq_pos_max(1) == pos);
            GGML_ASSERT(kv.seq_pos_min(0) == kv.seq_pos_min(1));
            GGML_ASSERT(kv.seq_pos_max(0) - kv.seq_pos_min(0) + 1 >= (llama_pos) n_swa);
        }
    }

    int fails = 0;
    fails += test_state_write_span_allocs();
    fails += test_kv_file_resize();
    fails += test_kpool_scans_bounded();
    fails += test_kpool_set_input_allocs();

    llama_backend_free();
    if (fails) {
        fprintf(stderr, "test-kv-cache: %d failure(s)\n", fails);
        return 1;
    }
    printf("test-kv-cache: OK\n");
    return 0;
}
