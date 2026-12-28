#include "llama-lm-head.h"

#include "llama-impl.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace {

constexpr float LM_HEAD_FILL = -1e30f; // as the draft vocabulary's rows left out: a softmax gives them 0
constexpr int   LM_HEAD_TOPK = 20;     // what the check counts, and what a sampled batch may use at most

ggml_type type_from_env(const char * name) {
    const char * e = getenv(name);
    if (e == nullptr || e[0] == '\0' || strcmp(e, "0") == 0) {
        return GGML_TYPE_COUNT;
    }
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * tn = ggml_type_name((ggml_type) t);
        if (tn != nullptr && strcmp(tn, e) == 0 && ggml_get_type_traits((ggml_type) t)->from_float_ref != nullptr) {
            return (ggml_type) t;
        }
    }
    LLAMA_LOG_WARN("%s: %s=%s is not a usable ggml type, the two-stage head stays off\n", __func__, name, e);
    return GGML_TYPE_COUNT;
}

int int_from_env(const char * name, int def) {
    const char * e = getenv(name);
    return e != nullptr && atoi(e) > 0 ? atoi(e) : def;
}

struct settings {
    ggml_type type_target = GGML_TYPE_COUNT;
    ggml_type type_draft  = GGML_TYPE_COUNT;
    int  group  = 128;
    int  blocks = 64;
    bool check  = false;
    bool guard  = false;
};

const settings & cfg() {
    static const settings s = [] {
        settings r;
        r.type_target = type_from_env("LLAMA_LM_HEAD_2STAGE");
        r.type_draft  = type_from_env("LLAMA_MTP_DRAFT_HEAD_2STAGE");
        r.group       = int_from_env("LLAMA_LM_HEAD_2STAGE_GROUP", 128);
        r.blocks      = int_from_env("LLAMA_LM_HEAD_2STAGE_BLOCKS", 64);
        const char * c = getenv("LLAMA_LM_HEAD_2STAGE_CHECK");
        r.check = c != nullptr && atoi(c) != 0;
        const char * gd = getenv("LLAMA_LM_HEAD_2STAGE_GUARD");
        r.guard = gd != nullptr && atoi(gd) != 0;
        return r;
    }();
    return s;
}

// the screen: a copy of a head in the screen type, built once per head tensor on its buffer type
struct screen_t {
    ggml_context *        ctx   = nullptr;
    ggml_backend_buffer_t buf   = nullptr;
    ggml_tensor *         w     = nullptr;
    ggml_tensor *         bound = nullptr; // [guard] F32 [2, n_rows]: |w_i - s_i|_2 and |w_i|_2 + |s_i|_2
};

const screen_t * screen_for(ggml_tensor * head, ggml_type type) {
    // a memory-fit dry run builds graphs over unallocated weights: nothing to copy yet
    if (head == nullptr || head->buffer == nullptr || head->data == nullptr || ggml_is_transposed(head) ||
            head->ne[0] % ggml_blck_size(type) != 0 || ggml_n_dims(head) != 2) {
        return nullptr;
    }
    static std::mutex mtx;
    static std::map<std::pair<const ggml_tensor *, int>, screen_t> cache;
    std::lock_guard<std::mutex> lock(mtx);
    auto key = std::make_pair((const ggml_tensor *) head, (int) type);
    auto it  = cache.find(key);
    if (it != cache.end()) {
        return it->second.w != nullptr ? &it->second : nullptr;
    }
    screen_t & sc = cache[key];
    const int64_t n_embd = head->ne[0], n_rows = head->ne[1];
    ggml_init_params ip = { 2*ggml_tensor_overhead(), nullptr, true };
    sc.ctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(sc.ctx, type, n_embd, n_rows);
    ggml_format_name(w, "%s.screen.%s", head->name, ggml_type_name(type));
    ggml_tensor * bound = ggml_new_tensor_2d(sc.ctx, GGML_TYPE_F32, 2, n_rows);
    ggml_format_name(bound, "%s.screen_bound.%s", head->name, ggml_type_name(type));
    sc.buf = ggml_backend_alloc_ctx_tensors_from_buft(sc.ctx, ggml_backend_buffer_get_type(head->buffer));
    if (sc.buf == nullptr) {
        LLAMA_LOG_WARN("%s: could not allocate the %s screen of %s, the two-stage head stays off\n", __func__,
                ggml_type_name(type), head->name);
        return nullptr;
    }
    const ggml_to_float_t to_f32 = ggml_get_type_traits(head->type)->to_float;
    const ggml_to_float_t sc_f32 = ggml_get_type_traits(type)->to_float;
    if ((head->type != GGML_TYPE_F32 && to_f32 == nullptr) || sc_f32 == nullptr) {
        LLAMA_LOG_WARN("%s: %s cannot be read as f32, the two-stage head stays off\n", __func__, ggml_type_name(head->type));
        sc.w = nullptr;
        return nullptr;
    }
    // k-quant reference quantizers take tens of ns a value: a 248k x 2560 head is spread over threads
    const size_t  row_src = head->nb[1];
    const size_t  row_dst = ggml_row_size(type, n_embd);
    const int64_t chunk   = 4096;
    const int     n_thr   = (int) std::max(1u, std::min(16u, std::thread::hardware_concurrency() / 2));
    std::vector<uint8_t> src(row_src * chunk), dst(row_dst * chunk);
    std::vector<float>   f32((size_t) n_embd * chunk);
    std::vector<float>   bnd((size_t) 2 * chunk);
    for (int64_t r0 = 0; r0 < n_rows; r0 += chunk) {
        const int64_t nr = std::min(chunk, n_rows - r0);
        ggml_backend_tensor_get(head, src.data(), r0 * row_src, nr * row_src);
        std::vector<std::thread> pool;
        for (int t = 0; t < n_thr; ++t) {
            pool.emplace_back([&, t] {
                const int64_t i0 = nr * t / n_thr, i1 = nr * (t + 1) / n_thr;
                for (int64_t i = i0; i < i1; ++i) {
                    if (head->type == GGML_TYPE_F32) {
                        memcpy(f32.data() + i * n_embd, src.data() + i * row_src, row_src);
                    } else {
                        to_f32(src.data() + i * row_src, f32.data() + i * n_embd, n_embd);
                    }
                }
                ggml_quantize_chunk(type, f32.data() + i0 * n_embd, dst.data() + i0 * row_dst, 0, i1 - i0, n_embd, nullptr);
                // the guard's per-row terms, in double so the bound is not lowered by its own rounding
                std::vector<float> sr(n_embd);
                for (int64_t i = i0; i < i1; ++i) {
                    sc_f32(dst.data() + i * row_dst, sr.data(), n_embd);
                    const float * wr = f32.data() + i * n_embd;
                    double d2 = 0.0, w2 = 0.0, s2 = 0.0;
                    for (int64_t c = 0; c < n_embd; ++c) {
                        d2 += ((double) wr[c] - sr[c]) * ((double) wr[c] - sr[c]);
                        w2 += (double) wr[c] * wr[c];
                        s2 += (double) sr[c] * sr[c];
                    }
                    bnd[2*i + 0] = (float) (std::sqrt(d2) * (1.0 + 1e-6));
                    bnd[2*i + 1] = (float) ((std::sqrt(w2) + std::sqrt(s2)) * (1.0 + 1e-6));
                }
            });
        }
        for (auto & th : pool) {
            th.join();
        }
        ggml_backend_tensor_set(w, dst.data(), r0 * row_dst, nr * row_dst);
        ggml_backend_tensor_set(bound, bnd.data(), r0 * 2 * sizeof(float), nr * 2 * sizeof(float));
    }
    sc.w     = w;
    sc.bound = bound;
    LLAMA_LOG_INFO("%s: [lm-head-2stage] %s screen of %s, %" PRId64 " rows, %.1f MiB (head %.1f MiB)\n", __func__,
            ggml_type_name(type), head->name, n_rows, ggml_nbytes(w) / 1048576.0, ggml_nbytes(head) / 1048576.0);
    return &sc;
}

struct counts {
    std::mutex mtx;
    int64_t rows        = 0;
    int64_t argmax_miss = 0;
    int64_t topk_rows   = 0; // rows with any of the top 20 outside the shortlist
    int64_t topk_miss   = 0;
    int64_t bit_diff    = 0;
    int64_t printed_at  = 0;

    // [guard] rows checked, rows the bound did not clear, graphs that computed the rest of the head
    int64_t guard_rows      = 0;
    int64_t guard_uncovered = 0;
    int64_t guard_fallbacks = 0;
    int64_t guard_printed   = 0;

    const char * head = "target";

    void print(const char * what) {
        fprintf(stderr, "[lm-head-2stage] check %s %s: %" PRId64 " rows, argmax outside the shortlist %" PRId64
                ", rows with a top-%d logit outside %" PRId64 " (%" PRId64 " logits), listed logits with other bits %" PRId64 "\n",
                head, what, rows, argmax_miss, LM_HEAD_TOPK, topk_rows, topk_miss, bit_diff);
    }

    void print_guard(const char * what) {
        fprintf(stderr, "[lm-head-2stage] guard %s: %" PRId64 " rows, %" PRId64 " not cleared by the bound, %" PRId64
                " graphs computed the full head\n", what, guard_rows, guard_uncovered, guard_fallbacks);
    }

    ~counts() {
        if (rows > 0) {
            print("final");
        }
        if (guard_rows > 0) {
            print_guard("final");
        }
    }
};

counts & check_counts(bool draft) {
    static counts target, drafts;
    return draft ? drafts : target;
}

} // namespace

bool llama_lm_head_2stage_enabled() {
    return cfg().type_target != GGML_TYPE_COUNT;
}

ggml_tensor * llama_lm_head_2stage_build(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * head_w, ggml_tensor * cur,
        bool draft, bool allowed, int top_k) {
    const settings & s = cfg();
    const ggml_type type = draft ? s.type_draft : s.type_target;
    if (type == GGML_TYPE_COUNT || (!allowed && !s.check)) {
        return nullptr;
    }
    const int64_t n_rows  = cur->ne[1];
    const int64_t n_vocab = head_w->ne[1];
    // the shortlist rows run on the full head's mat-vec kernel, which takes up to 8 rows
    if (n_rows < 1 || n_rows > 8 || cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_is_quantized(head_w->type)) {
        return nullptr;
    }
    int G = s.group;
    while (G >= 8 && n_vocab % G != 0) {
        G /= 2;
    }
    if (G < 8 || n_vocab / G > 4096) {
        return nullptr;
    }
    const screen_t * sc = screen_for(head_w, type);
    if (sc == nullptr) {
        return nullptr;
    }
    ggml_tensor * screen_w = sc->w;

    ggml_tensor * screen = ggml_mul_mat(ctx, screen_w, cur); // [n_vocab, n_rows]
    ggml_set_name(screen, draft ? "lm_head_2s_screen_draft" : "lm_head_2s_screen");

    const int64_t n_groups = n_vocab / G;
    const int64_t cap      = std::min<int64_t>((int64_t) s.blocks * n_rows, n_groups);
    ggml_tensor * args_b[] = { screen };
    ggml_tensor * groups = ggml_custom_4d(ctx, GGML_TYPE_I32, 1 + cap, 1, 1, 1, args_b, 1, nullptr, 1,
            const_cast<char *>("ggml_internal_lm_head_blocks"));
    const int32_t pb[2] = { G, s.blocks };
    memcpy(&groups->op_params[GGML_INTERNAL_OP_PARAMS], pb, sizeof(pb));
    ggml_set_name(groups, draft ? "lm_head_2s_groups_draft" : "lm_head_2s_groups");

    ggml_tensor * args_r[] = { head_w, cur, groups };
    ggml_tensor * logits = ggml_custom_4d(ctx, GGML_TYPE_F32, n_vocab, n_rows, 1, 1, args_r, 3, nullptr, GGML_N_TASKS_MAX,
            const_cast<char *>("ggml_internal_lm_head_rows"));
    const float fill = LM_HEAD_FILL;
    memcpy(&logits->op_params[GGML_INTERNAL_OP_PARAMS + 0], &G, sizeof(G));
    memcpy(&logits->op_params[GGML_INTERNAL_OP_PARAMS + 1], &fill, sizeof(fill));
    ggml_set_name(logits, draft ? "lm_head_2s_rows_draft" : "lm_head_2s_rows");

    // [guard] a draft only proposes, so only the target's rows are checked
    if (s.guard && !draft) {
        ggml_tensor * args_g[] = { screen, groups, logits, cur, sc->bound, head_w, screen_w };
        ggml_tensor * guard = ggml_custom_4d(ctx, GGML_TYPE_I32, 1 + n_groups + n_rows, 1, 1, 1, args_g, 7, nullptr, 1,
                const_cast<char *>("ggml_internal_lm_head_guard"));
        const int32_t pg[2] = { G, std::max(1, std::min(top_k, LM_HEAD_TOPK)) };
        memcpy(&guard->op_params[GGML_INTERNAL_OP_PARAMS], pg, sizeof(pg));
        ggml_set_name(guard, "lm_head_2s_guard");
        ggml_set_output(guard);

        ggml_tensor * args_f[] = { head_w, cur, guard, logits };
        logits = ggml_custom_4d(ctx, GGML_TYPE_F32, n_vocab, n_rows, 1, 1, args_f, 4, nullptr, GGML_N_TASKS_MAX,
                const_cast<char *>("ggml_internal_lm_head_fallback"));
        memcpy(&logits->op_params[GGML_INTERNAL_OP_PARAMS + 0], &G, sizeof(G));
        ggml_set_name(logits, "lm_head_2s_exact");
    }

    if (!s.check) {
        return logits;
    }

    ggml_tensor * full = ggml_mul_mat(ctx, head_w, cur);
    ggml_tensor * args_c[] = { full, logits, groups };
    ggml_tensor * stats = ggml_custom_4d(ctx, GGML_TYPE_I32, 4, n_rows, 1, 1, args_c, 3, nullptr, 1,
            const_cast<char *>("ggml_internal_lm_head_check"));
    const int32_t pc[2] = { G, LM_HEAD_TOPK };
    memcpy(&stats->op_params[GGML_INTERNAL_OP_PARAMS], pc, sizeof(pc));
    ggml_set_name(stats, draft ? "lm_head_2s_check_draft" : "lm_head_2s_check");
    ggml_set_output(stats);
    ggml_build_forward_expand(gf, stats);
    return full;
}

void llama_lm_head_2stage_collect(ggml_cgraph * gf) {
    if (gf == nullptr) {
        return;
    }
    if (cfg().guard) {
        ggml_tensor * t = ggml_graph_get_tensor(gf, "lm_head_2s_guard");
        if (t != nullptr && t->buffer != nullptr) {
            std::vector<int32_t> v(ggml_nelements(t));
            ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
            int32_t G = 0;
            memcpy(&G, &t->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(G));
            const int64_t n_groups = t->src[0]->ne[0] / G;
            const int64_t n        = (int64_t) v.size() - 1 - n_groups;
            counts & c = check_counts(false);
            std::lock_guard<std::mutex> lock(c.mtx);
            for (int64_t r = 0; r < n; ++r) {
                c.guard_rows      += 1;
                c.guard_uncovered += v[1 + n_groups + r] == 0;
            }
            c.guard_fallbacks += v[0] > 0;
            if (c.guard_rows - c.guard_printed >= 4096) {
                c.guard_printed = c.guard_rows;
                c.print_guard("running");
            }
        }
    }
    if (!cfg().check) {
        return;
    }
    for (const bool draft : { false, true }) {
        ggml_tensor * t = ggml_graph_get_tensor(gf, draft ? "lm_head_2s_check_draft" : "lm_head_2s_check");
        if (t == nullptr || t->buffer == nullptr) {
            continue;
        }
        std::vector<int32_t> v(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
        counts & c = check_counts(draft);
        std::lock_guard<std::mutex> lock(c.mtx);
        c.head = draft ? "draft" : "target";
        for (int64_t r = 0; r < t->ne[1]; ++r) {
            c.rows        += 1;
            c.argmax_miss += v[4*r + 0] == 0;
            c.topk_rows   += v[4*r + 1] > 0;
            c.topk_miss   += v[4*r + 1];
            c.bit_diff    += v[4*r + 2];
        }
        if (c.rows - c.printed_at >= 4096) {
            c.printed_at = c.rows;
            c.print("running");
        }
    }
}

ggml_tensor * llama_draft_vocab_scatter(ggml_context * ctx, ggml_tensor * sub, ggml_tensor * ids, ggml_tensor * neg) {
    const int64_t n_vocab = neg->ne[0];
    const int64_t n       = sub->ne[1];
    if (n == 1) {
        ggml_tensor * full = ggml_reshape_2d(ctx, ggml_dup(ctx, neg), 1, n_vocab);
        full = ggml_set_rows(ctx, full, ggml_reshape_2d(ctx, sub, 1, sub->ne[0]), ids);
        return ggml_reshape_2d(ctx, full, n_vocab, 1);
    }
    // the token axis becomes the row axis, so one set_rows places every draft row's logits
    ggml_tensor * full = ggml_repeat_4d(ctx, ggml_reshape_2d(ctx, neg, 1, n_vocab), n, n_vocab, 1, 1);
    full = ggml_set_rows(ctx, full, ggml_cont(ctx, ggml_transpose(ctx, sub)), ids);
    return ggml_cont(ctx, ggml_transpose(ctx, full));
}
