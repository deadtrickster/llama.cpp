#pragma once

#include <algorithm>
#include <cstdlib>
#include <thread>
#include <vector>

#include "ggml.h" // for ggml_log_level

#include <string>
#include <type_traits>
#include <vector>

#ifdef __GNUC__
#    if defined(__MINGW32__) && !defined(__clang__)
#        define LLAMA_ATTRIBUTE_FORMAT(...) __attribute__((format(gnu_printf, __VA_ARGS__)))
#    else
#        define LLAMA_ATTRIBUTE_FORMAT(...) __attribute__((format(printf, __VA_ARGS__)))
#    endif
#else
#    define LLAMA_ATTRIBUTE_FORMAT(...)
#endif

//
// logging
//

LLAMA_ATTRIBUTE_FORMAT(2, 3)
void llama_log_internal        (ggml_log_level level, const char * format, ...);
void llama_log_callback_default(ggml_log_level level, const char * text, void * user_data);

#define LLAMA_LOG(...)       llama_log_internal(GGML_LOG_LEVEL_NONE , __VA_ARGS__)
#define LLAMA_LOG_INFO(...)  llama_log_internal(GGML_LOG_LEVEL_INFO , __VA_ARGS__)
#define LLAMA_LOG_WARN(...)  llama_log_internal(GGML_LOG_LEVEL_WARN , __VA_ARGS__)
#define LLAMA_LOG_ERROR(...) llama_log_internal(GGML_LOG_LEVEL_ERROR, __VA_ARGS__)
#define LLAMA_LOG_DEBUG(...) llama_log_internal(GGML_LOG_LEVEL_DEBUG, __VA_ARGS__)
#define LLAMA_LOG_CONT(...)  llama_log_internal(GGML_LOG_LEVEL_CONT , __VA_ARGS__)

//
// helpers
//

// LLAMA_MASK_ROWLIM (default 1): the 0/-inf attention masks that are ranges are row-limit tensors
// (one or a few ints per row) instead of dense [n_kv, rows] values; 0 restores the dense masks for the
// GPU A/B and rollback
bool llm_mask_rowlim();

template <typename T>
struct no_init {
    T value;
    no_init() = default;
};

template <typename dst_t, typename src_t>
static inline dst_t llama_cast(src_t v) {
    if constexpr (std::is_same_v<src_t, dst_t>) {
        return v;
    } else if constexpr (std::is_same_v<src_t, ggml_fp16_t> && std::is_same_v<dst_t, float>) {
        return ggml_fp16_to_fp32(v);
    } else if constexpr (std::is_same_v<src_t, float> && std::is_same_v<dst_t, ggml_fp16_t>) {
        return ggml_fp32_to_fp16(v);
    } else {
        static_assert(std::is_same_v<dst_t, void>, "unsupported type combination");
    }
}

static inline ggml_tensor * llama_mul_mat_hadamard(
        ggml_context * ctx,
        ggml_tensor * cur,
        ggml_tensor * rot) {
    const auto n = rot->ne[0];

    ggml_tensor * res;

    if (!ggml_is_contiguous(cur)) {
        res = ggml_cont_2d(ctx, cur, n, ggml_nelements(cur)/n);
    } else {
        res = ggml_reshape_2d(ctx, cur, n, ggml_nelements(cur)/n);
    }
    res = ggml_mul_mat(ctx, rot, res);
    ggml_mul_mat_set_hint(res, GGML_HINT_SRC0_IS_HADAMARD);
    res = ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);

    return res;
}

// Prefetch the host pages needed to gather these rows.
void llama_prefetch_rows(const ggml_tensor * tensor, const int32_t * rows, size_t n_rows);

// LLAMA_ENGRAM_AHEAD=1: rows of a coming batch get their readahead advice now, on a worker the caller never waits for
bool llama_prefetch_ahead_enabled();
void llama_prefetch_rows_ahead(const ggml_tensor * tensor, const int32_t * rows, size_t n_rows);

struct time_meas {
    time_meas(int64_t & t_acc, bool disable = false);
    ~time_meas();

    const int64_t t_start_us;

    int64_t & t_acc;
};

template <typename T>
struct buffer_view {
    T * data;
    size_t size = 0;

    bool has_data() const {
        return data && size > 0;
    }
};

void replace_all(std::string & s, const std::string & search, const std::string & replace);

// TODO: rename to llama_format ?
LLAMA_ATTRIBUTE_FORMAT(1, 2)
std::string format(const char * fmt, ...);

// LLAMA_INPUT_THREADS=N: host masks are filled by N threads, a row range each, with fill_n instead of a
// per-element select. 0 (default) keeps the serial per-element loop. The result is the same bytes
inline int llama_input_threads() {
    static const int n = [] {
        const char * env = getenv("LLAMA_INPUT_THREADS");
        return env ? std::max(0, atoi(env)) : 0;
    }();
    return n;
}

template <typename F>
inline void llama_parallel_rows(int64_t n_rows, int n_threads, F && fn) {
    if (n_threads <= 1 || n_rows < 2*n_threads) {
        fn(0, n_rows);
        return;
    }
    std::vector<std::thread> workers;
    const int64_t chunk = (n_rows + n_threads - 1)/n_threads;
    for (int t = 1; t < n_threads; ++t) {
        const int64_t r0 = t*chunk;
        const int64_t r1 = std::min(n_rows, r0 + chunk);
        if (r0 < r1) {
            workers.emplace_back([&fn, r0, r1] { fn(r0, r1); });
        }
    }
    fn(0, std::min(n_rows, chunk));
    for (auto & w : workers) {
        w.join();
    }
}

// LLAMA_HOST_PROF: on while a profiled decode runs on this thread; inputs append their sub-phase times here
extern thread_local bool          llama_hp_active;
extern thread_local std::string   llama_hp_detail;
void llama_hp_lap(int64_t & t, const char * what);

std::string llama_format_tensor_shape(const std::vector<int64_t> & ne);
std::string llama_format_tensor_shape(const struct ggml_tensor * t);

// arrays are rendered only until the result is longer than max_len
std::string gguf_kv_to_str(const struct gguf_context * ctx_gguf, int i, size_t max_len = SIZE_MAX);
