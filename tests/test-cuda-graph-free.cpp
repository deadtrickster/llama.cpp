// A captured device graph bakes the device addresses of its tensors. A device buffer freed while graphs captured on
// the device exist (the KV pool of a resize does exactly that) must drop them, so that the next compute of each
// graph captures again instead of updating an executable whose nodes may keep the freed address. The graphs of every
// context of the device go, whichever one allocated the buffer. Needs a CUDA or HIP device (ctest skips with 77).

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); exit(1); } } while (0)

typedef size_t (*captured_graph_count_t)(ggml_backend_t);

static constexpr int N = 4096;

struct graph {
    ggml_context * ctx = nullptr;
    ggml_tensor  * a   = nullptr;
    ggml_tensor  * one = nullptr;
    ggml_tensor  * b   = nullptr;
    ggml_cgraph  * gf  = nullptr;
    ggml_backend_buffer_t buf = nullptr;

    // b = a + one, every tensor in one buffer of the backend. F32: the CUDA/HIP add kernel takes no integer types.
    void build() {
        ctx = ggml_init({ size_t(4*ggml_tensor_overhead()) + ggml_graph_overhead_custom(16, false) + 4096, nullptr, true });
        CHECK(ctx != nullptr, "ggml_init failed");
        a   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
        one = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
        b   = ggml_add(ctx, a, one);
        ggml_set_name(a, "a");
        ggml_set_name(one, "one");
        ggml_set_name(b, "b");
        gf = ggml_new_graph_custom(ctx, 16, false);
        ggml_build_forward_expand(gf, b);
    }

    // allocates the tensors in a new buffer and fills the inputs: a[i] = a0 + i*da, one[i] = c
    void alloc(ggml_backend_t backend, int32_t a0, int32_t da, int32_t c) {
        buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        CHECK(buf != nullptr, "allocating the tensors failed");
        std::vector<float> va(N), vc(N, (float) c);
        for (int i = 0; i < N; ++i) {
            va[i] = (float) (a0 + i * da);
        }
        ggml_backend_tensor_set(a, va.data(), 0, N * sizeof(float));
        ggml_backend_tensor_set(one, vc.data(), 0, N * sizeof(float));
    }

    // eager (a new graph), capture, then a replay: each must leave b = a + one
    void run(ggml_backend_t backend, int32_t a0, int32_t da, int32_t c, const char * what) {
        std::vector<float> vb(N);
        for (int step = 0; step < 3; ++step) {
            ggml_backend_graph_compute(backend, gf);
            ggml_backend_synchronize(backend);
            ggml_backend_tensor_get(b, vb.data(), 0, N * sizeof(float));
            for (int i = 0; i < N; ++i) {
                CHECK(vb[i] == (float) (a0 + i * da + c), "%s, step %d: b[%d] = %g, expected %d", what, step, i, vb[i], a0 + i * da + c);
            }
        }
    }

    void free_buf() {
        if (buf) {
            ggml_backend_buffer_free(buf);
            buf = nullptr;
            // the tensors keep the pointers of the freed buffer: the ctx cannot be allocated again until they go,
            // the same clearing a KV pool resize does before it rebuilds its views
            a->data = nullptr;
            a->buffer = nullptr;
            one->data = nullptr;
            one->buffer = nullptr;
            b->data = nullptr;
            b->buffer = nullptr;
        }
    }

    void free() {
        free_buf();
        if (ctx) {
            ggml_free(ctx);
            ctx = nullptr;
        }
    }
};

int main() {
    ggml_backend_load_all();

    captured_graph_count_t count = nullptr;
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && dev == nullptr; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU && ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
        captured_graph_count_t fn = (captured_graph_count_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_captured_graph_count");
        if (fn != nullptr) {
            dev = d;
            count = fn;
        }
    }
    if (dev == nullptr) {
        printf("test-cuda-graph-free: SKIP (no CUDA or HIP device)\n");
        return 77;
    }

    ggml_backend_t backend1 = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t backend2 = ggml_backend_dev_init(dev, nullptr);
    CHECK(backend1 && backend2, "backend init failed");

    graph g1, g2;
    g1.build();
    g1.alloc(backend1, 0, 1, 1);
    g1.run(backend1, 0, 1, 1, "first buffer");
    if (count(backend1) == 0) {
        printf("test-cuda-graph-free: SKIP (this device captures no graphs)\n");
        return 77;
    }

    // a graph of another context of the same device, captured on a buffer of its own
    g2.build();
    g2.alloc(backend2, 5, 2, 3);
    g2.run(backend2, 5, 2, 3, "second context");
    CHECK(count(backend2) > 0, "the second context captured no graph");

    // the buffer of the first graph goes: the graphs of both contexts of the device go with it
    g1.free_buf();
    CHECK(count(backend1) == 0, "%zu captured graphs survived the free of their buffer", count(backend1));
    CHECK(count(backend2) == 0, "%zu captured graphs of the other context survived the free", count(backend2));

    // the same tensors in a new buffer, with other values: the graphs are captured again and read the new memory
    g1.alloc(backend1, 100, -1, 7);
    g1.run(backend1, 100, -1, 7, "rebuilt buffer");
    CHECK(count(backend1) > 0, "the rebuilt buffer captured no graph");
    g2.run(backend2, 5, 2, 3, "second context, after the free");

    g1.free();
    g2.free();
    ggml_backend_free(backend1);
    ggml_backend_free(backend2);

    printf("test-cuda-graph-free: OK\n");
    return 0;
}
