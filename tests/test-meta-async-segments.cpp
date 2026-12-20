// The meta backend's async tensor get/set must give the same bytes as the sync buffer path for segmented
// split layouts (fused tensors: several segments, or a segment repeated nr times), including row offsets.
// Runs on two CPU devices; the CPU backend has no async copy, so this checks the layout walk, not overlap.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct split_cfg {
    ggml_backend_meta_split_state st;
};

ggml_backend_meta_split_state get_split(const ggml_tensor * t, void * ud) {
    (void) t;
    return ((split_cfg *) ud)->st;
}

int check(const char * name, ggml_type type, const int64_t ne[4], const ggml_backend_meta_split_state & st) {
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[2] = { cpu, cpu };
    split_cfg cfg = { st };
    ggml_backend_dev_t meta = ggml_backend_meta_device(devs, 2, get_split, &cfg);
    ggml_backend_t backend = ggml_backend_dev_init(meta, nullptr);
    if (!backend) {
        fprintf(stderr, "%s: no meta backend\n", name);
        return 1;
    }

    ggml_init_params ip = { ggml_tensor_overhead() * 4, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t = ggml_new_tensor_4d(ctx, type, ne[0], ne[1], ne[2], ne[3]);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(meta));
    if (!buf) {
        fprintf(stderr, "%s: alloc failed\n", name);
        return 1;
    }

    const size_t n = ggml_nbytes(t);
    std::mt19937 rng(1234);
    std::vector<uint8_t> a(n), b(n), c(n);
    for (auto & x : a) { x = (uint8_t) rng(); }
    for (auto & x : b) { x = (uint8_t) rng(); }

    int fails = 0;
    const int    row_dim    = st.axis == GGML_BACKEND_SPLIT_AXIS_0 ? 1 : 2;
    const size_t row_stride = t->nb[row_dim];

    // sync set, async get, whole tensor and a row window
    ggml_backend_tensor_set(t, a.data(), 0, n);
    std::fill(c.begin(), c.end(), 0);
    ggml_backend_tensor_get_async(backend, t, c.data(), 0, n);
    ggml_backend_synchronize(backend);
    fails += memcmp(a.data(), c.data(), n) != 0;

    std::fill(c.begin(), c.end(), 0);
    ggml_backend_tensor_get_async(backend, t, c.data(), row_stride, row_stride);
    ggml_backend_synchronize(backend);
    fails += memcmp(a.data() + row_stride, c.data(), row_stride) != 0;

    // async set, sync get
    ggml_backend_tensor_set_async(backend, t, b.data(), 0, n);
    ggml_backend_synchronize(backend);
    ggml_backend_tensor_get(t, c.data(), 0, n);
    fails += memcmp(b.data(), c.data(), n) != 0;

    // async set of one row window leaves the other rows alone
    ggml_backend_tensor_set_async(backend, t, a.data() + row_stride, row_stride, row_stride);
    ggml_backend_synchronize(backend);
    ggml_backend_tensor_get(t, c.data(), 0, n);
    std::vector<uint8_t> want = b;
    memcpy(want.data() + row_stride, a.data() + row_stride, row_stride);
    fails += memcmp(want.data(), c.data(), n) != 0;

    printf("%s: %s\n", name, fails ? "FAIL" : "ok");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return fails != 0;
}

ggml_backend_meta_split_state make(ggml_backend_meta_split_axis axis, std::initializer_list<std::pair<std::pair<int64_t, int64_t>, uint32_t>> segs) {
    ggml_backend_meta_split_state st = {};
    st.axis = axis;
    uint32_t s = 0;
    for (const auto & seg : segs) {
        st.ne[s*2 + 0] = seg.first.first;
        st.ne[s*2 + 1] = seg.first.second;
        st.nr[s]       = seg.second;
        s++;
    }
    st.n_segments = s;
    return st;
}

} // namespace

int main() {
    ggml_backend_load_all();
    int fails = 0;
    {
        // axis 0, a 6-wide segment then a 3-wide one repeated twice: 6 + 3*2 = 12 columns
        const int64_t ne[4] = { 12, 5, 1, 1 };
        fails += check("axis0 segments f32", GGML_TYPE_F32, ne, make(GGML_BACKEND_SPLIT_AXIS_0, { { { 4, 2 }, 1 }, { { 2, 1 }, 2 } }));
    }
    {
        // axis 0, uneven per-device widths including an empty share
        const int64_t ne[4] = { 10, 3, 1, 1 };
        fails += check("axis0 empty share f16", GGML_TYPE_F16, ne, make(GGML_BACKEND_SPLIT_AXIS_0, { { { 6, 0 }, 1 }, { { 1, 1 }, 2 } }));
    }
    {
        // axis 1 over a 3D tensor: rows are the ne[2] slices
        const int64_t ne[4] = { 4, 9, 3, 1 };
        fails += check("axis1 segments f32", GGML_TYPE_F32, ne, make(GGML_BACKEND_SPLIT_AXIS_1, { { { 2, 1 }, 1 }, { { 1, 2 }, 2 } }));
    }
    return fails ? 1 : 0;
}
