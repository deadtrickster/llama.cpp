// An elementwise op of a split tensor and a mirrored one of the same extent on the split axis: each device's op reads
// its slice of the mirrored source. The shape is the DSpark markov head's logits add: a logits matmul split along the
// vocabulary (uneven extents) plus a mirrored bias. Runs on two CPU devices; every output must equal the single-device
// graph bit for bit.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int64_t K  = 32;
constexpr int64_t T  = 5;
constexpr int64_t V  = 65; // not divisible by 2: 35 + 30
constexpr int64_t V0 = 35;
constexpr int64_t V1 = V - V0;

ggml_backend_meta_split_state get_split(const ggml_tensor * t, void *) {
    ggml_backend_meta_split_state st = {};
    st.n_segments = 1;
    st.nr[0]      = 1;
    if (strcmp(t->name, "w_head") == 0) {
        st.axis  = GGML_BACKEND_SPLIT_AXIS_1;
        st.ne[0] = V0;
        st.ne[1] = V1;
    } else {
        st.axis  = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    }
    return st;
}

struct inputs {
    ggml_tensor * x, * w, * bias, * bcol, * bias_t;
};

// o0  add(base, bias)                 split axis 0, mirrored source
// o1  add(view(base), bias)           the logits are read through a view
// o2  add(view(base, 1 row down), view(bias, 1 row down))
// o3  add(base, bias_col)             mirrored source broadcast over the other dim
// o4  mul(base, bias)
// o5  add(mm2, bias_t)                split axis 1, mirrored source
// o6  mul(mm2, bias_t)
std::vector<ggml_tensor *> build(ggml_context * ctx, ggml_cgraph * gf, const inputs & in) {
    ggml_tensor * base   = ggml_mul_mat(ctx, in.w, in.x);             // [V, T], axis 0
    ggml_tensor * bias   = ggml_scale(ctx, in.bias, 1.0f);            // [V, T] mirror
    ggml_tensor * bcol   = ggml_scale(ctx, in.bcol, 1.0f);            // [V, 1] mirror
    ggml_tensor * mm2    = ggml_mul_mat(ctx, in.x, in.w);             // [T, V], axis 1
    ggml_tensor * bias_t = ggml_scale(ctx, in.bias_t, 1.0f);          // [T, V] mirror

    ggml_tensor * o0 = ggml_add(ctx, base, bias);
    ggml_tensor * o1 = ggml_add(ctx, ggml_view_2d(ctx, base, V, T, base->nb[1], 0), bias);
    ggml_tensor * o2 = ggml_add(ctx,
            ggml_view_2d(ctx, base, V, T - 1, base->nb[1], base->nb[1]),
            ggml_view_2d(ctx, bias, V, T - 1, bias->nb[1], bias->nb[1]));
    ggml_tensor * o3 = ggml_add(ctx, base, bcol);
    ggml_tensor * o4 = ggml_mul(ctx, base, bias);
    ggml_tensor * o5 = ggml_add(ctx, mm2, bias_t);
    ggml_tensor * o6 = ggml_mul(ctx, mm2, bias_t);

    std::vector<ggml_tensor *> outs = { o0, o1, o2, o3, o4, o5, o6 };
    for (ggml_tensor * o : outs) {
        ggml_set_output(o);
        ggml_build_forward_expand(gf, o);
    }
    return outs;
}

std::vector<std::vector<float>> run(ggml_backend_t backend) {
    ggml_init_params ip = { 2048 * ggml_tensor_overhead() + ggml_graph_overhead_custom(2048, false), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    inputs in;
    in.x      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
    in.w      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, V);
    in.bias   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, T);
    in.bcol   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, 1);
    in.bias_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, V);
    ggml_set_name(in.w, "w_head");
    for (ggml_tensor * t : { in.x, in.w, in.bias, in.bcol, in.bias_t }) {
        ggml_set_input(t);
    }
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, false);
    std::vector<ggml_tensor *> outs = build(ctx, gf, in);

    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(ga, gf));

    uint64_t rng = 11;
    auto rnd = [&]() {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return (float) ((rng >> 40) & 0xffff) / 65536.0f - 0.5f;
    };
    for (ggml_tensor * t : { in.x, in.w, in.bias, in.bcol, in.bias_t }) {
        std::vector<float> v(ggml_nelements(t));
        for (float & f : v) {
            f = rnd();
        }
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    }

    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    std::vector<std::vector<float>> res;
    for (ggml_tensor * o : outs) {
        std::vector<float> v(ggml_nelements(o));
        ggml_backend_tensor_get(o, v.data(), 0, ggml_nbytes(o));
        res.push_back(v);
    }
    ggml_gallocr_free(ga);
    ggml_free(ctx);
    return res;
}

} // namespace

int main() {
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t cpu_be = ggml_backend_dev_init(cpu, nullptr);
    ggml_backend_dev_t devs[2] = { cpu, cpu };
    ggml_backend_dev_t meta = ggml_backend_meta_device(devs, 2, get_split, nullptr);
    ggml_backend_t meta_be = ggml_backend_dev_init(meta, nullptr);

    const auto ref = run(cpu_be);
    const auto tp  = run(meta_be);

    const char * names[] = { "add axis0", "add view", "add view off", "add bcast", "mul axis0", "add axis1", "mul axis1" };
    int fails = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        const bool same = ref[i].size() == tp[i].size() &&
                          memcmp(ref[i].data(), tp[i].data(), ref[i].size() * sizeof(float)) == 0;
        printf("%-16s %s\n", names[i], same ? "SAME" : "DIFFERENT");
        fails += !same;
    }
    ggml_backend_free(meta_be);
    ggml_backend_free(cpu_be);
    printf("%s\n", fails ? "FAIL" : "OK");
    return fails ? 1 : 0;
}
