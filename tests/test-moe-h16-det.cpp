// Repeatability of qwen4exp's MoE FFN in the LLAMA_QWEN4EXP_SHEXP_FIRST order on one GPU: the shared expert and its
// gate ahead of the routed experts, then the router-weighted sum, the gated MUL and the ffn_out ADD, for several
// layers. Every run must give the same output bits.
//
//   --runs N       runs per context (default 5)
//   --contexts C   C backend instances on the same device, each on its own thread and streams (default 1)
//   --poison       fill the compute buffers with a different byte before each run, so a read of memory that the
//                  run never wrote shows up as a changed output
//   --layers L --tokens T --experts E
//
// The MoE kernel flags come from the environment; GGML_HIP_MOE_F16, _F16_D16, _GUFO and _GUFO_H16 default to 1 here.
// Exit 0 when every output matches, 1 when one differs, 77 when there is no GPU.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

struct opts {
    int     runs     = 5;
    int     contexts = 1;
    bool    poison   = false;
    int     layers   = 4;
    int64_t tokens   = 512;
    int64_t experts  = 64;
};

// production shapes of the darwin MoE layer (qwen4exp): 2560 wide, 512 per expert, 10 experts per token
constexpr int64_t N_EMBD = 2560;
constexpr int64_t N_FF   = 512;
constexpr int64_t N_USED = 10;

struct layer_w {
    ggml_tensor * sh_up;
    ggml_tensor * sh_gate;
    ggml_tensor * sh_down;
    ggml_tensor * sh_gi;   // [n_embd, 1] f32, the shared expert's gate
    ggml_tensor * router;  // [n_embd, E] f32
    ggml_tensor * up;
    ggml_tensor * gate;
    ggml_tensor * down;
};

uint64_t fnv1a(const void * p, size_t n) {
    const uint8_t * b = (const uint8_t *) p;
    uint64_t        h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct rng {
    uint64_t s;
    float next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (float) ((s >> 40) & 0xFFFFFF) / (float) 0xFFFFFF * 2.0f - 1.0f;
    }
};

void fill(ggml_tensor * t, uint64_t seed, float scale) {
    rng r{ seed * 0x9E3779B97F4A7C15ULL + 1 };
    const int64_t n = ggml_nelements(t);
    std::vector<float> f(n);
    for (int64_t i = 0; i < n; ++i) {
        f[i] = r.next() * scale;
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, f.data(), 0, ggml_nbytes(t));
        return;
    }
    std::vector<uint8_t> q(ggml_nbytes(t));
    const int64_t        n_per_row = t->ne[0];
    ggml_quantize_chunk(t->type, f.data(), q.data(), 0, n / n_per_row, n_per_row, nullptr);
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
}

// the FFN of one layer in the SHEXP_FIRST node order, as qwen4exp builds it and as the fusions expect it
ggml_tensor * build_layer(ggml_context * ctx, ggml_cgraph * gf, const layer_w & w, ggml_tensor * x, int64_t n) {
    ggml_tensor * su  = ggml_mul_mat(ctx, w.sh_up, x);
    ggml_tensor * sg  = ggml_mul_mat(ctx, w.sh_gate, x);
    ggml_tensor * shx = ggml_mul_mat(ctx, w.sh_down, ggml_swiglu_split(ctx, sg, su));
    ggml_tensor * sig = ggml_sigmoid(ctx, ggml_mul_mat(ctx, w.sh_gi, x));
    ggml_build_forward_expand(gf, shx);
    ggml_build_forward_expand(gf, sig);

    ggml_tensor * probs   = ggml_soft_max(ctx, ggml_mul_mat(ctx, w.router, x));          // [E, n]
    ggml_tensor * ids     = ggml_argsort_top_k(ctx, probs, N_USED);                       // [n_used, n]
    ggml_tensor * weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, probs->ne[0], n), ids); // [1, n_used, n]

    ggml_tensor * x3   = ggml_reshape_3d(ctx, x, N_EMBD, 1, n);
    ggml_tensor * up   = ggml_mul_mat_id(ctx, w.up, x3, ids);
    ggml_tensor * gate = ggml_mul_mat_id(ctx, w.gate, x3, ids);
    ggml_tensor * glu  = ggml_swiglu_split(ctx, gate, up);
    ggml_tensor * out  = ggml_mul_mat_id(ctx, w.down, glu, ids);                           // [n_embd, n_used, n]

    ggml_tensor * weighted = ggml_mul(ctx, out, weights);
    ggml_build_forward_expand(gf, weighted);
    std::vector<ggml_tensor *> views(N_USED);
    for (int64_t e = 0; e < N_USED; ++e) {
        views[e] = ggml_view_2d(ctx, weighted, N_EMBD, n, weighted->nb[2], e * weighted->nb[1]);
        ggml_build_forward_expand(gf, views[e]);
    }
    ggml_tensor * sum = views[0];
    for (int64_t e = 1; e < N_USED; ++e) {
        sum = ggml_add(ctx, sum, views[e]);
        ggml_build_forward_expand(gf, sum);
    }
    ggml_tensor * ffn = ggml_add(ctx, sum, ggml_mul(ctx, shx, sig));
    return ggml_rms_norm(ctx, ggml_add(ctx, x, ffn), 1e-6f);
}

struct model {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<layer_w>  layers;
};

bool model_init(model & m, ggml_backend_t gpu, const opts & o) {
    ggml_init_params ip = { (size_t) o.layers * 8 * ggml_tensor_overhead() + 1024, nullptr, true };
    m.ctx = ggml_init(ip);
    for (int il = 0; il < o.layers; ++il) {
        layer_w w;
        w.sh_up   = ggml_new_tensor_2d(m.ctx, GGML_TYPE_Q8_0, N_EMBD, N_FF);
        w.sh_gate = ggml_new_tensor_2d(m.ctx, GGML_TYPE_Q8_0, N_EMBD, N_FF);
        w.sh_down = ggml_new_tensor_2d(m.ctx, GGML_TYPE_Q8_0, N_FF, N_EMBD);
        w.sh_gi   = ggml_new_tensor_2d(m.ctx, GGML_TYPE_F32, N_EMBD, 1);
        w.router  = ggml_new_tensor_2d(m.ctx, GGML_TYPE_F32, N_EMBD, o.experts);
        w.up      = ggml_new_tensor_3d(m.ctx, GGML_TYPE_Q4_K, N_EMBD, N_FF, o.experts);
        w.gate    = ggml_new_tensor_3d(m.ctx, GGML_TYPE_Q4_K, N_EMBD, N_FF, o.experts);
        w.down    = ggml_new_tensor_3d(m.ctx, GGML_TYPE_Q5_1, N_FF, N_EMBD, o.experts);
        m.layers.push_back(w);
    }
    m.buf = ggml_backend_alloc_ctx_tensors(m.ctx, gpu);
    if (m.buf == nullptr) {
        return false;
    }
    ggml_backend_buffer_set_usage(m.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    uint64_t seed = 1;
    for (const layer_w & w : m.layers) {
        fill(w.sh_up, seed++, 0.05f);
        fill(w.sh_gate, seed++, 0.05f);
        fill(w.sh_down, seed++, 0.05f);
        fill(w.sh_gi, seed++, 0.05f);
        fill(w.router, seed++, 0.2f);
        fill(w.up, seed++, 0.05f);
        fill(w.gate, seed++, 0.05f);
        fill(w.down, seed++, 0.05f);
    }
    return true;
}

// one backend instance: its own streams, scheduler and graph
struct runner {
    ggml_backend_t       gpu   = nullptr;
    ggml_backend_t       cpu   = nullptr;
    ggml_backend_sched_t sched = nullptr;
    ggml_context *       ctx   = nullptr;
    ggml_cgraph *        gf    = nullptr;
    ggml_tensor *        x     = nullptr;
    ggml_tensor *        out   = nullptr;
    std::vector<uint64_t> hashes;
    std::string           error;
};

void runner_run(runner & r, ggml_backend_dev_t dev, const model & m, const opts & o, int id) {
    r.gpu = ggml_backend_dev_init(dev, nullptr);
    r.cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (r.gpu == nullptr || r.cpu == nullptr) {
        r.error = "backend init failed";
        return;
    }
    const size_t     graph_size = 4096;
    ggml_init_params ip = { graph_size * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false), nullptr, true };
    r.ctx = ggml_init(ip);
    r.gf  = ggml_new_graph_custom(r.ctx, graph_size, false);
    r.x   = ggml_new_tensor_2d(r.ctx, GGML_TYPE_F32, N_EMBD, o.tokens);
    ggml_set_input(r.x);
    ggml_tensor * cur = r.x;
    for (const layer_w & w : m.layers) {
        cur = build_layer(r.ctx, r.gf, w, cur, o.tokens);
    }
    r.out = cur;
    ggml_set_output(r.out);
    ggml_build_forward_expand(r.gf, r.out);

    ggml_backend_t backends[2] = { r.gpu, r.cpu };
    r.sched = ggml_backend_sched_new(backends, nullptr, 2, graph_size, false, false);

    std::vector<float> xin(ggml_nelements(r.x));
    rng                g{ 0xC0FFEE };
    for (float & v : xin) {
        v = g.next();
    }
    std::vector<uint8_t> host(ggml_nbytes(r.out));
    for (int run = 0; run < o.runs; ++run) {
        ggml_backend_sched_reset(r.sched);
        if (!ggml_backend_sched_alloc_graph(r.sched, r.gf)) {
            r.error = "graph alloc failed";
            return;
        }
        if (o.poison) {
            std::set<ggml_backend_buffer_t> bufs;
            for (int i = 0; i < ggml_graph_n_nodes(r.gf); ++i) {
                ggml_tensor * t = ggml_graph_node(r.gf, i);
                if (t->buffer != nullptr && t->buffer != m.buf) {
                    bufs.insert(t->buffer);
                }
            }
            for (ggml_backend_buffer_t b : bufs) {
                ggml_backend_buffer_clear(b, (uint8_t) (0x11 * (run + 1) + 0x40 * id));
            }
        }
        ggml_backend_tensor_set(r.x, xin.data(), 0, ggml_nbytes(r.x));
        if (ggml_backend_sched_graph_compute(r.sched, r.gf) != GGML_STATUS_SUCCESS) {
            r.error = "compute failed";
            return;
        }
        ggml_backend_tensor_get(r.out, host.data(), 0, host.size());
        r.hashes.push_back(fnv1a(host.data(), host.size()));
    }
}

void runner_free(runner & r) {
    if (r.sched) {
        ggml_backend_sched_free(r.sched);
    }
    if (r.ctx) {
        ggml_free(r.ctx);
    }
    if (r.gpu) {
        ggml_backend_free(r.gpu);
    }
    if (r.cpu) {
        ggml_backend_free(r.cpu);
    }
}

bool parse(int argc, char ** argv, opts & o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](int64_t & v) {
            if (i + 1 >= argc) {
                return false;
            }
            v = atoll(argv[++i]);
            return true;
        };
        int64_t v = 0;
        if (a == "--poison") {
            o.poison = true;
        } else if (a == "--runs" && next(v)) {
            o.runs = (int) v;
        } else if (a == "--contexts" && next(v)) {
            o.contexts = (int) v;
        } else if (a == "--layers" && next(v)) {
            o.layers = (int) v;
        } else if (a == "--tokens" && next(v)) {
            o.tokens = v;
        } else if (a == "--experts" && next(v)) {
            o.experts = v;
        } else {
            fprintf(stderr, "usage: %s [--runs N] [--contexts C] [--poison] [--layers L] [--tokens T] [--experts E]\n", argv[0]);
            return false;
        }
    }
    return o.runs > 0 && o.contexts > 0 && o.layers > 0 && o.tokens > 0 && o.experts >= N_USED;
}

} // namespace

int main(int argc, char ** argv) {
    opts o;
    if (!parse(argc, argv, o)) {
        return 2;
    }
    // the production MoE route unless the caller set the flags
    for (const char * f : { "GGML_HIP_MOE_F16", "GGML_HIP_MOE_F16_D16", "GGML_HIP_MOE_GUFO", "GGML_HIP_MOE_GUFO_H16" }) {
        setenv(f, "1", 0);
    }
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && dev == nullptr; ++i) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            dev = ggml_backend_dev_get(i);
        }
    }
    if (dev == nullptr) {
        printf("test-moe-h16-det: SKIP (no GPU device)\n");
        return 77;
    }

    ggml_backend_t loader = ggml_backend_dev_init(dev, nullptr);
    model          m;
    if (loader == nullptr || !model_init(m, loader, o)) {
        fprintf(stderr, "test-moe-h16-det: weight allocation failed\n");
        return 1;
    }

    std::vector<runner>      rs(o.contexts);
    std::vector<std::thread> th;
    for (int c = 0; c < o.contexts; ++c) {
        th.emplace_back(runner_run, std::ref(rs[c]), dev, std::cref(m), std::cref(o), c);
    }
    for (std::thread & t : th) {
        t.join();
    }

    bool     ok   = true;
    uint64_t want = 0;
    bool     have = false;
    for (int c = 0; c < o.contexts; ++c) {
        if (!rs[c].error.empty()) {
            fprintf(stderr, "context %d: %s\n", c, rs[c].error.c_str());
            ok = false;
        }
        for (size_t k = 0; k < rs[c].hashes.size(); ++k) {
            const uint64_t h = rs[c].hashes[k];
            printf("context %d run %zu hash %016" PRIx64 "\n", c, k, h);
            if (!have) {
                want = h;
                have = true;
            }
            ok = ok && h == want;
        }
        runner_free(rs[c]);
    }
    printf("test-moe-h16-det: %s (layers %d, tokens %" PRId64 ", experts %" PRId64 ", runs %d, contexts %d%s) first %016" PRIx64 "\n",
           ok ? "OK" : "FAIL: outputs differ", o.layers, o.tokens, o.experts, o.runs, o.contexts, o.poison ? ", poison" : "",
           want);

    ggml_backend_buffer_free(m.buf);
    ggml_free(m.ctx);
    ggml_backend_free(loader);
    return ok ? 0 : 1;
}
