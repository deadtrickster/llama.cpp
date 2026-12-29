#include "det-hash.cuh"
#include "fusion.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace {

struct det_record {
    int         idx;
    std::string tag;
    size_t      nbytes;
};

// the queued hashes of one stream: a device slot per record, read back at the flush
struct det_stream {
    cudaStream_t            stream = nullptr;
    int                     device = 0;
    unsigned long long *    slots  = nullptr;
    size_t                  cap    = 0;
    std::vector<det_record> recs;
};

struct det_state {
    std::mutex              mtx;
    FILE *                  out      = nullptr;
    long                    graphs   = 0;
    long                    max_graphs = 64;
    std::vector<det_stream> streams;
};

det_state & det() {
    static det_state s;
    return s;
}

const char * det_path() {
    static const char * p = getenv("GGML_CUDA_DET_HASH");
    return p != nullptr && p[0] != '\0' && strcmp(p, "0") != 0 ? p : nullptr;
}

constexpr size_t DET_SLOTS = 1 << 16;

// sum over 32-bit words of a mix of (word, index): order free, so the atomics give the same value every run
__global__ void det_hash_kernel(const uint8_t * __restrict__ p, size_t n, unsigned long long * __restrict__ out) {
    const size_t n4  = n / 4;
    unsigned long long acc = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i <= n4; i += (size_t) gridDim.x * blockDim.x) {
        uint32_t w = 0;
        if (i < n4) {
            w = reinterpret_cast<const uint32_t *>(p)[i];
        } else {
            for (size_t b = 4 * n4; b < n; ++b) {
                w |= (uint32_t) p[b] << (8 * (b - 4 * n4));
            }
        }
        unsigned long long z = ((unsigned long long) w << 32 | (unsigned long long) (i & 0xffffffffu)) + 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        acc += z ^ (z >> 31);
    }
    atomicAdd(out, acc);
}

det_stream & det_stream_for(ggml_backend_cuda_context & ctx) {
    det_state &  s  = det();
    cudaStream_t st = ctx.stream();
    for (det_stream & d : s.streams) {
        if (d.stream == st) {
            return d;
        }
    }
    s.streams.emplace_back();
    det_stream & d = s.streams.back();
    d.stream       = st;
    d.device       = ctx.device;
    CUDA_CHECK(cudaMalloc((void **) &d.slots, DET_SLOTS * sizeof(unsigned long long)));
    d.cap = DET_SLOTS;
    return d;
}

} // namespace

bool ggml_cuda_det_hash_on() {
    return det_path() != nullptr;
}

void ggml_cuda_det_hash_bytes(ggml_backend_cuda_context & ctx, const void * p, size_t n, int idx, const char * tag) {
    if (!ggml_cuda_det_hash_on() || p == nullptr) {
        return;
    }
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &status));
    if (status != cudaStreamCaptureStatusNone) {
        return;
    }
    det_state &                 s = det();
    std::lock_guard<std::mutex> lock(s.mtx);
    if (s.graphs >= s.max_graphs) {
        return;
    }
    det_stream & d = det_stream_for(ctx);
    if (d.recs.size() >= d.cap) {
        return;
    }
    unsigned long long * slot = d.slots + d.recs.size();
    CUDA_CHECK(cudaMemsetAsync(slot, 0, sizeof(*slot), ctx.stream()));
    det_hash_kernel<<<128, 256, 0, ctx.stream()>>>((const uint8_t *) p, n, slot);
    CUDA_CHECK(cudaGetLastError());
    d.recs.push_back({ idx, tag, n });
}

void ggml_cuda_det_hash_node(ggml_backend_cuda_context & ctx, const ggml_tensor * t, int idx) {
    if (!ggml_cuda_det_hash_on() || t == nullptr || t->data == nullptr) {
        return;
    }
    std::string tag = std::string(ggml_op_desc(t)) + " " + t->name;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        tag += (i == 0 ? " [" : ",") + std::to_string(t->ne[i]);
    }
    tag += "]";
    ggml_cuda_det_hash_bytes(ctx, t->data, ggml_nbytes(t), idx, tag.c_str());
}

void ggml_cuda_det_hash_flush(ggml_backend_cuda_context & ctx) {
    if (!ggml_cuda_det_hash_on()) {
        return;
    }
    det_state &                 s = det();
    std::lock_guard<std::mutex> lock(s.mtx);
    bool any = false;
    for (const det_stream & e : s.streams) {
        any = any || (e.device == ctx.device && !e.recs.empty());
    }
    if (!any) {
        return;
    }
    if (s.out == nullptr) {
        const char * cap = getenv("GGML_CUDA_DET_HASH_GRAPHS");
        s.max_graphs     = cap != nullptr ? atol(cap) : 64;
        s.out            = fopen(det_path(), "w");
        if (s.out == nullptr) {
            GGML_LOG_WARN("%s: cannot open %s, hashes dropped\n", __func__, det_path());
            s.graphs = s.max_graphs;
        }
    }
    // every stream of the device: a region on a side stream records there
    for (det_stream & d : s.streams) {
        if (d.device != ctx.device || d.recs.empty()) {
            continue;
        }
        std::vector<unsigned long long> h(d.recs.size());
        CUDA_CHECK(cudaMemcpyAsync(h.data(), d.slots, h.size() * sizeof(h[0]), cudaMemcpyDeviceToHost, d.stream));
        CUDA_CHECK(cudaStreamSynchronize(d.stream));
        for (size_t k = 0; k < h.size() && s.out != nullptr; ++k) {
            const det_record & r = d.recs[k];
            fprintf(s.out, "g%ld dev%d n%d %016llx %zu %s\n", s.graphs, d.device, r.idx, h[k], r.nbytes, r.tag.c_str());
        }
        d.recs.clear();
    }
    if (s.out != nullptr) {
        fflush(s.out);
    }
    ++s.graphs;
}

void ggml_cuda_det_hash_group_srcs(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i, int n_skip) {
    static const bool on = getenv("GGML_CUDA_DET_HASH_SRCS") != nullptr && atoi(getenv("GGML_CUDA_DET_HASH_SRCS")) != 0;
    if (!on || !ggml_cuda_det_hash_on()) {
        return;
    }
    auto in_group = [&](const ggml_tensor * t) {
        for (int j = i; j <= i + n_skip; ++j) {
            if (cgraph->nodes[j] == t) {
                return true;
            }
        }
        return false;
    };
    for (int j = i; j <= i + n_skip; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor * src = node->src[k];
            if (src == nullptr || src->data == nullptr || in_group(src)) {
                continue;
            }
            std::string tag = "src(" + std::to_string(j) + "." + std::to_string(k) + ") " + src->name;
            ggml_cuda_det_hash_bytes(ctx, src->data, ggml_nbytes(src), i + n_skip, tag.c_str());
        }
    }
}

void ggml_cuda_fusion_overlap_audit(const ggml_cgraph * cgraph, int i, int n_skip) {
    static const bool on = getenv("GGML_CUDA_FUSION_OVERLAP_AUDIT") != nullptr && atoi(getenv("GGML_CUDA_FUSION_OVERLAP_AUDIT")) != 0;
    if (!on) {
        return;
    }
    static std::mutex                 mtx;
    static std::map<std::string, int> seen;
    auto in_group = [&](const ggml_tensor * t) {
        for (int j = i; j <= i + n_skip; ++j) {
            if (cgraph->nodes[j] == t) {
                return true;
            }
        }
        return false;
    };
    std::string sig;
    for (int j = i; j <= i + n_skip; ++j) {
        sig += std::string(j > i ? "," : "") + ggml_op_desc(cgraph->nodes[j]);
    }
    std::string hits;
    for (int j = i; j <= i + n_skip; ++j) {
        const ggml_tensor * w = cgraph->nodes[j];
        if (w->data == nullptr || w->buffer == nullptr || w->view_src != nullptr) {
            continue;
        }
        for (int q = i; q <= i + n_skip; ++q) {
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                const ggml_tensor * src = cgraph->nodes[q]->src[k];
                if (src == nullptr || src->data == nullptr || src->buffer == nullptr || in_group(src) ||
                    !ggml_cuda_tensors_overlap(w, src)) {
                    continue;
                }
                const bool same = src->data == w->data && ggml_nbytes(src) == ggml_nbytes(w);
                hits += " [" + std::to_string(j - i) + ":" + w->name + (same ? " == " : " ~ ") + std::to_string(q - i) + "." +
                        std::to_string(k) + ":" + src->name + "]";
            }
        }
    }
    if (hits.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lock(mtx);
    if (seen[sig]++ < 3) {
        fprintf(stderr, "fusion-overlap: %s rows %lld:%s\n", sig.c_str(), (long long) cgraph->nodes[i + n_skip]->ne[1], hits.c_str());
    }
}
