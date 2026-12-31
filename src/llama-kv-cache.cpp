#include "llama-kv-cache.h"

#include "llama-state-blob.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

static bool ggml_is_power_of_2(int n) {
    return (n & (n - 1)) == 0;
}

// orthonormal Walsh-Hadamard rotation matrix
// note: res^2 == I
static void ggml_gen_hadamard(ggml_tensor * tensor) {
    assert(tensor->type == GGML_TYPE_F32);

    const int n = tensor->ne[0];

    assert(ggml_is_power_of_2(n));
    assert(tensor->ne[1] == n);
    assert(tensor->ne[2] == 1);
    assert(tensor->ne[3] == 1);

    std::vector<float> data_f32;

    float * data = (float *) tensor->data;

    if (tensor->type != GGML_TYPE_F32) {
        data_f32.resize(n*n);
        data = data_f32.data();
    }

    data[0*n + 0] = 1.0 / sqrtf(n);

    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < s; j++) {
                const float val = data[i*n + j];

                data[(i + s)*n + (j    )] =  val;
                data[(i    )*n + (j + s)] =  val;
                data[(i + s)*n + (j + s)] = -val;
            }
        }
    }

    if (tensor->type != GGML_TYPE_F32) {
        ggml_quantize_chunk(tensor->type, data, tensor->data, 0, 1, n*n, nullptr);
    }
}

//
// llama_kv_cache
//

llama_kv_cache::llama_kv_cache(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share,
               const char * name_tag,
                     bool   is_indexer,
                     bool   vmm,
               const char * mmap_dir,
    const layer_filter_cb & filter_mmap) :
    model(model), hparams(hparams), v_trans(v_trans), vmm(vmm),
    n_seq_max(n_seq_max), n_stream(unified ? 1 : n_seq_max), n_swa(n_swa), is_indexer(is_indexer),
    attn_rot_bufs(no_alloc), swa_type(swa_type), ctxs_bufs(no_alloc),
    other(static_cast<llama_kv_cache *>(mem_other)),
    v_cells_impl(other ? other->v_cells_impl : std::make_shared<llama_kv_cells_vec>()),
    v_cells(*v_cells_impl) {

    // shared cells view the source cache's K/V tensors, so the cell count
    // follows the source allocation: a fitted target can be smaller than the
    // draft default and oversized views would overflow the source tensors
    if (other) {
        const uint32_t size_other = other->get_size();
        if (kv_size != size_other) {
            LLAMA_LOG_WARN("%s: kv_size = %u overridden to %u to match the shared source cache\n", __func__, kv_size, size_other);
            kv_size = size_other;
        }
    }

    const uint32_t n_layer = hparams.n_layer_all;

    // [grow] the cells this cache was built for are the ceiling a grow may reach without copying: the pool is
    // created at its ceiling and shrunk to its floor, so this is what a rebuild has to reserve (see build())
    n_ctx_max = kv_size;

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // [grow] two layouts cannot grow in place: a cache of more than one stream (stream s starts at s*kv_size*ne0,
    // so a longer kv_size moves every stream after the first - n_ctx_resize refuses such a cache anyway) and a
    // transposed V (kv_size elements per embedding row, so a longer kv_size inserts space inside every row). Say so
    // here rather than pay for the one-buffer-per-tensor layout a growable cache needs and never use it
    if (vmm && (n_stream != 1 || v_trans)) {
        LLAMA_LOG_WARN("%s: kv-vmm unavailable: %s; a resize of this cache copies its live rows\n", __func__,
                n_stream != 1 ? "a cache of more than one stream cannot grow in place"
                              : "a transposed V (-fa off) cannot grow in place");
        // both: the parameter, so the rest of this ctor keeps the plain layout, and the member, so a later resize
        // does not try to grow a cache whose buffers were never reserved. Naming the member keeps the two apart -
        // a bare `vmm = false` here would assign the parameter and leave the member saying it can grow
        vmm       = false;
        this->vmm = false;
    }

    // [grow] the tensors of a type whose buffers can grow in place, one context per tensor (and so one buffer per
    // tensor). A grow maps pages at the end of the range it is given, so two tensors that shared a buffer would have
    // to move each other; on their own, every row a tensor holds keeps its address (see n_ctx_resize)
    std::vector<std::pair<ggml_backend_buffer_type_t, ggml_context_ptr>> ctx_own;

    // create a context for a tensor of this buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        if (ggml_backend_buft_growable(buft) != nullptr) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2u*(1 + n_stream)*ggml_tensor_overhead() + 4096),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_own.emplace_back(buft, ggml_context_ptr(ctx));

            return ctx;
        }

        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2u*(1 + n_stream)*n_layer*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    GGML_ASSERT(n_stream == 1 || n_stream == n_seq_max);

    v_heads.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_heads[s] = 0;
    }

    v_cells.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].resize(kv_size);
    }

    // by default, all sequence ids are mapped to the 0th stream
    seq_to_stream.resize(LLAMA_MAX_SEQ, 0);

    if (n_stream > 1) {
        seq_to_stream.resize(n_stream, 0);
        for (uint32_t s = 0; s < n_stream; ++s) {
            seq_to_stream[s] = s;
        }
    }

    // [TAG_V_CACHE_VARIABLE]
    if (v_trans && hparams.is_n_embd_v_gqa_variable()) {
        LLAMA_LOG_WARN("%s: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to %d\n",
                __func__, hparams.n_embd_v_gqa_max());
    }

    const bool is_mla = hparams.is_mla();

    // keep the K/V of the sparse attention layers in a file in mmap_dir, mapped to host memory
    // a no-alloc load picks the same layers, so --fit sees them in host memory and reserves the same graphs
    const char * file_dir = (other || mmap_dir == nullptr || mmap_dir[0] == '\0') ? nullptr : mmap_dir;
    kv_file_dir = file_dir != nullptr ? file_dir : "";
    ggml_context_ptr ctx_file;

    for (uint32_t il = 0; il < n_layer; il++) {
        if (!hparams.has_kv(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: does not have KV cache\n", __func__, il);
            continue;
        }

        if (filter && !filter(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: filtered\n", __func__, il);
            continue;
        }

        if (share && other) {
            const int32_t il_share = share(il);

            if (il_share >= 0) {
                const auto & layer_share = other->layers[other->map_layer_ids[il_share]];

                LLAMA_LOG_WARN("%s: layer %3d: sharing with layer %d. k = %p, v = %p\n", __func__, il, il_share,
                        layer_share.k->data, layer_share.v->data);

                map_layer_ids[il] = layers.size();

                layers.push_back(layer_share);
                layers.back().il = il;
                buft_pref_l.push_back(nullptr);

                continue;
            }
        }

        if (n_embd_head_k_all == 0) {
            n_embd_head_k_all = (int32_t) hparams.n_embd_head_k(il);
        } else if (n_embd_head_k_all > 0 && n_embd_head_k_all != (int32_t) hparams.n_embd_head_k(il)) {
            n_embd_head_k_all = -1;
        }

        if (!is_mla) {
            if (n_embd_head_v_all == 0) {
                n_embd_head_v_all = (int32_t) hparams.n_embd_head_v(il);
            } else if (n_embd_head_v_all > 0 && n_embd_head_v_all != (int32_t) hparams.n_embd_head_v(il)) {
                n_embd_head_v_all = -1;
            }
        }

        // [TAG_V_CACHE_VARIABLE]
        const uint32_t n_embd_k_gqa =            hparams.n_embd_k_gqa(il);
        const uint32_t n_embd_v_gqa = !v_trans ? hparams.n_embd_v_gqa(il) : hparams.n_embd_v_gqa_max();

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(il);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev_name);

        const bool in_file = file_dir != nullptr && !is_indexer && name_tag[0] == '\0' &&
                             (filter_mmap == nullptr || filter_mmap(il));

        if (in_file) {
            if (!ctx_file) {
                ggml_init_params params = {
                    /*.mem_size   =*/ size_t(2u*(1 + n_stream)*n_layer*ggml_tensor_overhead()),
                    /*.mem_buffer =*/ NULL,
                    /*.no_alloc   =*/ true,
                };
                ctx_file.reset(ggml_init(params));
            }
            kv_file_layers.insert(il);
        }

        // [grow] take the buffer type whose buffers can be extended in place, when this context asked for one and
        // the layer's device has it. A layer that cannot grow - a CPU layer under a partial offload, a card without
        // VMM, a layer kept in a mapped file - turns the feature off for the whole cache: a grow that has to copy one
        // layer's rows may as well copy them all, and the one-buffer-per-type layout costs less than one per tensor
        if (vmm) {
            ggml_backend_buffer_type_t buft_grow = in_file ? nullptr : ggml_backend_buft_growable(buft);
            if (buft_grow == nullptr) {
                LLAMA_LOG_WARN("%s: kv-vmm unavailable: a buffer on %s cannot be reserved to grow in place; a "
                               "resize of this cache copies its live rows\n", __func__, ggml_backend_buft_name(buft));
                vmm       = false;
                this->vmm = false;
            } else {
                buft = buft_grow;
            }
        }

        const bool has_k = true;
        const bool has_v = !is_mla;

        // one context per tensor for a growable type (a buffer each), one per buffer type otherwise
        ggml_context * ctx_k = has_k ? (in_file ? ctx_file.get() : ctx_for_buft(buft)) : nullptr;
        ggml_context * ctx_v = has_v ? (in_file ? ctx_file.get() : ctx_for_buft(buft)) : nullptr;
        if ((has_k && !ctx_k) || (has_v && !ctx_v)) {
            throw std::runtime_error("failed to create ggml context for kv cache");
        }

        ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx_k, type_k, n_embd_k_gqa, kv_size, n_stream) : nullptr;
        ggml_tensor * v = has_v ? ggml_new_tensor_3d(ctx_v, type_v, n_embd_v_gqa, kv_size, n_stream) : nullptr;

        has_k && ggml_format_name(k, "cache_%sk_l%d", name_tag, il);
        has_v && ggml_format_name(v, "cache_%sv_l%d", name_tag, il);

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        for (uint32_t s = 0; s < n_stream; ++s) {
            k_stream.push_back(has_k ? ggml_view_2d(ctx_k, k, n_embd_k_gqa, kv_size, k->nb[1], s*k->nb[2]) : nullptr);
            v_stream.push_back(has_v ? ggml_view_2d(ctx_v, v, n_embd_v_gqa, kv_size, v->nb[1], s*v->nb[2]) : nullptr);
        }

        map_layer_ids[il] = layers.size();

        layers.push_back({ il, k, v, model.layers[il].k_cache_s, model.layers[il].v_cache_s, k_stream, v_stream, });
        buft_pref_l.push_back(buft);
    }

    if (reuse) {
        LLAMA_LOG_DEBUG("%s: reusing layers:\n", __func__);

        for (uint32_t il = 0; il < n_layer; il++) {
            const int32_t il_reuse = reuse(il);

            if (il_reuse < 0) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: no reuse\n", __func__, il);
                continue;
            }

            if (filter && !filter(il)) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: filtered\n", __func__, il);
                continue;
            }

            GGML_ASSERT(map_layer_ids.find(il_reuse) != map_layer_ids.end());

            map_layer_ids[il] = map_layer_ids[il_reuse];

            LLAMA_LOG_DEBUG("%s: - layer %3d: reuse layer %d, is_swa = %d\n", __func__, il, il_reuse, hparams.is_swa(il));
        }
    }

    if (ctx_file && no_alloc) {
        // no file: an empty buffer of the file's type, so the breakdown counts host memory and the graphs gather as in a real load
        ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(nullptr, 0);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_file.get()); t; t = ggml_get_next_tensor(ctx_file.get(), t)) {
            t->buffer = buf;
        }
        ctxs_bufs.bufs.emplace_back(std::move(ctx_file), ggml_backend_buffer_ptr(buf));
    } else if (ctx_file) {
        kv_file_alloc fa = kv_file_attach(file_dir, ctx_file.get());
        kv_file = std::move(fa.file);
        ctxs_bufs.bufs.emplace_back(std::move(ctx_file), std::move(fa.buf));
    }

    // allocate the tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    // [grow] one buffer per tensor: logged as one line, the count is what matters - a memory whose rows can be grown
    // in place has as many buffers as tensors, and every one of them keeps its rows
    if (!ctx_own.empty()) {
        size_t bytes = 0;
        for (auto & [buft, ctx] : ctx_own) {
            ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");
            bytes += ggml_backend_buffer_get_size(buf);
        }

        ggml_backend_buffer_t first = ctxs_bufs.bufs.front().second.get();
        LLAMA_LOG_INFO("%s: %10s KV buffers = %8zu x %.2f MiB (one per tensor, growable in place)\n", __func__,
                ggml_backend_buffer_name(first), ctxs_bufs.bufs.size(), bytes/1024.0/1024.0/ctxs_bufs.bufs.size());
    }

    {
        const size_t memory_size_k = size_k_bytes();
        const size_t memory_size_v = size_v_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f), kv_size, (int) layers.size(), n_seq_max, n_stream,
                ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));
    }

    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        n_embd_head_k_all = other->n_embd_head_k_all;
        n_embd_head_v_all = other->n_embd_head_v_all;

        n_rot_k = other->n_rot_k;
        n_rot_v = other->n_rot_v;
    } else {
        // two knobs turn the same thing off: the environment variable, for the whole process, and
        //   the model setting, for the contexts of one model - see llama_model_set_attn_rot
        const char * env_rot_disable = getenv("LLAMA_ATTN_ROT_DISABLE");

        const bool attn_rot_disable = !model.attn_rot || (env_rot_disable != nullptr && atoi(env_rot_disable) != 0);
        if (attn_rot_disable) {
            LLAMA_LOG_INFO("%s: attention rotation force disabled (%s)\n", __func__,
                    model.attn_rot ? "LLAMA_ATTN_ROT_DISABLE" : "llama_model_set_attn_rot");
        }

        bool attn_rot_k =
            !attn_rot_disable &&
            n_embd_head_k_all > 0 &&
            ggml_is_quantized(type_k) &&
            hparams.n_embd_head_k() % 64 == 0;

        // always create Hadamard rotation tensors for lightning indexer keys
        if (model.lid_k_hdmd() && hparams.n_embd_head_k_full == hparams.indexer_head_size) {
            attn_rot_k = true;
        }

        const bool attn_rot_v =
            !attn_rot_disable &&
            n_embd_head_v_all > 0 &&
            ggml_is_quantized(type_v) &&
            hparams.n_embd_head_v() % 64 == 0;

        if (attn_rot_k) {
            n_rot_k = 64;

            // TODO: investigate if using the smallest rotation matrix is beneficial also for K (similar as for V)
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4141323088
            while (n_embd_head_k_all % (2*n_rot_k) == 0) {
                n_rot_k *= 2;
            }
        }
        if (attn_rot_v) {
            n_rot_v = 64;
            // using smaller rotation matrices for V seems beneficial
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4146397570
            //while (hparams.n_embd_head_v() % (2*n_rot_v) == 0) {
            //    n_rot_v *= 2;
            //}
        }
    }

    LLAMA_LOG_INFO("%s: n_rot_k = %u, n_embd_head_k_all = %d\n", __func__, n_rot_k, n_embd_head_k_all);
    LLAMA_LOG_INFO("%s: n_rot_v = %u, n_embd_head_k_all = %d\n", __func__, n_rot_v, n_embd_head_v_all);

    // pre-compute the haramard matrices and keep them in host memory
    if (n_rot_k || n_rot_v) {
        for (int64_t n = 64; n <= std::max(n_embd_head_k_all, n_embd_head_v_all); n *= 2) {
            attn_rot_hadamard[n] = std::vector<float>(n*n);

            ggml_init_params params = {
                /* .mem_size   = */ 1*ggml_tensor_overhead(),
                /* .mem_buffer = */ nullptr,
                /* .no_alloc   = */ true,
            };

            ggml_context_ptr ctx { ggml_init(params) };

            ggml_tensor * tmp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
            tmp->data = attn_rot_hadamard[n].data();

            ggml_gen_hadamard(tmp);
        }
    }

    init_rotation(name_tag);

    const char * LLAMA_KV_CACHE_DEBUG = getenv("LLAMA_KV_CACHE_DEBUG");
    debug = LLAMA_KV_CACHE_DEBUG ? atoi(LLAMA_KV_CACHE_DEBUG) : 0;
}

void llama_kv_cache::init_rotation(const char * name_tag) {
    if (!(n_rot_k || n_rot_v) || layers.empty()) {
        return;
    }

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
    for (auto & layer : layers) {
        for (bool is_k : { true, false }) {
            const uint32_t n_rot = is_k ? n_rot_k : n_rot_v;
            auto * cache = is_k ? layer.k : layer.v;
            if (!n_rot || !cache) {
                continue;
            }

            // the rotation runs with q/k/v on the device, not with a file-backed cache
            const auto buft = layer_in_file(layer.il) ? ggml_backend_dev_buffer_type(model.dev_layer(layer.il))
                                                      : ggml_backend_buffer_get_type(cache->buffer);
            auto & ctx = ctx_map[buft];
            if (!ctx) {
                ggml_init_params params = { 2*layers.size()*ggml_tensor_overhead(), nullptr, true };
                ctx.reset(ggml_init(params));
                if (!ctx) {
                    throw std::runtime_error("failed to create ggml context for rotation matrices");
                }
            }

            auto * rot = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_rot, n_rot);
            ggml_format_name(rot, "cache_%s%s_rot_l%d", name_tag, is_k ? "k" : "v", layer.il);
            (is_k ? layer.k_rot : layer.v_rot) = rot;
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        auto * buf = attn_rot_bufs.emplace(std::move(ctx), buft, "rotation matrices");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        LLAMA_LOG_INFO("%s: %10s rotation buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (!attn_rot_bufs.no_alloc) {
        for (const auto & layer : layers) {
            for (auto * t : { layer.k_rot, layer.v_rot }) {
                if (t) {
                    ggml_backend_tensor_set(t, attn_rot_hadamard.at(t->ne[0]).data(), 0, ggml_nbytes(t));
                }
            }
        }
    }
}

void llama_kv_cache::clear(bool data) {
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].reset();
        v_heads[s] = 0;
    }

    kpool_scan_clear();

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
#if defined(__linux__) || defined(__APPLE__)
            if (kv_file && ggml_backend_buffer_get_base(buf.get()) == kv_file->addr) {
                // drop the pages: the file reads as zeros again and stays sparse, the mapping stays valid
                const bool ok = ftruncate(kv_file->fd, 0) == 0 && ftruncate(kv_file->fd, kv_file->size) == 0;
                GGML_ASSERT(ok && "kv_offload_dir: ftruncate failed");
                continue;
            }
#endif
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }
}

uint32_t llama_kv_cache::n_layers_in_file() const {
    return kv_file_layers.size();
}

// the file is a CPU_Mapped buffer, which a KV cache uses for nothing else
static ggml_backend_buffer_type_t kv_file_buft() {
    static ggml_backend_buffer_type_t buft = [] {
        ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(nullptr, 0);
        ggml_backend_buffer_type_t res = ggml_backend_buffer_get_type(buf);
        ggml_backend_buffer_free(buf);
        return res;
    }();
    return buft;
}

bool llama_kv_cache::tensor_in_file(const ggml_tensor * t) {
    const ggml_tensor * base = t->view_src ? t->view_src : t;
    return base->buffer != nullptr && ggml_backend_buffer_get_type(base->buffer) == kv_file_buft();
}

llama_kv_cache::kv_file_map::~kv_file_map() {
#if defined(__linux__) || defined(__APPLE__)
    if (addr) {
        munmap(addr, size);
    }
    if (fd >= 0) {
        close(fd);
    }
#endif
}

// one file per set of file-backed tensors (the constructor's, and each layout a resize builds): the maps are
// unlinked once opened, so a resize's new file is invisible on disk and the old one goes when its mapping does
llama_kv_cache::kv_file_alloc llama_kv_cache::kv_file_attach(const char * dir, ggml_context * ctx) const {
    kv_file_alloc ret;
#if !defined(__linux__) && !defined(__APPLE__)
    GGML_UNUSED(dir);
    GGML_UNUSED(ctx);
    throw std::runtime_error("kv_offload_dir is only supported on Linux and macOS");
#else
    const size_t page = 4096;

    size_t size = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src == nullptr) {
            size += GGML_PAD(ggml_nbytes(t), page);
        }
    }

    std::string path = std::string(dir) + "/llama-kv-XXXXXX";
    ret.file = std::make_unique<kv_file_map>();
    ret.file->fd = mkstemp(path.data());
    if (ret.file->fd < 0) {
        throw std::runtime_error("kv_offload_dir: cannot create " + path);
    }
    unlink(path.c_str());

    // sparse file: reads as zeros, uses no disk space until written
    if (ftruncate(ret.file->fd, size) != 0) {
        throw std::runtime_error("kv_offload_dir: ftruncate failed");
    }
    ret.file->addr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, ret.file->fd, 0);
    if (ret.file->addr == MAP_FAILED) {
        ret.file->addr = nullptr;
        throw std::runtime_error("kv_offload_dir: mmap failed");
    }
    ret.file->size = size;

    // decode reads few rows per layer: no readahead
    madvise(ret.file->addr, size, MADV_RANDOM);

    ret.buf.reset(ggml_backend_cpu_buffer_from_ptr(ret.file->addr, size));

    size_t offs = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src == nullptr) {
            ggml_backend_tensor_alloc(ret.buf.get(), t, (char *) ret.file->addr + offs);
            offs += GGML_PAD(ggml_nbytes(t), page);
        }
    }
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src != nullptr) {
            ggml_backend_view_init(t);
        }
    }

    LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB (%zu layers, file-backed in %s)\n", __func__,
            "mmap", size/1024.0/1024.0, kv_file_layers.size(), dir);
#endif
    return ret;
}

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if (seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];

        const uint32_t new_head = cells.seq_rm(seq_id, p0, p1);

        // the memo of a sequence that holds no cells any more is gone, not kept at its last extent
        if (cells.seq_pos_get(seq_id).empty()) {
            kpool_scan_erase(seq_id);
        }

        // If we freed up a slot, set head to it so searching can start there.
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    } else {
        // match any sequence
        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];
            auto & head  = v_heads[s];

            uint32_t new_head = cells.size();

            for (uint32_t i = 0; i < cells.size(); ++i) {
                if (!cells.pos_in(i, p0, p1)) {
                    continue;
                }

                cells.rm(i);

                if (new_head == cells.size()) {
                    new_head = i;
                }
            }

            // If we freed up a slot, set head to it so searching can start there.
            if (new_head != cells.size() && new_head < head) {
                head = new_head;
            }

            cells.release_empty_seq_bits();
        }

        kpool_scan_prune();
    }

    return true;
}

void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id_src >= 0 && (size_t) seq_id_src < seq_to_stream.size());
    GGML_ASSERT(seq_id_dst >= 0 && (size_t) seq_id_dst < seq_to_stream.size());

    const auto s0 = seq_to_stream[seq_id_src];
    const auto s1 = seq_to_stream[seq_id_dst];

    if (s0 == s1) {
        // since both sequences are in the same stream, no data copy is necessary
        // we just have to update the cells meta data

        auto & cells = v_cells[s0];

        if (seq_id_src == seq_id_dst) {
            return;
        }

        if (p0 < 0) {
            p0 = 0;
        }

        if (p1 < 0) {
            p1 = std::numeric_limits<llama_pos>::max();
        }

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id_src)) {
                cells.seq_add(i, seq_id_dst);
            }
        }

        return;
    }

    // cross-stream sequence copies require to copy the actual buffer data

    bool is_full = true;

    if (p0 > 0 && p0 + 1 < (int) get_size()) {
        is_full = false;
    }

    if (p1 > 0 && p1 + 1 < (int) get_size()) {
        is_full = false;
    }

    GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers");

    // enqueue the copy operation - the buffer copy will be performed during the next update
    sc_info.ssrc.push_back(s0);
    sc_info.sdst.push_back(s1);

    v_cells[s1].reset();
    for (uint32_t i = 0; i < v_cells[s0].size(); ++i) {
        if (v_cells[s0].seq_has(i, seq_id_src)) {
            llama_pos pos   = v_cells[s0].pos_get(i);
            llama_pos shift = v_cells[s0].get_shift(i);

            llama_kv_cell_ext ext = v_cells[s0].ext_get(i);

            if (shift != 0) {
                pos -= shift;
                assert(pos >= 0);
            }

            v_cells[s1].pos_set(i, pos);
            v_cells[s1].seq_add(i, seq_id_dst);

            if (shift != 0) {
                v_cells[s1].pos_add(i, shift);
            }

            v_cells[s1].ext_set(i, ext);
        }
    }

    v_heads[s1] = v_heads[s0];

    //for (uint32_t s = 0; s < n_stream; ++s) {
    //    LLAMA_LOG_WARN("%s: seq %d: min = %d, max = %d\n", __func__, s, v_cells[s].seq_pos_min(s), v_cells[s].seq_pos_max(s));
    //}
}

void llama_kv_cache::seq_keep(llama_seq_id seq_id) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    uint32_t new_head = cells.size();

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_keep(i, seq_id)) {
            if (new_head == cells.size()) {
                new_head = i;
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }

    cells.release_empty_seq_bits();
    kpool_scan_erase_others(seq_id);
}

void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_add() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    if (shift == 0) {
        return;
    }

    uint32_t new_head = cells.size();

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over all cells.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            if (cells.pos_add(i, shift)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    head = new_head != cells.size() ? new_head : 0;
}

void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_div() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];

    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            cells.pos_div(i, d);
        }
    }
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_min(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_max(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::memory_breakdown() const {
    auto ret = ctxs_bufs.memory_breakdown();

    for (const auto & [buft, size] : attn_rot_bufs.memory_breakdown()) {
        ret[buft] += size;
    }

    return ret;
}

size_t llama_kv_cache::memory_host_bytes() const {
    size_t ret = 0;
    for (const auto & c : v_cells) {
        ret += c.bytes();
    }
    return ret;
}

llama_memory_context_ptr llama_kv_cache::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    do {
        balloc.split_reset();

        llama_ubatch_vec ubatches;
        while (true) {
            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, true, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos = prepare(ubatches);
        if (sinfos.empty()) {
            break;
        }

        return std::make_unique<llama_kv_cache_context>(
                this, std::move(sinfos), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache::init_full() {
    return std::make_unique<llama_kv_cache_context>(this);
}

llama_memory_context_ptr llama_kv_cache::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(optimize);

    bool do_shift = get_has_shift();

    return std::make_unique<llama_kv_cache_context>(this, lctx, do_shift, std::move(sc_info));
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const llama_ubatch_vec & ubatches) {
    llama_kv_cache::slot_info_vec_t res;

    // recovery stack of the old cell state, reused across calls so a decode round allocates nothing here
    auto & states = prepare_states;
    size_t n_states = 0;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        // only find a suitable slot for the ubatch. don't modify the cells yet
        const auto sinfo_new = find_slot(ubatch, false);
        if (sinfo_new.empty()) {
            success = false;
            break;
        }

        // remember the position that we found
        res.push_back(sinfo_new);

        // store the old state of the cells in the recovery stack
        {
            if (n_states == states.size()) {
                states.emplace_back();
            }
            auto & state = states[n_states++];

            state.sinfo       = sinfo_new;
            state.v_heads_old = v_heads;
            if (state.v_cells.size() < sinfo_new.n_stream()) {
                state.v_cells.resize(sinfo_new.n_stream());
            }

            for (uint32_t s = 0; s < sinfo_new.n_stream(); ++s) {
                v_cells[sinfo_new.strm[s]].cp(sinfo_new.idxs[s], state.v_cells[s]);
            }
        }

        // now emplace the ubatch
        apply_ubatch(sinfo_new, ubatch);
    }

    GGML_ASSERT(n_states > 0 || !success);

    // iterate backwards and restore the cells to their original state
    for (size_t k = n_states; k-- > 0;) {
        const auto & st    = states[k];
        const auto & sinfo = st.sinfo;

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            auto & cells = v_cells[sinfo.strm[s]];
            auto & head  = v_heads[sinfo.strm[s]];

            cells.set(sinfo.idxs[s], st.v_cells[s]);
            head = st.v_heads_old[s];
        }
    }

    if (!success) {
        return {};
    }

    return res;
}

bool llama_kv_cache::update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    bool updated = false;

    auto * sched = lctx->get_sched();

    if (!sc_info.empty()) {
        assert(n_stream > 1 && "stream copy should never happen with a single stream");

        llama_synchronize(lctx);

        const size_t n_copy = sc_info.ssrc.size();

        for (size_t i = 0; i < n_copy; ++i) {
            const auto ssrc = sc_info.ssrc[i];
            const auto sdst = sc_info.sdst[i];

            assert(ssrc < n_stream);
            assert(sdst < n_stream);

            LLAMA_LOG_DEBUG("%s: copying KV buffer: stream %d to stream %d\n", __func__, ssrc, sdst);

            assert(ssrc != sdst);

            for (uint32_t il = 0; il < layers.size(); ++il) {
                const auto & layer = layers[il];

                ggml_backend_tensor_copy(layer.k_stream[ssrc], layer.k_stream[sdst]);

                if (layer.v_stream[ssrc]) {
                    ggml_backend_tensor_copy(layer.v_stream[ssrc], layer.v_stream[sdst]);
                }
            }
        }
    }

    if (do_shift) {
        if (!get_can_shift()) {
            GGML_ABORT("The current KV cache / model configuration does not support K-shift");
        }

        LLAMA_LOG_DEBUG("%s: applying K-shift\n", __func__);

        // apply K-shift if needed
        if (hparams.rope_type != LLAMA_ROPE_TYPE_NONE &&
                std::any_of(layers.begin(), layers.end(), [&](const auto & layer) {
                    return hparams.has_rope(layer.il);
                })) {
            ggml_backend_sched_reset(sched);

            auto * res = lctx->get_gf_res_reserve();

            res->reset();

            auto * gf = build_graph_shift(res, lctx);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute graph for K-shift\n", __func__);
                return updated;
            }

            res->set_inputs(nullptr);

            if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
                return updated;
            }

            updated = true;
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];

            cells.reset_shift();
        }
    }

    return updated;
}

llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont) const {

    if (debug > 0) {
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const auto seq_id = ubatch.seq_id_unq[s];
            const auto stream_id = seq_to_stream[seq_id];
            const auto & cells = v_cells[stream_id];
            const uint32_t head_cur = v_heads[stream_id];

            LLAMA_LOG_DEBUG("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n",
                    __func__, stream_id, cells.used_max_p1(), cells.get_used(), head_cur, get_size(), n_swa);

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    if (cells.is_empty(i)) {
                        ss += '.';
                    } else {
                        assert(cells.seq_count(i) >= 1);

                        if (cells.seq_count(i) == 1) {
                            ss += std::to_string(cells.seq_get(i));
                        } else {
                            ss += 'M';
                        }
                    }
                    if (i%256 == 255) {
                        ss += " *";
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    std::string cur;
                    if (cells.is_empty(i)) {
                        cur = '.';
                    } else {
                        cur = std::to_string(cells.pos_get(i));
                    }
                    const int n = cur.size();
                    for (int j = 0; j < 5 - n; ++j) {
                        cur += ' ';
                    }
                    ss += cur;
                    if (i%256 == 255) {
                        ss += " *";
                    }
                    if (i%64 == 63) {
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (cells.seq_pos_min(s) < 0) {
                    continue;
                }

                LLAMA_LOG_DEBUG("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", __func__, stream_id, s, cells.seq_pos_min(s), s, cells.seq_pos_max(s));
            }
        }
    }

    uint32_t n_tokens = ubatch.n_tokens;
    uint32_t n_seqs   = 1;

    if (n_stream > 1) {
        GGML_ASSERT(n_tokens % ubatch.n_seqs_unq == 0);

        n_seqs   = ubatch.n_seqs_unq;
        n_tokens = n_tokens / n_seqs;
    }

    slot_info res = {
        /*.s0   =*/ LLAMA_MAX_SEQ,
        /*.s1   =*/ 0,
        /*.strm =*/ { },
        /*.idxs =*/ { },
    };

    res.resize(n_seqs);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const auto seq_id = ubatch.seq_id_unq[s];

        if (n_stream > 1) {
            GGML_ASSERT(ubatch.n_seq_id[s*n_tokens]    == 1);
            GGML_ASSERT(ubatch.seq_id  [s*n_tokens][0] == seq_id);
        }

        res.s0 = std::min<uint32_t>(res.s0, seq_to_stream[seq_id]);
        res.s1 = std::max<uint32_t>(res.s1, seq_to_stream[seq_id]);

        res.strm[s] = seq_to_stream[seq_id];
        res.idxs[s].reserve(n_tokens);

        const auto & cells = v_cells[seq_to_stream[seq_id]];

        uint32_t head_cur = v_heads[seq_to_stream[seq_id]];

        // if we have enough unused cells before the current head ->
        //   better to start searching from the beginning of the cache, hoping to fill it
        if (head_cur > cells.get_used() + 2*n_tokens) {
            head_cur = 0;
        }

        if (n_tokens > cells.size()) {
            LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %u\n", __func__, n_tokens, cells.size());
            return { };
        }

        uint32_t n_tested = 0;

        // for continuous slots, we test that all tokens in the ubatch fit, starting from the current head
        // for non-continuous slots, we test the tokens one by one
        const uint32_t n_test = cont ? n_tokens : 1;

        while (true) {
            if (head_cur + n_test > cells.size()) {
                n_tested += cells.size() - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested++;

                //const llama_pos    pos    = ubatch.pos[i];
                //const llama_seq_id seq_id = ubatch.seq_id[i][0];

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                //  - the cell is shared by several sequences (e.g. after llama_memory_seq_cp in a unified cache):
                //    - mask SWA, the cell must be masked for all of its sequences
                bool can_use = cells.is_empty(idx);

                if (!can_use && (cells.seq_get_all(idx) & pinned_seqs).any()) {
                    // [layer-yield] a cell of a paused sequence: free only if no row of the paused ubatch sees it
                    const llama_pos pos_cell = cells.pos_get(idx);
                    can_use = n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE;
                    for (uint32_t seq_id_cell = 0; can_use && seq_id_cell < LLAMA_MAX_SEQ; ++seq_id_cell) {
                        if (!cells.seq_has(idx, seq_id_cell)) {
                            continue;
                        }
                        const llama_pos p1 = pinned_seqs.test(seq_id_cell) ? pinned_pos_min[seq_id_cell] : cells.seq_pos_max(seq_id_cell) + 1;
                        can_use = llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, p1);
                    }
                } else if (!can_use && cells.seq_count(idx) == 1) {
                    const llama_pos pos_cell = cells.pos_get(idx);

                    // (disabled) causal mask
                    // note: it's better to purge any "future" tokens beforehand
                    //if (cells.seq_has(idx, seq_id)) {
                    //    can_use = pos_cell >= pos;
                    //}

                    if (!can_use) {
                        const llama_seq_id seq_id_cell = cells.seq_get(idx);

                        // SWA mask
                        if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = true;
                        }
                    }
                } else if (!can_use && n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE) {
                    const llama_pos pos_cell = cells.pos_get(idx);
                    const auto &    seq_set  = cells.seq_get_all(idx);

                    // SWA mask
                    can_use = true;

                    for (uint32_t seq_id_cell = 0; seq_id_cell < LLAMA_MAX_SEQ; ++seq_id_cell) {
                        if (seq_set.test(seq_id_cell) &&
                            !llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = false;
                            break;
                        }
                    }
                }

                if (can_use) {
                    res.idxs[s].push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (res.idxs[s].size() == n_tokens) {
                break;
            }

            if (cont) {
                res.idxs[s].clear();
            }

            if (n_tested >= cells.size()) {
                //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
                return { };
            }
        }

        // we didn't find a suitable slot - return empty result
        if (res.idxs[s].size() < n_tokens) {
            return { };
        }
    }

    assert(res.s1 >= res.s0);

    return res;
}

void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    // keep track of the max sequence position that we would overwrite with this ubatch
    // for non-SWA cache, this would be always empty
    llama_seq_id seq_pos_max_rm[LLAMA_MAX_SEQ];
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        seq_pos_max_rm[s] = -1;
    }

    assert(ubatch.n_tokens == sinfo.n_stream()*sinfo.size());

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
            const uint32_t i = s*sinfo.size() + ii;

            auto & cells = v_cells[sinfo.strm[s]];

            const auto idx = sinfo.idxs[s][ii];

            if (!cells.is_empty(idx)) {
                // the cell can be shared by several sequences (see find_slot)
                const auto &    seq_set = cells.seq_get_all(idx);
                const llama_pos pos     = cells.pos_get(idx);

                for (uint32_t seq_id = 0; seq_id < LLAMA_MAX_SEQ; ++seq_id) {
                    if (seq_set.test(seq_id)) {
                        seq_pos_max_rm[seq_id] = std::max(seq_pos_max_rm[seq_id], pos);
                    }
                }

                cells.rm(idx);
            }

            cells.pos_set(idx, ubatch.pos[i]);

            if (ubatch.is_pos_2d() || ubatch.token || hparams.ple_n_heads > 0) {
                llama_kv_cell_ext ext;

                if (ubatch.is_pos_2d()) {
                    ext.x = ubatch.pos[i + ubatch.n_tokens*2];
                    ext.y = ubatch.pos[i + ubatch.n_tokens];
                }

                const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);

                if (!is_embd) {
                    ext.tok = ubatch.token[i];
                } else if (hparams.ple_n_heads > 0) {
                    // embd batch (multimodal input) has no token ids, need to pad it with the correct ID for PLE layers
                    // TODO @ngxson : check if we can do the same as gemma 3n / gemma 4
                    ext.tok = hparams.ple_embd_token;
                }

                cells.ext_set(idx, ext);
            }

            for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
                cells.seq_add(idx, ubatch.seq_id[i][s]);
            }
        }
    }

    // note: we want to preserve the invariant that all positions between [pos_min, pos_max] for each sequence
    //       will be present in the cache. so we have to purge any position which is less than those we would overwrite
    //       ref: https://github.com/ggml-org/llama.cpp/pull/13746#issuecomment-2916057092
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq_pos_max_rm[s] == -1) {
            continue;
        }

        GGML_ASSERT(s < seq_to_stream.size());

        auto & cells = v_cells[seq_to_stream[s]];

        if (cells.seq_pos_min(s) <= seq_pos_max_rm[s]) {
            LLAMA_LOG_DEBUG("%s: purging positions [%d, %d] of sequence %d from KV cache\n",
                    __func__, cells.seq_pos_min(s), seq_pos_max_rm[s], s);

            seq_rm(s, cells.seq_pos_min(s), seq_pos_max_rm[s] + 1);
        }
    }

    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }
}

bool llama_kv_cache::get_can_shift() const {
    // Step35 uses per-layer RoPE dims; K-shift assumes a single global n_rot.
    if (model.arch == LLM_ARCH_STEP35) {
        return false;
    }
    if (hparams.n_pos_per_embd() > 1) {
        return false;
    }
    return true;
}

uint32_t llama_kv_cache::get_size() const {
    const auto & cells = v_cells[seq_to_stream[0]];

    return cells.size();
}


llama_pos llama_kv_cache::cell_pos(uint32_t strm, uint32_t idx) const {
    const auto & cells = v_cells[strm];

    return idx < cells.size() && !cells.is_empty(idx) ? cells.pos_get(idx) : -1;
}

uint32_t llama_kv_cache::get_n_stream() const {
    return n_stream;
}

int64_t llama_kv_cache::n_cells_free() const {
    int64_t res = -1;
    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];
        const int64_t free = (int64_t) cells.size() - (int64_t) cells.get_used();
        res = res < 0 ? free : std::min(res, free);
    }
    return res;
}

// [draft-price] what state_write() will name as this sequence's cell_count, counted the same way it counts them:
// the cells that carry the id. The maximum over streams, because a non-unified layout gives an id one stream and
// a unified one gives it stream 0, and the reader checks the count against the stream it is restoring into.
// A masked-out row (an SWA window) is missing from the blob's count, never extra, so this is never too small.
int64_t llama_kv_cache::seq_n_cells(llama_seq_id seq_id) const {
    if (seq_id < 0 || seq_id >= LLAMA_MAX_SEQ) {
        return -1;
    }

    int64_t res = -1;
    for (uint32_t s = 0; s < n_stream; ++s) {
        const int64_t n = (int64_t) v_cells[s].seq_n_cells(seq_id);
        res = res < 0 ? n : std::max(res, n);
    }
    return res;
}

// [seq-max] under a unified layout every id lives on stream 0 and seq_to_stream is sized LLAMA_MAX_SEQ,
// so the ceiling is a number and nothing has to move. One stream per id would need every K/V tensor
// reallocated, which this does not do.
bool llama_kv_cache::seq_max_resize(uint32_t n_seq_max_new) {
    if (n_seq_max_new == n_seq_max) {
        return true;
    }

    if (n_seq_max_new < 1 || n_seq_max_new > LLAMA_MAX_SEQ) {
        LLAMA_LOG_ERROR("%s: n_seq_max = %u is out of range [1, %d]\n", __func__, n_seq_max_new, LLAMA_MAX_SEQ);
        return false;
    }

    if (n_stream != 1) {
        LLAMA_LOG_ERROR("%s: the sequence ceiling can only change with a unified KV cache (n_stream = %u)\n", __func__, n_stream);
        return false;
    }

    // the same contract as the recurrent module: an id above the new ceiling may hold nothing
    for (uint32_t s = n_seq_max_new; s < n_seq_max; ++s) {
        if (seq_pos_max(s) >= 0) {
            LLAMA_LOG_ERROR("%s: cannot shrink to %u: sequence %u still holds cells\n", __func__, n_seq_max_new, s);
            return false;
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max %u -> %u (unified, nothing reallocated)\n", __func__, n_seq_max, n_seq_max_new);

    n_seq_max = n_seq_max_new;

    // ids above the ceiling hold no cells (checked above), so their memos go too
    for (auto it = kpool_scans.begin(); it != kpool_scans.end(); ) {
        if ((uint32_t) it->first >= n_seq_max_new) {
            it = kpool_scans.erase(it);
        } else {
            ++it;
        }
    }

    return true;
}

// [pool] Resize the number of cells (the KV pool), keeping every live cell.
//
// The K/V rows are one contiguous tensor per layer with kv_size rows (K and non-transposed V: a row per
// cell; transposed V: n_embd rows of kv_size elements), so a resize allocates new tensors and moves the
// live cells across. Where a cell lands is a PLAN: a cell keeps its index when the new size holds it,
// and when a shrink would cut live cells off the end they are packed toward the front, in order - the
// metadata (position, sequences, extra) moves with the rows, so nothing above the cache notices. More
// live cells than the new size holds is a refusal.
//
// The rows move on the device when there is room for the old and the new tensors at once (a same-device
// copy per run of cells, no host traffic - a 1M-token conversation is 20 GiB of KV on GLM and would
// take seconds through the host); otherwise they are staged through host memory, the old tensors are
// freed and the new ones take their place, which is what makes growing at the edge of a device's memory
// possible at all. Before anything is freed the device is asked what it has: a request that could not fit
// even in the old tensors' place is refused without touching them, and the side-by-side attempt is a
// probe (skipped, not reported as an error, when the device already says no). If the in-place allocation
// fails the previous tensors are rebuilt from the staging copy and false is returned; if THAT fails too
// they are rebuilt in host memory - slower, but the context stays usable and the next resize tries the
// device again. The same contract as llama_memory_recurrent::seq_max_resize.
//
// A cache that views another cache's tensors (mem_other) cannot resize them; a pending position shift
// is applied on the next decode and has to land before cells move; both are refused. Unified only, as
// the sequence ceiling is: one stream per sequence would multiply every step by the stream count for a
// layout the pool is not used with.
bool llama_kv_cache::n_ctx_resize(uint32_t n_new) {
    const uint32_t n_old = get_size();

    // [pool] where a resize's time goes. A resize moves every live cell, so this is the number that decides
    // whether a grow is worth taking at all: one key=value line per resize, published to the caller through
    // n_ctx_resize_report() (libllama's INFO is dropped by a server running quieter than --verbose).
    struct resize_prof {
        int64_t plan = 0, probe = 0, ctx = 0, alloc = 0, clear = 0, move = 0, fence = 0, install = 0, free = 0;
        int64_t stage = 0, unstage = 0, drop = 0;
        size_t  n_buf = 0, n_copy = 0, n_vrow = 0, n_batch = 0;
        size_t  bytes = 0, staged = 0;
    } prof;
    const int64_t t_all  = ggml_time_us();
    int64_t       t_mark = t_all;

    // a report describes the resize that just ran, never an earlier one
    resize_report.clear();

    auto lap = [&t_mark]() {
        const int64_t now = ggml_time_us();
        const int64_t us  = now - t_mark;
        t_mark = now;
        return us;
    };

    if (n_new == n_old) {
        return true;
    }

    if (other) {
        LLAMA_LOG_ERROR("%s: this cache views another cache's tensors and cannot resize them\n", __func__);
        return false;
    }

    if (n_stream != 1) {
        LLAMA_LOG_ERROR("%s: the cell count can only change with a unified KV cache (n_stream = %u)\n", __func__, n_stream);
        return false;
    }

    if (ctxs_bufs.no_alloc) {
        LLAMA_LOG_ERROR("%s: a no-alloc cache holds no tensors to resize\n", __func__);
        return false;
    }

    // padded like n_kv so that the graph can be reused
    const uint32_t n_pad = 256;

    if (n_new < 1 || n_new % n_pad != 0) {
        LLAMA_LOG_ERROR("%s: n_ctx = %u is not a positive multiple of the padding (%u)\n", __func__, n_new, n_pad);
        return false;
    }

    // [grow] a resize past the cells this cache was built for raises the ceiling the buffers reserve: this resize
    // may have to copy (the range it has does not reach), but the buffers it builds reach
    if (n_new > n_ctx_max) {
        n_ctx_max = n_new;
    }

    if (get_has_shift()) {
        LLAMA_LOG_ERROR("%s: a position shift is pending; it has to be applied (llama_memory_update) before cells can move\n", __func__);
        return false;
    }

    auto & cells = v_cells[0];

    // 1. the plan: runs of cells {src, dst, n}, in ascending order of src
    struct run { uint32_t src; uint32_t dst; uint32_t n; };
    std::vector<run> plan;

    const uint32_t n_used = cells.get_used();
    const bool compact = n_new < cells.used_max_p1();

    if (compact) {
        if (n_used > n_new) {
            LLAMA_LOG_ERROR("%s: cannot shrink to %u cells: %u are in use\n", __func__, n_new, n_used);
            return false;
        }
        uint32_t dst = 0;
        for (uint32_t i = 0; i < n_old; ++i) {
            if (cells.is_empty(i)) {
                continue;
            }
            if (!plan.empty() && plan.back().src + plan.back().n == i) {
                plan.back().n++;
            } else {
                plan.push_back({ i, dst, 1 });
            }
            dst++;
        }
    } else if (cells.used_max_p1() > 0) {
        plan.push_back({ 0, 0, cells.used_max_p1() });
    }

    // 2. what the tensors look like, so the new ones match (layer.k/v may have moved to host after a
    //    refused resize; the buffer type they BELONG on is where the constructor put them, kept here)
    const size_t n_layer = layers.size();

    struct shape { ggml_type type_k; int64_t ne0_k; std::string name_k; ggml_type type_v; int64_t ne0_v; std::string name_v; };
    std::vector<shape> shape_l(n_layer);

    std::vector<ggml_backend_buffer_type_t> buft_l(n_layer, nullptr);
    for (size_t i = 0; i < n_layer; ++i) {
        const ggml_tensor * k = layers[i].k;
        const ggml_tensor * v = layers[i].v;
        const ggml_tensor * t = k ? k : v;
        GGML_ASSERT(t != nullptr);
        buft_l[i]  = buft_pref_l.size() == n_layer && buft_pref_l[i] ? buft_pref_l[i] : ggml_backend_buffer_get_type(t->buffer);
        if (kv_file_layers.count((int32_t) layers[i].il) > 0) {
            // a file-backed layer stays in the file: its rows never move to a device or the host
            buft_l[i] = kv_file_buft();
        }
        shape_l[i] = { k ? k->type : GGML_TYPE_F32, k ? k->ne[0] : 0, k ? k->name : "",
                       v ? v->type : GGML_TYPE_F32, v ? v->ne[0] : 0, v ? v->name : "" };
    }

    // bytes of a run in the given tensor's layout: rows for K and non-transposed V, a slice of every
    // embedding row for transposed V. offsets are computed the same way, on the tensor's own kv_size
    auto row_bytes = [](const ggml_tensor * t) { return t->nb[1]; };

    // the transposed V layout stores n_kv elements per embedding row; a run's slice of one embedding
    // row is contiguous, its offset (j * kv_size + cell) elements from the start
    auto v_trans_slice = [](const ggml_tensor * v, uint32_t kv_size, uint32_t j, uint32_t cell) {
        return ggml_row_size(v->type, (size_t) j * kv_size + cell);
    };

    if (v_trans) {
        // ggml_row_size() is exact for whole blocks only; a quantized transposed V with runs off a block
        // boundary cannot be sliced. FA is required for a quantized V anyway, and FA does not transpose.
        for (const auto & layer : layers) {
            if (layer.v && ggml_blck_size(layer.v->type) > 1) {
                for (const auto & r : plan) {
                    if (r.src % ggml_blck_size(layer.v->type) != 0 || r.dst % ggml_blck_size(layer.v->type) != 0 || r.n % ggml_blck_size(layer.v->type) != 0) {
                        LLAMA_LOG_ERROR("%s: a quantized transposed V cache cannot move cells off a block boundary\n", __func__);
                        return false;
                    }
                }
            }
        }
    }

    // 3. ask the devices first, as the recurrent module does: room for both, room in place, or neither
    bool room_for_both = true;
    bool room_in_place = true;
    prof.plan = lap();
    {
        std::map<ggml_backend_buffer_type_t, size_t> old_bytes;
        for (const auto & [ctx, buf] : ctxs_bufs) {
            old_bytes[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
        }
        for (const auto & [buft, bytes_old] : old_bytes) {
            ggml_backend_buffer_type_t buft_new = buft;
            for (size_t i = 0; i < n_layer; ++i) {
                ggml_tensor * t = layers[i].k ? layers[i].k : layers[i].v;
                if (ggml_backend_buffer_get_type(t->buffer) == buft) {
                    buft_new = buft_l[i];
                    break;
                }
            }
            const size_t bytes_new  = (bytes_old / n_old) * n_new + (bytes_old % n_old) * n_new / n_old;
            const size_t bytes_back = buft_new == buft ? bytes_old : 0;

            ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft_new);
            if (dev == nullptr) {
                continue;
            }
            size_t free  = 0;
            size_t total = 0;
            ggml_backend_dev_memory(dev, &free, &total);

            if (bytes_new > free) {
                room_for_both = false;
            }
            if (bytes_new > free + bytes_back) {
                room_in_place = false;
                LLAMA_LOG_WARN("%s: %u -> %u cells refused: %s needs %.1f MiB, has %.1f MiB free and %.1f MiB to give back\n", __func__,
                        n_old, n_new, ggml_backend_buft_name(buft_new), bytes_new / 1048576.0, free / 1048576.0, bytes_back / 1048576.0);
            }
        }
    }

    if (!room_in_place) {
        return false; // nothing was touched
    }
    prof.probe = lap();

    // 4. build a full set of tensors for n_cells cells, one no_alloc context per buffer type, as the constructor does
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };

    using ctxs_bufs_t = std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>>;

    auto build = [&](uint32_t n_cells, ctxs_bufs_t & out, std::vector<kv_layer> & out_layers, std::unique_ptr<kv_file_map> & out_file, ggml_backend_buffer_type_t buft_override = nullptr) -> bool {
        std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

        // [grow] a growable type keeps one buffer per tensor, here as in the constructor: a grow maps pages at the
        // end of one range, so two tensors sharing a range could not grow without moving each other. The types that
        // cannot grow keep the one-buffer-per-type layout they have always had
        std::vector<std::pair<ggml_backend_buffer_type_t, ggml_context_ptr>> ctx_own;

        out.clear();
        out_file.reset();
        out_layers = layers; // il and the per-layer shape come from the old ones; the tensors are replaced below
        const int64_t t_build = ggml_time_us();

        // the file-backed layers keep their file: their tensors are built in one context and mapped in a fresh
        // file at the new cell count, as the constructor did (see kv_file_attach)
        ggml_context_ptr ctx_file;

        for (size_t i = 0; i < n_layer; ++i) {
            const bool in_file = kv_file_layers.count((int32_t) layers[i].il) > 0;
            const ggml_backend_buffer_type_t buft_il = buft_override ? buft_override : buft_l[i];

            // a growable type needs a buffer per tensor, so k and v each get a context of their own; the types that
            // cannot grow keep sharing one context (and one buffer) per type
            const bool growable_il = !in_file && ggml_backend_buft_growable(buft_il) != nullptr;

            auto ctx_new = [&]() -> ggml_context * {
                ggml_init_params params = {
                    /*.mem_size   =*/ size_t(2u*(1 + n_stream)*ggml_tensor_overhead() + 4096),
                    /*.mem_buffer =*/ NULL,
                    /*.no_alloc   =*/ true,
                };
                ggml_context * c = ggml_init(params);
                if (c) {
                    ctx_own.emplace_back(buft_il, ggml_context_ptr(c));
                }
                return c;
            };

            auto ctx_shared = [&]() -> ggml_context * {
                auto it = ctx_map.find(buft_il);
                if (it == ctx_map.end()) {
                    ggml_init_params params = {
                        /*.mem_size   =*/ size_t(2u*(1 + n_stream)*n_layer*ggml_tensor_overhead()),
                        /*.mem_buffer =*/ NULL,
                        /*.no_alloc   =*/ true,
                    };
                    ggml_context * c = ggml_init(params);
                    if (!c) {
                        return nullptr;
                    }
                    it = ctx_map.emplace(buft_il, c).first;
                }
                return it->second.get();
            };

            auto ctx_in_file = [&]() -> ggml_context * {
                if (!ctx_file) {
                    ggml_init_params params = {
                        /*.mem_size   =*/ size_t(2u*(1 + n_stream)*n_layer*ggml_tensor_overhead()),
                        /*.mem_buffer =*/ NULL,
                        /*.no_alloc   =*/ true,
                    };
                    ctx_file.reset(ggml_init(params));
                }
                return ctx_file.get();
            };

            const shape & sh = shape_l[i];

            ggml_context * ctx_k = sh.ne0_k > 0 ? (in_file ? ctx_in_file() : growable_il ? ctx_new() : ctx_shared()) : nullptr;
            if (sh.ne0_k > 0 && ctx_k == nullptr) {
                return false;
            }
            ggml_context * ctx_v = sh.ne0_v > 0 ? (in_file ? ctx_in_file() : growable_il ? ctx_new() : (ctx_k ? ctx_k : ctx_shared())) : nullptr;
            if (sh.ne0_v > 0 && ctx_v == nullptr) {
                return false;
            }

            ggml_tensor * k = nullptr;
            ggml_tensor * v = nullptr;

            if (sh.ne0_k > 0) {
                k = ggml_new_tensor_3d(ctx_k, sh.type_k, sh.ne0_k, n_cells, n_stream);
                ggml_set_name(k, sh.name_k.c_str());
            }
            if (sh.ne0_v > 0) {
                // transposed V: ne[0] is the embedding, the cells are the rows - same shape either way,
                // the layout difference is in how the graph views it
                v = ggml_new_tensor_3d(ctx_v, sh.type_v, sh.ne0_v, n_cells, n_stream);
                ggml_set_name(v, sh.name_v.c_str());
            }

            out_layers[i].k = k;
            out_layers[i].v = v;
            out_layers[i].k_stream.clear();
            out_layers[i].v_stream.clear();
            for (uint32_t s = 0; s < n_stream; ++s) {
                out_layers[i].k_stream.push_back(k ? ggml_view_2d(ctx_k, k, k->ne[0], n_cells, k->nb[1], s*k->nb[2]) : nullptr);
                out_layers[i].v_stream.push_back(v ? ggml_view_2d(ctx_v, v, v->ne[0], n_cells, v->nb[1], s*v->nb[2]) : nullptr);
            }
        }

        prof.ctx += ggml_time_us() - t_build;

        // the file-backed layers' tensors: one fresh file in the same directory, mapped at the new cell count
        if (ctx_file) {
            const int64_t t_alloc = ggml_time_us();
            kv_file_alloc fa = kv_file_attach(kv_file_dir.c_str(), ctx_file.get());
            prof.alloc += ggml_time_us() - t_alloc;
            out_file = std::move(fa.file);
            out.emplace_back(std::move(ctx_file), std::move(fa.buf));
            prof.n_buf++;
        }

        // [grow] the bytes one tensor of this context would take at `n_want` cells. A growable context holds exactly
        // one root tensor - its stream views have no storage of their own - so a scratch tensor of the same shape is
        // the answer, and it costs a few hundred bytes to ask
        auto bytes_at = [&](ggml_context * ctx, ggml_backend_buffer_type_t buft, uint32_t n_want) -> size_t {
            ggml_tensor * t = ggml_get_first_tensor(ctx);
            if (t == nullptr) {
                return 0;
            }
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * sctx = ggml_init(params);
            if (sctx == nullptr) {
                return 0;
            }
            const size_t bytes = ggml_backend_buft_get_alloc_size(buft, ggml_new_tensor_3d(sctx, t->type, t->ne[0], n_want, t->ne[2]));
            ggml_free(sctx);
            return bytes;
        };

        // one buffer per context: for a growable type that is one per tensor, for the others one per type
        auto alloc_one = [&](ggml_context_ptr ctx, ggml_backend_buffer_type_t buft) -> bool {
            // a refused allocation throws in llama_memory_bufs; a resize reports it as a clean false
            ggml_backend_buffer_ptr buf;
            const int64_t t_alloc = ggml_time_us();
            try {
                if (ggml_backend_buft_growable(buft) != nullptr) {
                    // [grow] reserve the range this cache can grow into, not the one this resize happens to need: the
                    // pool is shrunk to its floor before it serves anything, and a buffer rebuilt here reserves 4x
                    // THAT - so a cache grown from the floor could only ever reach 4x the floor, and would copy
                    // (with a warn) for the rest of its life. Only the pages this resize needs are mapped
                    buf = llama_memory_bufs::alloc_buf_reserved(ctx.get(), buft, ctxs_bufs.no_alloc,
                            n_ctx_max > n_cells ? bytes_at(ctx.get(), buft, n_ctx_max) : 0, "kv cache");
                } else {
                    buf = llama_memory_bufs::alloc_buf(ctx.get(), buft, ctxs_bufs.no_alloc, "kv cache");
                }
            } catch (const std::exception &) {
                // already logged by llama_memory_bufs, at a level that knows a probe is expected
            }
            prof.alloc += ggml_time_us() - t_alloc;
            if (!buf) {
                return false;
            }
            // the fork cleared its buffers: an unstaged cell with stale bytes in it is a NaN waiting for a mask
            const int64_t t_clear = ggml_time_us();
            ggml_backend_buffer_clear(buf.get(), 0);
            prof.clear += ggml_time_us() - t_clear;
            prof.n_buf++;
            out.emplace_back(std::move(ctx), std::move(buf));
            return true;
        };

        for (auto & [buft, ctx] : ctx_map) {
            if (!alloc_one(std::move(ctx), buft)) {
                out.clear();
                out_file.reset();
                return false;
            }
        }
        for (auto & [buft, ctx] : ctx_own) {
            if (!alloc_one(std::move(ctx), buft)) {
                out.clear();
                out_file.reset();
                return false;
            }
        }

        return true;
    };

    // [grow] the same set of tensors, one cell count larger, in the buffers the cache already holds: every buffer is
    // extended in place (more pages behind the same addresses) and the tensor objects are re-pointed at it, so no row
    // is copied, no second set of buffers is built and nothing is staged. `out`/`out_layers` are filled exactly as
    // build() fills them, so the caller installs either one the same way. false leaves the cache untouched
    auto grow = [&](uint32_t n_cells, ctxs_bufs_t & out, std::vector<kv_layer> & out_layers) -> bool {
        const int64_t t_ctx = ggml_time_us();

        std::vector<kv_layer> lay = layers; // il and the rotation views come from the old set; the tensors are new

        std::vector<ggml_context_ptr>      ctx_l;
        std::vector<ggml_backend_buffer_t> buf_l;
        std::vector<ggml_tensor *>         root_l;
        std::vector<size_t>                offs_l;

        // a new tensor object for one of the old ones, in a context of its own: the buffer it lives in is the one the
        // old tensor is in, which is the one being extended
        auto add = [&](ggml_type type, int64_t ne0, const char * name, ggml_tensor * old_t,
                       std::vector<ggml_tensor *> & streams) -> ggml_tensor * {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2u*(1 + n_stream)*ggml_tensor_overhead() + 4096),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }
            ggml_context_ptr ctx_ptr { ctx };

            ggml_tensor * t = ggml_new_tensor_3d(ctx, type, ne0, n_cells, n_stream);
            ggml_set_name(t, name);

            ggml_backend_buffer_t buf = old_t->buffer;
            const size_t buf_max = buf ? ggml_backend_buffer_get_size_max(buf) : 0;
            const size_t need    = buf ? ggml_backend_buffer_get_alloc_size(buf, t) : 0;
            if (buf == nullptr || buf_max < need) {
                // not a buffer that was set aside for growth, or not enough of it: the caller copies instead. Said
                // out loud, because a resize that reports path=device has to say why it did not map pages
                LLAMA_LOG_WARN("%s: %s: its buffer cannot grow to %zu B (max %zu B)\n", __func__, name, need, buf_max);
                return nullptr;
            }

            for (uint32_t s = 0; s < n_stream; ++s) {
                streams.push_back(ggml_view_2d(ctx, t, ne0, n_cells, t->nb[1], s*t->nb[2]));
            }

            ctx_l.push_back(std::move(ctx_ptr));
            buf_l.push_back(buf);
            root_l.push_back(t);
            offs_l.push_back((size_t) ((const char *) old_t->data - (const char *) ggml_backend_buffer_get_base(buf)));

            return t;
        };

        for (size_t i = 0; i < n_layer; ++i) {
            const shape & sh = shape_l[i];

            lay[i].k_stream.clear();
            lay[i].v_stream.clear();

            lay[i].k = sh.ne0_k > 0 ? add(sh.type_k, sh.ne0_k, sh.name_k.c_str(), layers[i].k, lay[i].k_stream) : nullptr;
            lay[i].v = sh.ne0_v > 0 ? add(sh.type_v, sh.ne0_v, sh.name_v.c_str(), layers[i].v, lay[i].v_stream) : nullptr;

            if ((sh.ne0_k > 0 && lay[i].k == nullptr) || (sh.ne0_v > 0 && lay[i].v == nullptr)) {
                return false; // nothing has been grown yet
            }

            // [grow] a tensor this layer does not have still gets one slot per stream, as the constructor and
            // build() leave it: the indexer key cache has no V, and state_write_data indexes v_stream[stream] for
            // every layer. Unfilled it is empty, and the next grow's copy of the layers drops even its capacity
            if (sh.ne0_k == 0) {
                lay[i].k_stream.resize(n_stream, nullptr);
            }
            if (sh.ne0_v == 0) {
                lay[i].v_stream.resize(n_stream, nullptr);
            }
        }

        prof.ctx += ggml_time_us() - t_ctx;

        // extend the buffers, all or nothing: a buffer that refuses (no free pages, or a range set aside too small)
        // is enough to send the whole resize down its copy path, and the ones already extended give the pages back
        // This lambda swaps the buffers back into place one by one, which assumes they hold the k/v tensors and
        // nothing else: a cache with another tensor in them (an indexer key cache, say) keeps the copy path. Asked
        // before anything is extended, so a refusal here has nothing to undo
        if (buf_l.size() != ctxs_bufs.bufs.size()) {
            LLAMA_LOG_WARN("%s: the cache's buffers do not hold one tensor each (%zu buffers, %zu tensors); copying\n",
                    __func__, ctxs_bufs.bufs.size(), buf_l.size());
            return false;
        }

        const int64_t t_alloc = ggml_time_us();

        std::map<ggml_backend_buffer_t, size_t> need;
        for (size_t i = 0; i < buf_l.size(); ++i) {
            need[buf_l[i]] = std::max(need[buf_l[i]], ggml_backend_buffer_get_alloc_size(buf_l[i], root_l[i]));
        }

        std::vector<std::pair<ggml_backend_buffer_t, size_t>> grown;
        for (const auto & [buf, bytes] : need) {
            const size_t before = ggml_backend_buffer_get_size(buf);
            if (bytes <= before) {
                continue;
            }
            if (!ggml_backend_buffer_set_size(buf, bytes)) {
                for (const auto & [b, size_before] : grown) {
                    ggml_backend_buffer_set_size(b, size_before);
                }
                prof.alloc += ggml_time_us() - t_alloc;
                LLAMA_LOG_WARN("%s: a buffer would not extend to %zu B (it held %zu B); copying\n", __func__, bytes, before);
                return false;
            }
            grown.emplace_back(buf, before);
        }

        prof.alloc += ggml_time_us() - t_alloc;
        prof.n_buf    = need.size();

        // the tensor objects take their place in the extended buffers, at the offset they already had (a buffer per
        // tensor: 0), and their stream views follow them
        for (size_t i = 0; i < buf_l.size(); ++i) {
            const ggml_status st = ggml_backend_tensor_alloc(buf_l[i], root_l[i],
                    (char *) ggml_backend_buffer_get_base(buf_l[i]) + offs_l[i]);
            if (st != GGML_STATUS_SUCCESS) {
                return false; // cannot happen after the size check above; the old tensors are still the live ones
            }
        }
        for (auto & layer : lay) {
            for (auto * v : layer.k_stream) {
                if (v) {
                    ggml_backend_view_init(v);
                }
            }
            for (auto * v : layer.v_stream) {
                if (v) {
                    ggml_backend_view_init(v);
                }
            }
        }

        // the old buffers go on living in their new contexts: only the tensor objects they held are dropped here
        GGML_ASSERT(ctxs_bufs.bufs.size() == buf_l.size());

        std::map<ggml_backend_buffer_t, ggml_context_ptr> ctx_of;
        for (size_t i = 0; i < buf_l.size(); ++i) {
            ctx_of[buf_l[i]] = std::move(ctx_l[i]);
        }

        out.clear();
        for (auto & [ctx_old, buf_old] : ctxs_bufs.bufs) {
            auto it = ctx_of.find(buf_old.get());
            GGML_ASSERT(it != ctx_of.end());
            out.emplace_back(std::move(it->second), std::move(buf_old));
            ctx_of.erase(it);
        }

        out_layers = std::move(lay);

        return true;
    };

    // 5. moving the rows of a plan between two tensor sets (device to device, through views of the same
    //    layout), or staging them to the host and putting them back. `size_src`/`size_dst` are the cell
    //    counts of the tensors the offsets are computed on.
    auto move_on_device = [&](const std::vector<kv_layer> & src_l, uint32_t size_src, std::vector<kv_layer> & dst_l, uint32_t size_dst) {
        const int64_t t_move = ggml_time_us();
        // a scratch context for the views; per layer, so it stays small even with a transposed V
        for (size_t i = 0; i < n_layer; ++i) {
            size_t n_views = 0;
            for (const auto & r : plan) {
                n_views += 2 + (v_trans && src_l[i].v ? 2 * src_l[i].v->ne[0] : 2);
                GGML_UNUSED(r);
            }
            if (n_views == 0) {
                continue;
            }
            ggml_init_params params = {
                /*.mem_size   =*/ n_views * ggml_tensor_overhead() + 1024,
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr ctx { ggml_init(params) };
            GGML_ASSERT(ctx);

            // one batch per layer: a batch is synchronized once, and a transposed V is one copy per embedding
            // row, so a synchronize per row is what made a resize take seconds on the production box
            std::vector<const ggml_tensor *> batch_src;
            std::vector<ggml_tensor *>       batch_dst;
            batch_src.reserve(n_views / 2);
            batch_dst.reserve(n_views / 2);

            auto copy_rows = [&](ggml_tensor * src, ggml_tensor * dst, const run & r) {
                ggml_tensor * vs = ggml_view_2d(ctx.get(), src, src->ne[0], r.n, row_bytes(src), (size_t) r.src * row_bytes(src));
                ggml_tensor * vd = ggml_view_2d(ctx.get(), dst, dst->ne[0], r.n, row_bytes(dst), (size_t) r.dst * row_bytes(dst));
                ggml_backend_view_init(vs);
                ggml_backend_view_init(vd);
                batch_src.push_back(vs);
                batch_dst.push_back(vd);
                prof.n_copy++;
                prof.bytes += ggml_nbytes(vs);
            };

            for (const auto & r : plan) {
                if (src_l[i].k) {
                    copy_rows(src_l[i].k, dst_l[i].k, r);
                }
                if (!src_l[i].v) {
                    continue;
                }
                if (!v_trans) {
                    copy_rows(src_l[i].v, dst_l[i].v, r);
                    continue;
                }
                ggml_tensor * vsrc = src_l[i].v;
                ggml_tensor * vdst = dst_l[i].v;
                const int64_t n_embd_v = vsrc->ne[0];
                for (int64_t j = 0; j < n_embd_v; ++j) {
                    ggml_tensor * vs = ggml_view_1d(ctx.get(), vsrc, r.n, v_trans_slice(vsrc, size_src, (uint32_t) j, r.src));
                    ggml_tensor * vd = ggml_view_1d(ctx.get(), vdst, r.n, v_trans_slice(vdst, size_dst, (uint32_t) j, r.dst));
                    ggml_backend_view_init(vs);
                    ggml_backend_view_init(vd);
                    batch_src.push_back(vs);
                    batch_dst.push_back(vd);
                    prof.n_copy++;
                    prof.n_vrow++;
                    prof.bytes += ggml_nbytes(vs);
                }
            }

            ggml_backend_tensor_copy_n(batch_src.data(), batch_dst.data(), batch_src.size());
            prof.n_batch++;
        }

        // the device copies may be asynchronous on the backend's stream; a synchronous read from the
        // destination orders after them, and the old tensors are freed only once this returns
        const int64_t t_fence = ggml_time_us();
        for (size_t i = 0; i < n_layer; ++i) {
            ggml_tensor * t = dst_l[i].k ? dst_l[i].k : dst_l[i].v;
            if (t && ggml_nbytes(t) > 0) {
                uint8_t fence = 0;
                ggml_backend_tensor_get(t, &fence, 0, 1);
                break;
            }
        }
        prof.fence += ggml_time_us() - t_fence;
        prof.move  += ggml_time_us() - t_move;
    };

    // Staging is one host arena for K and one for V, described by a list of copies. It used to
    // be a std::vector per (layer, run), and each of those zero-filled its pages on the way out
    // before the copy overwrote every byte of them. Measured on a RTX 4080 SUPER with 48 layers
    // at 80% live: staging 8 GiB that way cost 3868 ms, the same copies into already-faulted
    // buffers 2631 ms (3.2 GiB: 2000 vs 1071 ms). The push never paid it, because it reuses the
    // buffers the pull just filled - which is why only one direction looked slow in the log.
    //
    // The arenas are malloc'd and not zeroed. Not a ggml buffer on purpose:
    // ggml_backend_buft_alloc_buffer() is where the allocation-failure test hook bites
    // (ggml-backend.cpp:67) and that hook is armed to budget the KV tensor builds - an arena
    // taken out of it moves a test's injected failure from the build it was aimed at. malloc of
    // a GiB or two is mmap'd, so the span is page aligned in practice; a genuine OOM throws, as
    // the per-run vectors' resize did.
    //
    // The batched ggml_backend_tensor_get_n / set_n was tried and rejected by the same bench:
    // 1.97 vs 3.04 GiB/s pulling and 1.96 vs 3.00 pushing at 10 GiB, in 512 MiB chunks. The
    // reason is not a sync per chunk - the batched path is one sync per call, which is its
    // point - it is that ggml_cuda_batch_copy_mapping (batch-copy.cu:148) registers the whole
    // CPU span of the run list and unregisters it on the way out, on every call. Measured on
    // this card: cudaHostRegister 53-124 ms per GiB, cudaHostUnregister 200-390 ms per GiB,
    // so a call pays ~310 ms/GiB before it copies anything - ~990 ms for the 3.2 GiB bench,
    // where the measured gap was 1015 ms. The plain path pays no pin (the driver stages its
    // own), and at runs of tens of megabytes the batched path runs no kernel either
    // (n_reads_small < 128 leaves n_reads_kernel = 0), so it is the same DMA plus a pin.
    // Keeping an arena pinned across resizes would amortise the pin, at the price of holding
    // GiB of unreclaimable host memory for the server's life; not worth 1 s on a resize.
    // A transposed V, where each embedding row of each run is its own small copy, is the shape
    // that might still want it - not the FA-on shape the pool runs in, and not measured here.
    struct stage_arena {
        uint8_t * data = nullptr;

        stage_arena() = default;
        stage_arena(const stage_arena &) = delete;
        stage_arena & operator=(const stage_arena &) = delete;

        ~stage_arena() {
            free(data);
        }

        void alloc(size_t bytes) {
            if (bytes == 0) {
                return; // nothing staged: no arena, and no copy to point at one
            }
            data = (uint8_t *) malloc(bytes);
            if (!data) {
                throw std::runtime_error("failed to allocate the KV staging buffer");
            }
        }
    };

    // one copy in an arena: layer `il`, its K or its V, embedding row `j` of a transposed V
    // (-1 for a row-major copy), run `ir`, `n` bytes at `host`. Only the host side is stored:
    // the device side depends on the tensors being read or written and on the run's cell for
    // that call (`at_dst`), which differ between staging and the two unstages, so it is
    // derived per call and one list serves all three.
    struct stage_copy {
        uint32_t il;
        bool     is_v;
        int32_t  j;
        uint32_t ir;
        size_t   host;
        size_t   n;
    };

    std::vector<ggml_tensor *> sc_t;
    std::vector<size_t>        sc_dev, sc_size, sc_host;

    // the same list, read against a given set of tensors: `ksz` cells each, sitting at the
    // run's dst when `at_dst`, at its src otherwise (a rebuild of the layout it came from).
    // Cell index only - it says nothing about which way the bytes move.
    auto stage_emit = [&](const std::vector<kv_layer> & l, uint32_t ksz, bool at_dst,
                          const std::vector<stage_copy> & cps) {
        sc_t.clear();
        sc_dev.clear();
        sc_size.clear();
        sc_host.clear();

        for (const stage_copy & c : cps) {
            ggml_tensor * t = c.is_v ? l[c.il].v : l[c.il].k;
            if (!t) {
                continue; // the layout this list was built against had a tensor here
            }
            const run &   r = plan[c.ir];

            sc_t.push_back(t);
            sc_dev.push_back(c.j < 0
                    ? (size_t) (at_dst ? r.dst : r.src) * row_bytes(t)
                    : v_trans_slice(t, ksz, (uint32_t) c.j, at_dst ? r.dst : r.src));
            sc_size.push_back(c.n);
            sc_host.push_back(c.host);
        }
    };

    // the copies of one arena, one backend call each. `to_dev` and `at_dst` are separate
    // arguments on purpose: `to_dev` says whether the arena is the destination (a pull out of
    // the device) or the source (a push back into it), `at_dst` picks the run's dst or src cell.
    // The restore path pushes into a rebuilt layout at the run's src, so welding the two
    // together would turn that push into a read and overwrite the staged bytes with the cleared
    // tensors that took the old ones' place.
    auto stage_move = [&](stage_arena & ar, const std::vector<kv_layer> & l, uint32_t ksz,
                          const std::vector<stage_copy> & cps, bool to_dev, bool at_dst) {
        if (cps.empty()) {
            return;
        }

        stage_emit(l, ksz, at_dst, cps);

        for (size_t i = 0; i < sc_t.size(); ++i) {
            uint8_t * p = ar.data + sc_host[i];

            if (to_dev) {
                ggml_backend_tensor_set(sc_t[i], p, sc_dev[i], sc_size[i]);
            } else {
                ggml_backend_tensor_get(sc_t[i], p, sc_dev[i], sc_size[i]);
            }
        }

        prof.n_copy += sc_t.size();
    };

    auto stage = [&](const std::vector<kv_layer> & src_l, uint32_t size_src,
                     stage_arena & ar_k, stage_arena & ar_v,
                     std::vector<stage_copy> & cps_k, std::vector<stage_copy> & cps_v) -> size_t {
        const int64_t t_stage = ggml_time_us();

        cps_k.clear();
        cps_v.clear();

        size_t off_k = 0, off_v = 0;
        for (size_t i = 0; i < n_layer; ++i) {
            for (size_t ir = 0; ir < plan.size(); ++ir) {
                const run & r = plan[ir];
                if (src_l[i].k) {
                    const size_t n = (size_t) r.n * row_bytes(src_l[i].k);
                    if (n != 0) {
                        cps_k.push_back({ (uint32_t) i, false, -1, (uint32_t) ir, off_k, n });
                        off_k += n;
                    }
                }
                if (!src_l[i].v) {
                    continue;
                }
                if (!v_trans) {
                    const size_t n = (size_t) r.n * row_bytes(src_l[i].v);
                    if (n != 0) {
                        cps_v.push_back({ (uint32_t) i, true, -1, (uint32_t) ir, off_v, n });
                        off_v += n;
                    }
                } else {
                    const ggml_tensor * v     = src_l[i].v;
                    const size_t        slice = ggml_row_size(v->type, r.n);
                    for (int64_t j = 0; slice != 0 && j < v->ne[0]; ++j) {
                        cps_v.push_back({ (uint32_t) i, true, (int32_t) j, (uint32_t) ir, off_v, slice });
                        off_v += slice;
                    }
                }
            }
        }

        ar_k.alloc(off_k);
        ar_v.alloc(off_v);

        stage_move(ar_k, src_l, size_src, cps_k, /*to_dev*/ false, /*at_dst*/ false);
        stage_move(ar_v, src_l, size_src, cps_v, /*to_dev*/ false, /*at_dst*/ false);

        prof.stage += ggml_time_us() - t_stage;
        return off_k + off_v;
    };

    // put staged rows into dst_l: always a push out of the arena, at the run's dst, or at its
    // src when the layout being written is the one the rows came from
    auto unstage = [&](std::vector<kv_layer> & dst_l, uint32_t size_dst,
                       stage_arena & ar_k, stage_arena & ar_v,
                       const std::vector<stage_copy> & cps_k, const std::vector<stage_copy> & cps_v, bool at_dst) {
        const int64_t t_unstage = ggml_time_us();

        stage_move(ar_k, dst_l, size_dst, cps_k, /*to_dev*/ true, at_dst);
        stage_move(ar_v, dst_l, size_dst, cps_v, /*to_dev*/ true, at_dst);

        prof.unstage += ggml_time_us() - t_unstage;
    };

    ctxs_bufs_t new_ctxs_bufs;
    std::vector<kv_layer> new_layers;
    std::unique_ptr<kv_file_map> new_kv_file; // the resize's file mapping, swapped in once its tensors are installed

    uint32_t n_install = n_new;
    bool     moved_on_device = false;
    bool     grown_in_place = false;
    size_t   n_staged = 0;

    // the phases, as one key=value line: `total` is wall time, the rest are parts of it. `drop` is the old
    // buffers being freed in the staging path, `free` the same in the device path, and `other` is what no
    // phase claimed. A resize that was refused after it had already staged and freed still says what it spent
    // - and says `packed=0`, because the layout it restored is the one it started from, not a packed one.
    auto report = [&](bool refused) {
        const int64_t t_total = ggml_time_us() - t_all;
        const int64_t sum     = prof.plan + prof.probe + prof.ctx + prof.alloc + prof.clear + prof.move
                              + prof.stage + prof.unstage + prof.drop + prof.install + prof.free;

        char buf[1024];
        const int n = snprintf(buf, sizeof(buf),
                "path=%s total=%.1fms moved=%.3fMiB copies=%zu batches=%zu vrows=%zu bufs=%zu "
                "plan=%.1fms probe=%.1fms ctx=%.1fms alloc=%.1fms clear=%.1fms "
                "move=%.1fms fence=%.1fms stage=%.1fms unstage=%.1fms staged=%.3fMiB drop=%.1fms "
                "install=%.1fms free=%.1fms other=%.1fms packed=%d refused=%d vmm=%d",
                grown_in_place ? "vmm" : moved_on_device ? "device" : "host",
                t_total / 1000.0, prof.bytes / 1048576.0, prof.n_copy, prof.n_batch, prof.n_vrow, prof.n_buf,
                prof.plan / 1000.0, prof.probe / 1000.0, prof.ctx / 1000.0, prof.alloc / 1000.0, prof.clear / 1000.0,
                prof.move / 1000.0, prof.fence / 1000.0, prof.stage / 1000.0, prof.unstage / 1000.0,
                prof.staged / 1048576.0, prof.drop / 1000.0,
                prof.install / 1000.0, prof.free / 1000.0, (t_total - sum) / 1000.0,
                (!refused && compact) ? 1 : 0, refused ? 1 : 0,
                grown_in_place ? 1 : 0);
        GGML_ASSERT(n > 0 && (size_t) n < sizeof(buf));

        resize_report = buf;
    };

    // [grow] a grow that moves no cell grows the buffers this cache already holds: no second set, no copy, no host
    // staging. Three layouts keep the copy path instead: a shrink, which has to pack cells toward the front; a
    // transposed V, which keeps kv_size elements per embedding row, so a longer kv_size inserts space inside every
    // row instead of appending past the last one; and more than one stream, where stream s starts at s*kv_size*ne0
    // and would move - n_ctx_resize refuses a non-unified cache a few lines up, so n_stream is 1 here. A card whose
    // buffers were not set aside to grow refuses inside grow() and lands on the same path
    if (vmm && !v_trans && !compact && n_new > n_old) {
        grown_in_place = grow(n_new, new_ctxs_bufs, new_layers);
        if (!grown_in_place) {
            // the one case a user who asked for --kv-vmm wants to hear about: it copied, and why is in grow()'s own
            // line just above
            LLAMA_LOG_WARN("%s: kv-vmm: %u -> %u cells could not be grown in place; copying\n", __func__, n_old, n_new);
        }
    } else if (vmm) {
        LLAMA_LOG_INFO("%s: kv-vmm: %u -> %u cells keep the copy path (v_trans=%d compact=%d growing=%d)\n",
                __func__, n_old, n_new, v_trans ? 1 : 0, compact ? 1 : 0, n_new > n_old ? 1 : 0);
    }

    if (!grown_in_place && room_for_both) {
        // a probe: the device said yes, but its accounting is not the allocator's, so a failure here is
        // a fallback and not an error - the backends log it as such (ggml_backend_alloc_probe_begin)
        ggml_backend_alloc_probe_begin();
        const bool built = build(n_new, new_ctxs_bufs, new_layers, new_kv_file);
        ggml_backend_alloc_probe_end();
        if (built) {
            move_on_device(layers, n_old, new_layers, n_new);
            moved_on_device = true;
        }
    }

    if (!grown_in_place && !moved_on_device) {
        LLAMA_LOG_INFO("%s: no room for the old and the new KV tensors at once (%u -> %u cells), staging %u live cells through the host\n",
                __func__, n_old, n_new, n_used);

        stage_arena ar_k, ar_v;
        std::vector<stage_copy> cps_k, cps_v;
        n_staged = stage(layers, n_old, ar_k, ar_v, cps_k, cps_v);

        // the old buffers go here: on a device that is a free of every KV tensor, which is not free
        const int64_t t_drop = ggml_time_us();
        ctxs_bufs.bufs.clear();
        prof.drop = ggml_time_us() - t_drop;
        prof.staged = n_staged;
        // the contexts go with the buffers: the old tensors are gone after this point
        for (auto & layer : layers) {
            layer.k = nullptr;
            layer.v = nullptr;
            layer.k_stream.clear();
            layer.v_stream.clear();
        }

        if (build(n_new, new_ctxs_bufs, new_layers, new_kv_file)) {
            unstage(new_layers, n_new, ar_k, ar_v, cps_k, cps_v, /*at_dst*/ true);
        } else {
            LLAMA_LOG_ERROR("%s: failed to allocate KV tensors for %u cells, restoring the previous %u\n", __func__, n_new, n_old);
            n_install = n_old;
            if (!build(n_old, new_ctxs_bufs, new_layers, new_kv_file)) {
                ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
                LLAMA_LOG_ERROR("%s: could not rebuild the previous %u cells where they were; rebuilding them in %s\n", __func__, n_old, ggml_backend_buft_name(buft_host));
                if (!build(n_old, new_ctxs_bufs, new_layers, new_kv_file, buft_host)) {
                    throw std::runtime_error("failed to restore the KV tensors after a refused resize: no device and no host memory for them");
                }
            }
            unstage(new_layers, n_old, ar_k, ar_v, cps_k, cps_v, /*at_dst*/ false);
        }
    }

    // 6. install the tensors; the cells follow only when the new size is in
    {
        const int64_t t_free = ggml_time_us();
        ctxs_bufs.bufs = std::move(new_ctxs_bufs);   // the old buffers go here
        prof.free = ggml_time_us() - t_free;
    }
    layers         = std::move(new_layers);
    // the old tensors are gone; a file-backed cache now maps the new file, and the old mapping goes with it
    if (new_kv_file || kv_file) {
        kv_file = std::move(new_kv_file);
    }

    if (n_install != n_new) {
        report(true); // restored the old layout after a refused allocation
        return false;
    }

    {
        const int64_t t_install = ggml_time_us();
        llama_kv_cells cells_new;
        cells_new.resize(n_new);
        for (const auto & r : plan) {
            cells_new.set(r.dst, cells.cp(r.src, r.n));
        }
        cells = std::move(cells_new);
        prof.install = ggml_time_us() - t_install;
    }

    v_heads[0] = 0; // a search hint only
    kpool_scan_clear(); // the cells were replaced: every memo of the old layout goes with them

    if (compact) {
        // pooled keys are grouped by cell index in the kpool cache; a move regroups them
        set_kpool_dirty();
    }

    LLAMA_LOG_INFO("%s: %u -> %u cells (%u live, %zu run(s), %s%s), KV now %.2f MiB\n",
            __func__, n_old, n_new, n_used, plan.size(),
            grown_in_place ? "grown in place" : moved_on_device ? "moved on the device" : "staged through the host",
            compact ? ", packed" : "",
            (size_k_bytes() + size_v_bytes()) / (1024.0 * 1024.0));

    // the phases go out with the resize: kept as the report (n_ctx_resize_report) so the caller - llama_context,
    // and through it the server's [pool] line - can put them in a log the library's verbosity does not govern
    report(false);

    LLAMA_LOG_INFO("%s: %s\n", __func__, resize_report.c_str());

    return true;
}

// [pool] every cell costs the same: the tensors hold kv_size rows of every layer that lives on that
// buffer type, so one more cell is one more kv_size-th of each buffer
std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::n_ctx_cost(uint32_t n_new) const {
    std::map<ggml_backend_buffer_type_t, size_t> res;

    const uint32_t n_old = get_size();

    if (other || n_new <= n_old) {
        return res;
    }

    for (const auto & [_, buf] : ctxs_bufs) {
        const size_t bytes = ggml_backend_buffer_get_size(buf.get());
        res[ggml_backend_buffer_get_type(buf.get())] += (bytes / n_old) * (n_new - n_old) + (bytes % n_old) * (n_new - n_old) / n_old;
    }

    return res;
}

void llama_kv_cache::set_n_kv_limit(uint32_t n_kv) {
    n_kv_limit = n_kv;
}

uint32_t llama_kv_cache::get_n_kv_full() const {
    const uint32_t n = get_size();
    return n_kv_limit > 0 ? std::min(n, n_kv_limit) : n;
}

bool llama_kv_cache::get_has_shift() const {
    bool result = false;

    for (uint32_t s = 0; s < n_stream; ++s) {
        result |= v_cells[s].get_has_shift();
    }

    return result;
}

void llama_kv_cache::set_kpool_dirty() {
    kpool_dirty = true;
}

llama_kpool_scan & llama_kv_cache::kpool_scan_for(llama_seq_id seq_id) const {
    return kpool_scans[seq_id];
}

void llama_kv_cache::kpool_scan_erase(llama_seq_id seq_id) const {
    kpool_scans.erase(seq_id);
}

void llama_kv_cache::kpool_scan_erase_others(llama_seq_id seq_id) const {
    for (auto it = kpool_scans.begin(); it != kpool_scans.end(); ) {
        if (it->first != seq_id) {
            it = kpool_scans.erase(it);
        } else {
            ++it;
        }
    }
}

// drop the memo of every id that holds no cells any more (the multi-id seq_rm branch cannot say which)
void llama_kv_cache::kpool_scan_prune() const {
    for (auto it = kpool_scans.begin(); it != kpool_scans.end(); ) {
        const llama_seq_id s = it->first;

        if (s < 0 || (size_t) s >= seq_to_stream.size() || v_cells[seq_to_stream[s]].seq_pos_get(s).empty()) {
            it = kpool_scans.erase(it);
        } else {
            ++it;
        }
    }
}

void llama_kv_cache::kpool_scan_clear() const {
    kpool_scans.clear();
}

bool llama_kv_cache::get_kpool_dirty() const {
    return kpool_dirty;
}

void llama_kv_cache::clear_kpool_dirty() const {
    kpool_dirty = false;
}

ggml_type llama_kv_cache::type_k() const {
    return layers[0].k->type;
}

ggml_type llama_kv_cache::type_v() const {
    return layers[0].v->type;
}

std::vector<uint32_t> llama_kv_cache::get_layer_ids() const {
    std::vector<uint32_t> res;
    res.reserve(layers.size());

    for (const auto & layer : layers) {
        res.push_back(layer.il);
    }

    return res;
}

ggml_tensor * llama_kv_cache::get_k_storage(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k;
}

const llama_kv_cells & llama_kv_cache::get_cells(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return v_cells[seq_to_stream[seq_id]];
}

uint32_t llama_kv_cache::get_stream(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return seq_to_stream[seq_id];
}

// LLAMA_DECODE_PAD=<cells>: n_kv of decode ubatches (decode, verify, draft) is padded to this multiple of 256,
// so their graphs keep their shapes, and their captured device graphs, for that many cells instead of 256
uint32_t llama_kv_decode_pad() {
    static const uint32_t pad = [] {
        const char * e = getenv("LLAMA_DECODE_PAD");
        const int v = e != nullptr ? atoi(e) : 0;
        return v > 256 ? (uint32_t) GGML_PAD(v, 256) : 256u;
    }();
    return pad;
}

uint32_t llama_kv_pad_cells(uint32_t n_tokens, uint32_t n_used) {
    const uint32_t pad = llama_kv_decode_pad();
    // LLAMA_DECODE_PAD_FROM=<cells>: below this many used cells the pad stays 256, a short context would
    // otherwise attend and select over mostly padding
    static const uint32_t pad_from = [] {
        const char * e = getenv("LLAMA_DECODE_PAD_FROM");
        const int v = e != nullptr ? atoi(e) : 0;
        return v > 0 ? (uint32_t) v : 0u;
    }();
    // LLAMA_DECODE_PAD_ROWS=<n>: ubatches of up to n tokens count as decode (default 8). Several seats verify
    // together in ubatches of seats x (draft + 1) rows, which must keep their shapes too
    static const uint32_t pad_rows = [] {
        const char * e = getenv("LLAMA_DECODE_PAD_ROWS");
        const int v = e != nullptr ? atoi(e) : 0;
        return v > 0 ? (uint32_t) v : 8u;
    }();
    if (n_tokens > pad_rows || n_used < pad_from) {
        return 256u;
    }
    const auto & geom = llama_kv_pad_geom();
    if (!geom.empty()) {
        const auto it = std::lower_bound(geom.begin(), geom.end(), std::max<uint32_t>(n_used, 1));
        return it != geom.end() ? *it : geom.back();
    }
    return pad;
}

// LLAMA_DECODE_PAD_GEOM=<percent>: decode pads to the smallest of a fixed series of sizes that holds n_used, each
// the one before plus <percent>, rounded up to LLAMA_DECODE_PAD. The shape changes only when the depth crosses into
// the next size, and the padding stays near <percent> of the real depth. Empty when off
const std::vector<uint32_t> & llama_kv_pad_geom() {
    static const std::vector<uint32_t> geom = [] {
        std::vector<uint32_t> v;
        const char * e = getenv("LLAMA_DECODE_PAD_GEOM");
        const int pct = e != nullptr ? atoi(e) : 0;
        const uint32_t pad = llama_kv_decode_pad();
        for (uint64_t b = pad; pct > 0 && b < (1ull << 31); b = GGML_PAD(b + b*(uint64_t) pct/100 + 1, pad)) {
            v.push_back((uint32_t) b);
        }
        return v;
    }();
    return geom;
}

uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {
    uint32_t result = 0;

    // pad the n_kv value so that the graph remains constant across batches and can be reused
    // note: this also helps some backends with performance (f.ex https://github.com/ggml-org/llama.cpp/pull/16812#issuecomment-3455112220)
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & cells = v_cells[sinfo.strm[s]];

        const uint32_t n_pad = llama_kv_pad_cells((uint32_t) sinfo.size(), cells.used_max_p1());

        result = std::max(std::min(cells.size(), std::max(n_pad, GGML_PAD(cells.used_max_p1(), n_pad))), result);
    }

    return result;
}

uint32_t llama_kv_cache::get_n_kv_slices(const llama_ubatch & ubatch) {
    if (ubatch.n_seqs_unq == 1) {
        return 1;
    }

    // each sequence set of an equal split is a single sequence
    if (ubatch.equal_seqs() && ubatch.n_seqs == ubatch.n_seqs_unq) {
        return ubatch.n_seqs;
    }

    // runs of equal length with a single sequence each, f.ex. one token per sequence or the drafts of several slots
    // there are n_seqs_unq runs, so each run has a different sequence
    if (ubatch.n_tokens % ubatch.n_seqs_unq == 0) {
        const uint32_t n_tps = ubatch.n_tokens/ubatch.n_seqs_unq;

        bool is_runs = true;
        for (uint32_t i = 0; i < ubatch.n_tokens && is_runs; ++i) {
            is_runs = ubatch.n_seq_id[i] == 1 && ubatch.seq_id[i][0] == ubatch.seq_id[i - i%n_tps][0];
        }

        if (is_runs) {
            return ubatch.n_seqs_unq;
        }
    }

    // cannot split into per-sequence slices - a single slice over the cells of all the sequences of the ubatch
    return 1;
}

// per slice: the sequences whose cells form the list of the slice and the min position of the cells that are not masked by the SWA
// res only grows, so its entries keep their seq_ids capacity from one ubatch to the next; the first n_slices are set
static void get_kv_rows_slices(const llama_ubatch & ubatch, uint32_t n_slices, uint32_t n_swa, llama_swa_type swa_type,
                               std::vector<llama_kv_rows_slice> & res) {
    if (res.size() < n_slices) {
        res.resize(n_slices);
    }

    if (n_slices == 1) {
        res[0].seq_ids.assign(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq);
        res[0].p_min = -1;
    } else {
        const uint32_t n_tps = ubatch.n_tokens/n_slices;

        for (uint32_t s = 0; s < n_slices; ++s) {
            res[s].seq_ids.assign(1, ubatch.seq_id[s*n_tps][0]);
            res[s].p_min = -1;
        }
    }

    // the cells below these positions are masked by the SWA for all tokens of the slice
    // only for SWA types that mask more cells as the token position grows
    if (n_swa == 0 || (swa_type != LLAMA_SWA_TYPE_STANDARD && swa_type != LLAMA_SWA_TYPE_CHUNKED)) {
        return;
    }

    const uint32_t n_tps = ubatch.n_tokens/n_slices;

    for (uint32_t s = 0; s < n_slices; ++s) {
        llama_pos p = ubatch.pos[s*n_tps];
        for (uint32_t i = 1; i < n_tps; ++i) {
            p = std::min(p, ubatch.pos[s*n_tps + i]);
        }

        res[s].p_min = swa_type == LLAMA_SWA_TYPE_STANDARD ? p - (llama_pos) n_swa + 1 : (p/(llama_pos) n_swa)*(llama_pos) n_swa;
    }
}

uint32_t llama_kv_cache::get_n_kv_rows(const llama_ubatch & ubatch) const {
    if (n_stream != 1) {
        return 0;
    }

    const uint32_t n_slices = get_n_kv_slices(ubatch);

    const auto & cells = v_cells[0];

    uint32_t n_max = 0;

    get_kv_rows_slices(ubatch, n_slices, n_swa, swa_type, rows_slices);
    const auto & slices = rows_slices;

    for (uint32_t s = 0; s < n_slices; ++s) {
        // a cell shared by several sequences of the slice is counted once per sequence, an upper bound is enough
        uint32_t n = 0;
        for (const llama_seq_id seq_id : slices[s].seq_ids) {
            n += slices[s].p_min < 0 ? cells.seq_n_cells(seq_id) : cells.seq_n_cells(seq_id, slices[s].p_min);
        }

        n_max = std::max(n_max, std::min(n, cells.used_max_p1()));
    }

    const uint32_t n_pad_cur = llama_kv_pad_cells(ubatch.n_tokens, n_max);

    // pad like n_kv so that the graph can be reused
    // never 0, it means that kv_rows are not used (f.ex. the sequences have no cells yet in a cache that shares the cells of another one)
    return std::min(std::max(n_pad_cur, GGML_PAD(n_max, n_pad_cur)), get_size());
}

ggml_tensor * llama_kv_cache::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * k = layers[ikv].k;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_k_gqa = k->ne[0];

    assert(n_embd_k_gqa == hparams.n_embd_k_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    return ggml_view_4d(ctx, k,
            hparams.n_embd_head_k(il), hparams.n_head_kv(il), n_kv, ns,
            ggml_row_size(k->type, hparams.n_embd_head_k(il)),
            ggml_row_size(k->type, n_embd_k_gqa),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_v_gqa = v->ne[0];

    // [TAG_V_CACHE_VARIABLE]
    assert(n_embd_v_gqa >= hparams.n_embd_v_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    if (!v_trans) {
        // note: v->nb[1] <= v->nb[2]
        return ggml_view_4d(ctx, v,
                hparams.n_embd_head_v(il), hparams.n_head_kv(il), n_kv, ns,
                ggml_row_size(v->type, hparams.n_embd_head_v(il)),          // v->nb[1]
                ggml_row_size(v->type, n_embd_v_gqa),                   // v->nb[2]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size),           // v->nb[3]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size)*sinfo.s0);
    }

    // note: v->nb[1] > v->nb[2]
    return ggml_view_4d(ctx, v,
            n_kv, hparams.n_head_kv(il), hparams.n_embd_head_v(il), ns,
            ggml_row_size(v->type, kv_size*hparams.n_embd_head_v(il)),  // v->nb[1]
            ggml_row_size(v->type, kv_size),                        // v->nb[2]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa),           // v->nb[3]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_k_scale(int32_t il) const {
    if (!ggml_needs_scale(type_k())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k_scale;
}

ggml_tensor * llama_kv_cache::get_v_scale(int32_t il) const {
    if (!ggml_needs_scale(type_v())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].v_scale;
}

ggml_tensor * llama_kv_cache::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * k = layers[ikv].k;

    const int64_t n_embd_head = k_cur->ne[0];
    const int64_t n_head      = k_cur->ne[1];
    const int64_t n_tokens    = k_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    // TODO: add ggml helper function for this?
    GGML_ASSERT(ggml_row_size(k_cur->type, n_embd_head) == k_cur->nb[1]);

    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

    const int64_t n_stream = k->ne[2];

    if (n_stream > 1) {
        const int64_t kv_size = get_size();

        assert(n_embd_gqa == k->ne[0]);
        assert(kv_size    == k->ne[1]);

        // merge the buffer across all streams because the idxs are global
        k = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size*n_stream);
    }

    // store the current K values into the cache
    return ggml_set_rows(ctx, k, k_cur, k_idxs);
}

ggml_tensor * llama_kv_cache::cpy_k_part(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il,
        int64_t n_embd, int64_t i_off) const {
    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * k = layers[ikv].k;

    const int64_t n_embd_gqa = k->ne[0];
    const int64_t kv_size    = get_size();
    const int64_t n_stream   = k->ne[2];

    GGML_ASSERT(i_off >= 0 && i_off + n_embd <= n_embd_gqa);
    GGML_ASSERT(k_cur->ne[0] == n_embd);

    // merge the streams: k_idxs are global, exactly as in cpy_k
    ggml_tensor * k2 = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size*n_stream);

    // a row-slice view of every cell. ggml_set_rows needs contiguous rows in the DEST,
    // which ggml_is_contiguous_rows() grants for a view whose ne[0] slice is contiguous.
    ggml_tensor * dst = ggml_view_2d(ctx, k2, n_embd, kv_size*n_stream,
            k2->nb[1], ggml_row_size(k2->type, i_off));

    return ggml_set_rows(ctx, dst, k_cur, k_idxs);
}

ggml_tensor * llama_kv_cache::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const int64_t n_embd_head = v_cur->ne[0];
    const int64_t n_head      = v_cur->ne[1];
    const int64_t n_tokens    = v_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    GGML_ASSERT(ggml_row_size(v_cur->type, n_embd_head) == v_cur->nb[1]);

    const int64_t n_stream = v->ne[2];

    // take this branch when FA is enabled (the V cache is not transposed)
    if (!v_trans) {
        v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);

        if (n_stream > 1) {
            const int64_t kv_size = get_size();

            assert(n_embd_gqa == v->ne[0]);
            assert(kv_size    == v->ne[1]);

            // merge the buffer across all streams because the idxs are global
            v = ggml_reshape_2d(ctx, v, n_embd_gqa, kv_size*n_stream);
        }

        return ggml_set_rows(ctx, v, v_cur, v_idxs);
    }

    if (ggml_row_size(v_cur->type, n_embd_gqa) == v_cur->nb[2]) {
        // we can merge dims 0, 1 and 2
        v_cur = ggml_reshape_2d(ctx, v_cur, n_embd_gqa, n_tokens);
    } else {
        // otherwise -> make a copy to get contiguous data
        v_cur = ggml_cont_2d   (ctx, v_cur, n_embd_gqa, n_tokens);
    }

    // [TAG_V_CACHE_VARIABLE]
    if (n_embd_gqa < v->ne[0]) {
        v_cur = ggml_pad(ctx, v_cur, v->ne[0] - n_embd_gqa, 0, 0, 0);
    }

    // in this branch the v_idxs are constructed in such a way that each row is a single head element
    ggml_tensor * v_view = ggml_reshape_2d(ctx, v, 1, ggml_nelements(v));

    v_cur = ggml_reshape_2d(ctx, v_cur, 1, ggml_nelements(v_cur));

    return ggml_set_rows(ctx, v_view, v_cur, v_idxs);
}

ggml_tensor * llama_kv_cache::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);

    ggml_set_input(k_idxs);
    ggml_set_name(k_idxs, "attn_inp_k_idxs");

    return k_idxs;
}

ggml_tensor * llama_kv_cache::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * v_idxs;

    if (!v_trans) {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    } else {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens*hparams.n_embd_v_gqa_max());
    }

    ggml_set_input(v_idxs);
    ggml_set_name(v_idxs, "attn_inp_v_idxs");

    return v_idxs;
}

std::vector<ggml_tensor *> llama_kv_cache::get_k_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].k_rot;
    }
    return res;
}

std::vector<ggml_tensor *> llama_kv_cache::get_v_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].v_rot;
    }
    return res;
}

void llama_kv_cache::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const int64_t offs = sinfo.strm[s]*get_size();

        for (uint32_t i = 0; i < sinfo.size(); ++i) {
            data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
        }
    }
}

void llama_kv_cache::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    if (!v_trans) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*get_size();

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
            }
        }
    } else {
        // note: the V cache is transposed when not using flash attention
        const int64_t kv_size = get_size();

        const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa_max();

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*kv_size*n_embd_v_gqa;

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    data[s*sinfo.size()*n_embd_v_gqa + i*n_embd_v_gqa + j] = offs + j*kv_size + sinfo.idxs[s][i];
                }
            }
        }
    }
}

void llama_kv_cache::set_input_k_shift(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        for (uint32_t i = 0; i < cells.size(); ++i) {
            data[s*cells.size() + i] = cells.is_empty(i) ? 0 : cells.get_shift(i);
        }
    }
}

struct args_set_input_attn_mask {
    const llama_hparams & hparams;
    const llama_ubatch  * ubatch;

    const std::vector<llama_kv_cells> & v_cells;
    const std::vector<uint32_t>       & seq_to_stream;

    uint32_t       n_swa;
    llama_swa_type swa_type;

    int64_t n_kv;
    int64_t n_stream;
    int64_t n_tps;

    // cell of each mask column per stream, nullptr if the columns are the cells
    const int32_t * rows;

    // every token of a sequence reuses the mask row of the first one (dspark draft blocks)
    bool block_uniform;

    // the token rows of each stream this call fills, [ii0, ii1)
    int64_t ii0 = 0;
    int64_t ii1 = -1;
};

template<typename T, bool causal, bool swa, bool is_2d, bool alibi>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
  //const auto & hparams = args.hparams;
    const auto & ubatch  = args.ubatch;

    const auto & v_cells       = args.v_cells;
    const auto & seq_to_stream = args.seq_to_stream;

    const uint32_t       n_swa    = args.n_swa;
    const llama_swa_type swa_type = args.swa_type;

    const int64_t n_kv     = args.n_kv;
    const int64_t n_stream = args.n_stream;
    const int64_t n_tps    = args.n_tps;

    const int32_t * rows_all = args.rows;

    const T mask_keep = llama_cast<T>(0.0f);
    const T mask_drop = llama_cast<T>(-INFINITY);

    // the min position in the batch for each sequence
    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    std::fill(seq_pos_min, seq_pos_min + LLAMA_MAX_SEQ, INT32_MAX);

    // first token of each sequence, used when the mask rows are shared within a sequence
    uint32_t seq_first[LLAMA_MAX_SEQ];
    std::fill(seq_first, seq_first + LLAMA_MAX_SEQ, ubatch->n_tokens);

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];

        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
        seq_first[seq_id]   = std::min(seq_first[seq_id],   i);
    }

    // per-thread scratch: input filling can run on several threads, and the lists keep their capacity between ubatches
    thread_local std::vector<std::vector<uint32_t>> seq_idxs(LLAMA_MAX_SEQ);

    for (uint32_t s = 0; s < n_stream; ++s) {
        // bookkeeping of the KQ mask cells that could change for other tokens of the same sequence:
        // the row a sequence's mask was first built in (UINT32_MAX: not yet), and its cell list
        uint32_t seq_srct[LLAMA_MAX_SEQ];
        std::fill(seq_srct, seq_srct + LLAMA_MAX_SEQ, UINT32_MAX);

        const int32_t * rows = rows_all ? rows_all + s*n_kv : nullptr;

        const int64_t ii1 = args.ii1 < 0 ? n_tps : args.ii1;
        for (uint32_t ii = args.ii0; ii < ii1; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

            // shared mask rows: every query of the sequence uses the row of its first token
            const uint32_t iq = args.block_uniform ? seq_first[seq_id] : i;

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[iq];

            // for M-RoPE
            const llama_pos p1_x = is_2d ? ubatch->pos[iq + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[iq + ubatch->n_tokens]   : 0;

            const uint64_t idst = n_kv*i;

            // for tokens of the same sequence, the mask is mostly the same, so we can reuse it
            // the only cells that could change are the ones that are with similar positions as the
            //   ones in the batch (i.e. due to causal masking, SWA, etc.)
            // keep track of those cells and shortcut the loop to save time
            // note: this optimization is not compatible with Alibi position encoding
            // ref:  https://github.com/ggml-org/llama.cpp/pull/18842
            bool prev = false;

            auto & idxs = seq_idxs[seq_id];

            if (!alibi) {
                if (seq_srct[seq_id] != UINT32_MAX) {
                    const uint32_t srct = seq_srct[seq_id];

                    const uint64_t idst_prev = n_kv*srct;

                    std::copy(data + idst_prev, data + idst_prev + n_kv, data + idst);

                    prev = true;
                } else {
                    idxs.clear();
                    idxs.reserve(ubatch->n_tokens + n_swa + 32);

                    seq_srct[seq_id] = i;
                }
            }

            for (uint32_t jj = 0; jj < n_kv; ++jj) {
                // column of the mask
                uint32_t c = jj;

                // we have an exiting mask for this sequence -> update just seq_idxs
                if (!alibi) {
                    if (prev) {
                        if (jj >= idxs.size()) {
                            break;
                        }

                        c = idxs[jj];
                    }
                }

                // cell of the column, negative for padding
                const int32_t j = rows ? rows[c] : (int32_t) c;

                if (j < 0 || cells.is_empty(j)) {
                    goto skip;
                }

                // mask the token if not the same sequence
                if (!cells.seq_has(j, seq_id)) {
                    goto skip;
                }

                p0 = cells.pos_get(j);

                if (!alibi) {
                    if (!prev) {
                        // record all cells for which: p0 >= seq_pos_min[seq_id] - n_swa - 32
                        if (p0 + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) {
                            idxs.push_back(c);
                        }
                    }
                }

                if (causal) {
                    // mask future tokens
                    if (p0 > p1) {
                        goto skip;
                    }

                    // M-RoPE causal mask
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);

                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                // apply SWA if any
                if (swa) {
                    // see llama_non_causal_type
                    const bool in_span = !causal && args.hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL && p0 >= seq_pos_min[seq_id];
                    if (!in_span && llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    data[idst + c] = llama_cast<T>(static_cast<float>(-std::abs(p0 - p1)));
                } else {
                    data[idst + c] = mask_keep;
                }

                continue;
skip:
                data[idst + c] = mask_drop;
            }
        }
    }
}

template<typename T, bool causal, bool swa, bool is_2d>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool alibi = args.hparams.use_alibi;
    if (alibi) {
        set_input_attn_mask_impl<T, causal, swa, is_2d, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, is_2d, false>(args, data);
    }
}

template<typename T, bool causal, bool swa>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool is_2d = args.ubatch->is_pos_2d();
    if (is_2d) {
        set_input_attn_mask_impl<T, causal, swa, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, false>(args, data);
    }
}

template<typename T, bool causal>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool swa = args.swa_type != LLAMA_SWA_TYPE_NONE;
    if (swa) {
        set_input_attn_mask_impl<T, causal, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, false>(args, data);
    }
}

template<typename T>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data, bool causal_attn) {
    if (causal_attn) {
        set_input_attn_mask_impl<T, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, false>(args, data);
    }
}

void llama_kv_cache::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    // fill the cell rows of each slice
    if (attn_mask.rows && attn_mask.rows->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(attn_mask.rows->buffer));
        GGML_ASSERT(n_stream == 1);

        const int64_t n_rows   = attn_mask.rows->ne[0];
        const int64_t n_slices = attn_mask.rows->ne[1];

        const auto & cells = v_cells[0];
        int32_t * data = (int32_t *) attn_mask.rows->data;

        get_kv_rows_slices(*ubatch, (uint32_t) n_slices, n_swa, swa_type, rows_slices);
        cells.get_seq_cells(rows_slices.data(), n_slices, data, n_rows);
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    if (attn_mask.raw && attn_mask.raw->buffer) {
        ggml_tensor * dst = attn_mask.raw;
        const int32_t * rows = attn_mask.rows && attn_mask.rows->buffer ? (const int32_t *) attn_mask.rows->data : nullptr;

        const uint32_t n_tokens = ubatch->n_tokens;

        const int64_t n_kv     = dst->ne[0];
        const int64_t n_stream = dst->ne[3]; // num streams in the current ubatch

        GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

        const bool lim = dst->type == GGML_TYPE_I32;
        if (rows && !lim) {
            GGML_ASSERT(attn_mask.rows->ne[0] == n_kv && attn_mask.rows->ne[1] == n_stream);
        }
        if (lim) {
            GGML_ASSERT(rows != nullptr && n_stream == 1 && attn_mask.rows->ne[1] == n_stream);
            GGML_ASSERT(n_kv == 2);
        }

        GGML_ASSERT(n_tokens%n_stream == 0);

        // n_tps == n_tokens_per_stream
        const int64_t n_tps = n_tokens/n_stream;

        // see llama_non_causal_type
        // only the SWA cache (or the SWA layers of a single cache) become non-causal
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY) {
            causal_attn = swa_type == LLAMA_SWA_TYPE_NONE;
        }
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY) {
            causal_attn = swa_type != LLAMA_SWA_TYPE_NONE;
        }

        if (lim) {
            // row-limit mask: the visible cells of a row are one [lo, hi) range of the slice's cell list.
            // The list is sorted by position (one sequence per slice), so the range is binary-searched.
            const auto & cells = v_cells[0];
            const int64_t n_rows = attn_mask.rows->ne[0];
            const int64_t n_sl   = attn_mask.rows->ne[1];
            const int32_t * rows_all = rows;
            const auto & ub  = *ubatch;

            uint32_t seq_first[LLAMA_MAX_SEQ];
            std::fill(seq_first, seq_first + LLAMA_MAX_SEQ, ub.n_tokens);
            for (uint32_t i = 0; i < ub.n_tokens; ++i) {
                const llama_seq_id seq_id = ub.seq_id[i][0];
                seq_first[seq_id] = std::min(seq_first[seq_id], i);
            }

            for (int64_t s = 0; s < n_sl; ++s) {
                GGML_ASSERT(s < (int64_t) rows_slices.size() && rows_slices[s].seq_ids.size() == 1);
                const llama_seq_id seq_slice = rows_slices[s].seq_ids[0];
                const int32_t * list = rows_all + s*n_rows;

                int64_t valid = 0;
                while (valid < n_rows && list[valid] >= 0) {
                    ++valid;
                }
                auto pos_at = [&](int64_t c) -> int64_t {
                    return cells.pos_get(list[c]);
                };

                for (int64_t ii = 0; ii < n_tps; ++ii) {
                    const int64_t i = s*n_tps + ii;
                    const llama_seq_id seq_id = ub.seq_id[i][0];
                    GGML_ASSERT(seq_id == seq_slice);
                    const uint32_t iq = attn_mask.block_uniform ? seq_first[seq_id] : (uint32_t) i;
                    const int64_t  p1 = ub.pos[iq];

                    int64_t L = INT32_MIN, U = INT32_MAX;
                    if (causal_attn) {
                        U = p1;
                    }
                    switch (swa_type) {
                        case LLAMA_SWA_TYPE_NONE:
                            break;
                        case LLAMA_SWA_TYPE_STANDARD:
                            L = (int64_t) p1 - (int64_t) n_swa + 1;
                            break;
                        case LLAMA_SWA_TYPE_CHUNKED:
                            L = ((int64_t) p1/(int64_t) n_swa)*(int64_t) n_swa;
                            break;
                        case LLAMA_SWA_TYPE_SYMMETRIC:
                            L = (int64_t) p1 - (int64_t) (n_swa/2);
                            U = std::min(U, (int64_t) p1 + (int64_t) (n_swa/2));
                            break;
                    }

                    int64_t lo = 0;
                    if (L > INT32_MIN) {
                        int64_t a = 0, b = valid;
                        while (a < b) {
                            const int64_t m = (a + b)/2;
                            if (pos_at(m) < L) { a = m + 1; } else { b = m; }
                        }
                        lo = a;
                    }
                    int64_t hi = valid;
                    if (U < INT32_MAX) {
                        int64_t a = lo, b = valid;
                        while (a < b) {
                            const int64_t m = (a + b)/2;
                            if (pos_at(m) <= U) { a = m + 1; } else { b = m; }
                        }
                        hi = a;
                    }
                    if (hi < lo) {
                        hi = lo;
                    }
                    int32_t * lp = (int32_t *) ((char *) dst->data + ii*dst->nb[1] + s*dst->nb[3]);
                    lp[0] = (int32_t) lo;
                    lp[1] = (int32_t) hi;
                }
            }
            return;
        }

        //const int64_t t_start = ggml_time_us();

        const args_set_input_attn_mask args = {
            /*.hparams          =*/ hparams,
            /*.ubatch           =*/ ubatch,
            /*.v_cells          =*/ v_cells,
            /*.seq_to_stream    =*/ seq_to_stream,
            /*.n_swa            =*/ n_swa,
            /*.swa_type         =*/ swa_type,
            /*.n_kv             =*/ n_kv,
            /*.n_stream         =*/ n_stream,
            /*.n_tps            =*/ n_tps,
            /*.rows             =*/ rows,
            /*.block_uniform    =*/ attn_mask.block_uniform,
        };

        // [input-threads] row ranges per thread: a range starts its own reuse bookkeeping, and the cells it
        // records cover the whole batch's positions (seq_pos_min), so every row comes out the same
        llama_parallel_rows(n_tps, llama_input_threads(), [&](int64_t r0, int64_t r1) {
            args_set_input_attn_mask a = args;
            a.ii0 = r0;
            a.ii1 = r1;
            if (dst->type == GGML_TYPE_F16) {
                set_input_attn_mask_impl<ggml_fp16_t>(a, (ggml_fp16_t *) dst->data, causal_attn);
            } else {
                set_input_attn_mask_impl<float>(a, (float *) dst->data, causal_attn);
            }
        });

        //const int64_t t_end = ggml_time_us();

        //LLAMA_LOG_ERROR("%s: kq mask time: %0.3f ms\n", __func__, (t_end - t_start)/1000.0);
    }
}

void llama_kv_cache::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    const auto & cells = v_cells[0];

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    int32_t * data = (int32_t *) dst->data;

    const int32_t n_kv = dst->ne[0];

    for (int h = 0; h < 1; ++h) {
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = 0; j < n_kv; ++j) {
                // the position when the cells is empty is irrelevant - it will be masked out later in the attention
                const llama_pos p0 = cells.is_empty(j) ? -1 : cells.pos_get(j);

                data[h*(n_kv*n_tokens) + i*n_kv + j] = llama_relative_position_bucket(p0, ubatch->pos[i], hparams.n_rel_attn_bkts, false);
            }
        }
    }
}

void llama_kv_cache::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const {
    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    GGML_ASSERT(pool_idxs->ne[0] == kpool && tail_idxs->ne[0] == kpool);
    GGML_ASSERT(pool_mask->type == GGML_TYPE_F16);
    GGML_ASSERT(sinfo.idxs.size() == 1 && sinfo.idxs[0].size() == ubatch->n_tokens);

    const auto & cells = v_cells[0];

    const int64_t  n_tokens = ubatch->n_tokens;
    const int64_t  n_pool   = pool_idxs->ne[1];
    const uint32_t n_planes = hparams.n_pos_per_embd();
    GGML_ASSERT(pool_mask->ne[0] == n_pool && pool_pos->ne[0] == n_pool*n_planes && n_kv <= cells.size());

    // one pool per kpool consecutive tokens of each sequence of the ubatch, in sequence order
    // the order is the position, then the cell: the tokens of an image share their position with M-RoPE
    // sequences that share a prefix share its pools, a lone sequence has nothing to share
    std::vector<int32_t> idxs;
    std::vector<int32_t> first;
    std::map<std::vector<int32_t>, int32_t> pool_of;
    const bool dedup = ubatch->n_seqs_unq > 1;

    // the pool of each group of each sequence
    std::vector<std::vector<int32_t>> seq_pools(ubatch->n_seqs_unq);

    // the cells of each sequence in order, and the rank of each cell in its sequence
    std::vector<std::vector<int32_t>> order(ubatch->n_seqs_unq);
    std::vector<std::vector<int32_t>> rank (ubatch->n_seqs_unq);

    std::vector<std::pair<llama_pos, int32_t>> seq_cells;
    std::vector<int32_t> members(kpool);
    for (uint32_t s = 0; s < ubatch->n_seqs_unq; ++s) {
        const llama_seq_id seq_id = ubatch->seq_id_unq[s];

        seq_cells.clear();
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (!cells.is_empty(j) && cells.seq_has(j, seq_id)) {
                seq_cells.emplace_back(cells.pos_get(j), (int32_t) j);
            }
        }
        if (!std::is_sorted(seq_cells.begin(), seq_cells.end())) {
            std::sort(seq_cells.begin(), seq_cells.end());
        }

        auto & ord = order[s];
        auto & rnk = rank[s];
        ord.resize(seq_cells.size());
        rnk.assign(n_kv, -1);
        for (size_t r = 0; r < seq_cells.size(); ++r) {
            ord[r] = seq_cells[r].second;
            rnk[ord[r]] = (int32_t) r;
        }

        for (int32_t g = 0; (size_t) (g + 1)*kpool <= ord.size(); ++g) {
            const auto beg = ord.begin() + g*kpool;
            const auto end = beg + kpool;
            int32_t k = (int32_t) first.size();
            if (dedup) {
                members.assign(beg, end);
                k = pool_of.try_emplace(members, k).first->second;
            }
            if (k == (int32_t) first.size()) {
                idxs.insert(idxs.end(), beg, end);
                first.push_back(*beg);
            }
            seq_pools[s].push_back(k);
        }
    }

    if ((int64_t) first.size() > n_pool) {
        GGML_ABORT("the ubatch has %zu pools, the graph has room for %lld", first.size(), (long long) n_pool);
    }

    // an unused pool is never picked, its score is -inf, but its members are still gathered: any cell does
    std::vector<int32_t> pool_idxs_data(kpool*n_pool, 0);
    std::copy(idxs.begin(), idxs.end(), pool_idxs_data.begin());

    // the pooled key is rotated at the position of its first member, the M-RoPE planes are t, y, x, t
    std::vector<int32_t> pool_pos_data(n_pool*n_planes, 0);
    for (size_t k = 0; k < first.size(); ++k) {
        const llama_pos t = cells.pos_get(first[k]);
        pool_pos_data[k] = t;
        if (n_planes == 4) {
            const auto & e = cells.ext_get(first[k]);
            pool_pos_data[1*n_pool + k] = e.y;
            pool_pos_data[2*n_pool + k] = e.x;
            pool_pos_data[3*n_pool + k] = t;
        }
    }

    std::vector<ggml_fp16_t> pool_mask_data(n_pool*n_tokens, ggml_fp32_to_fp16(-INFINITY));
    std::vector<int32_t>     tail_idxs_data(kpool*n_tokens, 0);

    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    for (int64_t i = 0; i < n_tokens; ++i) {
        // a token shared by several sequences has the same history in each, so its first one stands for all
        const llama_seq_id seq_id = ubatch->seq_id[i][0];
        const uint32_t     s      = ubatch->seq_idx[seq_id];
        const int32_t      r      = rank[s][sinfo.idxs[0][i]];
        GGML_ASSERT(r >= 0);
        const int32_t      group  = r/kpool;

        // the token sees the full pools of its sequence before its own
        for (int32_t g = 0; g < group; ++g) {
            pool_mask_data[i*n_pool + seq_pools[s][g]] = zero;
        }

        // the token's own pool, up to the token itself, the token's cell again for the members it does not have yet
        for (int32_t m = 0; m < (int32_t) kpool; ++m) {
            const int32_t rm = group*(int32_t) kpool + m;
            tail_idxs_data[i*kpool + m] = rm <= r ? order[s][rm] : (int32_t) sinfo.idxs[0][i];
        }
    }

    ggml_backend_tensor_set(pool_idxs, pool_idxs_data.data(), 0, ggml_nbytes(pool_idxs));
    ggml_backend_tensor_set(pool_pos,  pool_pos_data.data(),  0, ggml_nbytes(pool_pos));
    ggml_backend_tensor_set(pool_mask, pool_mask_data.data(), 0, ggml_nbytes(pool_mask));
    ggml_backend_tensor_set(tail_idxs, tail_idxs_data.data(), 0, ggml_nbytes(tail_idxs));
}

bool llama_kv_cache::has_cell_ext() const {
    // M-RoPE needs the 2D position, the PLE / Engram n-gram hashes need the token id
    return hparams.n_pos_per_embd() > 1 || hparams.ple_n_heads > 0;
}

void llama_kv_cache::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    const int64_t n_kv = dst->ne[0];
    std::vector<int32_t> data(n_kv * ubatch->n_tokens);
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const auto & cells = v_cells.at(seq_to_stream.at(ubatch->seq_id[i][0]));
        for (int64_t j = 0; j < n_kv; ++j) {
            const int64_t distance = cells.is_empty(j) ? -1 : int64_t(ubatch->pos[i]) - cells.pos_get(j);
            data[i*n_kv + j] = distance >= 0 && distance < extent ? distance : extent;
        }
    }
    ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
}

void llama_kv_cache::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    res.clear();
    res.resize(n_tokens*n, LLAMA_TOKEN_NULL);

    if (n == 0) {
        return;
    }

    // note: apply_ubatch() has already stored the current ubatch, so the cells cover the tokens
    //       of this very ubatch as well, which is what we want
    // the nearest cell at or before a position also resolves M-RoPE gaps, where multiple tokens
    // share the same temporal pos

    // an embd (multimodal) ubatch can repeat one position for a whole image, so positions
    // do not encode the token order; resolve its predecessors by ubatch order instead
    // same for a mixed ubatch
    const bool by_order = !ubatch.token || ubatch.is_mixed();

    std::vector<uint32_t> ord; // index among the ubatch tokens of the same seq
    std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idx;

    if (by_order) {
        ord.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            auto & v = seq_idx[ubatch.seq_id[i][0]];
            ord[i] = v.size();
            v.push_back(i);
        }
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        // TODO: a token that belongs to more than one sequence has an ambiguous history.
        //       the n-gram architectures have to reject such batches
        const llama_seq_id seq_id = ubatch.seq_id[i][0];

        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos d = (llama_pos) (n - j);

            llama_pos p;
            if (by_order) {
                const auto & v = seq_idx[seq_id];
                const int64_t k = (int64_t) ord[i] - d;
                // k >= 0: an earlier token of this very ubatch; k < 0: before the chunk
                p = k >= 0 ? ubatch.pos[v[k]] : ubatch.pos[v[0]] + (llama_pos) k;
            } else {
                p = ubatch.pos[i] - d;
            }

            if (p < 0) {
                continue;
            }

            res[i*n + j] = v_cells[seq_to_stream[seq_id]].seq_pos_tok_le(seq_id, p);
        }
    }
}

void llama_kv_cache::get_cells_in_pos_range(
        llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const {
    res.clear();
    if (p0 >= p1) {
        return;
    }

    const auto & cells = v_cells.at(seq_to_stream[seq_id]);
    const uint32_t lim = std::min<uint32_t>(n_kv, cells.size());

    for (uint32_t c = 0; c < lim; ++c) {
        if (cells.is_empty(c) || !cells.seq_has(c, seq_id)) {
            continue;
        }
        const llama_pos p = cells.pos_get(c);
        if (p >= p0 && p < p1) {
            res.push_back(c);
        }
    }
}

size_t llama_kv_cache::total_size() const {
    size_t size = 0;

    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_kv_cache::size_k_bytes() const {
    size_t size_k_bytes = 0;

    for (const auto & layer : layers) {
        size_k_bytes += ggml_nbytes(layer.k);
    }

    return size_k_bytes;
}

size_t llama_kv_cache::size_v_bytes() const {
    size_t size_v_bytes = 0;

    for (const auto & layer : layers) {
        size_v_bytes += layer.v ? ggml_nbytes(layer.v) : 0;
    }

    return size_v_bytes;
}

ggml_tensor * llama_kv_cache::build_rope_shift(
        const llama_cparams & cparams,
               ggml_context * ctx,
                ggml_tensor * k,
                ggml_tensor * shift,
                ggml_tensor * rot,
                   uint32_t   il) const {
    const llama_rope_params rp = is_indexer ? model.get_rope_params_indexer(cparams, il) : model.get_rope_params(cparams, il);

    const auto rope_type = rp.type == LLAMA_ROPE_TYPE_MROPE || rp.type == LLAMA_ROPE_TYPE_IMROPE
                                // @ngxson : this is a workaround
                                // for M-RoPE, we want to rotate the whole vector when doing KV shift
                                // a normal RoPE should work, we just need to use the correct ordering
                                // ref: https://github.com/ggml-org/llama.cpp/pull/13870
                                ? LLAMA_ROPE_TYPE_NEOX
                                : rp.type;

    const int64_t n_head_kv     = hparams.n_head_kv(il);
    const int64_t n_embd_k_gqa  = hparams.n_embd_k_gqa(il);
    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
    const int64_t n_cells       = ggml_nelements(k)/n_embd_k_gqa;

    if (!ggml_is_quantized(k->type) && !ggml_needs_scale(k->type) && !rot && !rp.k_norm) {
        // we rotate only the n_rot dimensions
        ggml_tensor * k_rope =
            ggml_view_3d(ctx, k,
                rp.n_rot, n_head_kv, n_cells,
                ggml_row_size(k->type, n_embd_head_k),
                ggml_row_size(k->type, n_embd_k_gqa),
                ggml_row_size(k->type, rp.n_offs));

        return ggml_rope_ext_inplace(ctx, k_rope,
                shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    // convert to f32 -> RoPE -> convert back, on whole rows as a head is not always a multiple of the block size
    ggml_tensor * tmp = ggml_reshape_3d(ctx, ggml_cast(ctx, k, GGML_TYPE_F32), n_embd_head_k, n_head_kv, n_cells);

    // rotate back
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    // the RMS norm commutes with RoPE, but the weight does not
    if (rp.k_norm) {
        tmp = ggml_div(ctx, tmp, rp.k_norm);
    }

    tmp = ggml_rope_ext(ctx, tmp,
            shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
            rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    if (rp.n_offs > 0) {
        tmp = ggml_rope_set_offset(tmp, rp.n_offs);
    }

    if (rp.k_norm) {
        tmp = ggml_mul(ctx, tmp, rp.k_norm);
    }

    // rotate fwd
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    return ggml_cpy(ctx, tmp, k);
}

class llm_graph_input_k_shift : public llm_graph_input_i {
public:
    llm_graph_input_k_shift(const llama_kv_cache * kv_self) : kv_self(kv_self) {}
    virtual ~llm_graph_input_k_shift() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * k_shift; // I32 [kv_size*n_stream]

    const llama_kv_cache * kv_self;
};

void llm_graph_input_k_shift::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (k_shift && k_shift->buffer) {
        kv_self->set_input_k_shift(k_shift);
    }
}

ggml_cgraph * llama_kv_cache::build_graph_shift(llm_graph_result * res, llama_context * lctx) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    GGML_ASSERT(!other);

    auto * ctx = res->get_ctx();
    auto * gf  = res->get_gf();

    auto inp = std::make_unique<llm_graph_input_k_shift>(this);

    inp->k_shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) get_size()*n_stream);
    ggml_set_input(inp->k_shift);

    const auto & cparams = lctx->get_cparams();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        if (!hparams.has_rope(il)) {
            continue;
        }

        ggml_tensor * cur = build_rope_shift(cparams, ctx, layer.k, inp->k_shift, layer.k_rot, il);

        ggml_build_forward_expand(gf, cur);
    }

    res->add_input(std::move(inp));

    return gf;
}

void llama_kv_cache::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    io.write(&n_stream, sizeof(n_stream));

    if (io.layout_only()) {
        io.write(&n_swa, sizeof(n_swa));
        io.write(&swa_type, sizeof(swa_type));
        state_write_data(io, { 0, {} });
        return;
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        cell_ranges_t cr { s, {} };

        uint32_t cell_count = 0;

        const auto & cells = v_cells[s];

        // Count the number of cells with the specified seq_id
        // Find all the ranges of cells with this seq id (or all, when -1)
        uint32_t cell_range_begin = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            bool add_cell = true;

            add_cell = add_cell && !cells.is_empty(i);
            add_cell = add_cell && (seq_id == -1 || cells.seq_has(i, seq_id));

            // check the cell is not SWA-masked
            if (add_cell && seq_id != -1) {
                const bool is_masked = llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), cells.seq_pos_max(seq_id));

                add_cell = !is_masked;
            }

            if (add_cell) {
                ++cell_count;
                if (cell_range_begin == cells.size()) {
                    cell_range_begin = i;
                }
            } else {
                if (cell_range_begin != cells.size()) {
                    cr.data.emplace_back(cell_range_begin, i);
                    cell_range_begin = cells.size();
                }
            }
        }

        if (cell_range_begin != cells.size()) {
            cr.data.emplace_back(cell_range_begin, cells.size());
        }

        // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
        uint32_t cell_count_check = 0;
        for (const auto & range : cr.data) {
            cell_count_check += range.second - range.first;
        }
        GGML_ASSERT(cell_count == cell_count_check);

        io.write(&cell_count, sizeof(cell_count));

        // skip empty streams
        if (cell_count == 0) {
            continue;
        }

        state_write_meta(io, cr, seq_id);
        state_write_data(io, cr);
    }
}

// a span writes the rows of seq_id whose absolute position is in [p0, p1) in state_write()'s meta+data framing,
// but in ascending POSITION order, so the bytes depend on the rows and not on where the pool put them. Ranges
// coalesce only pool-contiguous runs, so a scattered sequence becomes several ranges of the right rows.
bool llama_kv_cache::state_span_supported() const {
    return other == nullptr;
}

// with no sliding window, PARTIAL_ONLY returns before it writes anything (see state_write_sinfo), so the partial
// state and a span of rows are disjoint; with one, PARTIAL_ONLY is the window's own rows
bool llama_kv_cache::state_partial_has_rows() const {
    return swa_type != LLAMA_SWA_TYPE_NONE;
}

// the sequence's own stream first: a sequence's rows live in one stream (seq_to_stream, and with --kv-unified there
// is only one), and the reader installs whatever section it finds into the destination sequence's stream, not the
// one the blob names (state_read_span_sinfo). So the section index says which seat held the rows, and nothing else -
// and the disk tier hashes these bytes, so a conversation restored onto another seat rehashed every window of itself
// as new. Emitting the rows in the first section makes the bytes say what they hold.
std::vector<uint32_t> llama_kv_cache::span_stream_order(llama_seq_id seq_id) const {
    std::vector<uint32_t> order;
    order.reserve(n_stream);

    const uint32_t strm_self = seq_to_stream[seq_id];
    order.push_back(strm_self);

    for (uint32_t s = 0; s < n_stream; ++s) {
        if (s != strm_self) {
            order.push_back(s);
        }
    }

    return order;
}

// the rows of seq_id in stream s with position in [p0, p1), in span order: ascending position, ties in ascending
// cell. Stable across a restore, which installs a span's rows into cells in the order the span lists them
void llama_kv_cache::span_rows(uint32_t s, llama_seq_id seq_id, llama_pos p0, llama_pos p1,
        std::vector<std::pair<llama_pos, uint32_t>> & rows) const {
    const auto & cells = v_cells[s];

    rows.clear();

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.is_empty(i) || !cells.seq_has(i, seq_id)) {
            continue;
        }

        const llama_pos pos = cells.pos_get(i);

        if (pos < p0 || pos >= p1) {
            continue;
        }

        // the rule state_write() applies, kept identical: a masked cell is not part of this sequence's state
        if (llama_hparams::is_masked_swa(n_swa, swa_type, pos, cells.seq_pos_max(seq_id))) {
            continue;
        }

        rows.emplace_back(pos, i);
    }

    // the walk is in cell order, so sorting (pos, cell) is the stable sort on position. A pool seat's cells are
    // usually in position order already, and a whole conversation is too many rows to sort for nothing
    if (!std::is_sorted(rows.begin(), rows.end())) {
        std::sort(rows.begin(), rows.end());
    }
}

// rows [r0, r1) of each run's window, in its own framing: n_stream, then per stream a cell count and the cells
void llama_kv_cache::state_write_span_rows(llama_io_write_i * const * ios, const llama_state_span_rows * spans, uint32_t n, llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0);

    if (n == 0) {
        return;
    }

    llama_pos lo = spans[0].p0;
    llama_pos hi = spans[0].p1;

    for (uint32_t i = 0; i < n; ++i) {
        GGML_ASSERT(spans[i].p0 <= spans[i].p1);
        GGML_ASSERT(spans[i].r0 <= spans[i].r1);

        lo = std::min(lo, spans[i].p0);
        hi = std::max(hi, spans[i].p1);

        ios[i]->write(&n_stream, sizeof(n_stream));
    }

    std::vector<std::pair<llama_pos, uint32_t>> rows;

    for (const uint32_t s : span_stream_order(seq_id)) {
        // one walk for every run: the rows of [lo, hi) once, each run a slice of them
        span_rows(s, seq_id, lo, hi, rows);

        for (uint32_t i = 0; i < n; ++i) {
            const auto & sp = spans[i];

            const auto w0 = std::lower_bound(rows.begin(), rows.end(), std::make_pair(sp.p0, (uint32_t) 0));
            const auto w1 = std::lower_bound(w0, rows.end(), std::make_pair(sp.p1, (uint32_t) 0));

            const size_t n_win = (size_t) (w1 - w0);
            const size_t i0    = std::min<size_t>(sp.r0, n_win);
            const size_t i1    = std::min<size_t>(sp.r1, n_win);

            const uint32_t cell_count = (uint32_t) (i1 - i0);

            ios[i]->write(&cell_count, sizeof(cell_count));

            if (cell_count == 0) {
                continue;
            }

            // ranges coalesce only pool-contiguous runs, so a scattered sequence becomes several ranges of the right rows
            cell_ranges_t cr { s, {} };

            const auto r_beg = w0 + (std::ptrdiff_t) i0;
            const auto r_end = w0 + (std::ptrdiff_t) i1;

            for (auto it = r_beg; it != r_end;) {
                auto jt = it + 1;

                while (jt != r_end && jt->second == (jt - 1)->second + 1) {
                    ++jt;
                }

                cr.data.emplace_back(it->second, (jt - 1)->second + 1);
                it = jt;
            }

            state_write_meta(*ios[i], cr, seq_id);
            state_write_data(*ios[i], cr);
        }
    }
}

void llama_kv_cache::state_span_n_rows(llama_seq_id seq_id, llama_pos p0, llama_pos win, uint32_t n, uint32_t * counts) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0);
    GGML_ASSERT(win > 0);

    const llama_pos p1 = p0 + (llama_pos) n * win;

    std::vector<uint32_t> per(n);

    // a run slices one stream's list, so a window's count is its largest stream's
    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        std::fill(per.begin(), per.end(), 0);

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (cells.is_empty(i) || !cells.seq_has(i, seq_id)) {
                continue;
            }

            const llama_pos pos = cells.pos_get(i);

            if (pos < p0 || pos >= p1) {
                continue;
            }

            if (llama_hparams::is_masked_swa(n_swa, swa_type, pos, cells.seq_pos_max(seq_id))) {
                continue;
            }

            per[(pos - p0) / win]++;
        }

        for (uint32_t w = 0; w < n; ++w) {
            counts[w] = std::max(counts[w], per[w]);
        }
    }
}

void llama_kv_cache::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    state_read_sinfo(io, seq_id, flags, nullptr, nullptr);
}

void llama_kv_cache::state_read_sinfo(
        llama_io_read_i & io,
           llama_seq_id   seq_id,
  llama_state_seq_flags   flags,
      slot_info_vec_t *   sinfos_out,
const slot_info_vec_t *   sinfos_in) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (sinfos_out) {
        sinfos_out->assign(n_stream, slot_info{});
    }

    if (sinfos_in && sinfos_in->size() != n_stream) {
        throw std::runtime_error("failed to restore kv cache: mirrored slot layout has the wrong stream count");
    }

    uint32_t n_stream_cur;
    io.read(&n_stream_cur, sizeof(n_stream_cur));

    // LLAMA_STATE_STREAM_REMAP: a sequence's state names one non-empty stream, and its cells land in this cache's
    // stream for seq_id whatever the writer's stream count was (another --parallel or kv-unified setting)
    static const bool remap = [] {
        const char * e = getenv("LLAMA_STATE_STREAM_REMAP");
        return e != nullptr && atoi(e) != 0;
    }();
    const bool remap_now = remap && seq_id >= 0 && sinfos_in == nullptr && sinfos_out == nullptr;

    if (n_stream_cur != n_stream && !remap_now) {
        throw std::runtime_error("n_stream mismatch");
    }

    // a whole-context restore replaces every stream, so the cache is emptied once here
    // clear() resets all streams at once, so doing it per stream below would keep only the last one
    if (seq_id == -1) {
        clear(true);
    }

    for (uint32_t s = 0; s < n_stream_cur; ++s) {
        uint32_t cell_count;
        io.read(&cell_count, sizeof(cell_count));

        if (cell_count == 0) {
            // a mirrored cache must be empty here as well, or the two no longer agree cell for cell
            if (sinfos_in && !(*sinfos_in)[s].empty()) {
                throw std::runtime_error("failed to restore kv cache: mirrored cache holds cells this one does not");
            }
            continue;
        }

        const uint32_t strm = seq_id == -1 ? s : seq_to_stream[seq_id];

        slot_info sinfo;

        bool res = true;
        res = res && state_read_meta(io, strm, cell_count, sinfo, seq_id, sinfos_in ? &(*sinfos_in)[s] : nullptr);

        try {
            res = res && state_read_data(io, strm, cell_count, sinfo);
        } catch (...) {
            res = false;
        }

        if (!res) {
            state_clear(seq_id, strm, sinfo);
            throw std::runtime_error("failed to restore kv cache");
        }

        if (sinfos_out) {
            (*sinfos_out)[s] = sinfo;
        }
    }
}

// the read half of state_write_span: state_read_sinfo()'s walk, except that the destination sequence is not
// emptied (a conversation arrives group by group, and a group that wiped its neighbours would leave the last one
// read as the whole conversation) and a failed group rolls back only the cells it allocated
void llama_kv_cache::state_read_span_sinfo(
        llama_io_read_i & io,
           llama_seq_id   seq_id,
       slot_info_vec_t *  sinfos_out,
const slot_info_vec_t *   sinfos_in) {
    // a span belongs to one sequence. a whole-cache span (-1) has no meaning: the window is a sequence's window
    GGML_ASSERT(seq_id >= 0);

    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if (sinfos_out) {
        sinfos_out->assign(n_stream, slot_info{});
    }

    if (sinfos_in && sinfos_in->size() != n_stream) {
        throw std::runtime_error("failed to restore kv span: mirrored slot layout has the wrong stream count");
    }

    uint32_t n_stream_cur;
    io.read(&n_stream_cur, sizeof(n_stream_cur));
    if (n_stream_cur != n_stream) {
        throw std::runtime_error("n_stream mismatch");
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        uint32_t cell_count;
        io.read(&cell_count, sizeof(cell_count));

        if (cell_count == 0) {
            // a mirrored cache must be empty here as well, or the two no longer agree cell for cell
            if (sinfos_in && !(*sinfos_in)[s].empty()) {
                throw std::runtime_error("failed to restore kv span: mirrored cache holds cells this one does not");
            }
            continue;
        }

        const uint32_t strm = seq_to_stream[seq_id];

        slot_info sinfo;

        bool res = true;
        res = res && state_read_meta(io, strm, cell_count, sinfo, seq_id, sinfos_in ? &(*sinfos_in)[s] : nullptr, /*reset_seq*/ false);

        try {
            res = res && state_read_data(io, strm, cell_count, sinfo);
        } catch (...) {
            res = false;
        }

        if (!res) {
            state_clear(seq_id, strm, sinfo, /*rm_seq*/ false);
            throw std::runtime_error("failed to restore kv span");
        }

        if (sinfos_out) {
            (*sinfos_out)[s] = sinfo;
        }
    }
}

void llama_kv_cache::state_span_undo(llama_seq_id seq_id, const slot_info_vec_t & sinfos) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other || seq_id < 0) {
        return;
    }

    const uint32_t strm = seq_to_stream[seq_id];

    for (const auto & sinfo : sinfos) {
        if (!sinfo.empty()) {
            state_clear(seq_id, strm, sinfo, /*rm_seq*/ false);
        }
    }
}

void llama_kv_cache::state_read_span(llama_io_read_i & io, llama_seq_id seq_id) {
    state_read_span_sinfo(io, seq_id, nullptr, nullptr);
}

void llama_kv_cache::state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const {
    const auto & cells = v_cells[cr.strm];

    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            std::vector<llama_seq_id> seq_ids;

            for (llama_seq_id cur = 0; cur < (int) n_seq_max; ++cur) {
                if (cur == seq_id || seq_id == -1) {
                    if (cells.seq_has(i, cur)) {
                        seq_ids.push_back(cur);
                    }
                }
            }

            const llama_pos pos     = cells.pos_get(i);
            const uint32_t n_seq_id = seq_ids.size();

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (has_cell_ext()) {
                const llama_kv_cell_ext ext = cells.ext_get(i);
                io.write(&ext, sizeof(ext));
            }

            for (const auto & seq_id_cur : seq_ids) {
                // a single sequence's blob is read back by state_read_meta's single-sequence branch, which reads
                // this field and discards it: the rows join dest_seq_id, whatever id wrote them. So the seat's id
                // here is not information, it is a stamp - and the disk tier hashes these bytes. The server hands
                // seq ids out from a free list, so a conversation that comes back on another id re-hashed every
                // one of its windows as new and the store kept a second copy of rows it already had (measured: 5
                // groups of a restored prompt became 10). Write a fixed id instead, so the bytes say what the
                // rows are and nothing about who was holding them. A whole-cache write (-1) is the one case
                // where the ids are read back, so those go out as they are.
                const llama_seq_id stored = seq_id == -1 ? seq_id_cur : 0;

                io.write(&stored, sizeof(stored));
            }
        }
    }
}

void llama_kv_cache::state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const {
    const auto & cells = v_cells[cr.strm];

    const uint32_t v_trans = this->v_trans ? 1 : 0;
    const uint32_t n_layer = layers.size();

    io.write(&v_trans, sizeof(v_trans));
    io.write(&n_layer, sizeof(n_layer));
    io.write(&n_rot_k, sizeof(n_rot_k));
    io.write(&n_rot_v, sizeof(n_rot_v));

    // Iterate and write all the keys first, each row is a cell
    // Get whole range at a time
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[cr.strm];

        // Write key type
        const int32_t k_type_i = (int32_t) k->type;
        io.write(&k_type_i, sizeof(k_type_i));

        // Write row size of key
        const uint64_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        io.write(&k_size_row, sizeof(k_size_row));

        // Read each range of cells of k_size length and write out
        for (const auto & range : cr.data) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * k_size_row;
            io.write_tensor(k, range.first * k_size_row, buf_size);
        }
    }

    if (!v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write row size of value
            const uint64_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));

            // Read each range of cells of v_size length and write out
            for (const auto & range : cr.data) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * v_size_row;
                io.write_tensor(v, range.first * v_size_row, buf_size);
            }
        }
    } else {
        // When v is transposed, we also need the element size and get the element ranges from each row
        const uint32_t kv_size = cells.size();

        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write element size
            const uint32_t v_size_el = ggml_type_size(v->type);
            io.write(&v_size_el, sizeof(v_size_el));

            // Write GQA embedding size
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                // Read each range of cells of v_size_el length and write out
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                    const size_t buf_size = range_size * v_size_el;
                    io.write_tensor(v, src_offset, buf_size);
                }
            }
        }
    }
}

bool llama_kv_cache::state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, slot_info & sinfo, llama_seq_id dest_seq_id, const slot_info * sinfo_in, bool reset_seq) {
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    if (dest_seq_id != -1) {
        // single sequence
        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        // a span restore (reset_seq == false) adds rows to a sequence that already holds others, so nothing is
        // erased: the positions come from the stream and find_slot() below places them as the reset path would
        if (reset_seq) {
            seq_rm(dest_seq_id, -1, -1);
        }

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        ubatch.seq_id_unq[0] = dest_seq_id;

        // the ext as it was saved, to put back after apply_ubatch()
        std::vector<llama_kv_cell_ext> exts;
        if (has_cell_ext()) {
            exts.resize(cell_count);
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 1) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));

                if (hparams.n_pos_per_embd() > 1) {
                    ubatch.pos[i + ubatch.n_tokens]   = ext.y;
                    ubatch.pos[i + ubatch.n_tokens*2] = ext.x;
                }

                // apply_ubatch() below restores ext.tok from the ubatch tokens
                ubatch.token[i] = ext.tok;

                exts[i] = ext;
            }

            // read the sequence id, but directly discard it - we will use dest_seq_id instead
            {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));
            }

            ubatch.pos[i]      = pos;
            ubatch.n_seq_id[i] = n_seq_id;
            ubatch.seq_id[i]   = &dest_seq_id;
        }

        if (sinfo_in) {
            // this cache mirrors another one, so it takes that cache's layout instead of searching for its own cells
            if (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count) {
                LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                        sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
                return false;
            }

            sinfo = *sinfo_in;

            // the layout is cell indices, so it means the same in both caches only while their streams line up
            sinfo.s0 = strm;
            sinfo.s1 = strm;
            sinfo.strm[0] = strm;

            // seq_rm above freed exactly the cells this sequence held, so this layout is free by construction. a
            // span restore ran no seq_rm and the check still holds - find_slot() in the mirrored cache picked free
            // cells - so anything else in the way is a pair of caches that had drifted, which this must not hide
            for (uint32_t i = 0; i < cell_count; ++i) {
                const uint32_t idx = sinfo.idxs[0][i];

                if (idx >= cells.size() || !cells.is_empty(idx)) {
                    LLAMA_LOG_ERROR("%s: cell %u of the mirrored slot layout is not free\n", __func__, idx);
                    return false;
                }
            }
        } else {
            sinfo = find_slot(ubatch, false);
            if (sinfo.empty()) {
                LLAMA_LOG_ERROR("%s: failed to find %d available cells in kv cache\n", __func__,  cell_count);
                return false;
            }
        }

        // note: apply_ubatch() rebuilds llama_kv_cell_ext from the ubatch
        //       only ext.tok and the M-RoPE 2D position round-trip through it
        //       see: https://github.com/ggml-org/llama.cpp/pull/16825#issuecomment-3460868350
        apply_ubatch(sinfo, ubatch);

        // apply_ubatch() takes the 2D position from the ubatch, and that ubatch is built with this
        // cache's own n_pos_per_embd. a cache that does not use M-RoPE itself but mirrors one that
        // does (the qwen4exp QSA indexer) would drop x and y. put the saved ext back instead, which
        // is what the whole-context path below already does.
        for (uint32_t i = 0; i < (uint32_t) exts.size(); ++i) {
            cells.ext_set(sinfo.idxs[0][i], exts[i]);
        }

        LLAMA_LOG_DEBUG("%s: cell_count = %d, dest_seq_id = %d\n", __func__, cell_count, dest_seq_id);

        // DEBUG CHECK: verify that all cells were allocated and have correct seq_id and pos values
        GGML_ASSERT(sinfo.n_stream() == 1);
        GGML_ASSERT(sinfo.idxs[0].size() == cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t idx = sinfo.idxs[0][i];
            GGML_ASSERT(cells.pos_get(idx) == ubatch.pos[i]);
            GGML_ASSERT(cells.seq_has(idx, dest_seq_id));
        }
    } else {
        // whole KV cache restore

        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        // the cells go in from 0, so a mirrored cache lands on the same ones as long as it restores the same count. the layout itself carries no more information here
        if (sinfo_in && (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count)) {
            LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                    sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
            return false;
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cells.pos_set(i, pos);

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));
                cells.ext_set(i, ext);
            }

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cells.seq_add(i, seq_id);
            }
        }

        // Create contiguous slot_info for whole cache restore
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = strm;
        sinfo.idxs[0].resize(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            sinfo.idxs[0][i] = i;
        }

        head = 0;
    }

    return true;
}

bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo) {
    auto & cells = v_cells[strm];

    // batch the scatter reads per contiguous run of destination indices
    // from inclusive, to exclusive - same convention as cell_ranges_t
    // contiguous cells yield a single run covering the whole block
    struct cell_run { uint32_t from; uint32_t to; };
    std::vector<cell_run> runs;
    if (cell_count > 0) {
        const auto & idxs = sinfo.idxs[0];
        uint32_t i0 = 0;
        while (i0 < cell_count) {
            uint32_t i1 = i0 + 1;
            while (i1 < cell_count && idxs[i1] == idxs[i1 - 1] + 1) {
                ++i1;
            }
            runs.push_back({idxs[i0], idxs[i1 - 1] + 1});
            i0 = i1;
        }
    }

    uint32_t v_trans;
    uint32_t n_layer;
    uint32_t n_rot_k_ref;
    uint32_t n_rot_v_ref;

    io.read(&v_trans, sizeof(v_trans));
    io.read(&n_layer, sizeof(n_layer));
    io.read(&n_rot_k_ref, sizeof(n_rot_k_ref));
    io.read(&n_rot_v_ref, sizeof(n_rot_v_ref));

    if (n_layer != layers.size()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, (uint32_t) layers.size());
        return false;
    }

    if (cell_count > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, cells.size());
        return false;
    }

    if (this->v_trans != (bool) v_trans) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }

    if (n_rot_k_ref != n_rot_k) {
        LLAMA_LOG_ERROR("%s: incompatible key rotation (%u instead of %u)\n", __func__, n_rot_k_ref, n_rot_k);
        return false;
    }

    if (n_rot_v_ref != n_rot_v) {
        LLAMA_LOG_ERROR("%s: incompatible value rotation (%u instead of %u)\n", __func__, n_rot_v_ref, n_rot_v);
        return false;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        // Read type of key
        int32_t k_type_i_ref;
        io.read(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = (int32_t) k->type;
        if (k_type_i != k_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t k_size_row_ref;
        io.read(&k_size_row_ref, sizeof(k_size_row_ref));
        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        if (k_size_row != k_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
            return false;
        }

        for (const auto & r : runs) {
            io.read_tensor(k, (size_t) r.from * k_size_row, (size_t) (r.to - r.from) * k_size_row);
        }
    }

    if (!this->v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t v_size_row_ref;
            io.read(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            if (v_size_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }

            for (const auto & r : runs) {
                io.read_tensor(v, (size_t) r.from * v_size_row, (size_t) (r.to - r.from) * v_size_row);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t v_size_el_ref;
            io.read(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                return false;
            }

            // Read GQA embedding size
            uint32_t n_embd_v_gqa_ref;
            io.read(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                return false;
            }

            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                for (const auto & r : runs) {
                    const size_t dst_offset = ((size_t) r.from + j * cells.size()) * v_size_el;
                    io.read_tensor(v, dst_offset, (size_t) (r.to - r.from) * v_size_el);
                }
            }
        }
    }

    return true;
}

void llama_kv_cache::state_clear(llama_seq_id seq_id) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const uint32_t strm = seq_to_stream[seq_id];

    const auto & cells = v_cells[strm];

    slot_info sinfo;
    sinfo.s0 = strm;
    sinfo.s1 = strm;
    sinfo.resize(1);
    sinfo.strm[0] = strm;

    // a cell that another sequence still uses keeps its data
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_has(i, seq_id) && cells.seq_count(i) == 1) {
            sinfo.idxs[0].push_back(i);
        }
    }

    state_clear(seq_id, strm, sinfo);
}

// the cleared ranges mirror the write pattern of state_read_data() - keep both in sync
void llama_kv_cache::state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo, bool rm_seq) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    if (rm_seq) {
        seq_rm(seq_id, -1, -1);
    } else if (!sinfo.empty()) {
        // a span restore added these cells to a sequence that already held others. removing the sequence here
        // would take the conversation down with the group that failed, so drop only what this attempt allocated
        auto & cells_attempted = v_cells[strm];

        for (uint32_t i = 0; i < sinfo.size(); ++i) {
            const uint32_t idx = sinfo.idxs[0][i];

            if (cells_attempted.seq_has(idx, seq_id) && cells_attempted.seq_count(idx) == 1) {
                cells_attempted.rm(idx);
            }
        }

        cells_attempted.release_empty_seq_bits();
        kpool_scan_prune();
    }

    // zero the K/V data of the failed restore attempt - the attention can still read the data of free cells
    if (sinfo.empty() || sinfo.size() == 0) {
        return;
    }

    const auto & cells = v_cells[strm];

    const uint32_t cell_count = sinfo.size();

    const bool is_contiguous = sinfo.is_contiguous();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);

        if (is_contiguous) {
            ggml_backend_tensor_memset(k, 0, sinfo.head() * k_size_row, cell_count * k_size_row);
        } else {
            for (uint32_t i = 0; i < cell_count; ++i) {
                ggml_backend_tensor_memset(k, 0, sinfo.idxs[0][i] * k_size_row, k_size_row);
            }
        }
    }

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

        auto * v = layer.v_stream[strm];
        if (!v) {
            continue;
        }

        if (!v_trans) {
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);

            if (is_contiguous) {
                ggml_backend_tensor_memset(v, 0, sinfo.head() * v_size_row, cell_count * v_size_row);
            } else {
                for (uint32_t i = 0; i < cell_count; ++i) {
                    ggml_backend_tensor_memset(v, 0, sinfo.idxs[0][i] * v_size_row, v_size_row);
                }
            }
        } else {
            const size_t v_size_el = ggml_type_size(v->type);

            if (is_contiguous) {
                const uint32_t h = sinfo.head();

                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    ggml_backend_tensor_memset(v, 0, (h + j * cells.size()) * v_size_el, cell_count * v_size_el);
                }
            } else {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    for (uint32_t i = 0; i < cell_count; ++i) {
                        ggml_backend_tensor_memset(v, 0, (sinfo.idxs[0][i] + j * cells.size()) * v_size_el, v_size_el);
                    }
                }
            }
        }
    }
}

//
// llama_kv_cache_context
//

llama_kv_cache_context::llama_kv_cache_context(llama_memory_status status) : status(status) {}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv) {
    n_kv = kv->get_n_kv_full();

    // worst case for graph reservation, only a unified cache splits into per-sequence lists
    n_kv_rows = kv->get_n_stream() == 1 ? n_kv : 0;

    const uint32_t n_stream = kv->get_n_stream();

    // create a dummy slot info - the actual data is irrelevant. we just need to build the graph
    sinfos.resize(1);
    sinfos[0].s0 = 0;
    sinfos[0].s1 = n_stream - 1;
    sinfos[0].idxs.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        sinfos[0].strm.push_back(s);
        sinfos[0].idxs[s].resize(1, 0);
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_context * lctx,
        bool do_shift,
        stream_copy_info sc_info) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), lctx(lctx), do_shift(do_shift), sc_info(std::move(sc_info)) {
    if (!do_shift && this->sc_info.empty()) {
        status = LLAMA_MEMORY_STATUS_NO_UPDATE;
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_kv_cache::slot_info_vec_t sinfos,
        llama_ubatch_vec ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), sinfos(std::move(sinfos)), ubatches(std::move(ubatches)) {
}

llama_kv_cache_context::~llama_kv_cache_context() = default;

bool llama_kv_cache_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_cur >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is a KV cache update
    if (ubatches.empty()) {
        kv->update(lctx, do_shift, sc_info);

        return true;
    }

    kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);
    n_kv      = kv->get_n_kv(sinfos[i_cur]);
    n_kv_rows = kv->get_n_kv_rows(ubatches[i_cur]);

    return true;
}

llama_memory_status llama_kv_cache_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_cur];
}

uint32_t llama_kv_cache_context::get_n_kv() const {
    return n_kv;
}

uint32_t llama_kv_cache_context::get_n_kv_rows() const {
    return n_kv_rows;
}

ggml_type llama_kv_cache_context::type_k() const {
    return kv->type_k();
}

ggml_type llama_kv_cache_context::type_v() const {
    return kv->type_v();
}

uint32_t llama_kv_cache_context::get_n_stream() const {
    return sinfos[i_cur].s1 - sinfos[i_cur].s0 + 1;
}

uint32_t llama_kv_cache_context::get_strm(uint32_t s) const {
    const auto & sinfo = sinfos[i_cur];

    GGML_ASSERT(s < sinfo.strm.size());

    return sinfo.strm[s];
}

const llama_kv_cache * llama_kv_cache_context::get_kv() const {
    return kv;
}

ggml_tensor * llama_kv_cache_context::get_k(ggml_context * ctx, int32_t il) const {
    return kv->get_k(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::get_v(ggml_context * ctx, int32_t il) const {
    return kv->get_v(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::get_k_scale(int32_t il) const {
    return kv->get_k_scale(il);
}

ggml_tensor * llama_kv_cache_context::get_v_scale(int32_t il) const {
    return kv->get_v_scale(il);
}

ggml_tensor * llama_kv_cache_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_k_part(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il,
        int64_t n_embd, int64_t i_off) const {
    return kv->cpy_k_part(ctx, k_cur, k_idxs, il, n_embd, i_off);
}

ggml_tensor * llama_kv_cache_context::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const {
    return kv->cpy_v(ctx, v_cur, v_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_k_idxs(ctx, ubatch);
}

ggml_tensor * llama_kv_cache_context::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_v_idxs(ctx, ubatch);
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_k_rot() const {
    return kv->get_k_rot();
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_v_rot() const {
    return kv->get_v_rot();
}

void llama_kv_cache_context::set_input_k_shift(ggml_tensor * dst) const {
    kv->set_input_k_shift(dst);
}

void llama_kv_cache_context::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_k_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_v_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    kv->set_input_attn_mask(attn_mask, ubatch, causal_attn);
}

void llama_kv_cache_context::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_pos_bucket(dst, ubatch);
}

void llama_kv_cache_context::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, uint32_t kpool) const {
    kv->set_input_kpool(pool_idxs, pool_pos, pool_mask, tail_idxs, ubatch, sinfos[i_cur], kpool, n_kv);
}

void llama_kv_cache_context::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    kv->set_input_relative_pos(dst, ubatch, extent);
}

void llama_kv_cache_context::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    kv->get_prev_tokens(ubatch, n, res);
}

// [wear] state_write()'s section for one sequence: the meta and data framing, with the rows located per cell
bool llama_kv_cache::state_blob_index(llama_state_blob_cursor & c, llama_state_blob & out) const {
    if (other) {
        return false;
    }

    uint32_t n_v = 0;
    for (const auto & layer : layers) {
        n_v += !layer.v_stream.empty() && layer.v_stream[0] != nullptr ? 1 : 0;
    }

    out.add_kv(c, has_cell_ext(), n_v);

    return true;
}

void llama_kv_cache::set_pinned_seqs(const std::vector<llama_seq_id> & seqs, const std::vector<llama_pos> & pos_min) {
    GGML_ASSERT(seqs.size() == pos_min.size());
    pinned_seqs.reset();
    for (size_t i = 0; i < seqs.size(); ++i) {
        if (seqs[i] >= 0 && seqs[i] < LLAMA_MAX_SEQ) {
            pinned_seqs.set(seqs[i]);
            pinned_pos_min[seqs[i]] = pos_min[i];
        }
    }
}
