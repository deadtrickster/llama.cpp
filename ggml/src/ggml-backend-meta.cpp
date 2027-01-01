#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

struct ggml_backend_meta_device;
struct ggml_backend_meta_buffer_type;
struct ggml_backend_meta_buffer;
struct ggml_backend_meta;

const char * ggml_backend_meta_split_axis_name(enum ggml_backend_meta_split_axis split_axis) {
    switch (split_axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
            return "0";
        case GGML_BACKEND_SPLIT_AXIS_1:
            return "1";
        case GGML_BACKEND_SPLIT_AXIS_2:
            return "2";
        case GGML_BACKEND_SPLIT_AXIS_3:
            return "3";
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            return "MIRRORED";
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL:
            return "PARTIAL";
        case GGML_BACKEND_SPLIT_AXIS_NONE:
            return "NONE";
        case GGML_BACKEND_SPLIT_AXIS_UNKNOWN:
            return "UNKNOWN";
        default:
            GGML_ABORT("fatal error");
    }
}

// -1 for any tensor but a marked TP view, else the shard axis or GGML_META_VIEW_GATHER
static int ggml_meta_view_kind(const ggml_tensor * t) {
    if (t == nullptr || t->op != GGML_OP_VIEW || ggml_get_op_params_i32(t, 2) != GGML_META_VIEW_MAGIC) {
        return -1;
    }
    return ggml_get_op_params_i32(t, 3);
}

static ggml_tensor * ggml_meta_view_mark(ggml_context * ctx, ggml_tensor * a, int kind) {
    ggml_tensor * v = ggml_view_4d(ctx, a, a->ne[0], a->ne[1], a->ne[2], a->ne[3], a->nb[1], a->nb[2], a->nb[3], 0);
    ggml_set_op_params_i32(v, 2, GGML_META_VIEW_MAGIC);
    ggml_set_op_params_i32(v, 3, kind);
    return v;
}

ggml_tensor * ggml_meta_shard(ggml_context * ctx, ggml_tensor * a, int axis) {
    GGML_ASSERT(axis >= 0 && axis < GGML_MAX_DIMS);
    return ggml_meta_view_mark(ctx, a, axis);
}

ggml_tensor * ggml_meta_gather(ggml_context * ctx, ggml_tensor * z, ggml_tensor * dep) {
    ggml_tensor * v = ggml_meta_view_mark(ctx, z, GGML_META_VIEW_GATHER);
    // the copies into z are no sources of a plain view: without this edge nothing orders them before the reduce
    v->src[1] = dep;
    return v;
}

bool ggml_meta_is_gather(const ggml_tensor * t) {
    return ggml_meta_view_kind(t) == GGML_META_VIEW_GATHER;
}

// a view whose data is a slice of a shard: a shard, or a view or copy result built on one over the same root
static bool ggml_meta_from_shard(const ggml_tensor * t, int depth = 0) {
    if (t == nullptr || t->view_src == nullptr || depth > 8) {
        return false;
    }
    const int kind = ggml_meta_view_kind(t);
    if (kind >= 0 && kind < GGML_MAX_DIMS) {
        return true;
    }
    for (int i = 0; i < 2; i++) {
        const ggml_tensor * s = t->src[i];
        if (s != nullptr && s->view_src == t->view_src && ggml_meta_from_shard(s, depth + 1)) {
            return true;
        }
    }
    return false;
}

//
// meta backend device
//

struct ggml_backend_meta_device_context {
    std::vector<ggml_backend_dev_t>     simple_devs;
    ggml_backend_meta_get_split_state_t get_split_state;
    void *                              get_split_state_ud;

    std::string name;
    std::string description;

    ggml_backend_meta_device_context(
            std::vector<ggml_backend_dev_t> simple_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) :
            simple_devs(std::move(simple_devs)), get_split_state(get_split_state), get_split_state_ud(get_split_state_ud) {
        name        = std::string("Meta(");
        description = std::string("Meta(");
        // the parameter was moved from, read the member: bufts and contexts are keyed by these names
        for (size_t i = 0; i < this->simple_devs.size(); i++) {
            if (i > 0) {
                name        += ",";
                description += ",";
            }
            name        += ggml_backend_dev_name       (this->simple_devs[i]);
            description += ggml_backend_dev_description(this->simple_devs[i]);
        }
        name        += ")";
        description += ")";
    }

    bool operator<(const ggml_backend_meta_device_context & other) const {
        return std::tie(simple_devs, get_split_state, get_split_state_ud)
            < std::tie(other.simple_devs, other.get_split_state, other.get_split_state_ud);
    }
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev);

static const char * ggml_backend_meta_device_get_name(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->name.c_str();
}

static const char * ggml_backend_meta_device_get_description(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->description.c_str();
}

static void ggml_backend_meta_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    *free  = 0;
    *total = 0;
    for (ggml_backend_dev_t dev : meta_dev_ctx->simple_devs) {
        size_t tmp_free, tmp_total;
        ggml_backend_dev_memory(dev, &tmp_free, &tmp_total);
        *free  += tmp_free;
        *total += tmp_total;
    }
}

static enum ggml_backend_dev_type ggml_backend_meta_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_META;

    GGML_UNUSED(dev);
}

static void ggml_backend_meta_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    // TODO replace placeholders
    props->name        = ggml_backend_meta_device_get_name(dev);
    props->description = ggml_backend_meta_device_get_description(dev);
    props->type        = ggml_backend_meta_device_get_type(dev);
    props->device_id   = 0;

    ggml_backend_meta_device_get_memory(dev, &props->memory_free, &props->memory_total);

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false, // Not implemented.
        /* .buffer_from_host_ptr  = */ false, // Not implemented.
        /* .events                = */ false, // Not implemented.
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_dev_props tmp_props;
        ggml_backend_dev_get_props(simple_dev, &tmp_props);
        props->caps.async                = props->caps.async                && tmp_props.caps.async;
        props->caps.host_buffer          = props->caps.host_buffer          && tmp_props.caps.host_buffer;
        props->caps.buffer_from_host_ptr = props->caps.buffer_from_host_ptr && tmp_props.caps.buffer_from_host_ptr;
        props->caps.events               = props->caps.events               && tmp_props.caps.events;
        props->caps.mmap_support         = props->caps.mmap_support         && tmp_props.caps.mmap_support;
    }
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev);

static bool ggml_backend_meta_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    if (ggml_flash_attn_ext_has_bias(op)) {
        return false;
    }

    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return std::all_of(meta_dev_ctx->simple_devs.begin(), meta_dev_ctx->simple_devs.end(),
        [op](ggml_backend_dev_t simple_dev) { return ggml_backend_dev_supports_op(simple_dev, op); });
}

static bool ggml_backend_meta_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    ggml_backend_dev_t dev_buft = ggml_backend_buft_get_device(buft);
    if (!ggml_backend_dev_is_meta(dev_buft)) {
        return false;
    }
    const ggml_backend_meta_device_context * meta_dev_ctx      = (const ggml_backend_meta_device_context *) dev->context;
    const ggml_backend_meta_device_context * meta_buft_dev_ctx = (const ggml_backend_meta_device_context *) dev_buft->context;
    if (meta_dev_ctx->simple_devs.size() != meta_buft_dev_ctx->simple_devs.size()) {
        return false;
    }
    for (size_t i = 0; i < meta_dev_ctx->simple_devs.size(); i++) {
        if (meta_dev_ctx->simple_devs[i] != meta_buft_dev_ctx->simple_devs[i]) {
            return false;
        }
    }
    return true;
}

static const ggml_backend_device_i ggml_backend_meta_device_iface = {
    /* .get_name             = */ ggml_backend_meta_device_get_name,
    /* .get_description      = */ ggml_backend_meta_device_get_description,
    /* .get_memory           = */ ggml_backend_meta_device_get_memory,
    /* .get_type             = */ ggml_backend_meta_device_get_type,
    /* .get_props            = */ ggml_backend_meta_device_get_props,
    /* .init_backend         = */ ggml_backend_meta_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_meta_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_meta_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_meta_device_supports_op,
    /* .supports_buft        = */ ggml_backend_meta_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev) {
    return dev != nullptr && dev->iface.get_name == ggml_backend_meta_device_iface.get_name;
}

static size_t ggml_backend_meta_dev_n_devs(ggml_backend_dev_t meta_dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    return meta_dev_ctx->simple_devs.size();
}

static ggml_backend_dev_t ggml_backend_meta_dev_simple_dev(ggml_backend_dev_t meta_dev, size_t index) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    GGML_ASSERT(index < meta_dev_ctx->simple_devs.size());
    return meta_dev_ctx->simple_devs[index];
}

ggml_backend_dev_t ggml_backend_meta_device(
        ggml_backend_dev_t * devs, size_t n_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) {
    GGML_ASSERT(n_devs <= GGML_BACKEND_META_MAX_DEVICES);
    // TODO: this is not thread-safe - needs to be fixed
    static std::vector<std::unique_ptr<ggml_backend_meta_device_context>>         ctxs;
    static std::map<ggml_backend_meta_device_context, struct ggml_backend_device> meta_devs;

    std::vector<ggml_backend_dev_t> simple_devs;
    simple_devs.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_devs.push_back(devs[i]);
    }
    ggml_backend_meta_device_context ctx(simple_devs, get_split_state, get_split_state_ud);

    {
        auto it = meta_devs.find(ctx);
        if (it != meta_devs.end()) {
            return &it->second;
        }
    }
    ctxs.push_back(std::make_unique<ggml_backend_meta_device_context>(ctx));

    struct ggml_backend_device meta_dev = {
        /*iface  =*/ ggml_backend_meta_device_iface,
        /*reg    =*/ nullptr,
        /*ctx    =*/ ctxs.back().get(),
    };

    auto result = meta_devs.emplace(*ctxs.back(), meta_dev);
    return &result.first->second;
}

//
// meta backend buffer type
//

struct ggml_backend_meta_buffer_type_context {
    std::vector<ggml_backend_buffer_type_t> simple_bufts;

    std::string name;

    ggml_backend_meta_buffer_type_context(std::vector<ggml_backend_buffer_type_t> simple_bufts) : simple_bufts(std::move(simple_bufts)) {
        name = "Meta(";
        for (size_t i = 0; i < this->simple_bufts.size(); i++) {
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_buft_name(this->simple_bufts[i]);
        }
        name += ")";
    }

    bool operator<(const ggml_backend_meta_buffer_type_context & other) const {
        return simple_bufts < other.simple_bufts;
    }
};

static size_t ggml_backend_meta_buft_n_bufts(ggml_backend_buffer_type_t meta_buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    return meta_buft_ctx->simple_bufts.size();
}

static const char * ggml_backend_meta_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) buft->context;
    return meta_buft_ctx->name.c_str();
}

static ggml_backend_buffer_type_t ggml_backend_meta_buft_simple_buft(ggml_backend_buffer_type_t meta_buft, size_t index) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    GGML_ASSERT(index < meta_buft_ctx->simple_bufts.size());
    return meta_buft_ctx->simple_bufts[index];
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size);

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors);

static size_t ggml_backend_meta_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_alignment = 1;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_meta_buft_simple_buft(buft, i));
        max_alignment = std::max(max_alignment, alignment);
        GGML_ASSERT(max_alignment % alignment == 0);
    }
    return max_alignment;
}

static size_t ggml_backend_meta_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_size = SIZE_MAX;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        max_size = std::min(max_size, ggml_backend_buft_get_max_size(ggml_backend_meta_buft_simple_buft(buft, i)));
    }
    return max_size;
}

static size_t ggml_backend_meta_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_alloc_size = 0;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alloc_size = ggml_backend_buft_get_alloc_size(ggml_backend_meta_buft_simple_buft(buft, i), tensor);
        max_alloc_size = std::max(max_alloc_size, alloc_size);
    }
    return max_alloc_size;
}

static bool ggml_backend_meta_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        if (!ggml_backend_buft_is_host(ggml_backend_meta_buft_simple_buft(buft, i))) {
            return false;
        }
    }
    return true;
}

static const struct ggml_backend_buffer_type_i ggml_backend_meta_buffer_type_iface = {
    /* .get_name            = */ ggml_backend_meta_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_meta_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_meta_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_meta_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_meta_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_meta_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ ggml_backend_meta_buffer_type_is_host,
};

bool ggml_backend_buft_is_meta(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_meta_buffer_type_iface.get_name;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev) {
    static std::map<ggml_backend_dev_t, struct ggml_backend_buffer_type> meta_bufts;
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    {
        auto it = meta_bufts.find(dev);
        if (it != meta_bufts.end()) {
            return &it->second;
        }
    }

    const size_t n_devs = ggml_backend_meta_dev_n_devs(dev);
    std::vector<ggml_backend_buffer_type_t> simple_bufts;
    simple_bufts.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_bufts.push_back(ggml_backend_dev_buffer_type(ggml_backend_meta_dev_simple_dev(dev, i)));
    }
    ggml_backend_meta_buffer_type_context * buft_ctx = new ggml_backend_meta_buffer_type_context(simple_bufts);

    struct ggml_backend_buffer_type meta_buft = {
        /*iface  =*/ ggml_backend_meta_buffer_type_iface,
        /*device =*/ dev,
        /*ctx    =*/ buft_ctx,
    };
    auto result = meta_bufts.emplace(dev, meta_buft);
    return &result.first->second;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    ggml_backend_buffer_type_t host_buft = nullptr;
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_buffer_type_t simple_host_buft = ggml_backend_dev_host_buffer_type(simple_dev);
        if (simple_host_buft == nullptr) {
            return nullptr;
        }
        if (host_buft == nullptr) {
            host_buft = simple_host_buft;
        } else if (host_buft != simple_host_buft) {
            // if different simple devices have different host buffer types,
            // we cannot provide a single host buffer type for the meta device
            return nullptr;
        }
    }
    return host_buft;
}

//
// meta backend buffer
//

// Container to hold the tensor slices per simple ggml backend buffer.
struct ggml_backend_meta_simple_tensor_container {
    std::vector<ggml_context_ptr> ctxs;
    std::map<const ggml_tensor *, std::vector<ggml_tensor *>> simple_tensors;

    ggml_backend_meta_simple_tensor_container(const ggml_init_params & params, const int n_simple) {
        ctxs.reserve(n_simple);
        for (int i = 0; i < n_simple; i++) {
            ctxs.emplace_back(ggml_init(params));
        }
    }
    ggml_backend_meta_simple_tensor_container() {}
};

// Simple tensors of the compute views and graph tensors of one or more allocations. A cached graph shares
// every arena its subgraphs point into, so an arena is reset only once no cached graph uses it.
struct ggml_backend_meta_compute_arena {
    std::vector<ggml_context_ptr>    ctxs;
    std::vector<const ggml_tensor *> keys; // tensors initialized here, maybe since re-initialized elsewhere
    int64_t  live  = 0; // keys whose current mapping is in this arena
    uint64_t stamp = 0;
};

struct ggml_backend_meta_buffer_context {
    // Most tensors can simply be stored statically in their own buffer.
    // Externally created views and graph tensors live in compute arenas: a new arena per graph allocation,
    // so the graphs of several schedulers that share this buffer keep their simple tensors at the same time.
    ggml_backend_meta_simple_tensor_container stc_static;
    std::vector<std::shared_ptr<ggml_backend_meta_compute_arena>> arenas;
    ggml_backend_meta_compute_arena * arena_cur = nullptr;
    bool     arena_switch = true; // the next compute init opens a new arena
    uint64_t arena_stamp  = 0;
    size_t   arena_max    = 0;
    ggml_init_params arena_params;
    std::unordered_map<const ggml_tensor *, std::pair<ggml_backend_meta_compute_arena *, std::vector<ggml_tensor *>>> compute_tensors;
    std::unordered_map<const ggml_tensor *, uint64_t> compute_sig; // the tensor each mapping was made for
    std::vector<ggml_backend_buffer_ptr> bufs;

    // FIXME
    // The size of the split state cache is unbounded and can theoretically grow infinitely large.
    // However, it is also expensive to build and clearing it on every rebuild in ggml_backend_meta_graph_compute is too expensive.
    static constexpr size_t nbtc = GGML_TENSOR_SIZE - sizeof(ggml_tensor::padding);
    std::map<std::pair<const ggml_tensor *, bool>, std::pair<ggml_backend_meta_split_state, char[nbtc]>> split_state_cache;

    int debug;

    ggml_backend_meta_buffer_context(
            ggml_backend_meta_simple_tensor_container & stc_static,
            const ggml_init_params & arena_params,
            const std::vector<ggml_backend_buffer_t> & bufs)
            : stc_static(std::move(stc_static)), arena_params(arena_params) {
        this->bufs.reserve(bufs.size());
        for (ggml_backend_buffer_t buf : bufs) {
            this->bufs.emplace_back(buf);
        }
        const char * GGML_META_DEBUG = getenv("GGML_META_DEBUG");
        debug = GGML_META_DEBUG ? atoi(GGML_META_DEBUG) : 0;
        // GGML_META_ARENAS: arenas kept per buffer before an unreferenced one with live tensors is reset
        const char * GGML_META_ARENAS = getenv("GGML_META_ARENAS");
        arena_max = GGML_META_ARENAS ? std::max(2, atoi(GGML_META_ARENAS)) : 32;
    }

    // Simple backends for a batched copy (get_tensor_n/set_tensor_n): the async tensor copy needs a backend, and
    // a 68 MiB state checkpoint otherwise waits once per tensor per device (120 round trips). They copy on their
    // own streams, so a batch waits on them before it returns; llama synchronizes the context before it touches
    // state, and the wait keeps the next compute ordered after the copies. Made on first use, freed with the buffer.
    std::vector<ggml_backend_t> copy_backends;

    ggml_backend_t * copy_backends_get() {
        if (copy_backends.empty()) {
            for (const ggml_backend_buffer_ptr & buf : bufs) {
                copy_backends.push_back(ggml_backend_dev_init(ggml_backend_buft_get_device(buf->buft), nullptr));
            }
        }
        return copy_backends.data();
    }

    ~ggml_backend_meta_buffer_context() {
        for (ggml_backend_t b : copy_backends) {
            ggml_backend_free(b);
        }
    }

    // Host pinning for a large batch copy: a device-to-host DMA into pageable memory is staged by the driver and
    // blocks the caller per copy (a 68 MiB state checkpoint: 80 ms); registered, the same copies run at DMA
    // speed. The proc comes from the simple device's backend registry, looked up once.
    bool pin_resolved = false;
    bool (*pin_host)(void *, size_t) = nullptr;
    void (*unpin_host)(void *) = nullptr;

    void resolve_pin() {
        if (pin_resolved) {
            return;
        }
        pin_resolved = true;
        for (const ggml_backend_buffer_ptr & buf : bufs) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_buft_get_device(buf->buft));
            if (reg == nullptr) {
                continue;
            }
            auto p = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_pin_host_buffer");
            auto u = (void (*)(void *))          ggml_backend_reg_get_proc_address(reg, "ggml_backend_unpin_host_buffer");
            if (p != nullptr && u != nullptr) {
                pin_host   = p;
                unpin_host = u;
                return;
            }
        }
    }

    // pin the span the batch touches and return its base, or nullptr to leave the copies to the driver's staging
    void * pin_span(const void * const * data, const size_t * sizes, size_t n_tensors) {
        resolve_pin();
        if (pin_host == nullptr) {
            return nullptr;
        }
        uintptr_t begin = UINTPTR_MAX;
        uintptr_t end   = 0;
        size_t total    = 0;
        for (size_t i = 0; i < n_tensors; i++) {
            if (sizes[i] == 0) {
                continue;
            }
            const uintptr_t lo = (uintptr_t) data[i];
            begin = std::min(begin, lo);
            end   = std::max(end, lo + sizes[i]);
            total += sizes[i];
        }
        // registering costs more than the staging it avoids on a small batch
        if (total < ((size_t) 1 << 20)) {
            return nullptr;
        }
        return pin_host((void *) begin, end - begin) ? (void *) begin : nullptr;
    }

    bool is_static(const ggml_tensor * tensor) const {
        return stc_static.simple_tensors.find(tensor) != stc_static.simple_tensors.end();
    }

    // A mapping is only valid for the tensor that made it: a freed graph's address is taken by another tensor
    // (the same shapes at the same address are not the same tensor -- the scheduler may have re-allocated its
    // buffers underneath), and the simple tensors then point at data the new tensor does not own.
    static uint64_t compute_tensor_sig(const ggml_tensor * t) {
        uint64_t h = 1469598103934665603ull;
        const auto mix = [&h](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
        mix((uint64_t) (uintptr_t) t->data);
        mix((uint64_t) t->op);
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            mix((uint64_t) t->ne[i]);
            mix((uint64_t) t->nb[i]);
        }
        mix((uint64_t) (uintptr_t) t->view_src);
        mix((uint64_t) t->view_offs);
        return h;
    }

    const std::vector<ggml_tensor *> * find(const ggml_tensor * tensor) {
        auto it = compute_tensors.find(tensor);
        if (it != compute_tensors.end()) {
            const uint64_t sig = compute_tensor_sig(tensor);
            auto sit = compute_sig.find(tensor);
            if (sit != compute_sig.end() && sit->second == sig) {
                return &it->second.second;
            }
            // the pointer now names another tensor: drop the stale mapping, its simple tensors are not this tensor's
            if (it->second.first != nullptr) {
                it->second.first->live--;
            }
            compute_tensors.erase(it);
            compute_sig.erase(tensor);
            return nullptr;
        }
        auto it_static = stc_static.simple_tensors.find(tensor);
        return it_static == stc_static.simple_tensors.end() ? nullptr : &it_static->second;
    }

    ggml_backend_meta_compute_arena * arena_of(const ggml_tensor * tensor) const {
        auto it = compute_tensors.find(tensor);
        return it == compute_tensors.end() ? nullptr : it->second.first;
    }

    std::shared_ptr<ggml_backend_meta_compute_arena> share(const ggml_backend_meta_compute_arena * a) const {
        for (const auto & sa : arenas) {
            if (sa.get() == a) {
                return sa;
            }
        }
        return nullptr;
    }

    void arena_reset(ggml_backend_meta_compute_arena & a) {
        for (const ggml_tensor * key : a.keys) {
            auto it = compute_tensors.find(key);
            if (it != compute_tensors.end() && it->second.first == &a) {
                compute_tensors.erase(it);
                compute_sig.erase(key);
            }
        }
        a.keys.clear();
        a.live = 0;
        for (ggml_context_ptr & ctx : a.ctxs) {
            ggml_reset(ctx.get());
        }
    }

    ggml_backend_meta_compute_arena * arena_open() {
        if (!arena_switch && arena_cur != nullptr) {
            return arena_cur;
        }
        arena_switch = false;
        ggml_backend_meta_compute_arena * pick = nullptr;
        // GGML_META_REUSE_ARENA=1: a graph rebuilt with the same shapes reuses the arena it used last, reset, so
        // its simple tensors are allocated again in the same order at the same addresses and the per-device
        // CUDA graphs stay captured (a tensor-parallel decode rebuilds its llama graph often). Only an arena no
        // meta graph entry shares (use_count 1) is reset: a kept graph's entry holds its share.
        static const bool reuse_arena = getenv("GGML_META_REUSE_ARENA") != nullptr &&
            atoi(getenv("GGML_META_REUSE_ARENA")) != 0;
        if (reuse_arena && arena_cur != nullptr) {
            for (auto & a : arenas) {
                if (a.get() == arena_cur && a.use_count() == 1) {
                    pick = arena_cur;
                    break;
                }
            }
        }
        // an arena nobody points to costs nothing to reset
        for (auto & a : arenas) {
            if (pick == nullptr && a.get() != arena_cur && a.use_count() == 1 && a->live == 0) {
                pick = a.get();
                break;
            }
        }
        // past the cap, the oldest unreferenced arena goes; its tensors are initialized again on use
        // GGML_META_PIN_ARENAS=1: an arena a graph still maps (live > 0) is never reset. Its tensors are the
        // simple tensors of a cached graph's subgraphs: resetting it moves their addresses and every per-device
        // CUDA graph key with them. Instead the pool may grow to eight times the cap before anything mapped goes.
        static const bool pin_arenas = getenv("GGML_META_PIN_ARENAS") != nullptr &&
            atoi(getenv("GGML_META_PIN_ARENAS")) != 0;
        const size_t grow_cap = pin_arenas ? arena_max * 8 : arena_max;
        if (pick == nullptr && arenas.size() >= arena_max) {
            for (auto & a : arenas) {
                if (a.get() == arena_cur || a.use_count() != 1) {
                    continue;
                }
                if (pin_arenas && a->live > 0 && arenas.size() < grow_cap) {
                    continue;
                }
                if (pick == nullptr || a->stamp < pick->stamp) {
                    pick = a.get();
                }
            }
        }
        if (pick == nullptr) {
            arenas.push_back(std::make_shared<ggml_backend_meta_compute_arena>());
            pick = arenas.back().get();
            for (size_t j = 0; j < bufs.size(); j++) {
                pick->ctxs.emplace_back(ggml_init(arena_params));
            }
        } else {
            arena_reset(*pick);
        }
        pick->stamp = ++arena_stamp;
        arena_cur = pick;
        return pick;
    }

    void set_compute(const ggml_tensor * tensor, ggml_backend_meta_compute_arena * a, std::vector<ggml_tensor *> && simple_tensors) {
        auto & entry = compute_tensors[tensor];
        if (entry.first != nullptr) {
            entry.first->live--;
        }
        entry.first  = a;
        entry.second = std::move(simple_tensors);
        compute_sig[tensor] = compute_tensor_sig(tensor);
        a->live++;
        a->keys.push_back(tensor);
    }
};

static void ggml_backend_meta_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    delete buf_ctx;
}

static size_t ggml_backend_meta_buffer_n_bufs(ggml_backend_buffer_t meta_buf) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    return buf_ctx->bufs.size();
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_simple_buffer(ggml_backend_buffer_t meta_buf, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());
    return buf_ctx->bufs[index].get();
}

static void ggml_backend_meta_buffer_ensure_tensor(ggml_tensor * tensor);

static struct ggml_tensor * ggml_backend_meta_buffer_simple_tensor(const struct ggml_tensor * tensor, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());

    const std::vector<ggml_tensor *> * simple_tensors = buf_ctx->find(tensor);
    if (simple_tensors == nullptr && (tensor->data != nullptr || tensor->view_src != nullptr)) {
        ggml_backend_meta_buffer_ensure_tensor(const_cast<ggml_tensor *>(tensor));
        simple_tensors = buf_ctx->find(tensor);
    }
    return simple_tensors == nullptr ? nullptr : (*simple_tensors)[index];
}

// bytes spanned by all dims except skip_dim
static size_t ggml_backend_meta_inner_extent(const struct ggml_tensor * tensor, int skip_dim) {
    size_t extent = 0;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (i != skip_dim && tensor->ne[i] > 1) {
            extent += (size_t) (tensor->ne[i] - 1) * tensor->nb[i];
        }
    }
    return extent;
}

// the view dim that holds the split axis of src, or -1
// all other dims of src and view must stay inside one slab of that axis
static int ggml_backend_meta_view_slab_dim(const struct ggml_tensor * view, const struct ggml_tensor * src, int axis) {
    const size_t slab = src->nb[axis];
    if (ggml_backend_meta_inner_extent(src, axis) >= slab) {
        return -1;
    }
    for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
        if (view->ne[dim] == src->ne[axis] && view->nb[dim] == slab) {
            return ggml_backend_meta_inner_extent(view, dim) < slab ? dim : -1;
        }
    }
    return -1;
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync);

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(
        ggml_backend_meta_simple_tensor_container & stc, const struct ggml_tensor * tensor, bool assume_sync);

// The sources a split state reads; empty for tensors whose state comes from the device or is unknown.
static void ggml_backend_meta_split_state_deps(const ggml_tensor * t, std::vector<std::pair<const ggml_tensor *, bool>> & out) {
    out.clear();
    if (ggml_nelements(t) == 0 ||
            (ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && t->view_src == nullptr)) {
        return;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (t->src[i] != nullptr && t->src[i] != t) {
            out.emplace_back(t->src[i], true);
        }
    }
    if (t->op == GGML_OP_NONE && t->view_src != nullptr) {
        out.emplace_back(t->view_src, true);
    }
}

// Computes the uncached ancestors of tensor bottom-up, so the recursion in get_split_state stays one level deep:
// a cold cache on a deep graph otherwise recurses once per node and overflows the main thread's stack.
static void ggml_backend_meta_split_state_prewarm(ggml_backend_meta_simple_tensor_container & stc, const ggml_tensor * tensor) {
    auto cached = [](const ggml_tensor * t) {
        if (t->buffer == nullptr || !ggml_backend_buffer_is_meta(t->buffer)) {
            return true;
        }
        const auto * ctx = (const ggml_backend_meta_buffer_context *) t->buffer->context;
        auto it = ctx->split_state_cache.find(std::make_pair(t, true));
        return it != ctx->split_state_cache.end() && memcmp(it->second.second, (const char *) t, sizeof(it->second.second)) == 0;
    };
    std::vector<std::pair<const ggml_tensor *, bool>> deps;
    std::vector<std::pair<const ggml_tensor *, size_t>> stack;
    std::vector<std::vector<std::pair<const ggml_tensor *, bool>>> stack_deps;
    std::unordered_map<const ggml_tensor *, bool> seen;
    ggml_backend_meta_split_state_deps(tensor, deps);
    stack.emplace_back(tensor, 0);
    stack_deps.push_back(deps);
    while (!stack.empty()) {
        const size_t top = stack.size() - 1;
        if (stack[top].second < stack_deps[top].size()) {
            const ggml_tensor * s = stack_deps[top][stack[top].second++].first;
            if (!cached(s) && seen.emplace(s, true).second) {
                ggml_backend_meta_split_state_deps(s, deps);
                stack.emplace_back(s, 0);
                stack_deps.push_back(deps);
            }
            continue;
        }
        const ggml_tensor * t = stack[top].first;
        stack.pop_back();
        stack_deps.pop_back();
        if (t != tensor && !cached(t)) {
            ggml_backend_meta_get_split_state(stc, t, /*assume_sync =*/ true);
        }
    }
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(
        ggml_backend_meta_simple_tensor_container & stc, const struct ggml_tensor * tensor, bool assume_sync) {
    // FIXME Currently this function preserves/erases the information in n_segments and nr in an inconsistent way.
    // Since the operations in question are developed specifically for llama.cpp this currently does not manifest as a bug there.
    // However, in a broader ggml context with arbitrary ggml graphs this can lead to unexpected results.
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;

    auto split_states_equal = [&](const ggml_backend_meta_split_state & a, const ggml_backend_meta_split_state & b) -> bool {
        if (a.axis != b.axis) {
            return false;
        }
        if (a.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            for (size_t j = 0; j < n_bufs; j++) {
                if ((a.ne[j] == 0) != (b.ne[j] == 0)) {
                    return false;
                }
            }
            return true;
        }
        for (size_t j = 0; j < n_bufs; j++) {
            int64_t sum_a = 0;
            for (size_t s = 0; s < a.n_segments; s++) {
                sum_a += a.ne[s*n_bufs + j] * a.nr[s];
            }
            int64_t sum_b = 0;
            for (size_t s = 0; s < b.n_segments; s++) {
                sum_b += b.ne[s*n_bufs + j] * b.nr[s];
            }
            if (sum_a != sum_b) {
                return false;
            }
        }
        return true;
    };

    auto handle_generic = [&](const std::vector<ggml_backend_meta_split_state> & src_ss, bool scalar_only) -> ggml_backend_meta_split_state {
        ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            // The first valid source sets the split state from the UNKNOWN default:
            if (ret.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
                ret = src_ss[i];
                continue;
            }
            // If after the first source there is an inconsistency, restore the UNKNOWN default and terminate the loop:
            if (!split_states_equal(src_ss[i], ret)) {
                ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
                break;
            }
        }
        if (scalar_only && ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
            ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        if (ret.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
            // name the node: the assert alone does not say which graph op the split rules miss
            GGML_LOG_ERROR("%s: no split state for '%s' (%s)\n", __func__, tensor->name, ggml_op_desc(tensor));
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] != nullptr) {
                    GGML_LOG_ERROR("  src[%zu] '%s' (%s) axis %d\n", i, tensor->src[i]->name,
                        ggml_op_desc(tensor->src[i]), (int) src_ss[i].axis);
                }
            }
        }
        GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        return ret;
    };

    // Some ops process data on a per-row bases:
    auto handle_per_row = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0);
        return src_ss[0];
    };

    // Some ops broadcast the src1 data across src0:
    auto handle_bin_bcast = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS &&
                tensor->src[1]->ne[src_ss[0].axis] == 1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        if (src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[0].axis == src_ss[1].axis ||
           (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL)))) {
            return src_ss[0]; // GGML_OP_ADD_ID
        }
        GGML_ASSERT(tensor->src[2] == nullptr || src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_concat = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const ggml_backend_meta_split_axis concat_axis = ggml_backend_meta_split_axis(ggml_get_op_params_i32(tensor, 0));
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis >= 0 && src_ss[1].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[1].axis);
            return src_ss[1];
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[0].axis);
            return src_ss[0];
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis != concat_axis) {
            return src_ss[0];
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_mul_mat = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            ggml_backend_meta_split_state ret = src_ss[0];
            ret.axis = GGML_BACKEND_SPLIT_AXIS_0;
            ret.nr[0] = 1;
            ret.n_segments = 1;
            return ret;
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[1];
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return src_ss[0];
        }
        // batched matmul with the batches split across devices and a replicated activation
        if (src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 && src_ss[0].axis < GGML_MAX_DIMS &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        GGML_ABORT("unsupported mul_mat split states: node=%s src0=%s axis=%d src1=%s axis=%d",
            tensor->name, tensor->src[0]->name, (int) src_ss[0].axis, tensor->src[1]->name, (int) src_ss[1].axis);
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_reshape = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                int64_t base_ne_in = 1;
                for (int dim = 0; dim <= src_ss[0].axis; dim++) {
                    base_ne_in *= tensor->src[0]->ne[dim];
                }
                if (src_ss[0].n_segments == 1) {
                    base_ne_in /= src_ss[0].nr[0];
                    if (src_ss[0].axis == ggml_n_dims(tensor->src[0]) - 1 && src_ss[0].nr[0] == 1) {
                        return {ggml_backend_meta_split_axis(ggml_n_dims(tensor) - 1), {0}, {1}, 1};
                    }
                    if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && tensor->ne[0] == tensor->src[0]->ne[0] &&
                            tensor->ne[1] == 1 && src_ss[0].nr[0] == 1) {
                        bool complete_rows = true;
                        for (size_t j = 0; j < n_bufs; j++) {
                            const int64_t ne = src_ss[0].ne[j];
                            complete_rows = complete_rows && (ne == 0 || ne == tensor->src[0]->ne[0]);
                        }
                        if (complete_rows) {
                            // Move a complete dim-0 split to the following singleton dimension.
                            return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
                        }
                    }
                }
                // Reshape outputs use one segment; split-state propagation merges source segments.
                int64_t base_ne_out = 1;
                for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                    base_ne_out *= tensor->ne[dim];
                    if (base_ne_out % base_ne_in == 0) {
                        return {ggml_backend_meta_split_axis(dim), {0}, {uint32_t(base_ne_out/base_ne_in)}, 1};
                    }
                    if (base_ne_out > base_ne_in) {
                        GGML_ASSERT(src_ss[0].n_segments == 1);
                        GGML_ASSERT(src_ss[0].nr[0]      == 1);
                        return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                    }
                }
                GGML_ABORT("shape mismatch for %s", ggml_op_name(tensor->op));
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_cpy = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            return handle_reshape(src_ss);
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_view = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const int axis = src_ss[0].axis;
        {
            // Keep the split axis when strides match; reshape is ambiguous across singleton dimensions.
            bool all_strides_the_same = true;
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 && tensor->src[0]->ne[dim] == 1) {
                    continue;
                }
                if (tensor->nb[dim] != tensor->src[0]->nb[dim]) {
                    all_strides_the_same = false;
                    break;
                }
            }
            if (all_strides_the_same) {
                return src_ss[0];
            }
        }
        if (ggml_is_contiguous(tensor) && ggml_is_contiguous(tensor->src[0])) {
            return handle_reshape(src_ss);
        }
        if (!ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            for (int dim = 0; dim < GGML_MAX_DIMS-1; dim++) {
                if (tensor->nb[dim+1] == tensor->src[0]->nb[axis+1]) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
            GGML_ABORT("fatal error");
        }
        // permuted view: split the view dim that spans the src split axis, other dims must be inside one element of it or outside the span
        if (ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            const size_t nb_axis = tensor->src[0]->nb[axis];
            const size_t nb_next = tensor->src[0]->nb[axis+1];
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 || tensor->nb[dim] < nb_axis || tensor->nb[dim]*tensor->ne[dim] != nb_next) {
                    continue;
                }
                bool others_ok = true;
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    if (i == dim || tensor->ne[i] == 1) {
                        continue;
                    }
                    others_ok = others_ok && (tensor->nb[i]*tensor->ne[i] <= tensor->nb[dim] || tensor->nb[i] % nb_next == 0);
                }
                if (others_ok) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            return src_ss[0];
        }
        // a view that only regroups dims inside one slab of the split axis keeps the split,
        // the per-device strides are only rescaled above nb[axis] (e.g. the KV streams of a permuted q)
        if (axis >= 0 && axis < GGML_MAX_DIMS && tensor->view_offs == tensor->src[0]->view_offs) {
            const int dim = ggml_backend_meta_view_slab_dim(tensor, tensor->src[0], axis);
            if (dim >= 0) {
                ggml_backend_meta_split_state ret = src_ss[0];
                ret.axis = ggml_backend_meta_split_axis(dim);
                return ret;
            }
        }
        GGML_ABORT("view of permuted tensor not implemented");
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_permute = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(tensor->op_params[src_ss[0].axis]), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_transpose = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(int(src_ss[0].axis) ^ 1), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3:
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_get_rows = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_set_rows = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        // src 0 the values, 1 the ids, 2 the destination. Rows split above the row dim: values and destination by
        // dim k >= 2, the ids by dim k-1 (their dim for the destination's dim 2)
        if (src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 && src_ss[0].axis < GGML_MAX_DIMS && src_ss[2].axis == src_ss[0].axis &&
                src_ss[1].axis == src_ss[0].axis - 1) {
            return src_ss[0];
        }
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        GGML_ASSERT(split_states_equal(src_ss[0], src_ss[2]));
        return src_ss[0];
    };

    auto handle_rope = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return src_ss[0];
    };

    auto handle_pad = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 0] == 0);
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 1] == 0);
        }
        return src_ss[0];
    };

    auto handle_flash_attn_ext = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(tensor->src[3] == nullptr || src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        // every device reads its K/V heads through the full row lists
        GGML_ASSERT(tensor->src[5] == nullptr || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }

        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2);
        const bool kv_split = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_2;
        const bool kv_mirrored = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
        GGML_ASSERT(kv_split || kv_mirrored);
        GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_0);
        return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
    };

    auto handle_lightning_indexer = [&](
            const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        // query rows split (ggml_meta_shard): q by rows (axis 2), weights and mask by rows (axis 1), keys mirrored
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_1) {
            return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
        }
        for (size_t i = 0; i < 4; i++) {
            GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    };

    auto handle_ssm_conv = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        // state form (ggml_ssm_conv_state): the conv state, the window columns and the cells are never split
        if (tensor->src[2] != nullptr) {
            GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(tensor->src[3] == nullptr || src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        if (src_ss[0].axis == src_ss[1].axis) {
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0) {
                return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
            }
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1) {
                return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
            }
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_gated_delta_net = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        // replay (src 6..9): the pending k, v and gates/betas are split by heads like k, v and g, n_rep is per seq
        const bool replay = tensor->src[6] != nullptr;
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            for (int i = 6; replay && i < 10; i++) {
                GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            return src_ss[0];
        }
        if (replay) {
            GGML_ASSERT(src_ss[6].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[7].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[8].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[9].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_1);
        // state shape is [S_v, S_v, H_v, n_seqs] (s0 only); the heads dim is its own axis 2,
        // so a head-aligned split on the input cache lands on axis 2 here.
        GGML_ASSERT(src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_2 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_1 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_0);
        return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
    };

    auto calculate_split_state = [&]() -> ggml_backend_meta_split_state {
        if (ggml_nelements(tensor) == 0) {
            return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        if (ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && tensor->view_src == nullptr) {
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
            const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
            ggml_backend_meta_split_state ret = dev_ctx->get_split_state(tensor, dev_ctx->get_split_state_ud);
            if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
                const int64_t granularity = ret.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_blck_size(tensor->type) : 1;
                int64_t ne_sum = 0;
                int64_t ne_dev[GGML_BACKEND_META_MAX_DEVICES] = {0};
                for (size_t s = 0; s < ret.n_segments; s++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        GGML_ASSERT(ret.ne[s*n_bufs + j] % granularity == 0);
                        const int64_t ne_sj = ret.ne[s*n_bufs + j] * ret.nr[s];
                        ne_sum += ne_sj;
                        ne_dev[j] += ne_sj;
                    }
                }
                GGML_ASSERT(ne_sum == tensor->ne[ret.axis]);
                // override split state with NONE if all data is on the same device:
                if (n_bufs > 1) {
                    size_t n_active_devs = 0;
                    size_t j_single = 0;
                    for (size_t j = 0; j < n_bufs; j++) {
                        if (ne_dev[j] > 0) {
                            n_active_devs++;
                            j_single = j;
                        }
                    }
                    if (n_active_devs == 1) {
                        ret.axis = GGML_BACKEND_SPLIT_AXIS_NONE;
                        memset(ret.ne, 0, sizeof(ret.ne));
                        ret.ne[j_single] = 1;
                        ret.nr[0] = 1;
                        ret.n_segments = 1;
                    }
                }
            } else if (ret.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || ret.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL || ret.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                GGML_ASSERT(ret.n_segments == 1);
                GGML_ASSERT(ret.nr[0] == 1);
            }
            return ret;
        }

        if (tensor->op == GGML_OP_NONE) {
            if (tensor->view_src != nullptr) {
                // full-tensor view created with ggml_view_tensor (including scheduler alloc_dep nodes),
                // transparent for the split state regardless of any dummy src[] entries
                return ggml_backend_meta_get_split_state(stc, tensor->view_src, assume_sync);
            }
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }

        std::vector<ggml_backend_meta_split_state> src_ss(GGML_MAX_SRC, {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1});
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            src_ss[i] = ggml_backend_meta_get_split_state(stc, tensor->src[i], /*assume_sync =*/ true);
            GGML_ASSERT(src_ss[i].axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        }

        if (const int kind = ggml_meta_view_kind(tensor); kind >= 0) {
            if (kind == GGML_META_VIEW_GATHER) {
                GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
            }
            GGML_ASSERT(kind < GGML_MAX_DIMS);
            if (src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                return handle_view(src_ss);
            }
            // an even split, the remainder on the first devices
            ggml_backend_meta_split_state ret = {ggml_backend_meta_split_axis(kind), {0}, {1}, 1};
            const int64_t n = tensor->ne[kind];
            for (size_t j = 0; j < n_bufs; j++) {
                ret.ne[j] = n/(int64_t) n_bufs + ((int64_t) j < n % (int64_t) n_bufs ? 1 : 0);
            }
            return ret;
        }

        bool has_none_axis = false;
        bool all_axes_none_or_mirrored = true;
        ggml_backend_meta_split_state single_dev_ss = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            if (src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                if (!has_none_axis) {
                    single_dev_ss = src_ss[i];
                    has_none_axis = true;
                } else if (!split_states_equal(src_ss[i], single_dev_ss)) {
                    all_axes_none_or_mirrored = false;
                    break;
                }
            } else if (src_ss[i].axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                all_axes_none_or_mirrored = false;
                break;
            }
        }
        if (has_none_axis) {
            // if at least one NONE, then all other sources must be NONE with same dev or MIRRORED:
            GGML_ASSERT(all_axes_none_or_mirrored);
            if (tensor->op == GGML_OP_MUL_MAT || tensor->op == GGML_OP_MUL_MAT_ID) {
                // the synchronization pattern is to sync and restore MIRRORED after 2 matrix multiplications,
                //   therefore if src1 is already NONE, then we should transition back to PARTIAL/MIRRORED
                if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_NONE && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                    return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
                }
            } else if (tensor->op == GGML_OP_CPY) {
                GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            } else if (tensor->op == GGML_OP_SET_ROWS) {
                GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            } else if (tensor->op == GGML_OP_SET || tensor->op == GGML_OP_ACC) {
                GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            }
            return single_dev_ss;
        }

        ggml_backend_meta_split_state split_state;
        switch (tensor->op) {
            case GGML_OP_DUP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ADD:
            case GGML_OP_ADD_ID: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_ACC: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUB:
            case GGML_OP_MUL:
            case GGML_OP_DIV: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_SQR:
            case GGML_OP_SQRT:
            case GGML_OP_LOG:
            case GGML_OP_SIN:
            case GGML_OP_COS: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SUM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUM_ROWS:
            case GGML_OP_CUMSUM:
            case GGML_OP_MEAN:
            case GGML_OP_ARGMAX:
            case GGML_OP_COUNT_EQUAL: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_REPEAT:
            case GGML_OP_REPEAT_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONCAT: {
                split_state = handle_concat(src_ss);
            } break;
            case GGML_OP_SILU_BACK:
            case GGML_OP_SIGMOID_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_RMS_NORM_BACK:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_L2_NORM: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID: {
                split_state = handle_mul_mat(src_ss);
            } break;
            case GGML_OP_OUT_PROD: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SET: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CPY: {
                split_state = handle_cpy(src_ss);
            } break;
            case GGML_OP_CONT:
            case GGML_OP_RESHAPE: {
                split_state = handle_reshape(src_ss);
            } break;
            case GGML_OP_VIEW: {
                split_state = handle_view(src_ss);
            } break;
            case GGML_OP_PERMUTE: {
                split_state = handle_permute(src_ss);
            } break;
            case GGML_OP_TRANSPOSE: {
                split_state = handle_transpose(src_ss);
            } break;
            case GGML_OP_GET_ROWS: {
                split_state = handle_get_rows(src_ss);
            } break;
            case GGML_OP_GET_ROWS_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SET_ROWS: {
                split_state = handle_set_rows(src_ss);
            } break;
            case GGML_OP_DIAG: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SOFT_MAX:
            case GGML_OP_SOFT_MAX_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_ROPE: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_ROPE_BACK: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_CLAMP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONV_TRANSPOSE_1D:
            case GGML_OP_IM2COL:
            case GGML_OP_IM2COL_BACK:
            case GGML_OP_IM2COL_3D:
            case GGML_OP_CONV_2D:
            case GGML_OP_CONV_3D:
            case GGML_OP_CONV_2D_DW:
            case GGML_OP_CONV_TRANSPOSE_2D:
            case GGML_OP_POOL_1D:
                if (tensor->op == GGML_OP_POOL_1D && src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_1 && src_ss[0].axis < GGML_MAX_DIMS) {
                    // pools along dim 0 only
                    split_state = src_ss[0];
                    break;
                }
                [[fallthrough]];
            case GGML_OP_POOL_2D:
            case GGML_OP_POOL_2D_BACK:
            case GGML_OP_UPSCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_PAD: {
                split_state = handle_pad(src_ss);
            } break;
            case GGML_OP_PAD_REFLECT_1D:
            case GGML_OP_ROLL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARANGE: {
                // no sources, every device computes the full range
                split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            } break;
            case GGML_OP_TIMESTEP_EMBEDDING: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARGSORT:
            case GGML_OP_TOP_K: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_LEAKY_RELU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_FILL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_FLASH_ATTN_EXT: {
                split_state = handle_flash_attn_ext(src_ss);
            } break;
            case GGML_OP_FLASH_ATTN_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SSM_CONV: {
                split_state = handle_ssm_conv(src_ss);
            } break;
            case GGML_OP_SSM_SCAN:
            case GGML_OP_WIN_PART:
            case GGML_OP_WIN_UNPART:
            case GGML_OP_GET_REL_POS:
            case GGML_OP_ADD_REL_POS:
            case GGML_OP_RWKV_WKV6:
            case GGML_OP_GATED_LINEAR_ATTN:
            case GGML_OP_RWKV_WKV7:
            case GGML_OP_SOLVE_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_GATED_DELTA_NET: {
                split_state = handle_gated_delta_net(src_ss);
            } break;
            case GGML_OP_LIGHTNING_INDEXER: {
                split_state = handle_lightning_indexer(src_ss);
            } break;
            case GGML_OP_DSV4_HC_COMB:
            case GGML_OP_DSV4_HC_PRE:
            case GGML_OP_DSV4_HC_POST:
            case GGML_OP_TOP_K_MASK:
            case GGML_OP_LIM_MASK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_DSV4_HC_POST_AR: {
                // the collective is inside the kernel and the output is the same on every rank, so the op is
                // MIRRORED like any other hc write; the graph walk decides whether src[0] still needs the exchange
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_UNARY: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_MAP_CUSTOM1:
            case GGML_OP_MAP_CUSTOM2:
            case GGML_OP_MAP_CUSTOM3:
            case GGML_OP_CUSTOM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CROSS_ENTROPY_LOSS:
            case GGML_OP_CROSS_ENTROPY_LOSS_BACK: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_OPT_STEP_ADAMW:
            case GGML_OP_OPT_STEP_SGD:
            case GGML_OP_GLU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            default: {
                GGML_ABORT("ggml op not implemented: %s", ggml_op_name(tensor->op));
                split_state = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            } break;
        }
        if (split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS) {
            bool first_src_split_by_axis = true;
            const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || src_ss[i].axis < 0 || src_ss[i].axis >= GGML_MAX_DIMS) {
                    continue;
                }
                if (first_src_split_by_axis) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Take over ratio from src:
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[s*n_bufs + j] = 0;
                        }
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[j] += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        split_state.ne[j] *= tensor->ne[split_state.axis];
                        if (split_state.ne[j] != 0 || tensor->src[i]->ne[src_ss[i].axis] != 0) {
                            const int64_t div = tensor->src[i]->ne[src_ss[i].axis] * split_state.nr[0];
                            GGML_ASSERT(split_state.ne[j] % div == 0);
                            split_state.ne[j] /= div;
                        }
                    }
                } else {
                    GGML_ASSERT(split_state.n_segments == 1);
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Assert that ratio is consistent:
                        int64_t sum = 0;
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            sum += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        GGML_ASSERT(split_state.ne[j]*split_state.nr[0] * tensor->src[i]->ne[src_ss[i].axis]
                                                                 == sum * tensor->ne[split_state.axis]);
                    }
                }
                first_src_split_by_axis = false;
            }
            GGML_ASSERT(!first_src_split_by_axis);
        }
        return split_state;
    };

    const std::pair key = std::make_pair(tensor, assume_sync);
    auto it = buf_ctx->split_state_cache.find(key);
    if (it != buf_ctx->split_state_cache.end() && memcmp(it->second.second, (const char *) tensor, sizeof(it->second.second)) != 0) {
        buf_ctx->split_state_cache.clear();
        it = buf_ctx->split_state_cache.end();
    }

    if (it == buf_ctx->split_state_cache.end()) {
        ggml_backend_meta_split_state_prewarm(stc, tensor);
        buf_ctx->split_state_cache[key].first = calculate_split_state();
        memcpy(buf_ctx->split_state_cache[key].second, tensor, sizeof(buf_ctx->split_state_cache[key].second));
        if (buf_ctx->debug > 0) {
            std::string srcs_info;
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                    continue;
                }
                if (!srcs_info.empty()) {
                    srcs_info += ", ";
                }
                const ggml_backend_meta_split_state split_state =
                        ggml_backend_meta_get_split_state(tensor->src[i], true);
                GGML_ASSERT(split_state.n_segments == 1);
                const char * axis_name = ggml_backend_meta_split_axis_name(split_state.axis);
                std::string ne_info;
                for (size_t j = 0; j < n_bufs; j++) {
                    if (!ne_info.empty()) {
                        ne_info += ", ";
                    }
                    ne_info += std::to_string(split_state.ne[j]) + "x" + std::to_string(split_state.nr[0]);
                }
                srcs_info += std::string(tensor->src[i]->name) + "[" + ggml_op_name(tensor->src[i]->op) + ", " + axis_name + ", {" + ne_info + "}]";
            }
            std::string ne_info;
            for (size_t j = 0; j < n_bufs; j++) {
                if (!ne_info.empty()) {
                    ne_info += ", ";
                }
                const ggml_backend_meta_split_state & ss = buf_ctx->split_state_cache[key].first;
                ne_info += std::to_string(ss.ne[j]) + "x" + std::to_string(ss.nr[0]);
            }
            GGML_LOG_DEBUG("SPLIT_STATE: {%s} -> %s[%s, %s, {%s}]\n", srcs_info.c_str(), tensor->name, ggml_op_name(tensor->op),
                ggml_backend_meta_split_axis_name(buf_ctx->split_state_cache[key].first.axis), ne_info.c_str());
        }
    }

    ggml_backend_meta_split_state ret = buf_ctx->split_state_cache[key].first;
#ifndef NDEBUG
    if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
        int64_t ne_ret = 0;
        for (size_t s = 0; s < ret.n_segments; s++) {
            for (size_t j = 0; j < n_bufs; j++) {
                ne_ret += ret.ne[s*n_bufs + j] * ret.nr[s];
            }
        }
        assert(ne_ret == tensor->ne[int(ret.axis)]);
    }
#endif // NDEBUG
    return ret;
}

// a view of a host buffer, or of a plain device buffer when the meta device shares a scheduler with plain
// devices (hybrid split): a view node is not compute, so a split may contain views of other backends' tensors
static bool ggml_backend_meta_is_host_view(const struct ggml_tensor * tensor) {
    return ggml_is_view(tensor) && tensor->view_src->buffer != nullptr &&
        (ggml_backend_buffer_is_host(tensor->view_src->buffer) || !ggml_backend_buffer_is_meta(tensor->view_src->buffer));
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync) {
    // [TAG_META_HOST_VIEWS]
    // TODO: technically, this check should not be needed if the backend scheduler correctly prevents assigning
    //       such host-buffer views to the meta backend. figure out how to update the scheduler logic to achieve that
    //       ref: https://github.com/ggml-org/llama.cpp/pull/30217
    if (!ggml_backend_buffer_is_meta(tensor->buffer)) {
        GGML_ASSERT(ggml_backend_meta_is_host_view(tensor));

        // the view is not allocated in the meta buffer, it is not split across the sub-devices
        return { GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1 };
    }

    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    return ggml_backend_meta_get_split_state(buf_ctx->stc_static, tensor, assume_sync);
}

static void * ggml_backend_meta_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return (void *) 0x1000000000000000; // FIXME
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor_impl(
        ggml_backend_meta_simple_tensor_container & stc, std::vector<ggml_context_ptr> & ctxs, ggml_tensor * tensor,
        std::vector<ggml_tensor *> & simple_tensors) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    const size_t n_simple_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

    // The split state reads the sources' states. A source that is a view the allocator has not reached yet (e.g. a
    // reshape of a view node that is not itself in the graph) has no buffer: initialize it from its view_src first.
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        ggml_tensor * s = tensor->src[i];
        if (s != nullptr && s != tensor && s->buffer == nullptr && s->view_src != nullptr && s->view_src->buffer != nullptr) {
            const ggml_status st = ggml_backend_view_init(s);
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
        }
    }

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(stc, tensor, /*assume_sync =*/ true);
    GGML_ASSERT(ggml_nelements(tensor) == 0 || split_state.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
    GGML_ASSERT(split_state.n_segments <= 16);

    int split_dim = split_state.axis;

    const bool shard_slice = split_dim >= 0 && split_dim < GGML_MAX_DIMS && tensor->view_src != nullptr &&
        ggml_backend_buffer_is_meta(tensor->view_src->buffer) && ggml_meta_from_shard(tensor) &&
        ggml_backend_meta_get_split_state(tensor->view_src, /*assume_sync =*/ true).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    GGML_ASSERT(!shard_slice || split_state.n_segments == 1);
    int64_t shard_row0 = 0;

    simple_tensors.clear();
    simple_tensors.reserve(n_simple_bufs);
    for (size_t j = 0; j < n_simple_bufs; j++) {
        ggml_context          * simple_ctx = ctxs[j].get();
        ggml_backend_buffer_t   simple_buf = buf_ctx->bufs[j].get();

        int64_t ne[GGML_MAX_DIMS];
        size_t  nb[GGML_MAX_DIMS];
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ne[k] = tensor->ne[k];
            nb[k] = tensor->nb[k];
        }

        if (split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
            // TODO: the following assert fails for llama-parallel even though the results are correct:
            // GGML_ASSERT(ggml_is_contiguously_allocated(tensor));
            ne[split_dim] = 0;
            for (size_t s = 0; s < split_state.n_segments; s++) {
                ne[split_dim] += split_state.ne[s*n_simple_bufs + j] * split_state.nr[s];
            }
            for (int i = 0; i < GGML_MAX_DIMS && !shard_slice; i++) {
                if (tensor->nb[i] > tensor->nb[split_dim]) {
                    nb[i] = tensor->nb[i] * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        } else if (split_dim == GGML_BACKEND_SPLIT_AXIS_NONE && split_state.ne[j] == 0) {
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                ne[i] = 0;
                nb[i] = 0;
            }
        }

        ggml_tensor * t_ij = ggml_new_tensor(simple_ctx, tensor->type, GGML_MAX_DIMS, ne);
        t_ij->op = tensor->op;
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            t_ij->nb[i] = nb[i];
        }
        t_ij->flags = tensor->flags;
        memcpy(t_ij->op_params, tensor->op_params, sizeof(tensor->op_params));
        ggml_set_name(t_ij, tensor->name);
        t_ij->buffer = simple_buf;
        t_ij->view_src = tensor->view_src;
        t_ij->view_offs = tensor->view_offs;
        if (t_ij->view_src != nullptr && ggml_backend_buffer_is_meta(t_ij->view_src->buffer)) {
            t_ij->view_src = ggml_backend_meta_buffer_simple_tensor(tensor->view_src, j);
            if (shard_slice) {
                // a slice of mirrored data: the source's strides, the offset moved to this device's first row
                t_ij->view_offs = tensor->view_offs + shard_row0*tensor->nb[split_dim];
                shard_row0 += ne[split_dim];
            } else if (t_ij->view_offs > 0 && split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
                GGML_ASSERT(tensor->ne[split_dim] != 0);
                const int split_dim_view_src = ggml_backend_meta_get_split_state(tensor->view_src, /*assume_sync =*/ true).axis;
                GGML_ASSERT(split_dim_view_src >= 0 && split_dim_view_src < GGML_MAX_DIMS);

                // The offset can be internal to the data split, in those cases the view offset should not be scaled.
                // If however, the offset is larger than the data split then it needs to be scaled proportionally.
                bool split_internal_offset = t_ij->view_offs <= tensor->view_src->nb[split_dim_view_src];
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    const size_t dim_size = tensor->ne[i] * tensor->nb[i];
                    if (tensor->view_offs <= dim_size && dim_size < tensor->nb[split_dim]) {
                        split_internal_offset = true;
                        break;
                    }
                }
                if (!split_internal_offset) {
                    t_ij->view_offs = t_ij->view_offs * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        }
        // TODO: revisit once the graph allocator has been refactored, see https://github.com/ggml-org/llama.cpp/pull/25051#issuecomment-4842873396
        ggml_backend_buffer_t init_buf = simple_buf;
        if (t_ij->view_src != nullptr) {
            t_ij->data = (char *) t_ij->view_src->data + t_ij->view_offs;
            // views inherit the source slice's concrete sub-buffer (issue 22197)
            if (tensor->view_src != nullptr && ggml_backend_buffer_is_meta(tensor->view_src->buffer)
                    && t_ij->view_src->buffer != nullptr) {
                t_ij->buffer = t_ij->view_src->buffer;
                init_buf     = t_ij->view_src->buffer;
            }
        } else if (simple_buf != nullptr) {
            if (ggml_backend_buffer_is_multi_buffer(simple_buf)) {
                GGML_ABORT("multi buffers are not supported by the meta backend");
            }
            t_ij->data = (char *) ggml_backend_buffer_get_base(simple_buf)
                + size_t(tensor->data) - size_t(ggml_backend_buffer_get_base(tensor->buffer));
        }

        if (init_buf) {
            // the backend that owns the buffer will set .extra
            ggml_backend_buffer_init_tensor(init_buf, t_ij);
        } else {
            t_ij->extra = tensor->extra;
        }

        for (int i = 0; i < GGML_MAX_SRC; i++) {
            t_ij->src[i] = tensor->src[i];
            if (tensor->src[i] == tensor) {
                t_ij->src[i] = t_ij;
            } else if (t_ij->src[i] != nullptr && ggml_backend_buffer_is_meta(t_ij->src[i]->buffer)) {
                t_ij->src[i] = ggml_backend_meta_buffer_simple_tensor(tensor->src[i], j);
            }
        }

        simple_tensors.push_back(t_ij);
    }

    if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
        for (size_t j = 0; j < n_simple_bufs; j++) {
            if (split_state.ne[j] == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    // If one of the sources has a zero-sized slice, disable the computation:
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i] == nullptr || !ggml_backend_buffer_is_meta(tensor->src[i]->buffer)) {
            continue;
        }

        const ggml_backend_meta_split_state split_state_src = ggml_backend_meta_get_split_state(tensor->src[i], /*assume_sync =*/ true);
        if (split_state_src.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            for (size_t j = 0; j < n_simple_bufs; j++) {
                if (split_state_src.ne[j] == 0) {
                    simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                }
            }
            continue;
        }
        if (split_state_src.axis < 0 || split_state_src.axis >= GGML_MAX_DIMS) {
            continue;
        }
        for (size_t j = 0; j < n_simple_bufs; j++) {
            int64_t ne_sum = 0;
            for (size_t s = 0; s < split_state_src.n_segments; s++) {
                ne_sum += split_state_src.ne[s*n_simple_bufs + j] * split_state_src.nr[s];
            }
            if (ne_sum == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    if (tensor->extra != nullptr) {
        // - ggml_tensor::extra can hold arbitrary data
        // - the CUDA backend stores a pointer to a scratch tensor
        // - this is NOT the case in general so casting ggml_tensor::extra is also not valid in general
        // - however, because the simple tensor maps only use valid pointers as keys this is safe to do here
        const std::vector<ggml_tensor *> * extra_simple = buf_ctx->find((const ggml_tensor *) tensor->extra);
        if (extra_simple != nullptr) {
            const ggml_tensor * extra_meta = (const ggml_tensor *) tensor->extra;
            // A tensor mapped again (its arena was reset) gets new simple tensors, so a partner's back-pointer can
            // name the previous ones: re-link both directions whenever the meta pair points at each other.
            for (size_t j = 0; j < n_simple_bufs; j++) {
                if (simple_tensors[j]->extra == nullptr || simple_tensors[j]->extra == tensor->extra) {
                    simple_tensors[j]->extra = (*extra_simple)[j];
                }
                if (extra_meta->extra == tensor && simple_tensors[j]->extra == (*extra_simple)[j]) {
                    (*extra_simple)[j]->extra = simple_tensors[j];
                }
            }
        }
    }

    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    std::vector<ggml_tensor *> simple_tensors;
    if (buf_ctx->is_static(tensor)) {
        const ggml_status status = ggml_backend_meta_buffer_init_tensor_impl(buf_ctx->stc_static, buf_ctx->stc_static.ctxs, tensor, simple_tensors);
        buf_ctx->stc_static.simple_tensors[tensor] = std::move(simple_tensors);
        return status;
    }
    ggml_backend_meta_compute_arena * arena = buf_ctx->arena_open();
    const ggml_status status = ggml_backend_meta_buffer_init_tensor_impl(buf_ctx->stc_static, arena->ctxs, tensor, simple_tensors);
    buf_ctx->set_compute(tensor, arena, std::move(simple_tensors));
    return status;
}

// A graph tensor whose arena was reset while its graph stayed allocated: map it again, sources first.
static void ggml_backend_meta_buffer_ensure_tensor(ggml_tensor * tensor) {
    if (tensor == nullptr || !ggml_backend_buffer_is_meta(tensor->buffer)) {
        return;
    }
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    if (buf_ctx->find(tensor) != nullptr) {
        return;
    }
    ggml_backend_meta_buffer_ensure_tensor(tensor->view_src);
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i] != tensor) {
            ggml_backend_meta_buffer_ensure_tensor(tensor->src[i]);
        }
    }
    if (buf_ctx->debug > 0) {
        GGML_LOG_DEBUG("%s: mapping %s again\n", __func__, tensor->name);
    }
    GGML_ASSERT(ggml_backend_meta_buffer_init_tensor(tensor->buffer, tensor) == GGML_STATUS_SUCCESS);
}

// A shard slice holds no data of its own: each device's part is rows of the MIRRORED tensor it views. Outside the
// meta backend (a split on another device copying it out) it is the whole view, read from or written to each
// device's copy of that tensor; the split layout only describes how ops on the meta device divide the work.
static bool ggml_meta_shard_full_view(const ggml_tensor * tensor, const ggml_backend_meta_split_state & split_state, size_t j,
        ggml_tensor & full) {
    if (split_state.axis < 0 || split_state.axis >= GGML_MAX_DIMS || tensor->view_src == nullptr ||
            !ggml_backend_buffer_is_meta(tensor->view_src->buffer) || !ggml_meta_from_shard(tensor) ||
            ggml_backend_meta_get_split_state(tensor->view_src, /*assume_sync =*/ true).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        return false;
    }
    ggml_tensor * src = ggml_backend_meta_buffer_simple_tensor(tensor->view_src, j);
    GGML_ASSERT(src != nullptr && src->data != nullptr);
    full          = *tensor;
    full.buffer   = src->buffer;
    full.view_src = src;
    full.extra    = src->extra;
    full.data     = (char *) src->data + tensor->view_offs;
    return true;
}

static void ggml_backend_meta_buffer_memset_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state =
            ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    if (ggml_tensor full; ggml_meta_shard_full_view(tensor, split_state, 0, full)) {
        for (size_t j = 0; j < n_bufs; j++) {
            GGML_ASSERT(ggml_meta_shard_full_view(tensor, split_state, j, full));
            ggml_backend_tensor_memset(&full, value, offset, size);
        }
        return;
    }
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        for (int64_t row = 0; row < row_count; row++) {
                            ggml_backend_tensor_memset(simple_tensor, value,
                                    simple_offsets[j] + (row_start + row)*simple_tensor->nb[1], nbytes);
                        }
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            return;
        }

        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    for (int64_t row = 0; row < row_count; row++) {
                        ggml_backend_tensor_memset(simple_tensor, value,
                                simple_offsets[j] + (row_start + row)*simple_tensor->nb[2], nbytes);
                    }
                    simple_offsets[j] += nbytes;
                }
            }
        }
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        / chunk_size_full;
            const int64_t i_stop  = (offset + size) / chunk_size_full;
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size == 0) {
                    continue;
                }
                for (int64_t i = i_start; i < i_stop; i++) {
                    ggml_backend_tensor_memset(simple_tensor, value, i*chunk_size, chunk_size);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(value == 0);
            [[fallthrough]];
        }
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_memset(simple_tensor, value, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_memset(simple_tensor, value, offset, size);
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

// One tensor's copy between the meta tensor and a host buffer, split over the simple tensors. async issues each
// copy on the simple backend's stream so a batch (a 68 MiB state checkpoint) waits once per device; sync copies
// through the simple buffer and waits for each one.
template <bool is_set, bool async>
static void ggml_backend_meta_buffer_copy(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size,
        ggml_backend_t const * simple_backends) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);

    const auto copy1d = [&](size_t j, const ggml_tensor * simple, void * host, size_t off, size_t nbytes) {
        if (nbytes == 0) {
            return;
        }
        if constexpr (async) {
            if constexpr (is_set) {
                ggml_backend_tensor_set_async(simple_backends[j], const_cast<ggml_tensor *>(simple), host, off, nbytes);
            } else {
                ggml_backend_tensor_get_async(simple_backends[j], simple, host, off, nbytes);
            }
        } else {
            if constexpr (is_set) {
                ggml_backend_tensor_set(const_cast<ggml_tensor *>(simple), host, off, nbytes);
            } else {
                ggml_backend_tensor_get(simple, host, off, nbytes);
            }
        }
    };
    const auto copy2d = [&](size_t j, const ggml_tensor * simple, void * host, size_t off, size_t nbytes, size_t n_copies,
            size_t stride_tensor, size_t stride_data) {
        if (nbytes == 0 || n_copies == 0) {
            return;
        }
        if constexpr (async) {
            if constexpr (is_set) {
                ggml_backend_tensor_set_2d_async(simple_backends[j], const_cast<ggml_tensor *>(simple), host, off, nbytes, n_copies,
                        stride_tensor, stride_data);
            } else {
                ggml_backend_tensor_get_2d_async(simple_backends[j], simple, host, off, nbytes, n_copies, stride_tensor, stride_data);
            }
        } else {
            if constexpr (is_set) {
                ggml_backend_tensor_set_2d(const_cast<ggml_tensor *>(simple), host, off, nbytes, n_copies, stride_tensor, stride_data);
            } else {
                ggml_backend_tensor_get_2d(simple, host, off, nbytes, n_copies, stride_tensor, stride_data);
            }
        }
    };

    if (ggml_tensor full; ggml_meta_shard_full_view(tensor, split_state, 0, full)) {
        const size_t n_views = is_set ? n_bufs : 1;
        for (size_t j = 0; j < n_views; j++) {
            GGML_ASSERT(ggml_meta_shard_full_view(tensor, split_state, j, full));
            copy1d(j, &full, data, offset, size);
        }
        return;
    }
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        copy2d(j, simple_tensor, (char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data*row_count == size);
            return;
        }
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    copy2d(j, simple_tensor, (char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            if (size == 0) {
                return;
            }
            if (!is_set && size < chunk_size_full && offset / chunk_size_full == (offset + size - 1) / chunk_size_full) {
                // A read inside ONE chunk: walk the sub-chunks the simple tensors contribute to it. A KV
                // resize fences its device copies with a one-byte read of the new tensor (llama_kv_cache::
                // n_ctx_resize); demanding whole chunks there aborted every tensor-mode server start.
                const int64_t i = offset / chunk_size_full;
                size_t in_chunk = offset - (size_t) i * chunk_size_full;
                size_t done = 0;
                for (size_t j = 0; j < n_bufs && done < size; j++) {
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                    if (chunk_size_j == 0) {
                        continue;
                    }
                    if (in_chunk >= chunk_size_j) {
                        in_chunk -= chunk_size_j;
                        continue;
                    }
                    const size_t n = std::min(size - done, chunk_size_j - in_chunk);
                    copy1d(j, simple_tensor, (char *) data + done, (size_t) i * chunk_size_j + in_chunk, n);
                    done += n;
                    in_chunk = 0;
                }
                GGML_ASSERT(done == size);
                return;
            }
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                copy2d(j, simple_tensor, (char *) data + offset_j, simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            const size_t n_views = is_set ? n_bufs : 1;
            for (size_t j = 0; j < n_views; j++) {
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                copy1d(j, simple_tensor, data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    copy1d(j, simple_tensor, data, offset, size);
                    if (!is_set) {
                        break;
                    }
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            if (!is_set) {
                GGML_LOG_ERROR("%s: a partial tensor is read to the host: '%s' (%s)\n", __func__, tensor->name, ggml_op_desc(tensor));
            }
            GGML_ASSERT(is_set);
            GGML_ASSERT(tensor->type == GGML_TYPE_F32);
            GGML_ASSERT(offset % sizeof(float) == 0);
            GGML_ASSERT(size   % sizeof(float) == 0);
            const size_t n_values = size / sizeof(float);
            size_t n_contributors = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                n_contributors += split_state.ne[j] != 0;
            }
            const bool has_contributor_mask = n_contributors != 0;
            if (!has_contributor_mask) {
                n_contributors = n_bufs;
            }
            std::vector<float> tmp(n_values);
            for (size_t i = 0; i < n_values; i++) {
                tmp[i] = ((const float *) data)[i] / n_contributors;
            }
            std::vector<float> zero;
            if (has_contributor_mask) {
                zero.resize(n_values, 0.0f);
            }
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const float * partial = has_contributor_mask && split_state.ne[j] == 0 ? zero.data() : tmp.data();
                // the scaled temporary outlives an async copy, so this one waits here
                ggml_backend_tensor_set(simple_tensor, partial, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_meta_buffer_copy<true, false>(buffer, tensor, const_cast<void *>(data), offset, size, nullptr);
}

static void ggml_backend_meta_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_meta_buffer_copy<false, false>(buffer, tensor, data, offset, size, nullptr);
}

// A batch issues every copy async and waits once per device at the end, instead of once per tensor.
static void ggml_backend_meta_buffer_set_tensor_n(ggml_backend_buffer_t buffer, ggml_tensor * const * tensors, const void * const * data,
        const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    ggml_backend_t * backends = buf_ctx->copy_backends_get();
    void * pinned = buf_ctx->pin_span(data, sizes, n_tensors);
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_meta_buffer_copy<true, true>(buffer, tensors[i], const_cast<void *>(data[i]), offsets[i], sizes[i], backends);
    }
    for (ggml_backend_t b : buf_ctx->copy_backends) {
        ggml_backend_synchronize(b);
    }
    if (pinned != nullptr) {
        buf_ctx->unpin_host(pinned);
    }
}

static void ggml_backend_meta_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const ggml_tensor * const * tensors, void * const * data,
        const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    ggml_backend_t * backends = buf_ctx->copy_backends_get();
    void * pinned = buf_ctx->pin_span(data, sizes, n_tensors);
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_meta_buffer_copy<false, true>(buffer, tensors[i], data[i], offsets[i], sizes[i], backends);
    }
    for (ggml_backend_t b : buf_ctx->copy_backends) {
        ggml_backend_synchronize(b);
    }
    if (pinned != nullptr) {
        buf_ctx->unpin_host(pinned);
    }
}

static void ggml_backend_meta_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    const size_t n_buffers = ggml_backend_meta_buffer_n_bufs(buffer);
    for (size_t i = 0; i < n_buffers; i++) {
        ggml_backend_buffer_clear(ggml_backend_meta_buffer_simple_buffer(buffer, i), value);
    }
}

static void ggml_backend_meta_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        ggml_backend_buffer_reset(ggml_backend_meta_buffer_simple_buffer(buffer, i));
    }
}

// The simple tensors live in arenas that a reset does not touch, so only the simple buffers' own resets count.
bool ggml_backend_meta_buffer_reset_frees_state(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    const ggml_backend_meta_buffer_context * buf_ctx = (const ggml_backend_meta_buffer_context *) buffer->context;
    for (const auto & buf : buf_ctx->bufs) {
        if (buf && buf->iface.reset != nullptr) {
            return true;
        }
    }
    return false;
}

static const ggml_backend_buffer_i ggml_backend_meta_buffer_iface = {
    /* .free_buffer     = */ ggml_backend_meta_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_meta_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_meta_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_meta_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_meta_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_meta_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_meta_buffer_clear,
    /* .reset           = */ ggml_backend_meta_buffer_reset,
    /* .set_tensor_n    = */ ggml_backend_meta_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_meta_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ NULL,
};

bool ggml_backend_buffer_is_meta(ggml_backend_buffer_t buf) {
    return buf != nullptr && buf->iface.free_buffer == ggml_backend_meta_buffer_iface.free_buffer;
}

void ggml_backend_meta_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        if (buf_ctx->bufs[i]) {
            ggml_backend_buffer_set_usage(buf_ctx->bufs[i].get(), usage);
        }
    }
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    const ggml_init_params params = {
        /*.mem_size   =*/ 1024*1024*ggml_tensor_overhead(), // FIXME
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static;

    size_t max_size = 0;
    std::vector<ggml_backend_buffer_t> bufs;
    bufs.reserve(n_simple_bufts);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        bufs.push_back(ggml_backend_buft_alloc_buffer(ggml_backend_meta_buft_simple_buft(buft, i), size));
        GGML_ASSERT(bufs.back() != nullptr);
        max_size = std::max(max_size, ggml_backend_buffer_get_size(bufs.back()));
    }
    ggml_backend_meta_buffer_context * buf_ctx = new ggml_backend_meta_buffer_context(stc_static, params, bufs);

    return ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, buf_ctx, max_size);
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    constexpr size_t compute_headroom = 16; // Maximum number of views per statically allocated tensor that can be created between evals.
    constexpr size_t compute_headroom_min = 256; // A buffer with few tensors can still get many views, e.g. a KV cache shared by many layers.
    const ggml_init_params params_static = {
        /*.mem_size   =*/ n_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    const ggml_init_params params_compute = {
        /*.mem_size   =*/ std::max(compute_headroom * n_tensors, compute_headroom_min) * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static(params_static, n_simple_bufts);

    std::vector<ggml_backend_buffer_t> bufs(n_simple_bufts, nullptr);
    ggml_backend_meta_buffer_context * meta_buf_ctx = new ggml_backend_meta_buffer_context(stc_static, params_compute, bufs);

    ggml_backend_buffer_t meta_buf = ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, meta_buf_ctx, 0);
    for (int i = 0; i < n_tensors; i++) {
        ggml_tensor * t = tensors[i];
        t->buffer = meta_buf;
        std::vector<ggml_tensor *> simple_tensors;
        ggml_backend_meta_buffer_init_tensor_impl(meta_buf_ctx->stc_static, meta_buf_ctx->stc_static.ctxs, t, simple_tensors);
        meta_buf_ctx->stc_static.simple_tensors[t] = std::move(simple_tensors);
        t->data = (void *) 0x2000000000000000; // FIXME
    }
    for (size_t i = 0; i < n_simple_bufts; i++) {
        ggml_context * ctx = meta_buf_ctx->stc_static.ctxs[i].get();
        ggml_backend_buffer_type_t simple_buft = ggml_backend_meta_buft_simple_buft(buft, i);

        // If a ggml_context only has zero-sized tensors, ggml_backend_alloc_ctx_tensors_from_buft returns NULL.
        // For those edge cases, allocate a dummy buffer instead.
        bool any_nonzero_slice = false;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_nelements(t) != 0) {
                any_nonzero_slice = true;
                break;
            }
        }
        if (any_nonzero_slice) {
            meta_buf_ctx->bufs[i].reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, simple_buft));
        } else {
            meta_buf_ctx->bufs[i].reset(ggml_backend_buft_alloc_buffer(simple_buft, 0));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                t->buffer = meta_buf_ctx->bufs[i].get();
            }
        }
        GGML_ASSERT(meta_buf_ctx->bufs[i]);
        meta_buf->size = std::max(meta_buf->size, ggml_backend_buffer_get_size(meta_buf_ctx->bufs[i].get()));
    }
    return meta_buf;
}

//
// meta backend
//

static ggml_guid_t ggml_backend_meta_guid() {
    static ggml_guid guid = {0xf1, 0x0e, 0x34, 0xcf, 0x9c, 0x6f, 0x43, 0xcb, 0x96, 0x92, 0xbe, 0x8e, 0xbb, 0x71, 0x3f, 0xda};
    return &guid;
}

struct ggml_backend_meta_context {
    struct backend_config {
        ggml_backend_t backend;

        std::vector<ggml_tensor *>           nodes;
        std::vector<ggml_backend_buffer_ptr> bufs;

        backend_config(ggml_backend_t backend, const size_t n_reduce_steps) : backend(backend) {
            bufs.resize(n_reduce_steps);
        }
    };
    // The subgraphs of one graph, keyed by its uid. Their uids stay stable while cached, so an RPC backend
    // recomputes its stored copy instead of receiving the graph again.
    struct graph_entry {
        uint64_t            uid      = 0;
        uint64_t            last_use = 0;
        int                 n_nodes  = 0;
        const ggml_tensor * node0    = nullptr;
        const ggml_tensor * node1    = nullptr;
        ggml_context_ptr    ctx;
        std::vector<std::vector<ggml_cgraph *>> cgraphs; // [backend][subgraph]
        // the last subgraph ends on a partial sum: a meta split of a hybrid layout can end mid-layer
        bool                reduce_last = false;
        // shared, so an arena outlives its buffer while a stale entry still points into it
        std::vector<std::shared_ptr<ggml_backend_meta_compute_arena>> arenas;
    };
    std::string                 name;
    std::vector<backend_config> backend_configs;
    ggml_context_ptr            ctx;
    std::vector<ggml_cgraph *>  cgraphs_aux;
    std::vector<ggml_tensor *>  nodes_aux;
    size_t                      n_reduce_steps;
    size_t                      max_tmp_size  = 0;
    size_t                      max_subgraphs = 0;

    std::vector<std::unique_ptr<graph_entry>> graphs;
    graph_entry *               cur        = nullptr;
    std::unique_ptr<graph_entry> scratch; // a graph with uid 0
    size_t                      graphs_max = 8;
    uint64_t                    use_clock  = 0;
    bool                        last_hit   = false;
    int64_t                     n_hits     = 0;
    int64_t                     n_misses   = 0;
    int64_t                     n_evicted  = 0;

    void *                               comm_ctx       = nullptr;
    ggml_backend_comm_allreduce_tensor_t comm_allreduce = nullptr;

    ggml_backend_meta_context(ggml_backend_dev_t meta_dev, const char * params) {
        const size_t n_devs = ggml_backend_meta_dev_n_devs(meta_dev);
        n_reduce_steps = std::ceil(std::log2(n_devs));
        name = "Meta(";
        std::vector<ggml_backend_t> simple_backends;
        backend_configs.reserve(n_devs);
        simple_backends.reserve(n_devs);
        for (size_t i = 0; i < n_devs; i++) {
            ggml_backend_dev_t simple_dev = ggml_backend_meta_dev_simple_dev(meta_dev, i);
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_dev_name(simple_dev);
            simple_backends.push_back(ggml_backend_dev_init(simple_dev, params));
            backend_configs.emplace_back(simple_backends.back(), n_reduce_steps);
        }
        name += ")";

        // GGML_META_GRAPH_CACHE: graphs whose subgraphs are kept, LRU
        const char * GGML_META_GRAPH_CACHE = getenv("GGML_META_GRAPH_CACHE");
        if (GGML_META_GRAPH_CACHE != nullptr) {
            graphs_max = std::max(1, atoi(GGML_META_GRAPH_CACHE));
        }

        if (n_devs > 1) {
            ggml_backend_comm_init_t comm_init = (ggml_backend_comm_init_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_init");
            if (comm_init != nullptr) {
                comm_ctx = comm_init(simple_backends.data(), simple_backends.size());
            }
        }
        if (comm_ctx != nullptr) {
            comm_allreduce = (ggml_backend_comm_allreduce_tensor_t)
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(
                    ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_allreduce_tensor");
            GGML_ASSERT(comm_allreduce != nullptr);
        }
    }

    ~ggml_backend_meta_context() {
        if (comm_ctx != nullptr) {
            ggml_backend_comm_free_t comm_free = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_configs[0].backend)), "ggml_backend_comm_free");
            GGML_ASSERT(comm_free != nullptr);
            comm_free(comm_ctx);
        }
        for (auto & bc : backend_configs) {
            ggml_backend_free(bc.backend);
        }
    }
};

static const char * ggml_backend_meta_get_name(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    return backend_ctx->name.c_str();
}

static void ggml_backend_meta_free(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    delete backend_ctx;
    delete backend;
}

// The segmented layouts (several segments, or a segment repeated nr times) of the sync buffer get/set, issued as
// 2D copies on each simple backend's stream. Same walk and offsets as ggml_backend_meta_buffer_{get,set}_tensor.
template <bool is_set>
static void ggml_backend_meta_tensor_segments_async(ggml_backend_t backend, const ggml_tensor * tensor,
        const ggml_backend_meta_split_state & split_state, char * data, size_t offset, size_t size) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 || split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);
    GGML_ASSERT(split_state.nr[0] != 0);
    GGML_ASSERT(tensor->ne[3] == 1);
    if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
        GGML_ASSERT(tensor->ne[2] == 1);
    }

    const int    row_dim    = split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 ? 1 : 2;
    const size_t row_stride = tensor->nb[row_dim];
    GGML_ASSERT(offset % row_stride == 0);
    GGML_ASSERT(size   % row_stride == 0);
    const int64_t row_start = offset / row_stride;
    const int64_t row_count = size   / row_stride;
    GGML_ASSERT(row_start + row_count <= tensor->ne[row_dim]);

    const int64_t blck_size = split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_blck_size(tensor->type) : 1;
    const size_t  elem_size = split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 ? tensor->nb[0] : tensor->nb[1];

    size_t offset_data = 0;
    std::vector<size_t> simple_offsets(n_backends, 0);
    for (size_t s = 0; s < split_state.n_segments; s++) {
        for (size_t r = 0; r < split_state.nr[s]; r++) {
            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                ggml_tensor *  simple_tensor  = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                GGML_ASSERT(split_state.ne[s*n_backends + j] % blck_size == 0);
                const size_t nbytes = split_state.ne[s*n_backends + j]/blck_size * elem_size;
                const size_t simple_offset = simple_offsets[j] + row_start * simple_tensor->nb[row_dim];
                if (nbytes != 0) {
                    if constexpr (is_set) {
                        ggml_backend_tensor_set_2d_async(simple_backend, simple_tensor, data + offset_data, simple_offset,
                            nbytes, row_count, simple_tensor->nb[row_dim], tensor->nb[row_dim]);
                    } else {
                        ggml_backend_tensor_get_2d_async(simple_backend, simple_tensor, data + offset_data, simple_offset,
                            nbytes, row_count, simple_tensor->nb[row_dim], tensor->nb[row_dim]);
                    }
                }
                offset_data       += nbytes;
                simple_offsets[j] += nbytes;
            }
        }
    }
    GGML_ASSERT(offset_data*row_count == size);
}

static void ggml_backend_meta_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(ggml_is_contiguous(tensor));

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    if (ggml_tensor full; ggml_meta_shard_full_view(tensor, split_state, 0, full)) {
        for (size_t j = 0; j < n_backends; j++) {
            GGML_ASSERT(ggml_meta_shard_full_view(tensor, split_state, j, full));
            ggml_backend_tensor_set_async(ggml_backend_meta_simple_backend(backend, j), &full, data, offset, size);
        }
        return;
    }
    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        ggml_backend_meta_tensor_segments_async<true>(backend, tensor, split_state, (char *) const_cast<void *>(data), offset, size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                ggml_backend_tensor_set_2d_async(simple_backend, simple_tensor, (const char *) data + offset_j, i_start*chunk_size_j, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_tensor_set_async(
                    ggml_backend_meta_simple_backend(backend, j), ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_backends; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_backend_tensor_set_async(
                        ggml_backend_meta_simple_backend(backend, j), ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            // the sync path uploads a scaled temporary that an async copy would outlive
            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, j));
            }
            ggml_backend_meta_buffer_set_tensor(tensor->buffer, tensor, data, offset, size);
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(ggml_is_contiguous(tensor));

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    if (ggml_tensor full; ggml_meta_shard_full_view(tensor, split_state, 0, full)) {
        ggml_backend_tensor_get_async(ggml_backend_meta_simple_backend(backend, 0), &full, data, offset, size);
        return;
    }
    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        ggml_backend_meta_tensor_segments_async<false>(backend, tensor, split_state, (char *) data, offset, size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                ggml_backend_tensor_get_2d_async(simple_backend, simple_tensor, (char *) data + offset_j, i_start*chunk_size_j, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, 0);
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, 0);
            ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_backends; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
                    break;
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_synchronize(ggml_backend_t backend) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    for (size_t i = 0; i < n_backends; i++) {
        ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, i));
    }
}

// GGML_META_STATS=1: every 2000 all-reduces, how many went through the backend communicator and why the rest fell back
static bool ggml_backend_meta_stats_on() {
    static const bool on = getenv("GGML_META_STATS") != nullptr;
    return on;
}

static const ggml_tensor * nodes_last(const ggml_backend_meta_context * backend_ctx, size_t i) {
    const ggml_cgraph * g = backend_ctx->cur->cgraphs[0][i];
    return g->nodes[g->n_nodes - 1];
}

static void ggml_backend_meta_stats_count(bool comm_ok, const ggml_tensor * t) {
    static std::map<std::string, int64_t> fallback;
    static int64_t n_comm = 0, n_all = 0;
    n_all++;
    if (comm_ok) {
        n_comm++;
    } else {
        char key[160];
        snprintf(key, sizeof(key), "%s %s ne0=%lld flags=%d contig=%d", t->name, ggml_type_name(t->type), (long long) t->ne[0],
                 (int) t->flags, (int) ggml_is_contiguous(t));
        fallback[key]++;
    }
    if (n_all % 2000 == 0) {
        GGML_LOG_WARN("meta stats: %lld all-reduces, %lld via communicator\n", (long long) n_all, (long long) n_comm);
        for (const auto & kv : fallback) {
            GGML_LOG_WARN("  fallback %lld x %s\n", (long long) kv.second, kv.first.c_str());
        }
    }
}

static int64_t ggml_backend_meta_rebuild_us = 0;

static enum ggml_status ggml_backend_meta_graph_compute_impl(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(cgraph->grads == nullptr);
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;

    // A cached entry with the graph's uid skips rebuilding the subgraphs per simple backend; uid 0 is never cached.
    using graph_entry = ggml_backend_meta_context::graph_entry;
    graph_entry * entry = nullptr;
    graph_entry * stale = nullptr;
    if (cgraph->uid != 0) {
        for (auto & g : backend_ctx->graphs) {
            if (g->uid != cgraph->uid) {
                continue;
            }
            if (g->n_nodes == cgraph->n_nodes && g->node0 == cgraph->nodes[0] && g->node1 == cgraph->nodes[cgraph->n_nodes - 1]) {
                entry = g.get();
            } else {
                stale = g.get();
            }
            break;
        }
    }
    const bool needs_rebuild = entry == nullptr;
    backend_ctx->last_hit = !needs_rebuild;

    const int64_t t_rebuild0 = ggml_time_us();
    if (needs_rebuild) {
        backend_ctx->n_misses++;
        if (cgraph->uid == 0) {
            backend_ctx->scratch = std::make_unique<graph_entry>();
            entry = backend_ctx->scratch.get();
        } else if (stale != nullptr) {
            entry = stale;
        } else if (backend_ctx->graphs.size() < backend_ctx->graphs_max) {
            backend_ctx->graphs.push_back(std::make_unique<graph_entry>());
            entry = backend_ctx->graphs.back().get();
        } else {
            auto lru = std::min_element(backend_ctx->graphs.begin(), backend_ctx->graphs.end(),
                [](const std::unique_ptr<graph_entry> & x, const std::unique_ptr<graph_entry> & y) { return x->last_use < y->last_use; });
            lru->reset(new graph_entry());
            entry = lru->get();
            backend_ctx->n_evicted++;
        }
        entry->uid     = cgraph->uid;
        entry->n_nodes = cgraph->n_nodes;
        entry->node0   = cgraph->nodes[0];
        entry->node1   = cgraph->nodes[cgraph->n_nodes - 1];
        entry->arenas.clear();

        // GGML_META_TIME=2: the parts of a rebuild, to see what a new graph width costs under tensor split
        static const int meta_time2 = getenv("GGML_META_TIME") != nullptr ? atoi(getenv("GGML_META_TIME")) : 0;
        int64_t mt_us[6] = {};
        int64_t mt_t = meta_time2 >= 2 ? ggml_time_us() : 0;

        // map again the tensors whose arena was reset, in graph order so that sources come first
        for (int i = 0; i < cgraph->n_leafs; i++) {
            ggml_backend_meta_buffer_ensure_tensor(cgraph->leafs[i]);
        }
        for (int i = 0; i < cgraph->n_nodes; i++) {
            ggml_backend_meta_buffer_ensure_tensor(cgraph->nodes[i]);
        }
        if (meta_time2 >= 2) {
            mt_us[0] = ggml_time_us() - mt_t;
            mt_t = ggml_time_us();
        }

        // the entry shares every arena that its simple tensors and their sources live in
        std::vector<std::pair<ggml_backend_meta_buffer_context *, ggml_backend_meta_compute_arena *>> used_arenas;
        auto use_arena = [&](const ggml_tensor * t) {
            if (t == nullptr || !ggml_backend_buffer_is_meta(t->buffer)) {
                return;
            }
            ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) t->buffer->context;
            ggml_backend_meta_compute_arena * a = buf_ctx->arena_of(t);
            if (a == nullptr) {
                return;
            }
            for (const auto & ua : used_arenas) {
                if (ua.second == a) {
                    return;
                }
            }
            used_arenas.emplace_back(buf_ctx, a);
        };
        for (int i = 0; i < cgraph->n_leafs; i++) {
            use_arena(cgraph->leafs[i]);
        }
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * node = cgraph->nodes[i];
            use_arena(node);
            use_arena(node->view_src);
            for (int k = 0; k < GGML_MAX_SRC; k++) {
                use_arena(node->src[k]);
            }
        }
        for (const auto & ua : used_arenas) {
            entry->arenas.push_back(ua.first->share(ua.second));
            GGML_ASSERT(entry->arenas.back());
        }
        // the next allocation in these buffers gets its own arena
        for (int i = 0; i < cgraph->n_leafs; i++) {
            if (ggml_backend_buffer_is_meta(cgraph->leafs[i]->buffer)) {
                ((ggml_backend_meta_buffer_context *) cgraph->leafs[i]->buffer->context)->arena_switch = true;
            }
        }
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * node = cgraph->nodes[i];
            if (ggml_backend_buffer_is_meta(node->buffer)) {
                ((ggml_backend_meta_buffer_context *) node->buffer->context)->arena_switch = true;
            }
            // The sources also need to be considered: the scheduler can allocate views of them that are not nodes of this graph,
            //     e.g. the alloc_dep nodes for the weights, which would otherwise stay in one arena forever.
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                const ggml_tensor * src = node->src[j];
                if (src != nullptr && ggml_backend_buffer_is_meta(src->buffer)) {
                    ((ggml_backend_meta_buffer_context *) src->buffer->context)->arena_switch = true;
                }
            }
        }
        for (size_t j = 0; j < n_backends; j++) {
            backend_ctx->backend_configs[j].nodes.resize(cgraph->n_nodes);
        }
        if (meta_time2 >= 2) {
            mt_us[1] = ggml_time_us() - mt_t;
            mt_t = ggml_time_us();
        }
        size_t n_subgraphs  = 0;
        size_t max_tmp_size = 0;
        std::vector<int> offsets; // first node of each subgraph

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (!ggml_backend_buffer_is_meta(node->buffer)) {
                    // [TAG_META_HOST_VIEWS]
                    GGML_ASSERT(ggml_backend_meta_is_host_view(node));

                    // keep the node as is, mapping it to a simple tensor is not possible
                    bcj.nodes[i] = node;
                    continue;
                }
                bcj.nodes[i] = ggml_backend_meta_buffer_simple_tensor(node, j);
                GGML_ASSERT(bcj.nodes[i]);
            }
        }

        {
            // For MoE models it may make sense to delay the AllReduce in order to reduce I/O:
            auto get_i_delayed_branch = [&](const int i) -> int {
                int id = i; // i_delayed
                int idr = i; // i_delayed return, last safe return value

                ggml_tensor * node = cgraph->nodes[id];
                int32_t n_used = ggml_node_get_use_count(cgraph, id);

                // Skip MIRRORED nodes that don't consume node
                auto skip_unrelated = [&]() {
                    while (id + 1 < cgraph->n_nodes) {
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            break;
                        }
                        bool safe = true;
                        for (int s = 0; s < GGML_MAX_SRC; s++) {
                            if (next->src[s] == nullptr) {
                                continue;
                            }
                            if (next->src[s] == node) {
                                safe = false;
                                break;
                            }
                            if (ggml_backend_meta_get_split_state(next->src[s], false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                                safe = false;
                                break;
                            }
                        }
                        if (!safe) {
                            break;
                        }
                        id++;
                    }
                };

                // Chain of MULs with MIRRORED src[1], returns false at the end of the graph
                auto absorb_muls = [&]() -> bool {
                    while (true) {
                        skip_unrelated();
                        if (id + 1 >= cgraph->n_nodes) {
                            return false;
                        }
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (next->op == GGML_OP_MUL && next->src[0] == node &&
                                ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            node = next;
                            id++;
                            idr = id;
                            n_used = ggml_node_get_use_count(cgraph, id);
                        } else {
                            return true;
                        }
                    }
                };

                // MULs before the PARTIAL bias (e.g. a per-expert weight scale): sum_j(s*p_j + b/n) == s*sum_j(p_j) + b
                if (!absorb_muls()) {
                    return idr;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op == GGML_OP_ADD_ID && next->src[0] == node &&
                            ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL &&
                            ggml_backend_meta_get_split_state(next->src[2], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        node = next;
                        id++;
                        idr = id;
                        n_used = ggml_node_get_use_count(cgraph, id);
                    }
                }
                if (!absorb_muls()) {
                    return idr;
                }

                if (n_used != node->ne[1] || id + 2*n_used-1 >= cgraph->n_nodes) {
                    return idr;
                }
                for (int32_t k = 0; k < n_used; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_VIEW || next->view_src != node || next->view_offs != k*node->nb[1] ||
                            next->ne[0] != node->ne[0] || next->ne[1] != node->ne[2] || next->nb[1] != node->nb[2] ||
                            ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id - (n_used-1)] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                for (int32_t k = 0; k < n_used - 2; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                idr = id;
                return idr;
            };

            // AllReduce(a) + AllReduce(b) == AllReduce(a + b) for independent partial branches.
            auto get_i_delayed = [&](const int i) -> int {
                const int i_delayed = get_i_delayed_branch(i);
                ggml_tensor * node = cgraph->nodes[i_delayed];

                if (ggml_node_get_use_count(cgraph, i_delayed) != 1) {
                    return i_delayed;
                }

                for (int id = i_delayed + 1; id < cgraph->n_nodes; id++) {
                    ggml_tensor * next = cgraph->nodes[id];
                    if (next->view_src == node) {
                        return i_delayed;
                    }
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        if (next->src[s] == node) {
                            return i_delayed;
                        }
                    }

                    if (next->view_src != nullptr && next->view_src->op == GGML_OP_NONE && ggml_backend_buffer_is_host(next->view_src->buffer)) {
                        continue;
                    }
                    if (ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                        continue;
                    }

                    const int i_other = id;
                    const int i_other_delayed = get_i_delayed_branch(i_other);
                    ggml_tensor * other = cgraph->nodes[i_other_delayed];
                    if (ggml_node_get_use_count(cgraph, i_other_delayed) != 1 || i_other_delayed + 1 >= cgraph->n_nodes) {
                        return i_delayed;
                    }

                    ggml_tensor * sum = cgraph->nodes[i_other_delayed + 1];
                    if (sum->op != GGML_OP_ADD ||
                            !ggml_are_same_shape(node, other) || node->type != other->type || sum->type != node->type ||
                            !((sum->src[0] == node && sum->src[1] == other) ||
                              (sum->src[0] == other && sum->src[1] == node)) ||
                            ggml_backend_meta_get_split_state(sum, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        return i_delayed;
                    }

                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        const bool compute       = bcj.nodes[i]->flags       & GGML_TENSOR_FLAG_COMPUTE;
                        const bool compute_other = bcj.nodes[i_other]->flags & GGML_TENSOR_FLAG_COMPUTE;
                        if (compute != compute_other) {
                            return i_delayed;
                        }
                    }
                    return i_other_delayed + 1;
                }
                return i_delayed;
            };

            // The fused all-reduce write exchanges inside its own kernel, so the collective the walk would place at
            // its src[0] is the op's: no subgraph ends there, and the op is told to exchange. The all-reduce target of
            // a partial is the node the walk would reduce (the partial itself, or the ADD a delayed branch ends at).
            std::map<const ggml_tensor *, int> node_index;
            std::map<const ggml_tensor *, int> fused_uses;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                const ggml_tensor * node = cgraph->nodes[i];
                node_index[node] = i;
                if (node->op == GGML_OP_DSV4_HC_POST_AR && node->src[0] != nullptr) {
                    fused_uses[node->src[0]]++;
                }
            }
            std::map<int, int> ar_target; // partial node -> the node whose tensors the collective would reduce
            for (int i = 0; i < cgraph->n_nodes; i++) {
                if (ggml_backend_meta_get_split_state(cgraph->nodes[i], /*assume_sync =*/ false).axis != GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                    continue;
                }
                ar_target[i] = get_i_delayed(i);
            }
            std::set<int> fused_targets; // targets whose only use is a fused op: the op exchanges, the walk does not cut
            for (const auto & [i, t] : ar_target) {
                const auto it = fused_uses.find(cgraph->nodes[t]);
                if (it != fused_uses.end() && it->second == ggml_node_get_use_count(cgraph, t)) {
                    fused_targets.insert(t);
                }
            }
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (node->op != GGML_OP_DSV4_HC_POST_AR || node->src[0] == nullptr) {
                    continue;
                }
                const auto it = node_index.find(node->src[0]);
                const int exchange = it != node_index.end() && fused_targets.count(it->second) != 0 ? 1 : 0;
                // i32[2]: the kernel exchanges when set, writes the already reduced value when clear. Both the meta
                // node and the per-backend tensors already made for it carry the flag.
                ggml_set_op_params_i32(node, 2, exchange);
                for (size_t j = 0; j < n_backends; j++) {
                    ggml_tensor * simple = backend_ctx->backend_configs[j].nodes[i];
                    if (simple != nullptr && simple != node) {
                        ggml_set_op_params_i32(simple, 2, exchange);
                    }
                }
                // GGML_META_DEBUG_HC_AR=1: which fused writes exchange and what the walk would have reduced
                static const bool hc_ar_debug = getenv("GGML_META_DEBUG_HC_AR") != nullptr && atoi(getenv("GGML_META_DEBUG_HC_AR")) != 0;
                if (hc_ar_debug) {
                    GGML_LOG_WARN("%s: hc-ar '%s' src[0] '%s' (%s) axis %d uses %d exchange %d\n", __func__, node->name,
                            node->src[0]->name, ggml_op_desc(node->src[0]),
                            (int) ggml_backend_meta_get_split_state(node->src[0], /*assume_sync =*/ false).axis,
                            ggml_node_get_use_count(cgraph, it != node_index.end() ? it->second : 0), exchange);
                }
            }
            {
                static const bool hc_ar_debug = getenv("GGML_META_DEBUG_HC_AR") != nullptr && atoi(getenv("GGML_META_DEBUG_HC_AR")) != 0;
                if (hc_ar_debug) {
                    for (const auto & [i, t] : ar_target) {
                        GGML_LOG_WARN("%s: partial %d '%s' (%s) -> reduce target %d '%s'%s\n", __func__, i,
                                cgraph->nodes[i]->name, ggml_op_desc(cgraph->nodes[i]), t, cgraph->nodes[t]->name,
                                fused_targets.count(t) ? " (fused)" : "");
                    }
                }
            }

            int i_start = 0;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (node->view_src != nullptr && node->view_src->op == GGML_OP_NONE && ggml_backend_buffer_is_host(node->view_src->buffer)) {
                    continue;
                }
                const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(node, /*assume_sync =*/ false);
                if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                    const auto t = ar_target.find(i);
                    if (t != ar_target.end() && fused_targets.count(t->second) != 0) {
                        continue;
                    }
                    max_tmp_size = std::max(max_tmp_size, ggml_nbytes(node));
                }
                const bool new_subgraph = i + 1 == cgraph->n_nodes || split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL;
                if (!new_subgraph) {
                    continue;
                }
                entry->reduce_last = split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL;

                const int i_delayed = get_i_delayed(i);

                // If we can delay the AllReduce we need to consider the interaction with zero-sized tensor slices.
                // A backend with such a slice would normally have valid data after participating in the AllReduce with a node that has
                //     its compute flag disabled and thus gets its data zeroed out.
                // If the AllReduce is delayed then the dependent nodes until that point also need to have their compute flag disabled,
                //     while unrelated nodes skipped over by get_i_delayed must keep their compute flag intact.
                if (i_delayed > i) {
                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        if ((bcj.nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                            std::set<const ggml_tensor *> disabled;
                            disabled.insert(bcj.nodes[i]);
                            for (int ii = i + 1; ii <= i_delayed; ii++) {
                                ggml_tensor * node_ii = bcj.nodes[ii];
                                if ((node_ii->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                                    disabled.insert(node_ii);
                                    continue;
                                }
                                bool depends = node_ii->view_src != nullptr && disabled.count(node_ii->view_src);
                                for (int s = 0; !depends && s < GGML_MAX_SRC; s++) {
                                    if (node_ii->src[s] != nullptr && disabled.count(node_ii->src[s])) {
                                        depends = true;
                                    }
                                }
                                if (depends) {
                                    node_ii->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                                    disabled.insert(node_ii);
                                }
                            }
                        }
                    }
                }

                i = i_delayed;

                offsets.push_back(i_start);
                n_subgraphs++;
                i_start = i + 1;
            }
            GGML_ASSERT(i_start == cgraph->n_nodes);
        }

        offsets.push_back(cgraph->n_nodes);
        if (meta_time2 >= 2) {
            mt_us[2] = ggml_time_us() - mt_t;
            mt_t = ggml_time_us();
        }

        if (max_tmp_size > backend_ctx->max_tmp_size) {
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < backend_ctx->n_reduce_steps; i++) {
                    bcj.bufs[i].reset(ggml_backend_alloc_buffer(bcj.backend, max_tmp_size));
                }
            }
            backend_ctx->max_tmp_size = max_tmp_size;
        }

        if (n_subgraphs > backend_ctx->max_subgraphs) {
            backend_ctx->max_subgraphs = n_subgraphs;
            const size_t n_nodes_per_device = 3 * backend_ctx->n_reduce_steps; // tmp + ADD (+zeroing) graph per step and device
            const size_t n_cgraphs_per_device = 2 * backend_ctx->n_reduce_steps; // ADD ( + zeroing) graph per step and device
            const size_t mem_per_device_graphs_aux = n_cgraphs_per_device*backend_ctx->max_subgraphs*ggml_graph_overhead_custom(1, cgraph->grads);
            const size_t mem_per_device_nodes_aux = n_nodes_per_device*backend_ctx->max_subgraphs*ggml_tensor_overhead();
            const ggml_init_params params = {
                /*.mem_size   =*/ n_backends * (mem_per_device_graphs_aux + mem_per_device_nodes_aux),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            backend_ctx->ctx.reset(ggml_init(params));
            backend_ctx->cgraphs_aux.resize(n_backends*n_cgraphs_per_device*backend_ctx->max_subgraphs);
            for (size_t k = 0; k < backend_ctx->cgraphs_aux.size(); k++) {
                backend_ctx->cgraphs_aux[k] = ggml_new_graph_custom(backend_ctx->ctx.get(), 1, cgraph->grads);
            }
            backend_ctx->nodes_aux.resize(n_backends*n_nodes_per_device*backend_ctx->max_subgraphs);
            for (size_t k = 0; k < backend_ctx->nodes_aux.size(); k++) {
                backend_ctx->nodes_aux[k] = ggml_new_tensor_1d(backend_ctx->ctx.get(), GGML_TYPE_F32, 1);
            }
        }

        // each subgraph sized to its own nodes, so several cached graphs cost about one full graph each
        size_t mem_graphs = 0;
        for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
            mem_graphs += ggml_graph_overhead_custom(std::max(1, offsets[i_graph + 1] - offsets[i_graph]), /*grads =*/ false);
        }
        const ggml_init_params params = {
            /*.mem_size   =*/ n_backends * mem_graphs,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        entry->ctx.reset(ggml_init(params));
        entry->cgraphs.assign(n_backends, std::vector<ggml_cgraph *>(n_subgraphs, nullptr));
        if (meta_time2 >= 2) {
            mt_us[3] = ggml_time_us() - mt_t;
            mt_t = ggml_time_us();
        }

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                const size_t i_node_start = offsets[i_graph];
                const size_t i_node_stop  = offsets[i_graph + 1];
                ggml_cgraph * cgraph_ij = ggml_new_graph_custom(entry->ctx.get(), std::max<size_t>(1, i_node_stop - i_node_start), /*grads =*/ false);
                entry->cgraphs[j][i_graph] = cgraph_ij;
                cgraph_ij->n_nodes = i_node_stop - i_node_start;
                for (size_t i_node = i_node_start; i_node < i_node_stop; i_node++) {
                    ggml_tensor * node_ij = bcj.nodes[i_node];
                    cgraph_ij->nodes[i_node - i_node_start] = node_ij;
                    const size_t hash_pos_orig = ggml_hash_find(&cgraph->visited_hash_set, cgraph->nodes[i_node]);
                    const size_t hash_pos_ij = ggml_hash_insert(&cgraph_ij->visited_hash_set, node_ij);
                    cgraph_ij->use_counts[hash_pos_ij] = cgraph->use_counts[hash_pos_orig];
                }
                cgraph_ij->uid = ggml_graph_next_uid();
            }
        }
        if (meta_time2 >= 2) {
            mt_us[4] = ggml_time_us() - mt_t;
            static int64_t mt_n = 0, mt_sum[5] = {}, mt_nodes = 0;
            mt_n++;
            mt_nodes += cgraph->n_nodes;
            for (int i = 0; i < 5; i++) {
                mt_sum[i] += mt_us[i];
            }
            if (mt_n % 32 == 0) {
                GGML_LOG_WARN("meta-rebuild: %lld rebuilds (avg %lld nodes) | ms per rebuild: map %.2f arena %.2f nodes %.2f scan %.2f cgraph %.2f\n",
                        (long long) mt_n, (long long) (mt_nodes / mt_n), mt_sum[0] / (32.0 * 1e3), mt_sum[1] / (32.0 * 1e3),
                        mt_sum[2] / (32.0 * 1e3), mt_sum[3] / (32.0 * 1e3), mt_sum[4] / (32.0 * 1e3));
                for (int i = 0; i < 5; i++) {
                    mt_sum[i] = 0;
                }
                mt_nodes = 0;
            }
        }
    } else {
        backend_ctx->n_hits++;
    }
    entry->last_use  = ++backend_ctx->use_clock;
    backend_ctx->cur = entry;

    ggml_backend_meta_rebuild_us += ggml_time_us() - t_rebuild0;

    auto last_node = [&](size_t j, size_t i) -> ggml_tensor * {
        const ggml_cgraph * g = entry->cgraphs[j][i];
        return g->nodes[g->n_nodes - 1];
    };

    size_t iga = 0; // i graph aux
    size_t ina = 0; // i node aux

    auto get_node_aux = [&](ggml_tensor * t) -> ggml_tensor * {
        ggml_tensor * ret = backend_ctx->nodes_aux[ina++];
        memset(ret, 0, sizeof(ggml_tensor));
        ret->op   = GGML_OP_NONE;
        ret->type = t->type;
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ret->ne[k] = t->ne[k];
            ret->nb[k] = t->nb[k];
        }
        return ret;
    };
    auto set_tmp_data = [&](ggml_tensor * tensor, const size_t j, const size_t i_buf) {
        auto & bcj = backend_ctx->backend_configs[j];
        ggml_backend_buffer_ptr & buf_ptr = bcj.bufs[i_buf];
        if (!buf_ptr || ggml_backend_buffer_get_size(buf_ptr.get()) < backend_ctx->max_tmp_size) {
            buf_ptr.reset(ggml_backend_alloc_buffer(bcj.backend, backend_ctx->max_tmp_size));
        }
        tensor->buffer = buf_ptr.get();
        tensor->data   = ggml_backend_buffer_get_base(buf_ptr.get());
    };
    // FIXME usage_counts
    auto get_cgraph_aux = [&]() -> ggml_cgraph * {
        ggml_cgraph * ret = backend_ctx->cgraphs_aux[iga++];
        return ret;
    };

    // Preferentially use backend-specific allreduce_tensor_async (e.g. NCCL for CUDA), use a generic fallback if unavailable:
    auto allreduce_fallback = [&](size_t i) -> ggml_status {
        std::vector<ggml_cgraph *> step_cgraphs(n_backends, nullptr);

        // Zero out nodes that were disabled due to having a zero-sized slice:
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            ggml_tensor * node = last_node(j, i);
            if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                continue;
            }
            if (ggml_nelements(node) > 0) {
                ggml_tensor * node_zero = get_node_aux(node);
                node_zero->op = GGML_OP_FILL;
                node_zero->src[0] = node; // only used for the shape, the data is not read
                ggml_set_op_params_f32(node_zero, 0, 0.0f);
                node_zero->data = node->data;
                node_zero->buffer = node->buffer;
                node_zero->flags |= GGML_TENSOR_FLAG_COMPUTE;

                step_cgraphs[j] = get_cgraph_aux();
                step_cgraphs[j]->nodes[0] = node_zero;
                step_cgraphs[j]->n_nodes = 1;
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
        std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

        auto push_data = [&](const size_t j_src, const size_t j_dst, const size_t i_buf) {
            assert(step_cgraphs[j_dst] == nullptr);
            auto & bcj_src = backend_ctx->backend_configs[j_src];
            auto & bcj_dst = backend_ctx->backend_configs[j_dst];

            ggml_tensor * node_src = last_node(j_src, i);
            ggml_tensor * node_dst = last_node(j_dst, i);
            GGML_ASSERT(ggml_is_contiguous(node_src));
            GGML_ASSERT(ggml_is_contiguous(node_dst));

            ggml_tensor * node_tmp = get_node_aux(node_dst);
            set_tmp_data(node_tmp, j_dst, i_buf);

            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_tmp);

            ggml_tensor * node_red = get_node_aux(node_dst);
            node_red->view_src = node_dst->view_src == nullptr ? node_dst : node_dst->view_src;
            node_red->view_offs = node_dst->view_offs;
            node_red->op = GGML_OP_ADD;
            node_red->src[0] = node_dst;
            node_red->src[1] = node_tmp;
            node_red->flags |= GGML_TENSOR_FLAG_COMPUTE;
            ggml_backend_view_init(node_red);

            ggml_cgraph * cgraph_aux = get_cgraph_aux();
            cgraph_aux->nodes[0] = node_red;
            cgraph_aux->n_nodes = 1;
            step_cgraphs[j_dst] = cgraph_aux;
        };

        size_t offset_j = n_backends/2;
        while ((offset_j & (offset_j - 1)) != 0) {
            offset_j--;
        }
        const size_t offset_j_max = offset_j;
        size_t i_buf = 0;

        // If n_backends is not a power of 2, fold in the excess prior to butterfly reduction:
        for (size_t j_src = 2*offset_j_max; j_src < n_backends; j_src++) {
            const size_t j_dst = j_src - 2*offset_j_max;
            push_data(j_src, j_dst, i_buf);
            const ggml_status status = ggml_backend_graph_compute_async(backend_ctx->backend_configs[j_dst].backend, step_cgraphs[j_dst]);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            i_buf = 1;
        }

        // Butterfly reduction:
        for (; offset_j >= 1; offset_j /= 2) {
            std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                const size_t j_other = j ^ offset_j;
                if (j_other >= n_backends) {
                    continue;
                }
                push_data(j, j_other, i_buf);
            }

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                if (step_cgraphs[j] == nullptr) {
                    continue;
                }
                auto & bcj = backend_ctx->backend_configs[j];
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
            i_buf++;
        }
        assert(i_buf == backend_ctx->n_reduce_steps);

        // If n_backends is not a power of 2, copy back the reduced tensors to the excess:
        for (size_t j = 2*offset_j_max; j < n_backends; j++) {
            auto & bcj_src = backend_ctx->backend_configs[j - 2*offset_j_max];
            auto & bcj_dst = backend_ctx->backend_configs[j];

            ggml_tensor * node_src = last_node(j - 2*offset_j_max, i);
            ggml_tensor * node_dst = last_node(j, i);
            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_dst);
        }

        return GGML_STATUS_SUCCESS;
    };


    const size_t n_subgraphs = entry->cgraphs[0].size();
    // GGML_META_TIME=1: host time of a meta graph compute split into subgraph dispatch and the collectives,
    // printed every 64 computes. Tensor split pays both per subgraph (81 of them a pass on qwen4).
    static const int meta_time = getenv("GGML_META_TIME") != nullptr ? atoi(getenv("GGML_META_TIME")) : 0;
    static int64_t mt_n = 0, mt_compute = 0, mt_ar = 0;
    const int64_t mt_t0 = meta_time ? ggml_time_us() : 0;
    for (size_t i = 0; i < n_subgraphs; i++) {
        const int64_t mt_tc = meta_time ? ggml_time_us() : 0;
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, entry->cgraphs[j][i]);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
        }
        if (meta_time) {
            mt_compute += ggml_time_us() - mt_tc;
        }

        if (n_backends > 1 && (i < n_subgraphs - 1 || entry->reduce_last)) {
            const int64_t mt_ta = meta_time ? ggml_time_us() : 0;
            bool backend_allreduce_success = false;
            if (backend_ctx->comm_ctx) {
                std::vector<ggml_tensor *> nodes;
                nodes.reserve(n_backends);
                for (size_t j = 0; j < n_backends; j++) {
                    nodes.push_back(last_node(j, i));
                }
                backend_allreduce_success = backend_ctx->comm_allreduce(backend_ctx->comm_ctx, nodes.data());
            }
            if (meta_time) {
                mt_ar += ggml_time_us() - mt_ta;
            }

            if (ggml_backend_meta_stats_on()) {
                ggml_backend_meta_stats_count(backend_allreduce_success, nodes_last(backend_ctx, i));
            }
            if (!backend_allreduce_success) {
                const ggml_status status = allreduce_fallback(i);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
    }
    if (meta_time) {
        mt_n++;
        if (mt_n % 64 == 0) {
            GGML_LOG_WARN("meta-time: %lld computes, %zu subgraphs | host ms per compute: subgraph dispatch %.2f, collectives %.2f (%.1f us a collective)\n",
                    (long long) mt_n, n_subgraphs, mt_compute / (64.0 * 1e3), mt_ar / (64.0 * 1e3),
                    n_subgraphs > 1 ? mt_ar / (64.0 * (double) (n_subgraphs - 1)) : 0.0);
            mt_compute = 0;
            mt_ar = 0;
        }
        (void) mt_t0;
    }
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_backend_meta_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    if (!ggml_backend_meta_stats_on()) {
        return ggml_backend_meta_graph_compute_impl(backend, cgraph);
    }
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    const int64_t t0 = ggml_time_us();
    const ggml_status st = ggml_backend_meta_graph_compute_impl(backend, cgraph);
    const bool rebuild = !backend_ctx->last_hit;
    static int64_t n[2] = {0, 0}, us[2] = {0, 0}, nodes = 0, us_build = 0;
    us_build += rebuild ? ggml_backend_meta_rebuild_us : 0;
    ggml_backend_meta_rebuild_us = 0;
    n[rebuild]++;
    us[rebuild] += ggml_time_us() - t0;
    nodes += cgraph->n_nodes;
    if ((n[0] + n[1]) % 500 == 0) {
        GGML_LOG_WARN("meta stats: %lld graph computes (avg %lld nodes, %zu subgraphs), reuse %lld x %.0f us, rebuild %lld x %.0f us (of it subgraph build %.0f us)\n",
            (long long) (n[0] + n[1]), (long long) (nodes / (n[0] + n[1])), backend_ctx->cur ? backend_ctx->cur->cgraphs[0].size() : 0,
            (long long) n[0], n[0] ? (double) us[0] / n[0] : 0.0, (long long) n[1], n[1] ? (double) us[1] / n[1] : 0.0, n[1] ? (double) us_build / n[1] : 0.0);
        GGML_LOG_WARN("meta stats: graph cache %s: %zu/%zu graphs, %lld hits, %lld misses, %lld evicted\n", backend_ctx->name.c_str(),
            backend_ctx->graphs.size(), backend_ctx->graphs_max, (long long) backend_ctx->n_hits, (long long) backend_ctx->n_misses,
            (long long) backend_ctx->n_evicted);
    }
    return st;
}

static void ggml_backend_meta_graph_optimize(
        ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    // GGML_META_NO_GRAPH_OPTIMIZE=1: the meta graph is not optimized by the simple backends
    static const bool disabled = getenv("GGML_META_NO_GRAPH_OPTIMIZE") != nullptr;
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    if (n_backends == 0 || disabled) {
        return;
    }

    ggml_backend_t simple_0 = ggml_backend_meta_simple_backend(backend, 0);
    auto graph_optimize_0 = simple_0->iface.graph_optimize;
    if (graph_optimize_0 == nullptr) {
        return;
    }

    for (size_t j = 1; j < n_backends; j++) {
        if (ggml_backend_meta_simple_backend(backend, j)->iface.graph_optimize != graph_optimize_0) {
            return;
        }
    }

    graph_optimize_0(simple_0, cgraph, params);
}

static const ggml_backend_i ggml_backend_meta_i = {
    /* .get_name                = */ ggml_backend_meta_get_name,
    /* .free                    = */ ggml_backend_meta_free,
    /* .set_tensor_async        = */ ggml_backend_meta_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_meta_get_tensor_async,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ ggml_backend_meta_synchronize,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_meta_graph_compute,
    /* .event_record            = */ nullptr,
    /* .event_wait              = */ nullptr,
    /* .graph_optimize          = */ ggml_backend_meta_graph_optimize,
};

bool ggml_backend_is_meta(ggml_backend_t backend) {
    return backend != nullptr && backend->iface.get_name == ggml_backend_meta_i.get_name;
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_meta_context * backend_ctx = new ggml_backend_meta_context(dev, params);

    ggml_backend_t backend = new struct ggml_backend;
    backend->guid    = ggml_backend_meta_guid();
    backend->iface   = ggml_backend_meta_i;
    backend->device  = dev;
    backend->context = backend_ctx;
    return backend;
}

void ggml_backend_meta_graph_cache_stats(ggml_backend_t meta_backend, int64_t * hits, int64_t * misses, int64_t * evicted) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    *hits    = backend_ctx->n_hits;
    *misses  = backend_ctx->n_misses;
    *evicted = backend_ctx->n_evicted;
}

// Test hook: a hash of the subgraph node addresses and their data pointers of the entry the last compute used -- the
// two things a per-device CUDA graph key and its captured arguments follow. Two computes of a graph rebuilt with the
// same shapes must give the same value for the device graphs to stay captured.
uint64_t ggml_backend_meta_graph_node_key(ggml_backend_t meta_backend) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    if (backend_ctx->cur == nullptr) {
        return 0;
    }
    uint64_t h = 1469598103934665603ull;
    const auto mix = [&h](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
    for (const auto & cgraphs : backend_ctx->cur->cgraphs) {
        for (const ggml_cgraph * g : cgraphs) {
            if (g == nullptr || g->n_nodes == 0) {
                continue;
            }
            mix((uint64_t) (uintptr_t) g->nodes[0]);
            mix((uint64_t) (uintptr_t) g->nodes[g->n_nodes - 1]);
            mix((uint64_t) g->n_nodes);
            for (int i = 0; i < g->n_nodes; i++) {
                mix((uint64_t) (uintptr_t) g->nodes[i]->data);
            }
        }
    }
    return h;
}

size_t ggml_backend_meta_n_backends(ggml_backend_t meta_backend) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs.size();
}

struct ggml_tensor * ggml_backend_meta_mirrored_tensor(const struct ggml_tensor * tensor, size_t index) {
    if (tensor->buffer == nullptr || !ggml_backend_buffer_is_meta(tensor->buffer)) {
        return nullptr;
    }
    if (ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        return nullptr;
    }
    return ggml_backend_meta_buffer_simple_tensor(tensor, index);
}

ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs[index].backend;
}
