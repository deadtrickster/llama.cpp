#include "fit.h"

#include "common.h"
#include "json.h"
#include "llama-cpp.h"
#include "log.h"

#include "../src/llama-ext.h"
#include "../src/llama-cparams.h" // LLAMA_MAX_SEQ

#include <array>
#include <cassert>
#include <stdexcept>
#include <cinttypes>
#include <set>
#include <string>
#include <vector>

// this enum is only used in llama_params_fit_impl but needs to be defined outside of it to fix a Windows compilation issue
// enum to identify part of a layer for distributing its tensors:
enum common_layer_fraction_t {
    LAYER_FRACTION_NONE = 0, // nothing
    LAYER_FRACTION_ATTN = 1, // attention
    LAYER_FRACTION_UP   = 2, // attention + up
    LAYER_FRACTION_GATE = 3, // attention + up + gate
    LAYER_FRACTION_MOE  = 4, // everything but sparse MoE weights
};

class common_params_fit_exception : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// RAII: send llama logs below min_level to the debug log
struct common_fit_log_scope {
    common_fit_log_scope(ggml_log_level min_level) : min_level(min_level) {
        llama_log_get(&original_logger.callback, &original_logger.user_data);
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            const common_fit_log_scope * self = (const common_fit_log_scope *) user_data;
            const ggml_log_level level_eff = level >= self->min_level ? level : GGML_LOG_LEVEL_DEBUG;
            self->original_logger.callback(level_eff, text, self->original_logger.user_data);
        }, this);
    }

    ~common_fit_log_scope() {
        llama_log_set(original_logger.callback, original_logger.user_data);
    }

    common_fit_log_scope(const common_fit_log_scope &) = delete;
    common_fit_log_scope & operator=(const common_fit_log_scope &) = delete;

private:
    struct {
        ggml_log_callback callback;
        void * user_data;
    } original_logger;
    ggml_log_level min_level;
};

static std::vector<llama_device_memory_data> common_get_device_memory_data_impl(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_ngl_skip,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        common_fit_loaded * loaded,
        ggml_log_level log_level) { // log_level goes last
    common_fit_log_scope log_scope(log_level);

    llama_model_params mparams_copy = *mparams;
    mparams_copy.no_alloc  = true;
    mparams_copy.load_mode = LLAMA_LOAD_MODE_NONE;

    llama_model * model = common_model_load(paths_model, mparams_copy);
    if (model == nullptr) {
        throw std::runtime_error("failed to load model");
    }

    llama_context * ctx = llama_init_from_model(model, *cparams);
    if (ctx == nullptr) {
        llama_model_free(model);
        throw std::runtime_error("failed to create llama_context from model");
    }

    const size_t nd = llama_model_n_devices(model);
    std::vector<llama_device_memory_data> ret(nd + 1);
    ret.back().model_lazy = llama_model_lazy_size(model);
    for (size_t i = 0; i < nd; i++) {
        ret[i].moe_borrow_n_tokens = llama_model_moe_cache_borrow_n_tokens(model, llama_model_get_device(model, i));
        ret[i].moe_borrow          = llama_get_moe_cache_borrow_size(ctx, llama_model_get_device(model, i));
    }
    for (llama_device_memory_data & dmd : ret) {
        dmd.compute_shareable = llama_get_compute_shareable(ctx);
    }
    ret.back().graph_keep = llama_get_graph_keep_info(ctx);
    ret.back().host_struct = llama_memory_host_bytes(llama_get_memory(ctx));

    llama_memory_breakdown memory_breakdown = llama_get_memory_breakdown(ctx);

    for (const auto & [buft, mb] : memory_breakdown) {
        if (ggml_backend_buft_is_host(buft)) {
            ret.back().mb.model   += mb.model;
            ret.back().mb.context += mb.context;
            ret.back().mb.compute += mb.compute;
            continue;
        }

        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            continue;
        }
        for (size_t i = 0; i < nd; i++) {
            if (dev == llama_model_get_device(model, i)) {
                ret[i].mb.model   += mb.model;
                ret[i].mb.context += mb.context;
                ret[i].mb.compute += mb.compute;
                break;
            }
        }
    }

    {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr) {
            throw std::runtime_error("no CPU backend found");
        }
        size_t free;
        size_t total;
        ggml_backend_dev_memory(cpu_dev, &free, &total);
        ret.back().free  = free;
        ret.back().total = total;
    }
    for (size_t i = 0; i < nd; i++) {
        ggml_backend_dev_t dev = llama_model_get_device(model, i);

        size_t free;
        size_t total;
        ggml_backend_dev_memory(dev, &free, &total);

        // Some non-GPU accelerator backends, such as BLAS, report 0/0 and rely on
        // the host-memory fallback. For GPU-like backends, keep 0/0 so --fit does
        // not assign anything to a device with an unknown memory budget.
        if (free == 0 && total == 0) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                LOG_WRN("%s: device %s did not report memory; --fit will not use it\n",
                        __func__, ggml_backend_dev_name(dev));
            } else {
                free  = ret.back().free;
                total = ret.back().total;
            }
        }
        ret[i].free  = free;
        ret[i].total = total;
    }

    devs.clear();
    for (int i = 0; i < llama_model_n_devices(model); i++) {
        devs.push_back(llama_model_get_device(model, i));
    }

    // without MTP the NextN layers hold no weights but the model loader still counts them for n_gpu_layers
    hp_ngl_skip    = mparams->load_mtp ? 0 : llama_model_n_layer_nextn(model);
    hp_ngl         = llama_model_n_layer_offload(model) - hp_ngl_skip;
    hp_n_ctx_train = llama_model_n_ctx_train(model);
    hp_n_expert    = llama_model_n_expert(model);

    common_memory_breakdown_print(ctx);

    if (loaded != nullptr) {
        loaded->ctx.reset(ctx);
        loaded->model.reset(model);
    } else {
        llama_free(ctx);
        llama_model_free(model);
    }

    return ret;
}

std::vector<common_memory_breakdown_row> common_fit_measure(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        uint32_t * n_ctx_train,
        uint32_t * n_ctx,
        ggml_log_level log_level) {
    common_fit_log_scope log_scope(log_level);

    llama_model_params mparams_copy = *mparams;
    mparams_copy.no_alloc  = true;
    mparams_copy.load_mode = LLAMA_LOAD_MODE_NONE;

    llama_model_ptr model(common_model_load(paths_model, mparams_copy));
    if (!model) {
        throw std::runtime_error("failed to load model");
    }

    llama_context_ptr ctx(llama_init_from_model(model.get(), *cparams));
    if (!ctx) {
        throw std::runtime_error("failed to create llama_context from model");
    }

    if (n_ctx_train) {
        *n_ctx_train = llama_model_n_ctx_train(model.get());
    }
    if (n_ctx) {
        *n_ctx = llama_n_ctx(ctx.get());
    }

    return common_memory_breakdown_rows(ctx.get());
}

common_memory_reports common_measure_memory(common_params & params) {
    const ggml_log_level log_level = params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR;
    const std::vector<std::string> paths_model = params.model.get_paths();

    common_memory_reports res;

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    // max: what --fit picks now, no-op with -fit off
    {
        auto mparams_fit = mparams;
        auto cparams_fit = cparams;
        common_fit_apply(params, mparams_fit, cparams_fit);
        res.info_max = common_fit_measure(paths_model, &mparams_fit, &cparams_fit, &res.n_ctx_train, &res.n_ctx_max, log_level);
    }

    // min: the smallest context --fit may pick (--fit only changes n_ctx when it is 0)
    uint32_t n_ctx_min = cparams.n_ctx;
    if (n_ctx_min == 0 && params.fit_params) {
        const uint32_t n_streams = cparams.kv_unified ? 1 : std::max<uint32_t>(1, cparams.n_seq_max);
        // -c 0 sets fit_params_min_ctx to UINT32_MAX, cap at n_ctx_train like --fit
        n_ctx_min = (uint32_t) std::min<uint64_t>(
            uint64_t(params.fit_params_min_ctx) * n_streams,
            uint64_t(res.n_ctx_train) * n_streams);
    }
    if (n_ctx_min == 0 || n_ctx_min >= res.n_ctx_max) {
        // nothing to reduce, or -fit off with the trained context
        res.n_ctx_min = res.n_ctx_max;
        res.info_min  = res.info_max;
    } else {
        cparams.n_ctx = n_ctx_min;
        res.info_min  = common_fit_measure(paths_model, &mparams, &cparams, nullptr, &res.n_ctx_min, log_level);
    }

    return res;
}

common_device_memory_data_vec common_get_device_memory_data(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_ngl_skip,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        common_fit_loaded * loaded,
        ggml_log_level log_level) {
    std::vector<llama_device_memory_data> impl = common_get_device_memory_data_impl(
            paths_model, mparams, cparams, devs, hp_ngl, hp_ngl_skip, hp_n_ctx_train, hp_n_expert, loaded, log_level);

    common_device_memory_data_vec ret(impl.size());
    for (size_t i = 0; i < impl.size(); i++) {
        ret[i].total   = impl[i].total;
        ret[i].free    = impl[i].free;
        ret[i].model   = impl[i].mb.model;
        ret[i].context = impl[i].mb.context;
        ret[i].compute = impl[i].mb.compute;
        ret[i].model_lazy = impl[i].model_lazy;
        ret[i].moe_borrow_n_tokens = impl[i].moe_borrow_n_tokens;
        ret[i].moe_borrow = impl[i].moe_borrow;
        ret[i].compute_shareable = impl[i].compute_shareable;
        ret[i].graph_keep_n      = impl[i].graph_keep.n_keep_max;
        ret[i].graph_keep_capped = impl[i].graph_keep.capped;
        ret[i].graph_meta        = impl[i].graph_keep.meta_bytes;
        ret[i].graph_nodes       = impl[i].graph_keep.n_nodes;
        ret[i].host_struct       = impl[i].host_struct;
    }
    return ret;
}

static void common_params_fit_impl(
        const std::vector<std::string> & paths_model, struct llama_model_params * mparams, struct llama_context_params * cparams,
        float * tensor_split, struct llama_model_tensor_buft_override * tensor_buft_overrides,
        size_t * margins_s, uint32_t n_ctx_min, int32_t n_seq_reserve, const common_fit_extra_model * extra, enum ggml_log_level log_level) {
    if (mparams->split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        throw common_params_fit_exception("llama_params_fit is not implemented for SPLIT_MODE_TENSOR, abort");
    }
    if (mparams->device_tp_groups != nullptr) {
        throw common_params_fit_exception("llama_params_fit is not implemented for tensor-parallel groups (--tp-devices), abort");
    }
    if (!tensor_buft_overrides) {
        throw common_params_fit_exception("did not provide buffer to set tensor_buft_overrides, abort");
    }
    constexpr int64_t MiB = 1024*1024;
    typedef std::vector<llama_device_memory_data> dmds_t;

    // Everything the user set is a constraint, everything else is derived:
    //   - tensor buffer overrides the user passed (-ot, --cpu-moe, --n-cpu-moe) stay in front of the array; the fitter
    //     only ever appends behind them. The loader takes the first matching pattern, so a user pin always wins and
    //     every measurement below already includes its effect - "keep these experts in system memory" is a floor the
    //     search builds on, not a reason to refuse.
    //   - n_gpu_layers is an upper bound ("max. number of layers to store in VRAM"); the fitter may go below it.
    //   - a user tensor_split pins the placement; the context is then the only thing left to size.
    //   - the context is sized if and only if the user left it at 0.
    size_t n_tbo_user = 0;
    if (mparams->tensor_buft_overrides) {
        for (const llama_model_tensor_buft_override * o = mparams->tensor_buft_overrides; o->pattern != nullptr; ++o) {
            n_tbo_user++;
        }
        if (n_tbo_user + 1 >= llama_max_tensor_buft_overrides()) {
            throw common_params_fit_exception("too many user tensor_buft_overrides for the fitter to add its own, abort");
        }
        if (mparams->tensor_buft_overrides != tensor_buft_overrides) {
            for (size_t i = 0; i < n_tbo_user; i++) {
                tensor_buft_overrides[i] = mparams->tensor_buft_overrides[i];
            }
        }
    }
    tensor_buft_overrides[n_tbo_user] = {nullptr, nullptr};
    mparams->tensor_buft_overrides = tensor_buft_overrides;

    std::vector<ggml_backend_dev_t> devs;
    uint32_t hp_ngl = 0; // hparams.n_gpu_layers
    uint32_t hp_nsk = 0; // number of skipped NextN layers, counted by the model loader but not by hp_ngl
    uint32_t hp_nct = 0; // hparams.n_ctx_train
    uint32_t hp_nex = 0; // hparams.n_expert

    // with non-unified kv, we need to take into account n_streams
    // for example, if memory can hold more than model's trained context size, we must extend the n_ctx to hold enough n_streams
    const uint32_t n_streams  = cparams->kv_unified ? 1 : std::max<uint32_t>(1, cparams->n_seq_max);
    const bool     n_ctx_auto = cparams->n_ctx == 0;

    dmds_t   dmds_extra;       // memory of the extra model, laid out on the devices of the main model
    uint32_t n_ctx_extra = 0;  // context that memory was measured at
    uint32_t n_seq_extra = 0;  // sequence ceiling that memory was measured at

    // the extra model competes for the same memory as the main model, add it to every measurement
    // its memory is measured again whenever the context it follows changes
    auto add_extra_memory = [&](dmds_t & dmds) {
        if (extra == nullptr) {
            return;
        }

        if (dmds_extra.empty() || n_ctx_extra != cparams->n_ctx || n_seq_extra != cparams->n_seq_max) {
            std::vector<ggml_backend_dev_t> devs_extra;
            uint32_t ngl_extra = 0;
            uint32_t nsk_extra = 0;
            uint32_t nct_extra = 0;
            uint32_t nex_extra = 0;

            extra->cparams->n_ctx     = cparams->n_ctx;
            extra->cparams->n_seq_max = cparams->n_seq_max; // its per-sequence state (MTP rollback rows) is part of a sequence's cost
            if (extra->cparams->n_outputs_max != 0) {
                extra->cparams->n_outputs_max = std::max(extra->cparams->n_outputs_max,
                    cparams->n_seq_max * std::max(1u, extra->cparams->n_outputs_max_per_seq));
            }

            LOG_TRC("%s: getting device memory data for the extra model at a context size of %" PRIu32 ":\n",
                __func__, cparams->n_ctx);

            dmds_t measured;
            try {
                // a paired context is created with the context of the main model as its ctx_other, and the context of some
                // draft models (e.g. DFlash) cannot be created without it: the main model stays loaded for this measurement
                common_fit_loaded loaded_main;
                if (extra->shares_compute) {
                    std::vector<ggml_backend_dev_t> devs_main;
                    uint32_t ngl_main = 0;
                    uint32_t nsk_main = 0;
                    uint32_t nct_main = 0;
                    uint32_t nex_main = 0;
                    common_get_device_memory_data_impl(
                        paths_model, mparams, cparams, devs_main, ngl_main, nsk_main, nct_main, nex_main, &loaded_main, log_level);
                }
                llama_context_params cparams_extra = *extra->cparams;
                cparams_extra.ctx_other = loaded_main.ctx.get();

                measured = common_get_device_memory_data_impl(
                    extra->paths_model, extra->mparams, &cparams_extra, devs_extra, ngl_extra, nsk_extra, nct_extra, nex_extra, nullptr, log_level);
            } catch (const std::runtime_error & e) {
                // the extra model is optional, fit the main model alone rather than giving up
                LOG_WRN("%s: failed to measure the memory of the extra model, fitting without it: %s\n", __func__, e.what());
                dmds_extra = dmds_t(devs.size() + 1);
                n_ctx_extra = cparams->n_ctx;
                n_seq_extra = cparams->n_seq_max;
                return;
            }

            dmds_extra = dmds_t(devs.size() + 1);
            dmds_extra.back().mb = measured.back().mb;
            for (size_t je = 0; je < devs_extra.size(); je++) {
                for (size_t id = 0; id < devs.size(); id++) {
                    if (devs_extra[je] == devs[id]) {
                        dmds_extra[id].mb.model   += measured[je].mb.model;
                        dmds_extra[id].mb.context += measured[je].mb.context;
                        dmds_extra[id].mb.compute += measured[je].mb.compute;
                        break;
                    }
                }
            }
            if (extra->shares_model) {
                for (llama_device_memory_data & dmd : dmds_extra) {
                    dmd.mb.model = 0;
                }
            }
            for (llama_device_memory_data & dmd : dmds_extra) {
                dmd.compute_shareable = extra->shares_compute && devs_extra == devs && measured.back().compute_shareable;
            }

            n_ctx_extra = cparams->n_ctx;
            n_seq_extra = cparams->n_seq_max;
        }

        for (size_t id = 0; id < dmds.size(); id++) {
            // the two contexts use the same compute buffers if both can, see llama_get_compute_shareable
            const bool shared = dmds[id].compute_shareable && dmds_extra[id].compute_shareable;
            dmds[id].mb.model   += dmds_extra[id].mb.model;
            dmds[id].mb.context += dmds_extra[id].mb.context;
            dmds[id].mb.compute  = shared ? std::max(dmds[id].mb.compute, dmds_extra[id].mb.compute) : dmds[id].mb.compute + dmds_extra[id].mb.compute;
        }
    };

    // step 1: get data for default parameters and check whether any changes are necessary in the first place

    LOG_TRC("%s: getting device memory data for initial parameters:\n", __func__);
    dmds_t dmds_full = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, log_level);

    // saturate instead of overflowing, this also preserves the UINT32_MAX sentinel of n_ctx_min:
    const uint32_t n_ctx_max       = (uint32_t) std::min<uint64_t>(uint64_t(hp_nct)    * n_streams, UINT32_MAX);
    const uint32_t n_ctx_min_total = (uint32_t) std::min<uint64_t>(uint64_t(n_ctx_min) * n_streams, UINT32_MAX);

    // llama_context would use only hp_nct in total for n_ctx == 0, resolve the context before measuring anything else:
    if (n_ctx_auto) {
        cparams->n_ctx = n_ctx_max;
        if (n_streams > 1) {
            LOG_TRC("%s: context size unset and KV cache not unified -> using %" PRIu32 " for %" PRIu32 " sequences:\n",
                __func__, n_ctx_max, n_streams);
            dmds_full = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, log_level);
        }
    }
    add_extra_memory(dmds_full);

    const size_t nd = devs.size(); // number of devices

    std::vector<int64_t> margins; // this function uses int64_t rather than size_t for memory sizes to more conveniently handle deficits
    margins.reserve(nd);
    if (nd == 0) {
        margins.push_back(margins_s[0]);
    } else {
        for (size_t id = 0; id < nd; id++) {
            margins.push_back(margins_s[id]);
        }
    }

    std::vector<std::string> dev_names;
    {
        dev_names.reserve(nd);
        size_t max_length = 0;
        for (const auto & dev : devs) {
            std::string name = ggml_backend_dev_name(dev);
            name += " (";
            name += ggml_backend_dev_description(dev);
            name += ")";
            dev_names.push_back(name);
            max_length = std::max(max_length, name.length());
        }
        for (std::string & dn : dev_names) {
            dn.insert(dn.end(), max_length - dn.length(), ' ');
        }
    }

    int64_t sum_free            = 0;
    int64_t sum_projected_free  = 0;
    int64_t sum_projected_used  = 0;
    int64_t sum_projected_model = 0;
    std::vector<int64_t> projected_free_per_device;
    projected_free_per_device.reserve(nd);

    if (nd == 0) {
        sum_projected_used = dmds_full.back().mb.total();
        sum_free           = dmds_full.back().total;
        sum_projected_free = sum_free - sum_projected_used;
        LOG_TRC("%s: projected to use %" PRId64 " MiB of host memory vs. %" PRId64 " MiB of total host memory\n",
            __func__, sum_projected_used/MiB, sum_free/MiB);
        if (sum_projected_free >= margins[0]) {
            LOG_TRC("%s: will leave %" PRId64 " >= %" PRId64 " MiB of system memory, no changes needed\n",
                __func__, sum_projected_free/MiB, margins[0]/MiB);
            return;
        }
    } else {
        if (nd > 1) {
            LOG_TRC("%s: projected memory use with initial parameters [MiB]:\n", __func__);
        }
        for (size_t id = 0; id < nd; id++) {
            const llama_device_memory_data & dmd = dmds_full[id];

            const int64_t projected_used = dmd.mb.total();
            const int64_t projected_free = dmd.free - projected_used;
            projected_free_per_device.push_back(projected_free);

            sum_free            += dmd.free;
            sum_projected_used  += projected_used;
            sum_projected_free  += projected_free;
            sum_projected_model += dmd.mb.model;

            if (nd > 1) {
                LOG_TRC("%s:   - %s: %6" PRId64 " total, %6" PRId64 " used, %6" PRId64 " free vs. target of %6" PRId64 "\n",
                    __func__, dev_names[id].c_str(), dmd.total/MiB, projected_used/MiB, projected_free/MiB, margins[id]/MiB);
            }
        }
        assert(sum_free >= 0 && sum_projected_used >= 0);
        LOG_TRC("%s: projected to use %" PRId64 " MiB of device memory vs. %" PRId64 " MiB of free device memory\n",
            __func__, sum_projected_used/MiB, sum_free/MiB);
        if (nd == 1) {
            if (projected_free_per_device[0] >= margins[0]) {
                LOG_TRC("%s: will leave %" PRId64 " >= %" PRId64 " MiB of free device memory, no changes needed\n",
                    __func__, projected_free_per_device[0]/MiB, margins[0]/MiB);
                return;
            }
        } else {
            bool changes_needed = false;
            for (size_t id = 0; id < nd; id++) {
                if (projected_free_per_device[id] < margins[id]) {
                    changes_needed = true;
                    break;
                }
            }
            if (!changes_needed) {
                LOG_TRC("%s: targets for free memory can be met on all devices, no changes needed\n", __func__);
                return;
            }
        }
    }

    // step 2: try reducing memory use by reducing the context size

    {
        int64_t global_surplus = sum_projected_free;
        if (nd == 0) {
            global_surplus -= margins[0];
        } else {
            for (size_t id = 0; id < nd; id++) {
                global_surplus -= margins[id];
            }
        }
        if (global_surplus < 0) {
            if (nd <= 1) {
                LOG_TRC("%s: cannot meet free memory target of %" PRId64 " MiB, need to reduce device memory by %" PRId64 " MiB\n",
                    __func__, margins[0]/MiB, -global_surplus/MiB);
            } else {
                LOG_TRC(
                    "%s: cannot meet free memory targets on all devices, need to use %" PRId64 " MiB less in total\n",
                    __func__, -global_surplus/MiB);
            }
            if (n_ctx_auto) {
                if (n_ctx_max > n_ctx_min_total) {
                    int64_t sum_used_target = sum_free;
                    if (nd == 0) {
                        sum_used_target -= margins[0];
                    } else {
                        for (size_t id = 0; id < nd; id++) {
                            sum_used_target -= margins[id];
                        }
                    }
                    if (nd > 1) {
                        // for multiple devices we need to be more conservative in terms of how much context we think can fit:
                        //   - for dense models only whole layers can be assigned to devices
                        //   - for MoE models only whole tensors can be assigned to devices, which we estimate to be <= 1/3 of a layer
                        //   - on average we expect a waste of 0.5 layers/tensors per device
                        //   - use slightly more than the expected average for nd devices to be safe
                        const int64_t model_per_layer = sum_projected_model / std::max<uint32_t>(1, std::min(uint32_t(mparams->n_gpu_layers), hp_ngl));
                        sum_used_target -= (nd + 1) * model_per_layer / (hp_nex == 0 ? 2 : 6);
                    }

                    int64_t sum_projected_used_min_ctx = 0;
                    cparams->n_ctx = n_ctx_min_total;
                    dmds_t dmds_min_ctx = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, log_level);
                    add_extra_memory(dmds_min_ctx);
                    if (nd == 0) {
                        sum_projected_used_min_ctx = dmds_min_ctx.back().mb.total();
                    } else {
                        for (size_t id = 0; id < nd; id++) {
                            sum_projected_used_min_ctx += dmds_min_ctx[id].mb.total();
                        }
                    }
                    if (sum_used_target > sum_projected_used_min_ctx) {
                        // linear interpolation between minimum and maximum context size:
                        cparams->n_ctx += (n_ctx_max - n_ctx_min_total) * (sum_used_target - sum_projected_used_min_ctx)
                            / (sum_projected_used - sum_projected_used_min_ctx);
                        // round down context for CUDA backend, keep it divisible by the number of streams:
                        const uint32_t align = 256 * n_streams;
                        cparams->n_ctx = std::max(cparams->n_ctx - cparams->n_ctx % align, n_ctx_min_total);

                        const int64_t bytes_per_ctx = (sum_projected_used - sum_projected_used_min_ctx) / (n_ctx_max - n_ctx_min_total);
                        const int64_t memory_reduction = (n_ctx_max - cparams->n_ctx) * bytes_per_ctx;
                        LOG_TRC("%s: context size reduced from %" PRIu32 " to %" PRIu32 " -> need %" PRId64 " MiB less memory in total\n",
                            __func__, n_ctx_max, cparams->n_ctx, memory_reduction/MiB);
                        LOG_TRC("%s: entire model should be fit by reducing context, verified per device below\n", __func__);
                    } else {
                        const int64_t memory_reduction = sum_projected_used - sum_projected_used_min_ctx;
                        LOG_TRC("%s: context size reduced from %" PRIu32 " to %" PRIu32 " -> need %" PRId64 " MiB less memory in total\n",
                            __func__, n_ctx_max, cparams->n_ctx, memory_reduction/MiB);
                    }
                } else {
                    if (n_ctx_min == UINT32_MAX) {
                        LOG_TRC("%s: user has requested full context size of %" PRIu32 " -> no change\n", __func__, n_ctx_max);
                    } else {
                        LOG_TRC("%s: default model context size is %" PRIu32 " which is <= the min. context size of %" PRIu32 " -> no change\n",
                            __func__, n_ctx_max, n_ctx_min_total);
                    }
                }
            } else {
                LOG_TRC("%s: context size set by user to %" PRIu32 " -> no change\n", __func__, cparams->n_ctx);
            }
        }
    }
    if (nd == 0) {
        throw common_params_fit_exception("was unable to fit model into system memory by reducing context, abort");
    }

    // the most layers the fitter may put on devices: what the user allowed, else all of them (+1 for the output layer)
    const uint32_t ngl_max = mparams->n_gpu_layers >= 0 ?
        std::min<uint32_t>(uint32_t(mparams->n_gpu_layers), hp_ngl + 1) : hp_ngl + 1;
    if (mparams->n_gpu_layers >= 0) {
        LOG_TRC("%s: n_gpu_layers set by user to %d -> treating it as an upper bound of %" PRIu32 " layers\n",
            __func__, mparams->n_gpu_layers, ngl_max);
    }

    // a placement is pinned when the user decided the split themselves; the fitter then only sizes the context
    bool placement_pinned = false;
    if (nd > 1) {
        if (!tensor_split) {
            throw common_params_fit_exception("did not provide a buffer to write the tensor_split to, abort");
        }
        if (mparams->tensor_split) {
            for (size_t id = 0; id < nd; id++) {
                if (mparams->tensor_split[id] != 0.0f) {
                    placement_pinned = true;
                    break;
                }
            }
        }
        if (placement_pinned) {
            LOG_TRC("%s: tensor_split set by user -> keeping the placement, only the context is sized\n", __func__);
        }
        if (mparams->split_mode == LLAMA_SPLIT_MODE_ROW) {
            LOG_TRC("%s: changing weight allocation for LLAMA_SPLIT_MODE_ROW not implemented -> keeping the placement\n", __func__);
            placement_pinned = true;
        }
    }
    if (!n_ctx_auto && placement_pinned) {
        throw common_params_fit_exception("context size, tensor_split and layer placement all set by user, nothing left to adjust, abort");
    }

    // The reserve: device memory held back for sequences that have not arrived yet, so the next conversation can be
    // seated without evicting one. One sequence's worth by default - the context starts with cparams->n_seq_max ids
    // and the reserve is for id n+1; everything above that is pool, and moving it between cells and ids at runtime is
    // the server's business, not a startup ratio. Per device and measured, never a constant: a sequence's recurrent
    // state lands on whichever device holds each recurrent layer (GLM-5.3-Flash: 256.9 MiB on CUDA0, 180.1 on CUDA1,
    // and CUDA0 binds), so a scalar would be wrong on any uneven split.
    const uint32_t n_seq_start = cparams->n_seq_max;
    uint32_t n_seq_res = n_seq_reserve < 0 ? 1 : uint32_t(n_seq_reserve);
    if (n_seq_res > 0 && !cparams->kv_unified) {
        LOG_TRC("%s: the KV cache is not unified, the sequence ceiling cannot grow at runtime -> no sequence reserve\n", __func__);
        n_seq_res = 0;
    }
    if (n_seq_start + n_seq_res > LLAMA_MAX_SEQ) {
        n_seq_res = LLAMA_MAX_SEQ - std::min<uint32_t>(n_seq_start, LLAMA_MAX_SEQ);
    }
    std::vector<int64_t> reserve(nd, 0); // per device, for the placement last measured

    // measures memory at (n_ctx, n_seq_start) and at (n_ctx, n_seq_start + n_seq_res) for the placement in mparams:
    // returns the former, and leaves the difference in `reserve`. cparams->n_seq_max is restored: the context must be
    // created with the ids it starts with, the reserve is memory left FREE for the ids to come.
    auto measure_with_reserve = [&](const char * func_name, uint32_t n_ctx) -> std::vector<int64_t> {
        std::vector<int64_t> base(nd, 0);
        cparams->n_ctx     = n_ctx;
        cparams->n_seq_max = n_seq_start;
        {
            dmds_t dmds = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, log_level);
            add_extra_memory(dmds);
            for (size_t id = 0; id < nd; id++) {
                base[id] = dmds[id].mb.total();
            }
        }
        std::fill(reserve.begin(), reserve.end(), 0);
        if (n_seq_res > 0) {
            // llama_context::output_reserve() asserts n_seq_max <= n_outputs_max, and a server sizes n_outputs_max by the
            // ceiling it starts with; widen it for the measurement the way llama_set_n_seq_max() does, then put it back
            const uint32_t n_outputs_max_cur = cparams->n_outputs_max;
            cparams->n_seq_max = n_seq_start + n_seq_res;
            if (cparams->n_outputs_max != 0) {
                cparams->n_outputs_max = std::max(cparams->n_outputs_max, cparams->n_seq_max * std::max(1u, cparams->n_outputs_max_per_seq));
            }
            dmds_t dmds = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, log_level);
            add_extra_memory(dmds);
            cparams->n_seq_max     = n_seq_start;
            cparams->n_outputs_max = n_outputs_max_cur;
            for (size_t id = 0; id < nd; id++) {
                reserve[id] = std::max<int64_t>(0, int64_t(dmds[id].mb.total()) - base[id]);
                LOG_TRC("%s:   - %s: %" PRIu32 " more sequence(s) beyond the %" PRIu32 " the context starts with cost %.1f MiB\n",
                    func_name, dev_names[id].c_str(), n_seq_res, n_seq_start, double(reserve[id])/MiB);
            }
        }
        return base;
    };

    // utility: the largest context at which every device meets its target, for the placement currently in mparams.
    //   - a per-device search: the binding device is the one with the least room per token of context, and a sum over
    //     devices cannot see it (device 0 short by 500 MiB and device 1 with 2 GiB spare is a surplus that OOMs)
    //   - measured, not modelled: KV is linear in n_ctx but compute buffers need not be, so every candidate is checked
    //   - the search is seeded with the current n_ctx (the sum-based estimate from above), which is usually close
    //   - returns false if the placement does not fit even at the minimum context
    const uint32_t n_ctx_align = 256 * n_streams;
    auto fit_ctx_per_device = [&](const char * func_name, const std::vector<int64_t> & targets_in) -> bool {
        std::vector<int64_t> targets_local(nd); // targets_in minus the reserve measured for this placement, filled below

        auto measure = [&](uint32_t n_ctx) -> std::vector<int64_t> {
            cparams->n_ctx = n_ctx;
            dmds_t dmds = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, log_level);
            add_extra_memory(dmds);
            std::vector<int64_t> ret;
            ret.reserve(nd);
            for (size_t id = 0; id < nd; id++) {
                ret.push_back(dmds[id].mb.total());
            }
            return ret;
        };
        auto fits = [&](const std::vector<int64_t> & mem) -> bool {
            for (size_t id = 0; id < nd; id++) {
                if (mem[id] > targets_local[id]) {
                    return false;
                }
            }
            return true;
        };
        auto align_down = [&](uint32_t n_ctx) -> uint32_t {
            return n_ctx - n_ctx % n_ctx_align;
        };

        // the reserve for this placement, measured at the context the search starts from; it comes off the targets
        const bool nothing_to_size = !n_ctx_auto || n_ctx_max <= n_ctx_min_total;
        const uint32_t n_ctx_base = nothing_to_size ? cparams->n_ctx : n_ctx_min_total;
        const std::vector<int64_t> mem_base = measure_with_reserve(func_name, n_ctx_base);
        for (size_t id = 0; id < nd; id++) {
            targets_local[id] = targets_in[id] - reserve[id];
        }

        if (nothing_to_size) {
            // nothing to size: the user pinned the context, asked for the full one, or the model's is at the minimum;
            // the answer is still whether what is left fits
            const std::vector<int64_t> & mem = mem_base;
            const bool ok = fits(mem);
            if (!ok) {
                for (size_t id = 0; id < nd; id++) {
                    LOG_TRC("%s:   - %s: %6" PRId64 " MiB needed at the context size of %" PRIu32 " vs. target of %6" PRId64 "\n",
                        func_name, dev_names[id].c_str(), mem[id]/MiB, cparams->n_ctx, targets_local[id]/MiB);
                }
            }
            return ok;
        }

        uint32_t hi = n_ctx_max;
        uint32_t lo = n_ctx_min_total;

        LOG_TRC("%s: sizing the context per device for the final placement, range [%" PRIu32 ", %" PRIu32 "]:\n",
            func_name, lo, hi);

        std::vector<int64_t> mem_hi = measure(hi);
        if (fits(mem_hi)) {
            LOG_TRC("%s: full context of %" PRIu32 " fits on every device\n", func_name, hi);
            return true;
        }
        std::vector<int64_t> mem_lo = mem_base; // measured at lo above
        if (!fits(mem_lo)) {
            cparams->n_ctx = lo;
            for (size_t id = 0; id < nd; id++) {
                LOG_TRC("%s:   - %s: %6" PRId64 " MiB needed at the minimum context vs. target of %6" PRId64 "\n",
                    func_name, dev_names[id].c_str(), mem_lo[id]/MiB, targets_local[id]/MiB);
            }
            return false;
        }

        // the estimate we arrived with is the first probe, after that the binding device's secant
        uint32_t cand = align_down(cparams->n_ctx);
        for (int iter = 0; iter < 8 && hi - lo > n_ctx_align; iter++) {
            if (!(cand > lo && cand < hi)) {
                cand = hi;
                for (size_t id = 0; id < nd; id++) {
                    if (mem_hi[id] <= mem_lo[id]) {
                        continue; // this device does not grow with the context, it cannot bind
                    }
                    const uint32_t cand_id = lo + uint32_t(
                        int64_t(hi - lo) * (targets_local[id] - mem_lo[id]) / (mem_hi[id] - mem_lo[id]));
                    cand = std::min(cand, cand_id);
                }
                cand = align_down(cand);
                cand = std::max(cand, lo + n_ctx_align);
                cand = std::min(cand, hi - n_ctx_align);
                if (!(cand > lo && cand < hi)) {
                    break;
                }
            }
            const std::vector<int64_t> mem_cand = measure(cand);
            if (fits(mem_cand)) {
                lo     = cand;
                mem_lo = mem_cand;
                LOG_TRC("%s: context %" PRIu32 " fits\n", func_name, cand);
            } else {
                hi     = cand;
                mem_hi = mem_cand;
                LOG_TRC("%s: context %" PRIu32 " does not fit\n", func_name, cand);
            }
            cand = 0; // next probe from the secant
        }
        cparams->n_ctx = lo;
        LOG_TRC("%s: context size set to %" PRIu32 " (largest that meets every device's target)\n", func_name, lo);
        return true;
    };

    std::vector<int64_t> targets; // maximum acceptable memory use per device
    targets.reserve(nd);
    for (size_t id = 0; id < nd; id++) {
        targets.push_back(dmds_full[id].free - margins[id]);
        LOG_TRC("%s: id=%zu, target=%" PRId64 " MiB\n", __func__, id, targets[id]/MiB);
    }
    // the ctx sizing measures its own reserve on the final placement and takes it off these; the placement search
    // below works on `targets` with a provisional reserve already taken off
    const std::vector<int64_t> targets_full = targets;

    // utility: one line per device of what the fit arrived at, at a level the operator sees without -v
    auto log_result = [&](const char * func_name) {
        dmds_t dmds = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, log_level);
        add_extra_memory(dmds);
        size_t n_tbo_fit = 0;
        for (const llama_model_tensor_buft_override * o = mparams->tensor_buft_overrides + n_tbo_user; o->pattern != nullptr; ++o) {
            n_tbo_fit++;
        }
        LOG_INF("%s: fit result: n_ctx = %" PRIu32 ", n_gpu_layers = %d, %zu user + %zu fitted tensor overrides, "
            "%" PRIu32 " sequence(s) to start and room held for %" PRIu32 " more%s\n",
            func_name, cparams->n_ctx, mparams->n_gpu_layers, n_tbo_user, n_tbo_fit, n_seq_start, n_seq_res,
            placement_pinned ? " (placement pinned by user)" : "");
        for (size_t id = 0; id < nd; id++) {
            const int64_t used = dmds[id].mb.total();
            const int64_t left = dmds[id].free - used;
            LOG_INF("%s:   - %s: %6" PRId64 " MiB projected (model %" PRId64 " + context %" PRId64 " + compute %" PRId64 "), "
                "%6" PRId64 " MiB left = %.1f reserved for %" PRIu32 " sequence(s) + %" PRId64 " margin + %" PRId64 " spare%s\n",
                func_name, dev_names[id].c_str(), used/MiB, int64_t(dmds[id].mb.model)/MiB, int64_t(dmds[id].mb.context)/MiB,
                int64_t(dmds[id].mb.compute)/MiB, left/MiB, double(reserve[id])/MiB, n_seq_res, margins[id]/MiB, (left - reserve[id] - margins[id])/MiB,
                (nd > 1 && mparams->tensor_split) ? (", split " + std::to_string(int(mparams->tensor_split[id]))).c_str() : "");
        }
    };

    if (placement_pinned) {
        if (!fit_ctx_per_device(__func__, targets_full)) {
            throw common_params_fit_exception("the placement set by user does not fit within the margins at a context size of " + std::to_string(cparams->n_ctx) + ", abort");
        }
        log_result(__func__);
        return;
    }

    // the placement search below fills devices up to `targets`; take the reserve off first, measured on the placement
    // we arrived with, so the layers it chooses leave room for the next sequence. It is measured again on the final
    // placement in fit_ctx_per_device, where the recurrent layers may have moved.
    if (n_seq_res > 0) {
        measure_with_reserve(__func__, cparams->n_ctx);
        for (size_t id = 0; id < nd; id++) {
            targets[id] -= reserve[id];
            LOG_TRC("%s: id=%zu, target=%" PRId64 " MiB after the sequence reserve\n", __func__, id, targets[id]/MiB);
        }
    }

    // step 3: iteratively fill the back to front with "dense" layers
    //   - for a dense model simply fill full layers, giving each device a contiguous slice of the model
    //   - for a MoE model, same as dense model but with all MoE tensors in system memory

    // utility function that returns a static C string matching the tensors for a specific layer index and layer fraction:
    auto get_overflow_pattern = [&](const size_t il, const common_layer_fraction_t lf) -> const char * {
        constexpr size_t n_strings = 1000;
        if (il >= n_strings) {
            throw std::runtime_error("at most " + std::to_string(n_strings) + " model layers are supported");
        }
        switch (lf) {
            case LAYER_FRACTION_ATTN: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(gate|up|gate_up|down).*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_UP: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(gate|gate_up|down).*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_GATE: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_down.*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_MOE: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(up|down|gate_up|gate)_(ch|)exps";
                }
                return patterns[il].c_str();
            }
            default:
                GGML_ABORT("fatal error");
        }
    };

    struct ngl_t {
        uint32_t n_layer = 0; // number of total layers
        uint32_t n_part  = 0; // number of partial layers, <= n_layer

        // for the first partial layer varying parts can overflow, all further layers use LAYER_FRACTION_MOE:
        common_layer_fraction_t overflow_type = LAYER_FRACTION_MOE;

        uint32_t n_full() const {
            assert(n_layer >= n_part);
            return n_layer - n_part;
        }
    };

    const size_t ntbo = llama_max_tensor_buft_overrides();

    // utility function to set n_gpu_layers and tensor_split
    auto set_ngl_tensor_split_tbo = [&](
            const std::vector<ngl_t> & ngl_per_device,
            const std::vector<ggml_backend_buffer_type_t> & overflow_bufts,
            llama_model_params & mparams) {
        mparams.n_gpu_layers = 0;
        for (size_t id = 0; id < nd; id++) {
            mparams.n_gpu_layers += ngl_per_device[id].n_layer;
            if (nd > 1) {
                tensor_split[id] = ngl_per_device[id].n_layer;
            }
        }
        assert(uint32_t(mparams.n_gpu_layers) <= hp_ngl + 1);
        uint32_t il0 = hp_ngl + 1 - mparams.n_gpu_layers; // start index for tensor buft overrides

        // the skipped NextN layers come right before the output layer, put them on the same device as the output layer
        // so that the layers assigned by the model loader match the layers above
        if (hp_nsk > 0 && mparams.n_gpu_layers > 0) {
            mparams.n_gpu_layers += hp_nsk;
            if (nd > 1) {
                // the last devices have no layers if not even the output layer fits
                size_t id_last = nd - 1;
                while (ngl_per_device[id_last].n_layer == 0) {
                    id_last--;
                }
                tensor_split[id_last] += hp_nsk;
            }
        }

        mparams.tensor_split = tensor_split;

        size_t itbo = n_tbo_user;
        for (size_t id = 0; id < nd; id++) {
            il0 += ngl_per_device[id].n_full();
            for (uint32_t il = il0; il < il0 + ngl_per_device[id].n_part; il++) {
                if (itbo + 1 >= ntbo) {
                    tensor_buft_overrides[itbo].pattern = nullptr;
                    tensor_buft_overrides[itbo].buft    = nullptr;
                    itbo++;
                    mparams.tensor_buft_overrides = tensor_buft_overrides;
                    throw common_params_fit_exception("llama_max_tensor_buft_overrides() == "
                        + std::to_string(ntbo) + " is insufficient for model");
                }
                tensor_buft_overrides[itbo].pattern = get_overflow_pattern(il, il == il0 ? ngl_per_device[id].overflow_type : LAYER_FRACTION_MOE);
                tensor_buft_overrides[itbo].buft = il == il0 ? overflow_bufts[id] : ggml_backend_cpu_buffer_type();
                itbo++;
            }
            il0 += ngl_per_device[id].n_part;
        }
        tensor_buft_overrides[itbo].pattern = nullptr;
        tensor_buft_overrides[itbo].buft    = nullptr;
        itbo++;
        mparams.tensor_buft_overrides = tensor_buft_overrides;
    };

    // utility function that returns the memory use per device for given numbers of layers per device
    auto get_memory_for_layers = [&](
            const char * func_name,
            const std::vector<ngl_t> & ngl_per_device,
            const std::vector<ggml_backend_buffer_type_t> & overflow_bufts) -> std::vector<int64_t> {
        llama_model_params mparams_copy = *mparams;
        set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, mparams_copy);

        dmds_t dmd_nl = common_get_device_memory_data_impl(
            paths_model, &mparams_copy, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, log_level);
        add_extra_memory(dmd_nl);

        LOG_TRC("%s: memory for test allocation by device:\n", func_name);
        for (size_t id = 0; id < nd; id++) {
            const ngl_t & n = ngl_per_device[id];
            LOG_TRC(
                "%s: id=%zu, n_layer=%2" PRIu32 ", n_part=%2" PRIu32 ", overflow_type=%d, mem=%6" PRId64 " MiB\n",
                func_name, id, n.n_layer, n.n_part, int(n.overflow_type), dmd_nl[id].mb.total()/MiB);
        }

        std::vector<int64_t> ret;
        ret.reserve(nd);
        for (size_t id = 0; id < nd; id++) {
            ret.push_back(dmd_nl[id].mb.total());
        }
        return ret;
    };

    int64_t global_surplus_cpu_moe = 0;
    if (hp_nex > 0) {
        const static std::string pattern_moe_all = "blk\\.\\d+\\.ffn_(up|down|gate_up|gate)_(ch|)exps"; // matches all MoE tensors
        ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
        tensor_buft_overrides[n_tbo_user]     = {pattern_moe_all.c_str(), cpu_buft};
        tensor_buft_overrides[n_tbo_user + 1] = {nullptr, nullptr};
        mparams->tensor_buft_overrides = tensor_buft_overrides;

        LOG_TRC("%s: getting device memory data with all MoE tensors moved to system memory:\n", __func__);
        dmds_t dmds_cpu_moe = common_get_device_memory_data_impl(
            paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, log_level);
        add_extra_memory(dmds_cpu_moe);

        for (size_t id = 0; id < nd; id++) {
            global_surplus_cpu_moe += dmds_cpu_moe[id].free;
            global_surplus_cpu_moe -= int64_t(dmds_cpu_moe[id].mb.total()) + margins[id];
        }

        if (global_surplus_cpu_moe > 0) {
            LOG_TRC("%s: with only dense weights in device memory there is a total surplus of %" PRId64 " MiB\n",
                __func__, global_surplus_cpu_moe/MiB);
        } else {
            LOG_TRC("%s: with only dense weights in device memory there is still a total deficit of %" PRId64 " MiB\n",
                __func__, -global_surplus_cpu_moe/MiB);
        }

        // reset
        tensor_buft_overrides[n_tbo_user] = {nullptr, nullptr};
        mparams->tensor_buft_overrides = tensor_buft_overrides;
    }

    std::vector<ggml_backend_buffer_type_t> overflow_bufts; // which bufts the first partial layer of a device overflows to:
    overflow_bufts.reserve(nd);
    for (size_t id = 0; id < nd; id++) {
        overflow_bufts.push_back(ggml_backend_cpu_buffer_type());
    }

    std::vector<ngl_t> ngl_per_device(nd);
    std::vector<int64_t> mem = get_memory_for_layers(__func__, ngl_per_device, overflow_bufts);

    // optimize the number of layers per device using the method of false position:
    //   - ngl_per_device has 0 layers for each device, lower bound
    //   - try a "high" configuration where a device is given all unassigned layers
    //   - interpolate the memory use / layer between low and high linearly to get a guess where it meets our target
    //   - check memory use of our guess, replace either the low or high bound
    //   - once we only have a difference of a single layer, stop and return the lower bound that just barely still fits
    //   - the last device has the output layer, which cannot be a partial layer
    if (hp_nex == 0) {
        LOG_TRC("%s: filling dense layers back-to-front:\n", __func__);
    } else {
        LOG_TRC("%s: filling dense-only layers back-to-front:\n", __func__);
    }
    for (int id = nd - 1; id >= 0; id--) {
        uint32_t n_unassigned = ngl_max;
        for (size_t jd = id + 1; jd < nd; ++jd) {
            assert(n_unassigned >= ngl_per_device[jd].n_layer);
            n_unassigned -= ngl_per_device[jd].n_layer;
        }

        std::vector<ngl_t> ngl_per_device_high = ngl_per_device;
        ngl_per_device_high[id].n_layer = n_unassigned;
        if (hp_nex > 0) {
            ngl_per_device_high[id].n_part = size_t(id) < nd - 1 ? ngl_per_device_high[id].n_layer : ngl_per_device_high[id].n_layer - 1;
        }
        if (ngl_per_device_high[id].n_layer > 0) {
            std::vector<int64_t> mem_high = get_memory_for_layers(__func__, ngl_per_device_high, overflow_bufts);
            if (mem_high[id] > targets[id]) {
                assert(ngl_per_device_high[id].n_layer > ngl_per_device[id].n_layer);
                uint32_t delta = ngl_per_device_high[id].n_layer - ngl_per_device[id].n_layer;
                LOG_TRC("%s: start filling device %" PRIu32 ", delta=%" PRIu32 "\n", __func__, id, delta);
                while (delta > 1) {
                    uint32_t step_size = int64_t(delta) * (targets[id] - mem[id]) / (mem_high[id] - mem[id]);
                    step_size = std::max(step_size, uint32_t(1));
                    step_size = std::min(step_size, delta - 1);

                    std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
                    ngl_per_device_test[id].n_layer += step_size;
                    if (hp_nex) {
                        ngl_per_device_test[id].n_part += size_t(id) == nd - 1 && ngl_per_device_test[id].n_part == 0 ?
                            step_size - 1 : step_size; // the first layer is the output layer which must always be full
                    }
                    const std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts);

                    if (mem_test[id] <= targets[id]) {
                        ngl_per_device = ngl_per_device_test;
                        mem            = mem_test;
                        LOG_TRC("%s: set ngl_per_device[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device[id].n_layer);
                    } else {
                        ngl_per_device_high = ngl_per_device_test;
                        mem_high            = mem_test;
                        LOG_TRC("%s: set ngl_per_device_high[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device_high[id].n_layer);
                    }
                    delta = ngl_per_device_high[id].n_layer - ngl_per_device[id].n_layer;
                }
            } else {
                assert(ngl_per_device_high[id].n_layer == n_unassigned);
                ngl_per_device = ngl_per_device_high;
                mem            = mem_high;
                LOG_TRC("%s: set ngl_per_device[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device[id].n_layer);
            }
        }

        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers, %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, mem[id]/MiB, projected_margin/MiB);
    }
    if (hp_nex == 0 || global_surplus_cpu_moe <= 0) {
        set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, *mparams);
        if (!fit_ctx_per_device(__func__, targets_full)) {
            throw common_params_fit_exception("the fitted placement does not fit within the margins at a context size of " + std::to_string(cparams->n_ctx) + ", abort");
        }
        log_result(__func__);
        return;
    }

    // step 4: for a MoE model where all dense tensors fit,
    //     convert the dense-only layers in the back to full layers in the front until all devices are full
    // essentially the same procedure as for the dense-only layers except front-to-back
    // also, try fitting at least part of one more layer to reduce waste for "small" GPUs with e.g. 24 GiB VRAM

    size_t id_dense_start = nd;
    for (int id = nd - 1; id >= 0; id--) {
        if (ngl_per_device[id].n_layer > 0) {
            id_dense_start = id;
            continue;
        }
        break;
    }
    assert(id_dense_start < nd);

    LOG_TRC("%s: converting dense-only layers to full layers and filling them front-to-back with overflow to next device/system memory:\n", __func__);
    for (size_t id = 0; id <= id_dense_start && id_dense_start < nd; id++) {
        std::vector<ngl_t> ngl_per_device_high = ngl_per_device;
        for (size_t jd = id_dense_start; jd < nd; jd++) {
            const uint32_t n_layer_move = jd < nd - 1 ? ngl_per_device_high[jd].n_layer : ngl_per_device_high[jd].n_layer - 1;
            ngl_per_device_high[id].n_layer += n_layer_move;
            ngl_per_device_high[jd].n_layer -= n_layer_move;
            ngl_per_device_high[jd].n_part = 0;
        }
        size_t id_dense_start_high = nd - 1;
        std::vector<int64_t> mem_high = get_memory_for_layers(__func__, ngl_per_device_high, overflow_bufts);

        if (mem_high[id] > targets[id]) {
            assert(ngl_per_device_high[id].n_full() >= ngl_per_device[id].n_full());
            uint32_t delta = ngl_per_device_high[id].n_full() - ngl_per_device[id].n_full();
            while (delta > 1) {
                uint32_t step_size = int64_t(delta) * (targets[id] - mem[id]) / (mem_high[id] - mem[id]);
                step_size = std::max(step_size, uint32_t(1));
                step_size = std::min(step_size, delta - 1);

                std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
                size_t id_dense_start_test = id_dense_start;
                uint32_t n_converted_test = 0;
                for (;id_dense_start_test < nd; id_dense_start_test++) {
                    const uint32_t n_convert_jd = std::min(step_size - n_converted_test, ngl_per_device_test[id_dense_start_test].n_part);
                    ngl_per_device_test[id_dense_start_test].n_layer -= n_convert_jd;
                    ngl_per_device_test[id_dense_start_test].n_part -= n_convert_jd;
                    ngl_per_device_test[id].n_layer += n_convert_jd;
                    n_converted_test += n_convert_jd;

                    if (ngl_per_device_test[id_dense_start_test].n_part > 0) {
                        break;
                    }
                }
                const std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts);

                if (mem_test[id] <= targets[id]) {
                    ngl_per_device = ngl_per_device_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                } else {
                    ngl_per_device_high = ngl_per_device_test;
                    mem_high            = mem_test;
                    id_dense_start_high = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device_high[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start_high=%zu\n",
                        __func__, id, ngl_per_device_high[id].n_layer, ngl_per_device_high[id].n_part, id_dense_start_high);
                }
                assert(ngl_per_device_high[id].n_full() >= ngl_per_device[id].n_full());
                delta = ngl_per_device_high[id].n_full() - ngl_per_device[id].n_full();
            }
        } else {
            ngl_per_device = ngl_per_device_high;
            mem            = mem_high;
            id_dense_start = id_dense_start_high;
            LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start=%zu\n",
                __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
        }

        // try to fit at least part of one more layer
        if (ngl_per_device[id_dense_start].n_layer > (id < nd - 1 ? 0 : 1)) {
            std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
            size_t id_dense_start_test = id_dense_start;
            ngl_per_device_test[id_dense_start_test].n_layer--;
            ngl_per_device_test[id_dense_start_test].n_part--;
            ngl_per_device_test[id].n_layer++;
            ngl_per_device_test[id].n_part++;
            if (ngl_per_device_test[id_dense_start_test].n_part == 0) {
                id_dense_start_test++;
            }
            ngl_per_device_test[id].overflow_type = LAYER_FRACTION_UP;
            std::vector<ggml_backend_buffer_type_t> overflow_bufts_test = overflow_bufts;
            if (id < nd - 1) {
                overflow_bufts_test[id] = ggml_backend_dev_buffer_type(devs[id + 1]);
            }
            LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_UP\n", __func__);
            std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
            if (mem_test[id] < targets[id] && (id + 1 == nd || mem_test[id + 1] < targets[id + 1])) {
                ngl_per_device = ngl_per_device_test;
                overflow_bufts = overflow_bufts_test;
                mem            = mem_test;
                id_dense_start = id_dense_start_test;
                LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", UP), id_dense_start=%zu\n",
                    __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);

                ngl_per_device_test[id].overflow_type = LAYER_FRACTION_GATE;
                LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_GATE\n", __func__);
                mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
                if (mem_test[id] < targets[id] && (id + 1 == nd || mem_test[id + 1] < targets[id + 1])) {
                    ngl_per_device = ngl_per_device_test;
                    overflow_bufts = overflow_bufts_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", GATE), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                }
            } else {
                ngl_per_device_test[id].overflow_type = LAYER_FRACTION_ATTN;
                LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_ATTN\n", __func__);
                mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
                if (mem_test[id] < targets[id] && (id + 1 == nd || mem_test[id + 1] < targets[id + 1])) {
                    ngl_per_device = ngl_per_device_test;
                    overflow_bufts = overflow_bufts_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", ATTN), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                }
            }
        }

        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers (%2" PRIu32 " overflowing), %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, ngl_per_device[id].n_part, mem[id]/MiB, projected_margin/MiB);
    }

    // print info for devices that were not changed during the conversion from dense only to full layers:
    for (size_t id = id_dense_start + 1; id < nd; id++) {
        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers (%2" PRIu32 " overflowing), %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, ngl_per_device[id].n_part, mem[id]/MiB, projected_margin/MiB);
    }

    set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, *mparams);
    if (!fit_ctx_per_device(__func__, targets_full)) {
        throw common_params_fit_exception("the fitted placement does not fit within the margins at a context size of " + std::to_string(cparams->n_ctx) + ", abort");
    }
    log_result(__func__);
}

enum common_params_fit_status common_fit_params(
        const std::vector<std::string> & paths_model,
        llama_model_params * mparams,
        llama_context_params * cparams,
        float * tensor_split,
        llama_model_tensor_buft_override * tensor_buft_overrides,
        size_t * margins,
        uint32_t n_ctx_min,
        int32_t n_seq_reserve,
        const common_fit_extra_model * extra,
        ggml_log_level log_level) {
    const int64_t t0_us = llama_time_us();
    common_params_fit_status status = COMMON_PARAMS_FIT_STATUS_SUCCESS;
    try {
        common_params_fit_impl(paths_model, mparams, cparams, tensor_split, tensor_buft_overrides, margins, n_ctx_min, n_seq_reserve, extra, log_level);
        LOG_TRC("%s: successfully fit params to free device memory\n", __func__);
    } catch (const common_params_fit_exception & e) {
        LOG_WRN("%s: failed to fit params to free device memory: %s\n", __func__, e.what());
        status = COMMON_PARAMS_FIT_STATUS_FAILURE;
    } catch (const std::runtime_error & e) {
        LOG_ERR("%s: encountered an error while trying to fit params to free device memory: %s\n", __func__, e.what());
        status = COMMON_PARAMS_FIT_STATUS_ERROR;
    }
    const int64_t t1_us = llama_time_us();
    LOG_TRC("%s: fitting params to free memory took %.2f seconds\n", __func__, (t1_us - t0_us) * 1e-6);
    return status;
}

std::vector<common_memory_breakdown_row> common_memory_breakdown_rows(const struct llama_context * ctx) {
    const auto * model = llama_get_model(ctx);

    std::vector<ggml_backend_dev_t> devices;
    for (int i = 0; i < llama_model_n_devices(model); i++) {
        devices.push_back(llama_model_get_device(model, i));
    }

    llama_memory_breakdown memory_breakdown = llama_get_memory_breakdown(ctx);

    const std::vector<std::string> desc_prefixes_strip = {"NVIDIA ", "GeForce ", "Tesla ", "AMD ", "Radeon ", "Instinct "};

    // track seen buffer types to avoid double counting:
    std::set<ggml_backend_buffer_type_t> seen_buffer_types;

    // accumulative memory breakdown for each device and for host:
    std::vector<llama_memory_breakdown_data> mb_dev(devices.size());
    llama_memory_breakdown_data              mb_host;

    for (const auto & buft_mb : memory_breakdown) {
        ggml_backend_buffer_type_t          buft = buft_mb.first;
        const llama_memory_breakdown_data & mb   = buft_mb.second;
        if (ggml_backend_buft_is_host(buft)) {
            mb_host.model   += mb.model;
            mb_host.context += mb.context;
            mb_host.compute += mb.compute;
            seen_buffer_types.insert(buft);
            continue;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (dev) {
            int i_dev = -1;
            for (size_t i = 0; i < devices.size(); i++) {
                if (devices[i] == dev) {
                    i_dev = i;
                    break;
                }
            }
            if (i_dev != -1) {
                mb_dev[i_dev].model   += mb.model;
                mb_dev[i_dev].context += mb.context;
                mb_dev[i_dev].compute += mb.compute;
                seen_buffer_types.insert(buft);
                continue;
            }
        }
    }

    std::vector<common_memory_breakdown_row> rows;
    rows.reserve(devices.size() + 1 + memory_breakdown.size());

    for (size_t i = 0; i < devices.size(); i++) {
        ggml_backend_dev_t dev = devices[i];

        common_memory_breakdown_row row;
        row.kind        = common_memory_breakdown_row::DEVICE;
        row.name        = ggml_backend_dev_name(dev);
        row.description = ggml_backend_dev_description(dev);
        for (const std::string & prefix : desc_prefixes_strip) {
            if (row.description.length() >= prefix.length() && row.description.substr(0, prefix.length()) == prefix) {
                row.description = row.description.substr(prefix.length());
            }
        }

        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);
        row.total   = total;
        row.free    = free;
        row.model   = mb_dev[i].model;
        row.context = mb_dev[i].context;
        row.compute = mb_dev[i].compute;
        rows.push_back(std::move(row));
    }

    {
        common_memory_breakdown_row row;
        row.kind    = common_memory_breakdown_row::HOST;
        row.name    = "Host";
        row.model   = mb_host.model;
        row.context = mb_host.context;
        row.compute = mb_host.compute;
        rows.push_back(std::move(row));
    }

    // all remaining buffer types:
    for (const auto & buft_mb : memory_breakdown) {
        ggml_backend_buffer_type_t          buft = buft_mb.first;
        const llama_memory_breakdown_data & mb   = buft_mb.second;
        if (seen_buffer_types.count(buft) == 1) {
            continue;
        }
        common_memory_breakdown_row row;
        row.kind    = common_memory_breakdown_row::BUFFER_TYPE;
        row.name    = ggml_backend_buft_name(buft);
        row.model   = mb.model;
        row.context = mb.context;
        row.compute = mb.compute;
        rows.push_back(std::move(row));

        seen_buffer_types.insert(buft);
    }

    return rows;
}

void common_memory_breakdown_print(const struct llama_context * ctx) {
    const std::vector<common_memory_breakdown_row> rows = common_memory_breakdown_rows(ctx);

    std::vector<std::array<std::string, 9>> table_data;
    table_data.reserve(rows.size() + 1);

    // same data as the table below, for --log-jsonl consumers
    common_json json_rows = common_json::array();
    const std::string template_header = "%s: | %s | %s   %s    %s   %s   %s   %s    %s |\n";
    const std::string template_gpu    = "%s: | %s | %s = %s + (%s = %s + %s + %s) + %s |\n";
    const std::string template_other  = "%s: | %s | %s   %s    %s = %s + %s + %s    %s |\n";

    table_data.push_back({template_header, "memory breakdown [MiB]", "total", "free", "self", "model", "context", "compute", "unaccounted"});

    constexpr size_t MiB = 1024 * 1024;

    for (const auto & row : rows) {
        const size_t self = row.model + row.context + row.compute;

        if (row.kind == common_memory_breakdown_row::DEVICE) {
            const int64_t unaccounted = row.total - row.free - static_cast<int64_t>(self);

            table_data.push_back({
                template_gpu,
                "  - " + row.name + " (" + row.description + ")",
                std::to_string(row.total / MiB),
                std::to_string(row.free / MiB),
                std::to_string(self / MiB),
                std::to_string(row.model / MiB),
                std::to_string(row.context / MiB),
                std::to_string(row.compute / MiB),
                std::to_string(unaccounted / static_cast<int64_t>(MiB))});

            json_rows.push_back({
                {"kind",        "device"},
                {"name",        row.name},
                {"description", row.description},
                {"total",       row.total / MiB},
                {"free",        row.free / MiB},
                {"self",        self / MiB},
                {"model",       row.model / MiB},
                {"context",     row.context / MiB},
                {"compute",     row.compute / MiB},
                {"unaccounted", unaccounted / static_cast<int64_t>(MiB)},
            });
            continue;
        }

        table_data.push_back({
            template_other,
            "  - " + row.name,
            "", // total
            "", // free
            std::to_string(self / MiB),
            std::to_string(row.model / MiB),
            std::to_string(row.context / MiB),
            std::to_string(row.compute / MiB),
            ""}); // unaccounted

        json_rows.push_back({
            {"kind",    row.kind == common_memory_breakdown_row::HOST ? "host" : "buffer_type"},
            {"name",    row.name},
            {"self",    self / MiB},
            {"model",   row.model / MiB},
            {"context", row.context / MiB},
            {"compute", row.compute / MiB},
        });
    }

    for (size_t j = 1; j < table_data[0].size(); j++) {
        size_t max_len = 0;
        for (const auto & td : table_data) {
            max_len = std::max(max_len, td[j].length());
        }
        for (auto & td : table_data) {
            td[j].insert(j == 1 ? td[j].length() : 0, max_len - td[j].length(), ' ');
        }
    }
    for (const auto & td : table_data) {
        LOG_TRC(td[0].c_str(),
            __func__, td[1].c_str(), td[2].c_str(), td[3].c_str(), td[4].c_str(), td[5].c_str(),
            td[6].c_str(), td[7].c_str(), td[8].c_str());
    }

    LOG_JSON("fit_memory_breakdown", common_json({
        {"unit", "MiB"},
        {"rows", json_rows},
    }));
}

void common_fit_print(
        const std::vector<std::string> & paths_model,
        llama_model_params * mparams,
        llama_context_params * cparams) {
    std::vector<ggml_backend_dev_t> devs;
    uint32_t hp_ngl = 0; // hparams.n_gpu_layers
    uint32_t hp_nsk = 0; // number of skipped NextN layers, counted by the model loader but not by hp_ngl
    uint32_t hp_nct = 0; // hparams.n_ctx_train
    uint32_t hp_nex = 0; // hparams.n_expert

    auto dmd = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, nullptr, GGML_LOG_LEVEL_ERROR);
    GGML_ASSERT(dmd.size() == devs.size() + 1);

    for (size_t id = 0; id < devs.size(); id++) {
        printf("%s ",  ggml_backend_dev_name(devs[id]));
        printf("%zu ", dmd[id].mb.model/1024/1024);
        printf("%zu ", dmd[id].mb.context/1024/1024);
        printf("%zu ", dmd[id].mb.compute/1024/1024);
        printf("\n");
    }

    printf("Host ");
    printf("%zu ", dmd.back().mb.model/1024/1024);
    printf("%zu ", dmd.back().mb.context/1024/1024);
    printf("%zu ", dmd.back().mb.compute/1024/1024);
    printf("\n");
}
