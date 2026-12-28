#include "llama-io.h"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

// the largest finite f8_e4m3 magnitude; a row's absmax is scaled onto it, so the row's biggest value is exact
static const float LLAMA_IO_F8_MAX = 448.0f;

// an f8 row is one float scale and then one byte per element of the tensor's own row. The row is the tensor's
// row, which is the same row the section's stored row size is written from
static size_t llama_io_f8_row_src(const ggml_tensor * tensor) {
    if (tensor->nb[1] == 0 || tensor->nb[1] % sizeof(float) != 0) {
        throw std::runtime_error("an f8 state row is not a whole number of f32 elements");
    }

    return tensor->nb[1];
}

static size_t llama_io_f8_row_stored(size_t row_src) {
    return sizeof(float) + row_src / sizeof(float);
}

static void llama_io_f8_checked(const ggml_tensor * tensor, size_t size, size_t row, const char * what) {
    if (tensor->type != GGML_TYPE_F32) {
        throw std::runtime_error("only f32 rows can be stored narrowed");
    }
    if (size % row != 0) {
        throw std::runtime_error(std::string("an f8 state ") + what + " is not a whole number of rows");
    }
}

size_t llama_io_stored_size(const ggml_tensor * tensor, size_t size, ggml_type type) {
    if (tensor->type == type) {
        return size;
    }

    if (tensor->type != GGML_TYPE_F32) {
        throw std::runtime_error("only f32 rows can be stored narrowed");
    }

    if (type == GGML_TYPE_BF16) {
        if (size % sizeof(float) != 0) {
            throw std::runtime_error("a bf16 state row is not a whole number of f32 elements");
        }

        return size / sizeof(float) * ggml_type_size(type);
    }

    if (type == GGML_TYPE_F8_E4M3) {
        const size_t row_src = llama_io_f8_row_src(tensor);
        llama_io_f8_checked(tensor, size, row_src, "write");

        return size / row_src * llama_io_f8_row_stored(row_src);
    }

    throw std::runtime_error("a state's rows can only be stored as bf16 or f8_e4m3");
}

size_t llama_io_loaded_size(const ggml_tensor * tensor, size_t size, ggml_type type) {
    if (tensor->type == type) {
        return size;
    }

    if (tensor->type != GGML_TYPE_F32) {
        throw std::runtime_error("only f32 rows can be restored narrowed");
    }

    if (type == GGML_TYPE_BF16) {
        if (size % ggml_type_size(type) != 0) {
            throw std::runtime_error("a bf16 state row is not a whole number of elements");
        }

        return size / ggml_type_size(type) * sizeof(float);
    }

    if (type == GGML_TYPE_F8_E4M3) {
        const size_t row_st = llama_io_f8_row_stored(llama_io_f8_row_src(tensor));
        llama_io_f8_checked(tensor, size, row_st, "read");

        return size / row_st * tensor->nb[1];
    }

    throw std::runtime_error("a state's rows can only be restored as bf16 or f8_e4m3");
}

bool llama_io_type_widenable(const ggml_tensor * tensor, ggml_type type) {
    if (tensor->type == type) {
        return true;
    }

    return tensor->type == GGML_TYPE_F32 && (type == GGML_TYPE_BF16 || type == GGML_TYPE_F8_E4M3);
}

size_t llama_io_row_stored(const ggml_tensor * tensor, ggml_type type) {
    if (type == tensor->type) {
        return tensor->nb[1];
    }

    if (tensor->type != GGML_TYPE_F32) {
        throw std::runtime_error("only f32 rows can be stored narrowed");
    }

    if (type == GGML_TYPE_BF16) {
        return ggml_type_size(type); // one element
    }

    if (type == GGML_TYPE_F8_E4M3) {
        return llama_io_f8_row_stored(llama_io_f8_row_src(tensor));
    }

    throw std::runtime_error("a state's rows can only be stored as bf16 or f8_e4m3");
}

size_t llama_io_row_loaded(const ggml_tensor * tensor, ggml_type type) {
    if (type == tensor->type) {
        return tensor->nb[1];
    }

    if (tensor->type != GGML_TYPE_F32) {
        throw std::runtime_error("only f32 rows can be restored narrowed");
    }

    if (type == GGML_TYPE_BF16) {
        return sizeof(float); // one element
    }

    if (type == GGML_TYPE_F8_E4M3) {
        return llama_io_f8_row_src(tensor);
    }

    throw std::runtime_error("a state's rows can only be restored as bf16 or f8_e4m3");
}

void llama_io_narrow(const ggml_tensor * tensor, ggml_type type, const void * src, size_t size, void * dst) {
    if (!llama_io_type_widenable(tensor, type) || type == tensor->type) {
        GGML_ABORT("%s: an f32 state row cannot be stored as %s", __func__, ggml_type_name(type));
    }

    if (type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(static_cast<const float *>(src), static_cast<ggml_bf16_t *>(dst), size / sizeof(float));
        return;
    }

    const size_t row_src  = llama_io_f8_row_src(tensor);
    const size_t n_elem   = row_src / sizeof(float);
    const size_t row_st   = llama_io_f8_row_stored(row_src);

    llama_io_f8_checked(tensor, size, row_src, "write");

    const ggml_from_float_t to_f8 = ggml_get_type_traits(GGML_TYPE_F8_E4M3)->from_float_ref;

    std::vector<float> scaled(n_elem);

    for (size_t row = 0; row * row_src < size; ++row) {
        const float * in = static_cast<const float *>(src) + row * n_elem;
        uint8_t *     out = static_cast<uint8_t *>(dst) + row * row_st;

        float absmax = 0.0f;
        for (size_t i = 0; i < n_elem; ++i) {
            const float v = fabsf(in[i]);
            if (v > absmax) {
                absmax = v;
            }
        }

        // a row with nothing in it has no scale to carry: write 0 and no bytes, which reads back as zeros. The
        // bound is well above any state value and below where a scale would go denormal, whose reciprocal
        // overflows and turns the rest of the row into NaN
        const float scale = absmax > 1e-30f ? absmax / LLAMA_IO_F8_MAX : 0.0f;
        std::memcpy(out, &scale, sizeof(scale));

        if (scale == 0.0f) {
            std::memset(out + sizeof(scale), 0, n_elem);
            continue;
        }

        const float inv = 1.0f / scale;
        for (size_t i = 0; i < n_elem; ++i) {
            scaled[i] = in[i] * inv;
        }

        to_f8(scaled.data(), out + sizeof(scale), (int64_t) n_elem);
    }
}

void llama_io_widen(const ggml_tensor * tensor, ggml_type type, const void * src, size_t size, void * dst) {
    if (!llama_io_type_widenable(tensor, type) || type == tensor->type) {
        GGML_ABORT("%s: a state row tagged %s cannot widen into %s", __func__, ggml_type_name(type),
                ggml_type_name(tensor->type));
    }

    if (type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row(static_cast<const ggml_bf16_t *>(src), static_cast<float *>(dst),
                size / ggml_type_size(GGML_TYPE_BF16));
        return;
    }

    const size_t row_src = llama_io_f8_row_src(tensor);
    const size_t n_elem  = row_src / sizeof(float);
    const size_t row_st  = llama_io_f8_row_stored(row_src);

    llama_io_f8_checked(tensor, size, row_st, "read");

    const ggml_to_float_t from_f8 = ggml_get_type_traits(GGML_TYPE_F8_E4M3)->to_float;

    for (size_t row = 0; row * row_st < size; ++row) {
        const uint8_t * in = static_cast<const uint8_t *>(src) + row * row_st;
        float *         out = static_cast<float *>(dst) + row * n_elem;

        float scale;
        std::memcpy(&scale, in, sizeof(scale));

        from_f8(in + sizeof(scale), out, (int64_t) n_elem);

        if (scale != 0.0f) {
            for (size_t i = 0; i < n_elem; ++i) {
                out[i] *= scale;
            }
        }
    }
}

void llama_io_write_i::write_string(const std::string & str) {
    uint32_t str_size = str.size();

    write(&str_size,  sizeof(str_size));
    write(str.data(), str_size);
}

void llama_io_read_i::read_string(std::string & str) {
    uint32_t str_size;
    read(&str_size, sizeof(str_size));

    std::vector<char> buf(str_size);
    read(buf.data(), str_size);

    str.assign(buf.data(), str_size);
}
