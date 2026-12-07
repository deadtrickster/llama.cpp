#include "llama-io.h"

#include <stdexcept>
#include <vector>

size_t llama_io_stored_size(const ggml_tensor * tensor, size_t size, ggml_type type) {
    if (tensor->type == type) {
        return size;
    }

    if (tensor->type != GGML_TYPE_F32 || type != GGML_TYPE_BF16) {
        throw std::runtime_error("only f32 rows can be stored as bf16");
    }
    if (size % sizeof(float) != 0) {
        throw std::runtime_error("a bf16 state row is not a whole number of f32 elements");
    }

    return size / sizeof(float) * ggml_type_size(type);
}

size_t llama_io_loaded_size(const ggml_tensor * tensor, size_t size, ggml_type type) {
    if (tensor->type == type) {
        return size;
    }

    if (tensor->type != GGML_TYPE_F32 || type != GGML_TYPE_BF16) {
        throw std::runtime_error("only f32 rows can be stored as bf16");
    }
    if (size % ggml_type_size(type) != 0) {
        throw std::runtime_error("a bf16 state row is not a whole number of elements");
    }

    return size / ggml_type_size(type) * sizeof(float);
}

void llama_io_narrow(const void * src, size_t size, void * dst) {
    ggml_fp32_to_bf16_row(static_cast<const float *>(src), static_cast<ggml_bf16_t *>(dst), size / sizeof(float));
}

void llama_io_widen(const void * src, size_t size, void * dst) {
    ggml_bf16_to_fp32_row(static_cast<const ggml_bf16_t *>(src), static_cast<float *>(dst),
            size / ggml_type_size(GGML_TYPE_BF16));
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
