#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <string>

struct ggml_tensor;

// the bytes `size` of `tensor`'s rows take when they are stored as `type`. Only f32 rows narrow to bf16: the
// recurrent state of a hybrid model is f32 in memory, and bf16 is what the disk tier wants in the record
size_t llama_io_stored_size(const ggml_tensor * tensor, size_t size, ggml_type type);

// the read half: `size` bytes stored as `type` are this many bytes of the tensor's own rows
size_t llama_io_loaded_size(const ggml_tensor * tensor, size_t size, ggml_type type);

// the two directions of that narrowing, over `size` bytes of the source
void llama_io_narrow(const void * src, size_t size, void * dst);
void llama_io_widen (const void * src, size_t size, void * dst);

class llama_io_write_i {
public:
    llama_io_write_i() = default;
    virtual ~llama_io_write_i() = default;

    virtual void write(const void * src, size_t size) = 0;
    virtual void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    // the same rows stored as `type`, which is how a state saves half its bytes. `size` is the source byte count,
    // so a reader needs no arithmetic beyond the type the writer named
    virtual void write_tensor_as(ggml_tensor * tensor, size_t offset, size_t size, ggml_type type) = 0;

    virtual bool layout_only() const { return false; }

    // bytes written so far
    virtual size_t n_bytes() = 0;

    void write_string(const std::string & str);
};

class llama_io_read_i {
public:
    llama_io_read_i() = default;
    virtual ~llama_io_read_i() = default;

    virtual void read(void * dst, size_t size) = 0;
    virtual void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    // the read half of write_tensor_as: `size` bytes stored as `type`, widened into the tensor's own type
    virtual void read_tensor_as(ggml_tensor * tensor, size_t offset, size_t size, ggml_type type) = 0;

    // drop tensor data that has been read but not yet applied (e.g. when a restore fails)
    virtual void discard() {}

    // bytes read so far
    virtual size_t n_bytes() = 0;

    void read_string(std::string & str);
};
