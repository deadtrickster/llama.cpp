#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <string>

struct ggml_tensor;

// the bytes `size` of `tensor`'s rows take when they are stored as `type`. Only f32 rows narrow: the recurrent
// state of a hybrid model is f32 in memory, and the disk tier stores it as bf16 (half) or f8_e4m3 (a quarter)
size_t llama_io_stored_size(const ggml_tensor * tensor, size_t size, ggml_type type);

// the read half: `size` bytes stored as `type` are this many bytes of the tensor's own rows
size_t llama_io_loaded_size(const ggml_tensor * tensor, size_t size, ggml_type type);

// whether a section tagged `type` can be widened into `tensor`'s rows. The tag is the record's own claim, so a
// dtype this build cannot widen is refused instead of read as if it were the tensor's
bool llama_io_type_widenable(const ggml_tensor * tensor, ggml_type type);

// one row of a narrowed state: the bytes it takes stored as `type` and the bytes it widens back into, so a reader
// that widens without holding the whole tensor can go a row at a time
size_t llama_io_row_stored(const ggml_tensor * tensor, ggml_type type);
size_t llama_io_row_loaded(const ggml_tensor * tensor, ggml_type type);

// the two directions of that narrowing. `size` is the source byte count going out and the stored byte count
// coming back, which is what each side has in hand. f8_e4m3 is quantized per row of the tensor against that
// row's absmax, and its scale rides in front of the row, so a reader needs nothing but the row size
void llama_io_narrow(const ggml_tensor * tensor, ggml_type type, const void * src, size_t size, void * dst);
void llama_io_widen (const ggml_tensor * tensor, ggml_type type, const void * src, size_t size, void * dst);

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
