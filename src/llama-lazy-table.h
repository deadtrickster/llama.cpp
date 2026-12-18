#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

struct ggml_tensor;

// LLAMA_LAZY_DIRECT selects how the rows of a lazily read tensor reach memory:
//   unset or 0 - mmap through the page cache (the default)
//   1, direct  - O_DIRECT reads into an anonymous mirror, the rows never enter the page cache
//   drop       - mmap, then the pages of old rows are dropped from the page cache
enum llama_lazy_table_mode {
    LLAMA_LAZY_TABLE_MMAP,
    LLAMA_LAZY_TABLE_DIRECT,
    LLAMA_LAZY_TABLE_DROP,
};

llama_lazy_table_mode llama_lazy_table_mode_from_env();

const char * llama_lazy_table_mode_name(llama_lazy_table_mode mode);

// one lazily read tensor: fill() is handed the rows of a ubatch before the graph reads them
struct llama_lazy_table {
    // direct: reserves an anonymous mirror of the tensor bytes [offs, offs + size) of the file; nullptr when the
    // file cannot be read with direct I/O, and the tensor then stays mmap'd
    static std::unique_ptr<llama_lazy_table> create_direct(const std::string & path, size_t offs, size_t size, const std::string & name);

    // drop: the tensor stays mmap'd at data
    static std::unique_ptr<llama_lazy_table> create_drop(const std::string & path, size_t offs, size_t size, const std::string & name);

    virtual ~llama_lazy_table();

    // where the tensor is allocated: the mirror in direct mode, nullptr in drop mode (the mapping decides)
    virtual void * mirror() const = 0;

    // ties the table to the tensor, so llama_lazy_table_fill() finds it; data is where the tensor lives
    void attach(const ggml_tensor * tensor, void * data);

    // the rows the next graph gathers; returns once they are readable at their address in the tensor
    virtual void fill(const int32_t * rows, size_t n_rows) = 0;

protected:
    llama_lazy_table(const std::string & path, size_t offs, size_t size, const std::string & name);

    std::string path;
    size_t      offs; // of the tensor in the file
    size_t      size;
    std::string name;

    const ggml_tensor * tensor = nullptr;
    uint8_t           * data   = nullptr;
};

// fills the rows when the tensor has a table; false when it has none and the caller falls back to readahead
bool llama_lazy_table_fill(const ggml_tensor * tensor, const int32_t * rows, size_t n_rows);
