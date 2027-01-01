#pragma once

#include "llama.h"
#include "llama-cparams.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <set>
#include <type_traits>
#include <vector>

#if defined(__GNUC__)
#    define LLAMA_ATTRIBUTE_NOINLINE __attribute__((noinline))
#else
#    define LLAMA_ATTRIBUTE_NOINLINE
#endif

#if defined(_MSC_VER)
#    include <intrin.h>
#endif

// index of the lowest set bit, x != 0
static inline int ctz64(uint64_t x) {
#if defined(_MSC_VER)
    unsigned long i;
#if defined(_WIN64)
    _BitScanForward64(&i, x);
    return (int) i;
#else
    if (_BitScanForward(&i, (unsigned long) x)) {
        return (int) i;
    }
    _BitScanForward(&i, (unsigned long) (x >> 32));
    return (int) i + 32;
#endif
#else
    return __builtin_ctzll(x);
#endif
}

// index of the highest set bit counted from bit 63, x != 0
static inline int clz64(uint64_t x) {
#if defined(_MSC_VER)
    unsigned long i;
#if defined(_WIN64)
    _BitScanReverse64(&i, x);
    return 63 - (int) i;
#else
    if (_BitScanReverse(&i, (unsigned long) (x >> 32))) {
        return 31 - (int) i;
    }
    _BitScanReverse(&i, (unsigned long) x);
    return 63 - (int) i;
#endif
#else
    return __builtin_clzll(x);
#endif
}

struct llama_kv_cell_ext {
    // 2D spatial positions, typically used for M-RoPE
    llama_pos x = 0;
    llama_pos y = 0;

    // when tok = LLAMA_TOKEN_NULL when the cell is produced by embedding input (i.e. multimodal)
    // use case: n-gram embeddings hash
    llama_token tok = LLAMA_TOKEN_NULL;

    // return true if the current 2D spatial position is greater than other
    bool is_2d_gt(llama_pos ox, llama_pos oy) const {
        return (y > oy) || (y == oy && x > ox);
    }

    void reset() {
        static_assert(std::is_trivially_copyable_v<llama_kv_cell_ext>);

        *this = llama_kv_cell_ext{};
    }
};

// the data of one slice of a ubatch, used to build the cell rows of the kv_rows attention (see ggml_flash_attn_ext_rows)
struct llama_kv_rows_slice {
    std::vector<llama_seq_id> seq_ids; // the sequences whose cells form the list of the slice

    // min position of the cells that are not masked by the SWA (-1 if all cells are kept)
    llama_pos p_min = -1;
};

// fixed-size node slab for the seq_pos sets: freed nodes go to a free list and are reused, so steady-state
// serving never reaches the heap. The first chunk holds one node per cell; more only when cells are shared.
class llama_kv_node_pool {
public:
    void * alloc(size_t size, size_t align) {
        if (free_head) {
            void * p = free_head;
            std::memcpy(&free_head, p, sizeof(void *));
            return p;
        }

        if (node_size == 0) {
            node_size = (std::max(size, sizeof(void *)) + align - 1)/align*align;
        }
        assert(size <= node_size && align <= __STDCPP_DEFAULT_NEW_ALIGNMENT__);

        if (bump == bump_end) {
            grow();
        }

        void * p = bump;
        bump += node_size;
        return p;
    }

    void free(void * p) {
        std::memcpy(p, &free_head, sizeof(void *));
        free_head = p;
    }

    // drop every chunk; call only when no node is live
    void release(size_t n_nodes_hint) {
        chunks.clear();
        bump      = nullptr;
        bump_end  = nullptr;
        free_head = nullptr;
        hint      = n_nodes_hint;
        bytes     = 0;
    }

    size_t get_hint() const {
        return hint;
    }

    // [mem-plan] the slab as it stands now, for a memory plan that counts what a pool costs beside its buffers.
    // A pool that has not handed out a node yet holds nothing and will take hint nodes at its first one
    size_t get_bytes() const {
        return bytes;
    }

private:
    void grow() {
        const size_t n = chunks.empty() ? std::max<size_t>(hint, 64) : std::max<size_t>(hint/8, 1024);

        chunks.emplace_back(new std::byte[n*node_size]);
        bytes      += n*node_size;
        bump     = chunks.back().get();
        bump_end = bump + n*node_size;
    }

    size_t hint      = 0;
    size_t node_size = 0;
    size_t bytes     = 0;   // every chunk together

    std::vector<std::unique_ptr<std::byte[]>> chunks;

    std::byte * bump      = nullptr;
    std::byte * bump_end  = nullptr;
    void      * free_head = nullptr;
};

template <typename T>
struct llama_kv_pool_allocator {
    using value_type = T;

    using propagate_on_container_copy_assignment = std::false_type;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap            = std::true_type;
    using is_always_equal                        = std::false_type;

    llama_kv_node_pool * pool = nullptr;

    llama_kv_pool_allocator() = default;
    explicit llama_kv_pool_allocator(llama_kv_node_pool * pool) : pool(pool) {}

    template <typename U>
    llama_kv_pool_allocator(const llama_kv_pool_allocator<U> & other) : pool(other.pool) {}

    T * allocate(size_t n) {
        assert(n == 1 && pool != nullptr);
        GGML_UNUSED(n);
        return static_cast<T *>(pool->alloc(sizeof(T), alignof(T)));
    }

    void deallocate(T * p, size_t) {
        pool->free(p);
    }

    template <typename U>
    bool operator==(const llama_kv_pool_allocator<U> & other) const {
        return pool == other.pool;
    }

    template <typename U>
    bool operator!=(const llama_kv_pool_allocator<U> & other) const {
        return pool != other.pool;
    }
};

// the per-sequence (pos, cell) sets of one cells object, all drawing nodes from one slab
class llama_kv_seq_pos_sets {
public:
    using value_t = std::pair<llama_pos, uint32_t>;
    using set_t   = std::set<value_t, std::less<value_t>, llama_kv_pool_allocator<value_t>>;

    llama_kv_seq_pos_sets() : pool(std::make_unique<llama_kv_node_pool>()) {
        for (auto & sp : sets) {
            sp = set_t(llama_kv_pool_allocator<value_t>(pool.get()));
        }
    }

    llama_kv_seq_pos_sets(const llama_kv_seq_pos_sets & other) : llama_kv_seq_pos_sets() {
        *this = other;
    }

    // copies the elements into this object's own slab
    llama_kv_seq_pos_sets & operator=(const llama_kv_seq_pos_sets & other) {
        if (this != &other) {
            for (auto & sp : sets) {
                sp.clear();
            }
            pool->release(other.pool->get_hint());
            for (size_t s = 0; s < sets.size(); ++s) {
                sets[s] = other.sets[s];
            }
        }
        return *this;
    }

    llama_kv_seq_pos_sets(llama_kv_seq_pos_sets && other) noexcept : llama_kv_seq_pos_sets() {
        swap(other);
    }

    llama_kv_seq_pos_sets & operator=(llama_kv_seq_pos_sets && other) noexcept {
        swap(other);
        return *this;
    }

    void swap(llama_kv_seq_pos_sets & other) noexcept {
        std::swap(pool, other.pool);
        for (size_t s = 0; s < sets.size(); ++s) {
            sets[s].swap(other.sets[s]);
        }
    }

    set_t & operator[](size_t s) {
        return sets[s];
    }

    const set_t & operator[](size_t s) const {
        return sets[s];
    }

    // true when no sequence holds a node: every node is free, so the slab may be trimmed to the pool size
    bool empty() const {
        for (const auto & sp : sets) {
            if (!sp.empty()) {
                return false;
            }
        }
        return true;
    }

    // every node is back to the slab once the sets are cleared: the chunk(s) grown for shared cells go and the
    // slab is back to the pool's own size, which is what the next grow() allocates again
    void clear() {
        for (auto & sp : sets) {
            sp.clear();
        }
        pool->release(pool->get_hint());
    }

    // empty every set and size the slab for a new cell count
    void reset_capacity(uint32_t n_cells) {
        clear();
        pool->release(n_cells);
    }

    // [mem-plan] the slab: what it holds, or one node per cell it is sized for (a set node: three pointers, a
    // colour and the value, to the alignment of a pointer)
    size_t bytes() const {
        if (pool->get_bytes() > 0) {
            return pool->get_bytes();
        }
        const size_t node = (3 * sizeof(void *) + sizeof(int32_t) + sizeof(value_t) + sizeof(void *) - 1) / sizeof(void *) * sizeof(void *);
        return pool->get_hint() * node;
    }

private:
    // declared before the sets, so the sets return their nodes before the slab goes away
    std::unique_ptr<llama_kv_node_pool> pool;

    std::array<set_t, LLAMA_MAX_SEQ> sets;
};

// meta information about KV cells that can be part of multiple sequences at the same time
// TODO: add unit tests
class llama_kv_cells {
public:
    using seq_set_t = std::bitset<LLAMA_MAX_SEQ>;

    // incremented by every mutating method, so a consumer can memoize work derived from the
    // cell state (the pooled-indexer scan is O(n_kv) per decode step otherwise) and redo it
    // only when the cells actually changed
    uint64_t generation() const {
        return gen;
    }

    // drawn from one process-wide counter so no two states of any cells object share a value;
    // a memo keyed on it cannot be fooled by an object that was replaced wholesale
    // (llama_kv_cache: cells = std::move(cells_new)) and happened to reach the same count
    static uint64_t next_generation() {
        static std::atomic<uint64_t> counter{0};
        return ++counter;
    }

    void reset() {
        gen = next_generation();
        for (uint32_t i = 0; i < pos.size(); ++i) {
            pos[i]   = -1;
            ext[i].reset();
            shift[i] =  0;
            seq[i].reset();
        }

        has_shift = false;

        std::fill(used_bits.begin(), used_bits.end(), 0);
        used_n  = 0;
        used_lo = 0;
        used_hi = 0;

        seq_pos.clear();

        for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
            std::vector<uint64_t>().swap(seq_bits[s]);
        }
    }

    void reset_shift() {
        gen = next_generation();
        has_shift = false;

        for (uint32_t i = 0; i < shift.size(); ++i) {
            shift[i] = 0;
        }
    }

    uint32_t size() const {
        return pos.size();
    }

    void resize(uint32_t n) {
        gen = next_generation();
        pos.resize(n);
        ext.resize(n);
        shift.resize(n);
        seq.resize(n);

        used_bits.assign((n + 63)/64, 0);

        seq_pos.reset_capacity(n);

        // a cleared vector keeps its capacity: the bitset of every id is dropped here and allocated again at the
        // new pool's size on the first cell of the id (seq_pos_inc), never at the old pool's
        for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
            std::vector<uint64_t>().swap(seq_bits[s]);
        }

        reset();
    }

    // [mem-plan] the heap this holds beside the cells' buffers, a few hundred bytes per cell: the plan that sizes a
    // pool from memory counts them as the cells' host cost, seq_bits (one bit per cell per live id) included
    size_t bytes() const {
        size_t bits = 0;
        for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
            bits += seq_bits[s].capacity() * sizeof(uint64_t);
        }
        return pos.capacity() * sizeof(llama_pos)
             + ext.capacity() * sizeof(llama_kv_cell_ext)
             + shift.capacity() * sizeof(llama_pos)
             + seq.capacity() * sizeof(seq_set_t)
             + used_bits.capacity() * sizeof(uint64_t)
             + seq_pos.bytes()
             + bits;
    }

    bool is_empty(uint32_t i) const {
        assert(i < pos.size());
        assert((pos[i] < 0 && pos[i] == -1) || pos[i] >= 0);

        return pos[i] == -1;
    }

    uint32_t get_used() const {
        return used_n;
    }

    // the index of the first cell that is used
    // return 0 if no cells are used
    uint32_t used_min() const {
        return used_lo;
    }

    // the index of the last cell that is used + 1
    // return 0 if no cells are used
    uint32_t used_max_p1() const {
        return used_hi;
    }

    bool get_has_shift() const {
        return has_shift;
    }

    // move cell isrc to idst (used during defrag)
    //void mv(uint32_t isrc, uint32_t idst) {
    //    assert(isrc < pos.size());
    //    assert(idst < pos.size());

    //    assert(pos[idst] == -1);
    //    assert(pos[isrc] != -1);

    //    pos  [idst] = pos  [isrc];
    //    shift[idst] = shift[isrc];
    //    seq  [idst] = seq  [isrc];

    //    pos  [isrc] = -1;
    //    shift[isrc] =  0;
    //    seq  [isrc].reset();

    //    used_erase (isrc);
    //    used_insert(idst);
    //}

    // copy the state of cells [i, i + n) (used for save/restore the state of the cells)
    llama_kv_cells cp(uint32_t i, uint32_t n) const {
        assert(i + n <= pos.size());

        llama_kv_cells res;

        res.resize(n);

        for (uint32_t j = 0; j < n; ++j) {
            const auto idx = i + j;

            res.pos[j] = pos[idx];
            res.ext[j] = ext[idx];
            res.seq[j] = seq[idx];

            assert(shift[idx] == 0);
        }

        return res;
    }

    // copy the state of cells [idxs[0], idxs[1], ..., idxs[idxs.size() - 1])
    template <typename V>
    llama_kv_cells cp(const V & idxs) const {
        llama_kv_cells res;

        res.resize(idxs.size());

        for (uint32_t j = 0; j < idxs.size(); ++j) {
            const auto idx = idxs[j];

            res.pos[j] = pos[idx];
            res.ext[j] = ext[idx];
            res.seq[j] = seq[idx];

            assert(shift[idx] == 0);
        }

        return res;
    }

    // the per-cell fields cp(idxs) keeps, without a whole cells object: that one carries LLAMA_MAX_SEQ
    // sets and vectors (~43 KB) and prepare() built and reset one per ubatch per stream
    struct snapshot {
        std::vector<llama_pos>         pos;
        std::vector<llama_kv_cell_ext> ext;
        std::vector<seq_set_t>         seq;
    };

    template <typename V>
    void cp(const V & idxs, snapshot & res) const {
        res.pos.resize(idxs.size());
        res.ext.resize(idxs.size());
        res.seq.resize(idxs.size());

        for (uint32_t j = 0; j < idxs.size(); ++j) {
            const auto idx = idxs[j];

            res.pos[j] = pos[idx];
            res.ext[j] = ext[idx];
            res.seq[j] = seq[idx];

            assert(shift[idx] == 0);
        }
    }

    // same as set(idxs, other) for a snapshot taken by cp(idxs, res)
    template <typename V>
    void set(const V & idxs, const snapshot & other) {
        gen = next_generation();
        assert(idxs.size() == other.pos.size());

        for (uint32_t j = 0; j < other.pos.size(); ++j) {
            const auto idx = idxs[j];

            if (pos[idx] == -1 && other.pos[j] != -1) {
                used_insert(idx);
            }

            if (pos[idx] != -1 && other.pos[j] == -1) {
                used_erase(idx);
            }

            if (pos[idx] != -1) {
                seq_pos_rm(idx);
            }

            pos[idx] = other.pos[j];
            ext[idx] = other.ext[j];
            seq[idx] = other.seq[j];

            if (pos[idx] != -1) {
                seq_pos_add(idx);
            }

            assert(shift[idx] == 0);
        }
    }

    // set the state of cells [i, i + other.pos.size()) (used for save/restore the state of the cells)
    void set(uint32_t i, const llama_kv_cells & other) {
        gen = next_generation();
        assert(i + other.pos.size() <= pos.size());

        for (uint32_t j = 0; j < other.pos.size(); ++j) {
            const auto idx = i + j;

            if (pos[idx] == -1 && other.pos[j] != -1) {
                used_insert(idx);
            }

            if (pos[idx] != -1 && other.pos[j] == -1) {
                used_erase(idx);
            }

            if (pos[idx] != -1) {
                seq_pos_rm(i + j);
            }

            pos[idx] = other.pos[j];
            ext[idx] = other.ext[j];
            seq[idx] = other.seq[j];

            if (pos[idx] != -1) {
                seq_pos_add(i + j);
            }

            assert(shift[idx] == 0);
        }
    }

    // set the state of cells [idxs[0], idxs[1], ..., idxs[idxs.size() - 1])
    template <typename V>
    void set(const V & idxs, const llama_kv_cells & other) {
        gen = next_generation();
        assert(idxs.size() == other.pos.size());

        for (uint32_t j = 0; j < other.pos.size(); ++j) {
            const auto idx = idxs[j];

            if (pos[idx] == -1 && other.pos[j] != -1) {
                used_insert(idx);
            }

            if (pos[idx] != -1 && other.pos[j] == -1) {
                used_erase(idx);
            }

            if (pos[idx] != -1) {
                seq_pos_rm(idx);
            }

            pos[idx] = other.pos[j];
            ext[idx] = other.ext[j];
            seq[idx] = other.seq[j];

            if (pos[idx] != -1) {
                seq_pos_add(idx);
            }

            assert(shift[idx] == 0);
        }
    }

    // clear a non-empty cell
    void rm(uint32_t i) {
        gen = next_generation();
        assert(i < pos.size());
        assert(pos[i] != -1);

        seq_pos_rm(i);
        seq[i].reset();

        pos[i] = -1;
        ext[i].reset();
        shift[i] = 0;

        used_erase(i);
    }

    // note: call only if the cell has seq_id
    // return true if the cell becomes empty
    bool seq_rm(uint32_t i, llama_seq_id seq_id) {
        gen = next_generation();
        assert(i < pos.size());
        assert(seq[i].test(seq_id));
        assert(pos[i] != -1);
        assert(seq_id >= 0);

        seq[i].reset(seq_id);
        seq_pos_dec(seq_id, i);

        if (seq[i].none()) {
            pos[i] = -1;
            ext[i].reset();
            shift[i] = 0;

            used_erase(i);

            return true;
        }

        return false;
    }

    // free the bitset of every sequence id that holds no cells any more: an id churn (or a pool shrink) leaves
    // nothing allocated, and the next cell of the id allocates its bitset at the current pool size again
    void release_empty_seq_bits() {
        for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq_pos[s].empty() && !seq_bits[s].empty()) {
                std::vector<uint64_t>().swap(seq_bits[s]);
            }
        }
    }

    // remove seq_id from its cells at positions in [p0, p1)
    // return the lowest index of a cell that becomes empty, or size() if none does
    uint32_t seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        uint32_t res = size();

        const auto & sp = seq_pos[seq_id];
        for (auto it = sp.lower_bound({ p0, 0 }); it != sp.end() && it->first < p1; ) {
            const uint32_t i = it->second;
            ++it; // advance first: seq_rm(i, seq_id) erases this entry from sp

            if (seq_rm(i, seq_id)) {
                res = std::min(res, i);
            }
        }

        if (seq_pos[seq_id].empty()) {
            std::vector<uint64_t>().swap(seq_bits[seq_id]);
        }

        // the last sequence is gone: every node is free, so the chunks grown for shared cells go with it and the
        // slab is back to one node per cell of the pool
        if (seq_pos.empty()) {
            seq_pos.reset_capacity(size());
        }

        return res;
    }

    // return true if the cell becomes empty (i.e. it did not contain seq_id before the call)
    bool seq_keep(uint32_t i, llama_seq_id seq_id) {
        gen = next_generation();
        assert(i < pos.size());

        if (seq[i].test(seq_id)) {
            seq_pos_rm(i);
            seq[i].reset();

            seq[i].set(seq_id);
            seq_pos_inc(seq_id, i);

            return false;
        }

        if (seq[i].any()) {
            seq_pos_rm(i);
            seq[i].reset();

            pos[i] = -1;
            ext[i].reset();
            shift[i] = 0;

            used_erase(i);

            return true;
        }

        assert(pos[i] == -1);

        return false;
    }

    // number of different sequences in the cell
    int seq_count(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return seq[i].count();
    }

    // the full set of sequences this cell is visible to
    const seq_set_t & seq_get_all(uint32_t i) const {
        assert(i < pos.size());

        return seq[i];
    }

    // check if the cell contains seq_id
    bool seq_has(uint32_t i, llama_seq_id seq_id) const {
        assert(i < pos.size());
        assert(seq_id >= 0);

        return seq[i].test(seq_id);
    }

    // the (pos, cell) pairs of sequence seq_id, ordered by position
    const llama_kv_seq_pos_sets::set_t & seq_pos_get(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        return seq_pos[seq_id];
    }

    // the token of the cell of sequence seq_id at the largest position <= p
    // when several cells share that position, the one with the highest index wins
    // return LLAMA_TOKEN_NULL if the sequence has no cell at or before p
    // note: used by n-gram input embeddings to recover the tokens preceding a ubatch
    llama_token seq_pos_tok_le(llama_seq_id seq_id, llama_pos p) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        const auto & sp = seq_pos[seq_id];

        auto it = sp.upper_bound({ p, std::numeric_limits<uint32_t>::max() });
        if (it == sp.begin()) {
            return LLAMA_TOKEN_NULL;
        }

        return ext[(--it)->second].tok;
    }

    // note: call only if the cell is not empty and the seq_id is not in the cell
    void seq_add(uint32_t i, llama_seq_id seq_id) {
        gen = next_generation();
        assert(i < pos.size());
        assert(pos[i] != -1);
        assert(!seq[i].test(seq_id));

        seq[i].set(seq_id);
        seq_pos_inc(seq_id, i);
    }

    // return the sequence id of this cell
    // note: call only for cells with exactly one sequence
    llama_seq_id seq_get(uint32_t i) const {
        assert(seq[i].count() == 1);

        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                return s;
            }
        }

        return -1;
    }

    // number of cells that contain seq_id
    uint32_t seq_n_cells(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        return seq_pos[seq_id].size();
    }

    // number of cells that contain seq_id at a position >= p_min
    uint32_t seq_n_cells(llama_seq_id seq_id, llama_pos p_min) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        const auto & sp = seq_pos[seq_id];

        return std::distance(sp.lower_bound({ p_min, 0 }), sp.end());
    }

    // list cells in position order for a single sequence, in cell order for a union of sequences
    // one list of max `n_per_seq` for each slice, padded with -1
    // the cells of slice s at a position below slices[s].p_min are skipped
    LLAMA_ATTRIBUTE_NOINLINE
    void get_seq_cells(const std::vector<llama_kv_rows_slice> & slices, int32_t * data, int64_t n_per_seq) const {
        get_seq_cells(slices.data(), (int64_t) slices.size(), data, n_per_seq);
    }

    // the first n_slices entries of slices, so a caller can keep a scratch array that only grows
    LLAMA_ATTRIBUTE_NOINLINE
    void get_seq_cells(const llama_kv_rows_slice * slices, int64_t n_slices, int32_t * data, int64_t n_per_seq) const {
        assert(n_slices >= 1);

        const uint32_t n_words = (used_max_p1() + 63)/64;

        for (int64_t s = 0; s < n_slices; ++s) {
            const llama_pos pm = slices[s].p_min;

            int32_t * dst = data + s*n_per_seq;
            int32_t * end = dst + n_per_seq;

            // reusing a freed cell must not change the order of the attention sum
            if (slices[s].seq_ids.size() == 1) {
                const llama_seq_id seq_id = slices[s].seq_ids.front();
                const auto & sp = seq_pos[seq_id];

                std::fill(dst, end, -1);
                if (sp.empty()) {
                    continue;
                }

                const llama_pos base = sp.begin()->first;
                bool dense = base >= pm && int64_t(sp.rbegin()->first) - base + 1 == int64_t(sp.size());
                if (dense) {
                    GGML_ASSERT(sp.size() <= (size_t) n_per_seq);
                    const auto & bits = seq_bits[seq_id];
                    for (uint32_t w = 0; w < n_words; ++w) {
                        for (uint64_t b = bits[w]; b != 0; b &= b - 1) {
                            const int32_t i = 64*w + ctz64(b);
                            const int32_t j = pos[i] - base;
                            dense &= dst[j] < 0;
                            dst[j] = i;
                        }
                    }
                }

                // gaps and repeated positions can cancel out in the range check above
                if (!dense) {
                    for (auto it = sp.lower_bound({ pm, 0 }); it != sp.end(); ++it) {
                        GGML_ASSERT(dst < end);
                        *dst++ = it->second;
                    }
                }
                continue;
            }

            for (uint32_t w = 0; w < n_words; ++w) {
                uint64_t word = 0;
                for (const llama_seq_id seq_id : slices[s].seq_ids) {
                    const auto & bits = seq_bits[seq_id];
                    if (w < bits.size()) {
                        word |= bits[w];
                    }
                }

                for (uint64_t b = word; b != 0; b &= b - 1) {
                    const int32_t i = 64*w + ctz64(b);
                    if (pos[i] >= pm) {
                        GGML_ASSERT(dst < end);
                        *dst++ = i;
                    }
                }
            }

            std::fill(dst, end, -1);
        }
    }

    // the minimum position of sequence seq_id currently present in any of the cells
    // return -1 if the sequence is not present
    llama_pos seq_pos_min(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        if (seq_pos[seq_id].empty()) {
            return -1;
        }

        return seq_pos[seq_id].begin()->first;
    }

    // the maximum position of sequence seq_id currently present in any of the cells
    // return -1 if the sequence is not present
    llama_pos seq_pos_max(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        if (seq_pos[seq_id].empty()) {
            return -1;
        }

        return seq_pos[seq_id].rbegin()->first;
    }

    // note: call only if the cell is not empty
    llama_pos pos_get(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return pos[i];
    }

    const llama_kv_cell_ext & ext_get(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return ext[i];
    }

    // note: call only if the cell is not empty
    llama_pos get_shift(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return shift[i];
    }

    // check if a cell is not empty and its position is within [p0, p1)
    bool pos_in(uint32_t i, llama_pos p0, llama_pos p1) const {
        assert(i < pos.size());

        return pos[i] >= p0 && pos[i] < p1;
    }

    // set the position of an empty cell
    // does not modify "has_shift"
    // note: call only if the cell is empty
    void pos_set(uint32_t i, llama_pos p) {
        gen = next_generation();
        assert(i < pos.size());
        assert(pos[i] == -1);
        assert(seq[i].none());

        pos[i] = p;

        used_insert(i);
    }

    void ext_set(uint32_t i, llama_kv_cell_ext p) {
        gen = next_generation();
        assert(i < ext.size());
        ext[i] = p;
    }

    // pos[i] = pos[i] + d
    // sets "has_shift" to true
    // note: call only if the cell is not empty
    bool pos_add(uint32_t i, llama_pos d) {
        gen = next_generation();
        assert(i < pos.size());
        assert(pos[i] != -1);

        seq_pos_rm(i);

        pos[i]   += d;
        shift[i] += d;

        has_shift = true;

        if (pos[i] < 0) {
            seq[i].reset();
            pos[i] = -1;
            shift[i] = 0;

            used_erase(i);

            return true;
        }

        seq_pos_add(i);

        return false;
    }

    // pos[i] = pos[i] / d
    // sets "has_shift" to true
    // note: call only if the cell is not empty
    void pos_div(uint32_t i, int d) {
        gen = next_generation();
        assert(i < pos.size());
        assert(pos[i] != -1);

        const llama_pos p_old = pos[i];

        seq_pos_rm(i);

        pos[i]   /= d;
        shift[i] += p_old - pos[i];

        seq_pos_add(i);

        has_shift = true;
    }

private:
    uint64_t gen = 0;

    bool has_shift = false;

    // bit i is set if cell i is used (i.e. pos[i] != -1, allowed to not have any seq_id)
    // with the count and the exact [used_lo, used_hi) range kept alongside, so no query scans
    std::vector<uint64_t> used_bits;
    uint32_t used_n  = 0;
    uint32_t used_lo = 0;
    uint32_t used_hi = 0;

    std::vector<llama_pos> pos;

    // stores extra info per cell
    std::vector<llama_kv_cell_ext> ext;

    // this array accumulates any applied shifts to the pos array since the last reset_shift() call
    // this is used to queue multiple updates to the pos array, which in the end can be applied in one go:
    //
    //   cells.pos_add(x, shift_x);
    //   cells.pos_div(y, shift_y);
    //   ...
    //
    //   if (cells.has_shift()) {
    //      for (int i = 0; i < n; ++i) {
    //          auto shift_i = cells.get_shift(i);
    //          ...
    //      }
    //      cells.reset_shift();
    //   }
    //
    std::vector<llama_pos> shift;

    // the bitset seq[i] tells us which sequences are currently occupying the i-th cell
    std::vector<seq_set_t> seq;

    // the set seq_pos[s] holds one (pos, cell) pair per cell that carries sequence s, ordered by position
    // this way seq_pos[s].begin() and seq_pos[s].rbegin() give us the min/max positions currently in the cache
    // and upper_bound() on a position finds the nearest cell of the sequence in logarithmic time
    //
    // the cell index is part of the key because a position can occur more than once for the same seq:
    //  - during performing a cache reuse via (rm + add)
    //  - some vision models have input embeddings with repeating positions
    //
    llama_kv_seq_pos_sets seq_pos;

    // bit i of seq_bits[s] is set if cell i carries sequence s (the transpose of `seq`), used to build the cell lists
    // allocated on the first cell of the sequence, so the copies made by cp() never allocate it
    std::vector<uint64_t> seq_bits[LLAMA_MAX_SEQ];

    void used_insert(uint32_t i) {
        uint64_t & w = used_bits[i/64];
        const uint64_t b = 1ull << (i%64);
        if (w & b) {
            return;
        }
        w |= b;

        if (used_n++ == 0) {
            used_lo = i;
            used_hi = i + 1;
        } else {
            used_lo = std::min(used_lo, i);
            used_hi = std::max(used_hi, i + 1);
        }
    }

    // an erase at either end rescans words toward the other end; the range stays exact
    void used_erase(uint32_t i) {
        uint64_t & w = used_bits[i/64];
        const uint64_t b = 1ull << (i%64);
        if (!(w & b)) {
            return;
        }
        w &= ~b;

        if (--used_n == 0) {
            used_lo = 0;
            used_hi = 0;
            return;
        }

        if (i == used_lo) {
            uint32_t k = i/64;
            uint64_t x = used_bits[k] & (~0ull << (i%64));
            while (x == 0) {
                x = used_bits[++k];
            }
            used_lo = 64*k + ctz64(x);
        }

        if (i + 1 == used_hi) {
            uint32_t k = i/64;
            uint64_t x = used_bits[k] & ((1ull << (i%64)) - 1);
            while (x == 0) {
                x = used_bits[--k];
            }
            used_hi = 64*k + (63 - clz64(x)) + 1;
        }
    }

    // helper functions for updating `seq_pos` and `seq_bits`, once cell at a time:

    void seq_pos_dec(llama_seq_id s, uint32_t i) {
        const auto n = seq_pos[s].erase({ pos[i], i });
        assert(n == 1);
        GGML_UNUSED(n);

        seq_bits[s][i/64] &= ~(1ull << (i%64));
    }

    void seq_pos_inc(llama_seq_id s, uint32_t i) {
        seq_pos[s].insert({ pos[i], i });

        if (seq_bits[s].empty()) {
            seq_bits[s].assign((pos.size() + 63)/64, 0);
        }

        seq_bits[s][i/64] |= 1ull << (i%64);
    }

    // remove cell i
    void seq_pos_rm(uint32_t i) {
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                seq_pos_dec(s, i);
            }
        }
    }

    // add cell i
    void seq_pos_add(uint32_t i) {
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                seq_pos_inc(s, i);
            }
        }
    }
};

using llama_kv_cells_vec = std::vector<llama_kv_cells>;
