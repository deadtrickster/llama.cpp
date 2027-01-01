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
#include <utility>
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

// fixed-size chunk storage shared by the per-sequence arrays of one cells object: a chunk holds CHUNK (pos, cell)
// pairs, is handed out from blocks and reused through a free list, so steady state allocates nothing once the pool
// is sized. The first block holds about one chunk per CHUNK entries of the pool plus slack for the head and tail
// chunks of every array; more only when cells are shared between sequences
struct llama_kv_seq_chunk_pool {
    static constexpr uint32_t CHUNK = 256;

    // (pos, cell): trivially copyable, so a chunk moves entries with memmove; convertible to and from std::pair for
    // the callers that keep a plain vector of pairs
    struct value_t {
        llama_pos first  = 0;
        uint32_t  second = 0;

        value_t() = default;
        value_t(llama_pos p, uint32_t c) : first(p), second(c) {}
        value_t(const std::pair<llama_pos, uint32_t> & p) : first(p.first), second(p.second) {}
        operator std::pair<llama_pos, uint32_t>() const { return std::pair<llama_pos, uint32_t>(first, second); }
    };
    static_assert(std::is_trivially_copyable_v<value_t>);

    inline friend bool operator==(const value_t & a, const value_t & b) {
        return a.first == b.first && a.second == b.second;
    }
    inline friend bool operator!=(const value_t & a, const value_t & b) {
        return !(a == b);
    }
    inline friend bool operator==(const value_t & a, const std::pair<llama_pos, uint32_t> & b) {
        return a.first == b.first && a.second == b.second;
    }
    inline friend bool operator==(const std::pair<llama_pos, uint32_t> & a, const value_t & b) {
        return a.first == b.first && a.second == b.second;
    }
    inline friend bool operator!=(const value_t & a, const std::pair<llama_pos, uint32_t> & b) {
        return !(a == b);
    }
    inline friend bool operator!=(const std::pair<llama_pos, uint32_t> & a, const value_t & b) {
        return !(a == b);
    }

    struct chunk {
        value_t  v[CHUNK];
        uint32_t n = 0;
    };

    chunk * alloc() {
        chunk * c = nullptr;
        if (!free_list.empty()) {
            c = free_list.back();
            free_list.pop_back();
        } else {
            if (bump_n == 0) {
                grow();
            }
            c = &bump[--bump_n];
        }
        c->n = 0;
        return c;
    }

    void free(chunk * c) {
        free_list.push_back(c);
    }

    // drop every block; call only when no chunk is handed out
    void release(size_t n_entries_hint) {
        blocks.clear();
        free_list.clear();
        bump   = nullptr;
        bump_n = 0;
        hint   = n_entries_hint;
        bytes_ = 0;
    }

    // [mem-plan] the bytes the pool holds now, or what it takes at its first chunk for `hint` entries
    size_t bytes() const {
        return bytes_ > 0 ? bytes_ : planned_bytes();
    }

    size_t planned_bytes() const {
        return first_chunks(hint) * sizeof(chunk);
    }

    size_t hint    = 0;
    size_t bytes_  = 0;

private:
    static size_t first_chunks(size_t n_entries) {
        return n_entries / CHUNK + 32;
    }

    void grow() {
        const size_t n = blocks.empty() ? first_chunks(hint) : std::max<size_t>(hint / CHUNK / 8, 8);
        blocks.emplace_back(new chunk[n]);
        bytes_ += n * sizeof(chunk);
        bump   = blocks.back().get();
        bump_n = n;
    }

    std::vector<std::unique_ptr<chunk[]>> blocks;
    std::vector<chunk *> free_list;
    chunk * bump   = nullptr;
    size_t  bump_n = 0;
};

// the (pos, cell) pairs of one sequence, sorted: 8 bytes an entry where a std::set node took 40. A chunk holds
// CHUNK entries before it splits, and the next cell's position (the largest key) appends into the last chunk, so
// adding a token moves no existing entry
class llama_kv_seq_pos_array {
public:
    using value_t = llama_kv_seq_chunk_pool::value_t;
    using chunk   = llama_kv_seq_chunk_pool::chunk;
    static constexpr uint32_t CHUNK = llama_kv_seq_chunk_pool::CHUNK;

    static bool less(const value_t & a, const value_t & b) {
        return a.first < b.first || (a.first == b.first && a.second < b.second);
    }

    class iterator {
    public:
        using value_type        = value_t;
        using difference_type   = std::ptrdiff_t;
        using pointer           = const value_t *;
        using reference         = const value_t &;
        using iterator_category = std::bidirectional_iterator_tag;

        const value_t & operator*()  const { return a_->chunks_[ci_]->v[i_]; }
        const value_t * operator->() const { return &a_->chunks_[ci_]->v[i_]; }

        iterator & operator++() {
            if (++i_ >= a_->chunks_[ci_]->n) {
                ++ci_;
                i_ = 0;
            }
            return *this;
        }

        iterator & operator--() {
            if (i_ == 0) {
                --ci_;
                i_ = a_->chunks_[ci_]->n - 1;
            } else {
                --i_;
            }
            return *this;
        }

        bool operator==(const iterator & o) const { return ci_ == o.ci_ && i_ == o.i_; }
        bool operator!=(const iterator & o) const { return !(*this == o); }

    private:
        friend class llama_kv_seq_pos_array;
        iterator(const llama_kv_seq_pos_array * a, size_t ci, uint32_t i) : a_(a), ci_(ci), i_(i) {}
        const llama_kv_seq_pos_array * a_ = nullptr;
        size_t   ci_ = 0;
        uint32_t i_  = 0;
    };

    void set_pool(llama_kv_seq_chunk_pool * p) {
        pool_ = p;
    }

    size_t size()  const { return n_; }
    bool   empty() const { return n_ == 0; }

    iterator begin() const { return iterator(this, 0, 0); }
    iterator end()   const { return iterator(this, chunks_.size(), 0); }

    // the last entry of the array (rbegin); call only when not empty
    iterator rbegin() const {
        return iterator(this, chunks_.size() - 1, chunks_.back()->n - 1);
    }

    iterator lower_bound(const value_t & k) const {
        const size_t ci = chunk_of(k);
        if (ci == chunks_.size()) {
            return end();
        }
        chunk * c = chunks_[ci];
        return iterator(this, ci, (uint32_t) (std::lower_bound(c->v, c->v + c->n, k, less) - c->v));
    }

    iterator upper_bound(const value_t & k) const {
        const size_t ci = chunk_of(k);
        if (ci == chunks_.size()) {
            return end();
        }
        chunk * c = chunks_[ci];
        const value_t * it = std::upper_bound(c->v, c->v + c->n, k, less);
        if (it == c->v + c->n) {
            return iterator(this, ci + 1, 0);
        }
        return iterator(this, ci, (uint32_t) (it - c->v));
    }

    void insert(const value_t & v) {
        ++n_;
        if (chunks_.empty()) {
            chunks_.reserve(pool_->hint / CHUNK + 32);
            chunk * c = pool_->alloc();
            c->v[0] = v;
            c->n = 1;
            chunks_.push_back(c);
            return;
        }
        // the common case: a position past every other one, appended into the last chunk
        chunk * last = chunks_.back();
        if (last->n < CHUNK && less(last->v[last->n - 1], v)) {
            last->v[last->n++] = v;
            return;
        }
        size_t ci = chunk_of(v);
        if (ci == chunks_.size()) {
            ci = chunks_.size() - 1;
        }
        chunk * c = chunks_[ci];
        if (c->n < CHUNK) {
            insert_sorted(c, v);
            return;
        }
        // the chunk is full: half of it moves to a fresh chunk from the pool
        chunk * hi = pool_->alloc();
        const uint32_t half = c->n / 2;
        const uint32_t moved = c->n - half;
        std::memcpy(hi->v, c->v + half, moved * sizeof(value_t));
        hi->n = moved;
        c->n = half;
        chunks_.insert(chunks_.begin() + ci + 1, hi);
        insert_sorted(less(v, hi->v[0]) ? c : hi, v);
    }

    // 1 when the entry was there, 0 otherwise
    size_t erase(const value_t & v) {
        const size_t ci = chunk_of(v);
        if (ci == chunks_.size()) {
            return 0;
        }
        chunk * c = chunks_[ci];
        const value_t * it = std::lower_bound(c->v, c->v + c->n, v, less);
        if (it == c->v + c->n || less(v, *it) || less(*it, v)) {
            return 0;
        }
        const uint32_t pos = (uint32_t) (it - c->v);
        std::memmove(c->v + pos, c->v + pos + 1, (c->n - pos - 1) * sizeof(value_t));
        c->n--;
        --n_;
        if (c->n == 0) {
            pool_->free(c);
            chunks_.erase(chunks_.begin() + ci);
        }
        return 1;
    }

    // give every chunk back to the pool, keeping the chunk list's capacity
    void clear() {
        for (chunk * c : chunks_) {
            pool_->free(c);
        }
        chunks_.clear();
        n_ = 0;
    }

    // drop the chunk list (and its capacity) without touching the pool (the pool goes too)
    void forget() {
        std::vector<chunk *>().swap(chunks_);
        n_ = 0;
    }

    // copies the entries into chunks of `pool`
    void copy_from(const llama_kv_seq_pos_array & other, llama_kv_seq_chunk_pool * pool) {
        clear();
        pool_ = pool;
        if (other.n_ == 0) {
            return;
        }
        chunks_.reserve(other.chunks_.size());
        for (chunk * oc : other.chunks_) {
            chunk * c = pool_->alloc();
            std::memcpy(c->v, oc->v, oc->n * sizeof(value_t));
            c->n = oc->n;
            chunks_.push_back(c);
        }
        n_ = other.n_;
    }

    // swaps the entries with another array drawn from `other_pool`; each keeps its own pool
    void swap_with(llama_kv_seq_pos_array & other, llama_kv_seq_chunk_pool * my_pool,
                   llama_kv_seq_chunk_pool * other_pool) {
        std::swap(chunks_, other.chunks_);
        std::swap(n_, other.n_);
        pool_        = my_pool;
        other.pool_  = other_pool;
    }

    // [mem-plan] what this array's chunk list costs beside the chunks themselves
    size_t bytes() const {
        return chunks_.capacity() * sizeof(chunk *);
    }

private:
    static void insert_sorted(chunk * c, const value_t & v) {
        const uint32_t pos = (uint32_t) (std::lower_bound(c->v, c->v + c->n, v, less) - c->v);
        std::memmove(c->v + pos + 1, c->v + pos, (c->n - pos) * sizeof(value_t));
        c->v[pos] = v;
        c->n++;
    }

    // first chunk whose last entry is >= k, or chunks_.size()
    size_t chunk_of(const value_t & k) const {
        size_t lo = 0;
        size_t hi = chunks_.size();
        while (lo < hi) {
            const size_t mid = (lo + hi) / 2;
            chunk * c = chunks_[mid];
            if (less(c->v[c->n - 1], k)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    llama_kv_seq_chunk_pool * pool_ = nullptr;
    std::vector<chunk *>      chunks_;
    size_t                    n_ = 0;
};

// the per-sequence (pos, cell) arrays of one cells object, drawing chunks from one pool
class llama_kv_seq_pos_sets {
public:
    using value_t = llama_kv_seq_pos_array::value_t;
    using set_t   = llama_kv_seq_pos_array;

    llama_kv_seq_pos_sets() : pool(std::make_unique<llama_kv_seq_chunk_pool>()) {
        for (auto & sp : sets) {
            sp.set_pool(pool.get());
        }
    }

    llama_kv_seq_pos_sets(const llama_kv_seq_pos_sets & other) : llama_kv_seq_pos_sets() {
        *this = other;
    }

    llama_kv_seq_pos_sets & operator=(const llama_kv_seq_pos_sets & other) {
        if (this != &other) {
            for (auto & sp : sets) {
                sp.forget();
            }
            pool->release(other.pool->hint);
            for (size_t s = 0; s < sets.size(); ++s) {
                sets[s].copy_from(other.sets[s], pool.get());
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
            sets[s].swap_with(other.sets[s], pool.get(), other.pool.get());
        }
    }

    set_t & operator[](size_t s) {
        return sets[s];
    }

    const set_t & operator[](size_t s) const {
        return sets[s];
    }

    // true when no sequence holds a cell
    bool empty() const {
        for (const auto & sp : sets) {
            if (!sp.empty()) {
                return false;
            }
        }
        return true;
    }

    // every chunk returns to the pool's free list: the blocks stay, so the next cell allocates nothing
    void clear() {
        for (auto & sp : sets) {
            sp.clear();
        }
    }

    // empty every array and size the pool for a new cell count
    void reset_capacity(uint32_t n_cells) {
        for (auto & sp : sets) {
            sp.forget();
        }
        pool->release(n_cells);
    }

    // [mem-plan] the chunks the pool holds (or will hold) and the arrays' chunk lists: 8 bytes an entry
    size_t bytes() const {
        size_t b = pool->bytes();
        for (const auto & sp : sets) {
            b += sp.bytes();
        }
        return b;
    }

private:
    std::unique_ptr<llama_kv_seq_chunk_pool> pool;
    std::array<set_t, LLAMA_MAX_SEQ>         sets;
};

// meta information about KV cells that can be part of multiple sequences at the same time
// TODO: add unit tests
class llama_kv_cells {
public:
    using seq_set_t = std::bitset<LLAMA_MAX_SEQ>;

    // the per-cell sequence sets are one byte a cell while the pool holds at most 8 sequence ids, a bitset a cell
    // otherwise: the bitset is 32 bytes of every cell of every cells object
    static constexpr uint32_t SEQ_NARROW_MAX = 8;

    // size the sequence sets for a new pool: narrowing frees 31 bytes a cell, widening keeps every id of every cell
    void set_seq_max(uint32_t n_seq_max) {
        const bool want_wide = n_seq_max > SEQ_NARROW_MAX;
        if (want_wide == seq_wide) {
            return;
        }
        gen = next_generation();
        const size_t n = pos.size();
        if (want_wide) {
            seq.assign(n, seq_set_t());
            for (size_t i = 0; i < n; ++i) {
                seq[i] = seq_bits_all((uint32_t) i);
            }
            std::vector<uint8_t>().swap(seq8);
        } else {
            seq8.assign(n, 0);
            for (size_t i = 0; i < n; ++i) {
                GGML_ASSERT((seq[i] >> SEQ_NARROW_MAX).none());
                seq8[i] = (uint8_t) (seq[i] & seq_set_t(0xff)).to_ullong();
            }
            std::vector<seq_set_t>().swap(seq);
        }
        seq_wide = want_wide;
    }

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
            seq_bits_clear(i);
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
        if (seq_wide) {
            seq.resize(n);
        } else {
            seq8.resize(n);
        }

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
             + seq_bytes()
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

        res.set_seq_max(seq_wide ? SEQ_NARROW_MAX + 1 : 1);
        res.resize(n);

        for (uint32_t j = 0; j < n; ++j) {
            const auto idx = i + j;

            res.pos[j] = pos[idx];
            res.ext[j] = ext[idx];
            res.seq_bits_set_all(j, seq_bits_all(idx));

            assert(shift[idx] == 0);
        }

        return res;
    }

    // copy the state of cells [idxs[0], idxs[1], ..., idxs[idxs.size() - 1])
    template <typename V>
    llama_kv_cells cp(const V & idxs) const {
        llama_kv_cells res;

        res.set_seq_max(seq_wide ? SEQ_NARROW_MAX + 1 : 1);
        res.resize(idxs.size());

        for (uint32_t j = 0; j < idxs.size(); ++j) {
            const auto idx = idxs[j];

            res.pos[j] = pos[idx];
            res.ext[j] = ext[idx];
            res.seq_bits_set_all(j, seq_bits_all(idx));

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
            res.seq[j] = seq_bits_all(idx);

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
            seq_bits_set_all(idx, other.seq[j]);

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
            seq_bits_set_all(idx, other.seq_bits_all(j));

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
            seq_bits_set_all(idx, other.seq_bits_all(j));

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
        seq_bits_clear(i);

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
        assert(seq_bits_test(i, seq_id));
        assert(pos[i] != -1);
        assert(seq_id >= 0);

        seq_bits_reset(i, seq_id);
        seq_pos_dec(seq_id, i);

        if (seq_bits_none(i)) {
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
        while (true) {
            auto it = sp.lower_bound({ p0, 0 });
            if (it == sp.end() || it->first >= p1) {
                break;
            }
            const uint32_t i = it->second;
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

        if (seq_bits_test(i, seq_id)) {
            seq_pos_rm(i);
            seq_bits_clear(i);

            seq_bits_set(i, seq_id);
            seq_pos_inc(seq_id, i);

            return false;
        }

        if (seq_bits_any(i)) {
            seq_pos_rm(i);
            seq_bits_clear(i);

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

        return seq_bits_count(i);
    }

    // the full set of sequences this cell is visible to
    seq_set_t seq_get_all(uint32_t i) const {
        assert(i < pos.size());

        return seq_bits_all(i);
    }

    // check if the cell contains seq_id
    bool seq_has(uint32_t i, llama_seq_id seq_id) const {
        assert(i < pos.size());
        assert(seq_id >= 0);

        return seq_bits_test(i, seq_id);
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
        assert(!seq_bits_test(i, seq_id));

        seq_bits_set(i, seq_id);
        seq_pos_inc(seq_id, i);
    }

    // return the sequence id of this cell
    // note: call only for cells with exactly one sequence
    llama_seq_id seq_get(uint32_t i) const {
        assert(seq_bits_count(i) == 1);

        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq_bits_test(i, s)) {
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
        assert(seq_bits_none(i));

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
            seq_bits_clear(i);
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

    // the bitset seq[i] (or the byte seq8[i], while every id is below 8) tells us which sequences occupy cell i
    std::vector<seq_set_t> seq;
    std::vector<uint8_t>   seq8;
    // wide until set_seq_max() says the pool holds 8 ids or fewer: every id is representable before that
    bool                   seq_wide = true;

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

    // the helpers over the per-cell sequence sets, whichever width they have
    bool seq_bits_test(uint32_t i, llama_seq_id s) const {
        if (seq_wide) {
            return seq[i].test(s);
        }
        // the callers probe every id: an id the narrow set cannot hold is simply not there
        return s >= 0 && s < (llama_seq_id) SEQ_NARROW_MAX && ((seq8[i] >> s) & 1u) != 0;
    }

    void seq_bits_set(uint32_t i, llama_seq_id s) {
        if (seq_wide) {
            seq[i].set(s);
        } else {
            GGML_ASSERT(s >= 0 && s < (llama_seq_id) SEQ_NARROW_MAX);
            seq8[i] = (uint8_t) (seq8[i] | (1u << s));
        }
    }

    void seq_bits_reset(uint32_t i, llama_seq_id s) {
        if (seq_wide) {
            seq[i].reset(s);
        } else {
            GGML_ASSERT(s >= 0 && s < (llama_seq_id) SEQ_NARROW_MAX);
            seq8[i] = (uint8_t) (seq8[i] & ~(1u << s));
        }
    }

    void seq_bits_clear(uint32_t i) {
        if (seq_wide) {
            seq[i].reset();
        } else {
            seq8[i] = 0;
        }
    }

    bool seq_bits_none(uint32_t i) const {
        return seq_wide ? seq[i].none() : seq8[i] == 0;
    }

    bool seq_bits_any(uint32_t i) const {
        return seq_wide ? seq[i].any() : seq8[i] != 0;
    }

    int seq_bits_count(uint32_t i) const {
        if (seq_wide) {
            return (int) seq[i].count();
        }
        int c = 0;
        for (uint8_t b = seq8[i]; b != 0; b &= b - 1) {
            ++c;
        }
        return c;
    }

    seq_set_t seq_bits_all(uint32_t i) const {
        if (seq_wide) {
            return seq[i];
        }
        seq_set_t b;
        for (int s = 0; s < (int) SEQ_NARROW_MAX; ++s) {
            if ((seq8[i] >> s) & 1u) {
                b.set(s);
            }
        }
        return b;
    }

    void seq_bits_set_all(uint32_t i, const seq_set_t & b) {
        if (seq_wide) {
            seq[i] = b;
            return;
        }
        GGML_ASSERT((b >> SEQ_NARROW_MAX).none());
        uint8_t v = 0;
        for (int s = 0; s < (int) SEQ_NARROW_MAX; ++s) {
            if (b.test(s)) {
                v = (uint8_t) (v | (1u << s));
            }
        }
        seq8[i] = v;
    }

    size_t seq_bytes() const {
        return seq_wide ? seq.capacity() * sizeof(seq_set_t) : seq8.capacity() * sizeof(uint8_t);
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
            if (seq_bits_test(i, s)) {
                seq_pos_dec(s, i);
            }
        }
    }

    // add cell i
    void seq_pos_add(uint32_t i) {
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq_bits_test(i, s)) {
                seq_pos_inc(s, i);
            }
        }
    }
};

using llama_kv_cells_vec = std::vector<llama_kv_cells>;
