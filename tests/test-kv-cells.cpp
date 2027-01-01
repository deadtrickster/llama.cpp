// differential test of llama_kv_cells against the std::set implementation it replaced, plus a check that
// steady-state cell operations do not allocate

#if !defined(LLAMA_KV_CELLS_BENCH) && defined(NDEBUG)
#    undef NDEBUG
#endif

#include "llama-kv-cells.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <random>
#include <string>

static long g_n_alloc  = 0;
static bool g_counting = false;

static void * counted_alloc(size_t n) {
    if (g_counting) {
        ++g_n_alloc;
    }
    void * p = std::malloc(n ? n : 1);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void * operator new(size_t n) { return counted_alloc(n); }
void * operator new[](size_t n) { return counted_alloc(n); }
void * operator new(size_t n, const std::nothrow_t &) noexcept { try { return counted_alloc(n); } catch (...) { return nullptr; } }
void * operator new[](size_t n, const std::nothrow_t &) noexcept { try { return counted_alloc(n); } catch (...) { return nullptr; } }
void operator delete(void * p) noexcept { std::free(p); }
void operator delete[](void * p) noexcept { std::free(p); }
void operator delete(void * p, size_t) noexcept { std::free(p); }
void operator delete[](void * p, size_t) noexcept { std::free(p); }

// the std::set based class as it was, kept as the reference model
namespace ref {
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

        used.clear();

        for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
            seq_pos[s].clear();
            std::fill(seq_bits[s].begin(), seq_bits[s].end(), 0);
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

        for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
            seq_bits[s].clear();
        }

        reset();
    }

    bool is_empty(uint32_t i) const {
        assert(i < pos.size());
        assert((pos[i] < 0 && pos[i] == -1) || pos[i] >= 0);

        return pos[i] == -1;
    }

    uint32_t get_used() const {
        return used.size();
    }

    // the index of the first cell that is used
    // return 0 if no cells are used
    uint32_t used_min() const {
        return used.empty() ? 0 : *used.begin();
    }

    // the index of the last cell that is used + 1
    // return 0 if no cells are used
    uint32_t used_max_p1() const {
        return used.empty() ? 0 : *used.rbegin() + 1;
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

    //    used.erase (isrc);
    //    used.insert(idst);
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
    llama_kv_cells cp(const std::vector<uint32_t> & idxs) const {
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

    void cp(const std::vector<uint32_t> & idxs, snapshot & res) const {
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
    void set(const std::vector<uint32_t> & idxs, const snapshot & other) {
        gen = next_generation();
        assert(idxs.size() == other.pos.size());

        for (uint32_t j = 0; j < other.pos.size(); ++j) {
            const auto idx = idxs[j];

            if (pos[idx] == -1 && other.pos[j] != -1) {
                used.insert(idx);
            }

            if (pos[idx] != -1 && other.pos[j] == -1) {
                used.erase(idx);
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
                used.insert(i + j);
            }

            if (pos[idx] != -1 && other.pos[j] == -1) {
                used.erase(i + j);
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
    void set(const std::vector<uint32_t> & idxs, const llama_kv_cells & other) {
        gen = next_generation();
        assert(idxs.size() == other.pos.size());

        for (uint32_t j = 0; j < other.pos.size(); ++j) {
            const auto idx = idxs[j];

            if (pos[idx] == -1 && other.pos[j] != -1) {
                used.insert(idx);
            }

            if (pos[idx] != -1 && other.pos[j] == -1) {
                used.erase(idx);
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

        used.erase(i);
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

            used.erase(i);

            return true;
        }

        return false;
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

            used.erase(i);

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
    const std::set<std::pair<llama_pos, uint32_t>> & seq_pos_get(llama_seq_id seq_id) const {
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
        assert(slices.size() >= 1);

        const int64_t n_slices = (int64_t) slices.size();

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

        used.insert(i);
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

            used.erase(i);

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

    // set of indices of used cells (i.e. pos[i] != -1, allowed to not have any seq_id)
    std::set<uint32_t> used;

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
    std::set<std::pair<llama_pos, uint32_t>> seq_pos[LLAMA_MAX_SEQ];

    // bit i of seq_bits[s] is set if cell i carries sequence s (the transpose of `seq`), used to build the cell lists
    // allocated on the first cell of the sequence, so the copies made by cp() never allocate it
    std::vector<uint64_t> seq_bits[LLAMA_MAX_SEQ];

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

} // namespace ref

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: check failed: %s (op %ld, kind %d)\n", __FILE__, __LINE__, #cond, g_op, g_kind); std::abort(); } } while (0)

static long g_op   = 0;
static int  g_kind = -1;

static const llama_seq_id k_seqs[] = { 0, 1, 2, 3, 5, LLAMA_MAX_SEQ - 1 };
static const int          k_n_seqs = (int) (sizeof(k_seqs)/sizeof(k_seqs[0]));

template <typename A, typename B>
static void compare_cheap(const A & a, const B & b, std::mt19937 & rng) {
    CHECK(a.get_used()      == b.get_used());
    CHECK(a.used_min()      == b.used_min());
    CHECK(a.used_max_p1()   == b.used_max_p1());
    CHECK(a.get_has_shift() == b.get_has_shift());

    for (llama_seq_id s : k_seqs) {
        CHECK(a.seq_pos_min(s)  == b.seq_pos_min(s));
        CHECK(a.seq_pos_max(s)  == b.seq_pos_max(s));
        CHECK(a.seq_n_cells(s)  == b.seq_n_cells(s));

        const llama_pos p = (llama_pos) (rng() % 700) - 50;
        CHECK(a.seq_n_cells(s, p)    == b.seq_n_cells(s, p));
        CHECK(a.seq_pos_tok_le(s, p) == b.seq_pos_tok_le(s, p));
    }
}

template <typename A, typename B>
static void compare_full(const A & a, const B & b, std::mt19937 & rng) {
    compare_cheap(a, b, rng);

    CHECK(a.size() == b.size());
    for (uint32_t i = 0; i < a.size(); ++i) {
        CHECK(a.is_empty(i) == b.is_empty(i));
        CHECK(a.seq_get_all(i) == b.seq_get_all(i));
        if (!a.is_empty(i)) {
            CHECK(a.pos_get(i)       == b.pos_get(i));
            CHECK(a.get_shift(i)     == b.get_shift(i));
            CHECK(a.ext_get(i).tok   == b.ext_get(i).tok);
            CHECK(a.ext_get(i).x     == b.ext_get(i).x);
            CHECK(a.seq_count(i)     == b.seq_count(i));
        }
    }

    for (llama_seq_id s : k_seqs) {
        const auto & sa = a.seq_pos_get(s);
        const auto & sb = b.seq_pos_get(s);
        CHECK(sa.size() == sb.size());
        CHECK(std::equal(sa.begin(), sa.end(), sb.begin(), sb.end()));

        // the lookups llama-memory-hybrid-idx makes on the set
        const llama_pos p = (llama_pos) (rng() % 700);
        auto la = sa.lower_bound({ p, 0 });
        auto lb = sb.lower_bound({ p, 0 });
        CHECK(std::distance(la, sa.end()) == std::distance(lb, sb.end()));
    }

    std::vector<llama_kv_rows_slice> slices(2);
    slices[0].seq_ids = { k_seqs[rng() % k_n_seqs] };
    slices[0].p_min   = (llama_pos) (rng() % 300) - 1;
    slices[1].seq_ids = { k_seqs[rng() % k_n_seqs], k_seqs[rng() % k_n_seqs] };
    slices[1].p_min   = -1;

    const int64_t n_per = a.size();
    std::vector<int32_t> da(2*n_per), db(2*n_per);
    a.get_seq_cells(slices, da.data(), n_per);
    b.get_seq_cells(slices, db.data(), n_per);
    CHECK(da == db);
}

// one random operation applied to both; preconditions are read from the reference
template <typename A, typename B>
static void random_op(A & a, B & b, std::mt19937 & rng, bool fill) {
    const uint32_t n = b.size();
    const llama_seq_id s = k_seqs[rng() % k_n_seqs];
    uint32_t i = rng() % n;

    // fill phases push occupancy up, so dense and near-full pools are covered too
    const int kind = fill && rng() % 10 < 8 ? 0 : (int) (rng() % 100);
    g_kind = kind;

    if (kind < 40) {
        // apply_ubatch: overwrite a cell with a new position for one or two sequences
        if (!b.is_empty(i)) {
            a.rm(i);
            b.rm(i);
        }
        // mostly the next position of the sequence, sometimes a repeat or an arbitrary one
        llama_pos p;
        const int r = (int) (rng() % 10);
        if (r < 6) {
            p = b.seq_pos_max(s) + 1;
        } else if (r < 8) {
            p = std::max(0, b.seq_pos_max(s));
        } else {
            p = (llama_pos) (rng() % 600);
        }
        a.pos_set(i, p);
        b.pos_set(i, p);
        if (rng() % 2) {
            llama_kv_cell_ext ext;
            ext.tok = (llama_token) (rng() % 1000);
            ext.x   = (llama_pos) (rng() % 7);
            a.ext_set(i, ext);
            b.ext_set(i, ext);
        }
        a.seq_add(i, s);
        b.seq_add(i, s);
        if (rng() % 8 == 0) {
            const llama_seq_id s2 = k_seqs[rng() % k_n_seqs];
            if (!b.seq_has(i, s2)) {
                a.seq_add(i, s2);
                b.seq_add(i, s2);
            }
        }
    } else if (kind < 46) {
        if (!b.is_empty(i)) {
            a.rm(i);
            b.rm(i);
        }
    } else if (kind < 54) {
        if (!b.is_empty(i) && b.seq_has(i, s)) {
            CHECK(a.seq_rm(i, s) == b.seq_rm(i, s));
        }
    } else if (kind < 62) {
        // seq_rm by position range, including the [p0, max) tail and the head prune
        llama_pos p0 = (llama_pos) (rng() % 600) - 10;
        llama_pos p1 = p0 + (llama_pos) (rng() % 80);
        if (rng() % 4 == 0) {
            p1 = std::numeric_limits<llama_pos>::max();
        }
        CHECK(a.seq_rm(s, p0, p1) == b.seq_rm(s, p0, p1));
    } else if (kind < 66) {
        for (uint32_t k = 0; k < 16; ++k, i = (i + 1) % n) {
            CHECK(a.seq_keep(i, s) == b.seq_keep(i, s));
        }
    } else if (kind < 72) {
        // seq_cp: a range of cells of s0 gets s
        const llama_seq_id s0 = k_seqs[rng() % k_n_seqs];
        for (uint32_t k = 0; k < 64; ++k, i = (i + 1) % n) {
            if (!b.is_empty(i) && b.seq_has(i, s0) && !b.seq_has(i, s)) {
                a.seq_add(i, s);
                b.seq_add(i, s);
            }
        }
    } else if (kind < 80) {
        const llama_pos d = (llama_pos) (rng() % 101) - 50;
        for (uint32_t k = 0; k < 32; ++k, i = (i + 1) % n) {
            if (!b.is_empty(i) && b.seq_has(i, s)) {
                CHECK(a.pos_add(i, d) == b.pos_add(i, d));
            }
        }
    } else if (kind < 83) {
        const int d = 2 + (int) (rng() % 3);
        for (uint32_t k = 0; k < 32; ++k, i = (i + 1) % n) {
            if (!b.is_empty(i)) {
                a.pos_div(i, d);
                b.pos_div(i, d);
            }
        }
    } else if (kind < 87) {
        a.reset_shift();
        b.reset_shift();
    } else if (kind < 92) {
        // the prepare() round trip: snapshot some cells, write a batch over them, restore the snapshot
        a.reset_shift();
        b.reset_shift();
        std::vector<uint32_t> idxs;
        for (uint32_t k = 0; k < 24; ++k) {
            idxs.push_back(rng() % n);
        }
        std::sort(idxs.begin(), idxs.end());
        idxs.erase(std::unique(idxs.begin(), idxs.end()), idxs.end());
        llama_kv_cells::snapshot     sa;
        ref::llama_kv_cells::snapshot sb;
        a.cp(idxs, sa);
        b.cp(idxs, sb);
        for (uint32_t idx : idxs) {
            if (!b.is_empty(idx)) {
                a.rm(idx);
                b.rm(idx);
            }
            const llama_pos p = b.seq_pos_max(s) + 1;
            a.pos_set(idx, p);
            b.pos_set(idx, p);
            a.seq_add(idx, s);
            b.seq_add(idx, s);
        }
        compare_cheap(a, b, rng);
        a.set(idxs, sa);
        b.set(idxs, sb);
    } else if (kind < 97) {
        // copy a range of cells somewhere else (the resize/compaction path), whole cells objects in between
        a.reset_shift();
        b.reset_shift();
        const uint32_t len = 1 + rng() % std::min<uint32_t>(200, n/2);
        const uint32_t src = rng() % (n - len);
        const uint32_t dst = rng() % (n - len);
        if (rng() % 2) {
            a.set(dst, a.cp(src, len));
            b.set(dst, b.cp(src, len));
        } else {
            std::vector<uint32_t> isrc, idst;
            for (uint32_t k = 0; k < len; ++k) {
                isrc.push_back(src + k);
                idst.push_back((dst + 7*k) % n);
            }
            std::sort(idst.begin(), idst.end());
            idst.erase(std::unique(idst.begin(), idst.end()), idst.end());
            isrc.resize(idst.size());
            a.set(idst, a.cp(isrc));
            b.set(idst, b.cp(isrc));
        }
    } else if (kind < 99) {
        // whole-object copy and move, the cells must survive both
        llama_kv_cells c(a);
        llama_kv_cells d;
        d = c;
        llama_kv_cells e(std::move(d));
        a = std::move(e);
    } else {
        if (rng() % 20 == 0) {
            a.reset();
            b.reset();
        }
    }
}

static int test_differential(uint32_t n_cells, long n_ops, uint32_t seed) {
    std::mt19937 rng(seed);

    llama_kv_cells      a;
    ref::llama_kv_cells b;
    a.resize(n_cells);
    b.resize(n_cells);

    std::mt19937 qa(seed + 1);
    uint32_t used_max = 0;
    for (g_op = 0; g_op < n_ops; ++g_op) {
        random_op(a, b, rng, (g_op/(4*(long) n_cells)) % 2 == 1);
        used_max = std::max(used_max, b.get_used());
        compare_cheap(a, b, qa);
        if (g_op % 97 == 0) {
            compare_full(a, b, qa);
        }
    }
    compare_full(a, b, qa);

    printf("differential: %u cells, %ld ops, seed %u: ok (peak used %u)\n", n_cells, n_ops, seed, used_max);
    return 0;
}

// a decode-like steady state: every sequence appends at its tail, drops a draft tail, and prunes its head
template <typename C>
struct steady {
    C        cells;
    uint32_t n_cells;
    uint32_t head = 0;
    typename C::snapshot snap;
    std::vector<uint32_t> idxs;

    explicit steady(uint32_t n) : n_cells(n) {
        cells.resize(n);
    }

    uint32_t next_free() {
        while (!cells.is_empty(head)) {
            head = (head + 1) % n_cells;
        }
        return head;
    }

    void tick(uint32_t window, uint32_t n_seq) {
        for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
            // ubatch of 4: snapshot the cells first, as prepare() does
            idxs.clear();
            for (int k = 0; k < 4; ++k) {
                const uint32_t i = next_free();
                idxs.push_back(i);
                head = (head + 1) % n_cells;
            }
            cells.cp(idxs, snap);
            for (uint32_t i : idxs) {
                const llama_pos p = cells.seq_pos_max(s) + 1;
                cells.pos_set(i, p);
                llama_kv_cell_ext ext;
                ext.tok = p;
                cells.ext_set(i, ext);
                cells.seq_add(i, s);
            }
            // two of four drafts rejected
            cells.seq_rm(s, cells.seq_pos_max(s) - 1, std::numeric_limits<llama_pos>::max());
            if (cells.seq_n_cells(s) > window) {
                const llama_pos p0 = cells.seq_pos_min(s);
                cells.seq_rm(s, p0, p0 + (llama_pos) (cells.seq_n_cells(s) - window));
            }
            (void) cells.used_min();
            (void) cells.used_max_p1();
        }
    }
};

static int test_no_alloc() {
    const uint32_t n_cells = 20000;
    const uint32_t window  = 4000;

    steady<llama_kv_cells>      a(n_cells);
    steady<ref::llama_kv_cells> b(n_cells);

    for (int t = 0; t < 3000; ++t) {
        a.tick(window, 4);
        b.tick(window, 4);
    }

    g_n_alloc  = 0;
    g_counting = true;
    for (int t = 0; t < 10000; ++t) {
        a.tick(window, 4);
    }
    g_counting = false;
    const long n_new = g_n_alloc;

    g_n_alloc  = 0;
    g_counting = true;
    for (int t = 0; t < 10000; ++t) {
        b.tick(window, 4);
    }
    g_counting = false;
    const long n_ref = g_n_alloc;

    printf("allocations over 10000 ticks x 4 seqs: llama_kv_cells %ld, std::set reference %ld\n", n_new, n_ref);

    return n_new == 0 ? 0 : 1;
}

template <typename C>
static double bench_decode(uint32_t n_cells, uint32_t window, int n_ticks) {
    steady<C> st(n_cells);
    for (uint32_t t = 0; t < window/2 + 16; ++t) {
        st.tick(window, 4);
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < n_ticks; ++t) {
        st.tick(window, 4);
    }
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::nano>(t1 - t0).count()/n_ticks;
}

// a restore: pos_set + seq_add for a whole span, then the span is dropped again
template <typename C>
static double bench_restore(uint32_t n_cells, uint32_t span, int n_rounds) {
    C cells;
    cells.resize(n_cells);
    double ns = 0;
    for (int r = 0; r < n_rounds + 1; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        for (llama_seq_id s = 0; s < 4; ++s) {
            const uint32_t base = s*span;
            for (uint32_t k = 0; k < span; ++k) {
                cells.pos_set(base + k, (llama_pos) k);
                cells.seq_add(base + k, s);
            }
        }
        for (llama_seq_id s = 0; s < 4; ++s) {
            cells.seq_rm(s, -1, std::numeric_limits<llama_pos>::max());
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (r > 0) {
            ns += std::chrono::duration<double, std::nano>(t1 - t0).count();
        }
    }
    return ns/((double) n_rounds*4*span);
}

// what used_min()/used_max_p1() would cost if found by scanning the bitmap on each query instead
static double bench_lazy_used(uint32_t n_cells, uint32_t window) {
    steady<llama_kv_cells> st(n_cells);
    std::vector<uint64_t> bits((n_cells + 63)/64);
    double ns = 0;
    long   n  = 0;
    uint64_t sink = 0;
    for (uint32_t t = 0; t < 4*window; ++t) {
        st.tick(window, 4);
        if (t % 1024 != 0) {
            continue;
        }
        std::fill(bits.begin(), bits.end(), 0);
        for (uint32_t i = 0; i < n_cells; ++i) {
            if (!st.cells.is_empty(i)) {
                bits[i/64] |= 1ull << (i%64);
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 100; ++r) {
            uint32_t lo = 0;
            while (lo < bits.size() && bits[lo] == 0) {
                ++lo;
            }
            uint32_t hi = bits.size();
            while (hi > lo && bits[hi - 1] == 0) {
                --hi;
            }
            sink += lo + hi + r;
        }
        const auto t1 = std::chrono::steady_clock::now();
        ns += std::chrono::duration<double, std::nano>(t1 - t0).count();
        n  += 100;
    }
    return sink == 42 ? 0 : ns/n;
}

static void bench() {
    const uint32_t n_cells = 528384;
    printf("lazy used_min+used_max_p1 scan: %.0f ns per query pair (incremental: two loads)\n", bench_lazy_used(n_cells, 100000));
    for (int rep = 0; rep < 3; ++rep) {
        const double d_ref = bench_decode<ref::llama_kv_cells>(n_cells, 100000, 20000);
        const double d_new = bench_decode<llama_kv_cells>     (n_cells, 100000, 20000);
        const double r_ref = bench_restore<ref::llama_kv_cells>(n_cells, 60000, 5);
        const double r_new = bench_restore<llama_kv_cells>     (n_cells, 60000, 5);
        printf("bench %d: decode tick (4 seqs x 4 cells) std::set %.0f ns, slab %.0f ns | restore per cell std::set %.1f ns, slab %.1f ns\n",
                rep, d_ref, d_new, r_ref, r_new);
    }
}

// the cells' host bookkeeping is bounded by the live sequences and the pool: seq_bits is counted in bytes()
// (the memory plan sees it), a cleared or shrunken cells object gives its seq_bits and its shared-cell node
// chunks back, and a removed sequence leaves no bitset behind
static int test_bookkeeping_bytes() {
    const uint32_t n_cells = 4096;
    const size_t   bits    = ((size_t) n_cells + 63)/64 * sizeof(uint64_t);

    llama_kv_cells cells;
    cells.resize(n_cells);
    const size_t base = cells.bytes();

    cells.pos_set(0, 0);
    cells.seq_add(0, 0);
    const size_t with_one = cells.bytes();
    if (with_one < base + bits) {
        fprintf(stderr, "bytes() did not count seq_bits: %zu -> %zu, expected at least +%zu\n", base, with_one, bits);
        return 1;
    }

    // reset releases the bitset, so the bookkeeping is back to the pool-sized slab it started at
    cells.reset();
    if (cells.bytes() >= with_one) {
        fprintf(stderr, "reset kept the seq_bits slab: %zu (was %zu)\n", cells.bytes(), with_one);
        return 1;
    }

    // a pool resize (same size here: the release is what is checked) drops the bitset's capacity too
    llama_kv_cells c2;
    c2.resize(n_cells);
    c2.pos_set(0, 0);
    c2.seq_add(0, 0);
    const size_t c2_before = c2.bytes();
    c2.resize(n_cells);
    if (c2_before < c2.bytes() + bits) {
        fprintf(stderr, "resize kept seq_bits: %zu -> %zu (expected a drop of %zu)\n", c2_before, c2.bytes(), bits);
        return 1;
    }

    // the last cell of a sequence releases its bitset
    llama_kv_cells c3;
    c3.resize(256);
    const size_t bits256 = (256u/64)*sizeof(uint64_t);
    c3.pos_set(0, 0);
    c3.seq_add(0, 0);
    const size_t c3_before = c3.bytes();
    c3.seq_rm(0, -1, std::numeric_limits<llama_pos>::max());
    if (c3_before < c3.bytes() + bits256) {
        fprintf(stderr, "seq_rm kept the bitset of an emptied sequence: %zu -> %zu\n", c3_before, c3.bytes());
        return 1;
    }

    // the seq_pos chunk pool: sized for the pool's cells (one entry each) plus slack, so the first sequence and a
    // shared second one fit without a new block; enough shared sequences grow it in a block; reset returns the chunks
    // to the pool and keeps the blocks (a reset of the cells is not a resize)
    llama_kv_cells c4;
    c4.resize(1024);
    for (uint32_t i = 0; i < 1024; ++i) {
        c4.pos_set(i, (llama_pos) i);
        c4.seq_add(i, 0);
    }
    const size_t one_seq = c4.bytes();
    for (uint32_t i = 0; i < 1024; ++i) {
        c4.seq_add(i, 1);
    }
    const size_t shared = c4.bytes();
    if (shared > one_seq + 1024) {
        fprintf(stderr, "a second sequence reallocated the seq_pos pool: %zu -> %zu\n", one_seq, shared);
        return 1;
    }
    for (llama_seq_id s = 2; s < 12; ++s) {
        for (uint32_t i = 0; i < 1024; ++i) {
            c4.seq_add(i, s);
        }
    }
    const size_t many = c4.bytes();
    if (many < one_seq + 1024*8) {
        fprintf(stderr, "shared cells did not grow the seq_pos pool: %zu -> %zu\n", one_seq, many);
        return 1;
    }
    c4.reset();
    if (many - c4.bytes() > 12*128) { // the 12 seq_bits slabs go, the pool's blocks stay
        fprintf(stderr, "reset dropped the seq_pos pool's blocks: %zu (was %zu)\n", c4.bytes(), many);
        return 1;
    }
    c4.resize(1024);
    if (c4.bytes() > many) {
        fprintf(stderr, "a resize kept the grown seq_pos pool: %zu (was %zu)\n", c4.bytes(), many);
        return 1;
    }

    printf("bookkeeping: %zu B/cell with one live seq (seq_bits %zu), slab trims on reset\n",
            (with_one - base) / n_cells + (base / n_cells), bits);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc > 1 && std::string(argv[1]) == "bench") {
        bench();
        return 0;
    }

    long n_ops = 200000;
    if (argc > 1) {
        n_ops = std::atol(argv[1]);
    }

    int res = 0;
    res |= test_differential(3001, n_ops, 1);
    res |= test_differential(4096, n_ops, 2);
    res |= test_differential(130,  n_ops, 3);
    res |= test_no_alloc();
    res |= test_bookkeeping_bytes();

    printf("%s\n", res == 0 ? "OK" : "FAILED");
    return res;
}
