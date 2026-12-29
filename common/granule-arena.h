#pragma once

// Bookkeeping for a fixed region cut into equal granules: a request takes the exact run of granules it needs, best
// fit, and a release coalesces with both neighbours at once through boundary tags. All state is sized in init();
// take, give and grow allocate nothing. The caller owns the memory and maps an index to an address.

#include <cstdint>
#include <vector>

class granule_arena {
public:
    void init(uint32_t n) {
        n_ = n;
        len_.assign(n, 0);
        free_.assign(n, 0);
        next_.assign(n, -1);
        prev_.assign(n, -1);
        head_   = -1;
        used_   = 0;
        n_runs_ = 0;
        if (n > 0) {
            mark(0, n, true);
            push(0);
        }
    }

    uint32_t size() const { return n_; }
    uint32_t used() const { return used_; }
    uint32_t free_runs() const { return n_runs_; }

    // first granule of a run of k, -1 when no free run is that long. Best fit, the lowest address on a tie
    int64_t take(uint32_t k) {
        if (k == 0 || k > n_ - used_) {
            return -1;
        }
        int32_t best = -1;
        for (int32_t i = head_; i >= 0; i = next_[i]) {
            const uint32_t l = len_[i];
            if (l >= k && (best < 0 || l < len_[best] || (l == len_[best] && i < best))) {
                best = i;
                if (l == k) {
                    break;
                }
            }
        }
        if (best < 0) {
            return -1;
        }
        const uint32_t l = len_[best];
        unlink(best);
        mark((uint32_t) best, k, false);
        if (l > k) {
            mark((uint32_t) best + k, l - k, true);
            push((int32_t) best + (int32_t) k);
        }
        used_ += k;
        return best;
    }

    // the run starting at i goes back; returns its length
    uint32_t give(uint32_t i) {
        const uint32_t own = len_[i];
        uint32_t s = i;
        uint32_t l = own;
        used_ -= own;
        if (s > 0 && free_[s - 1]) {
            const uint32_t ll = len_[s - 1];
            unlink((int32_t) (s - ll));
            s -= ll;
            l += ll;
        }
        if (s + l < n_ && free_[s + l]) {
            const uint32_t rl = len_[s + l];
            unlink((int32_t) (s + l));
            l += rl;
        }
        mark(s, l, true);
        push((int32_t) s);
        return own;
    }

    // the length of the used run starting at i
    uint32_t len(uint32_t i) const { return len_[i]; }

    // extend the used run at i to k granules from the free run right after it; false leaves it as it was
    bool grow(uint32_t i, uint32_t k) {
        const uint32_t l = len_[i];
        if (k <= l) {
            return true;
        }
        const uint32_t r = i + l;
        if (r >= n_ || !free_[r] || l + len_[r] < k) {
            return false;
        }
        const uint32_t rl = len_[r];
        unlink((int32_t) r);
        mark(i, k, false);
        if (l + rl > k) {
            mark(i + k, l + rl - k, true);
            push((int32_t) (i + k));
        }
        used_ += k - l;
        return true;
    }

    uint32_t largest_free() const {
        uint32_t m = 0;
        for (int32_t i = head_; i >= 0; i = next_[i]) {
            m = len_[i] > m ? len_[i] : m;
        }
        return m;
    }

private:
    // a run is tagged at its head and its tail; interior tags are stale and never read
    void mark(uint32_t s, uint32_t l, bool is_free) {
        len_[s] = l;
        len_[s + l - 1] = l;
        free_[s] = is_free;
        free_[s + l - 1] = is_free;
    }
    void push(int32_t i) {
        prev_[i] = -1;
        next_[i] = head_;
        if (head_ >= 0) {
            prev_[head_] = i;
        }
        head_ = i;
        n_runs_++;
    }
    void unlink(int32_t i) {
        if (prev_[i] >= 0) {
            next_[prev_[i]] = next_[i];
        } else {
            head_ = next_[i];
        }
        if (next_[i] >= 0) {
            prev_[next_[i]] = prev_[i];
        }
        n_runs_--;
    }

    uint32_t              n_      = 0;
    std::vector<uint32_t> len_;
    std::vector<uint8_t>  free_;
    std::vector<int32_t>  next_;
    std::vector<int32_t>  prev_;
    int32_t               head_   = -1;
    uint32_t              used_   = 0;
    uint32_t              n_runs_ = 0;
};
