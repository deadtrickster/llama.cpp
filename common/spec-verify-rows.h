#pragma once

// The target model's hidden rows one sequence keeps from its last batch, for the draft speculator to pick from.
// Row i is the token at the batch's first row + i, and accept() reads row min(n_accepted, n_rows - 1) with
// n_accepted <= n_max: so a sequence needs n_max + 1 rows and no more.
//
// A std::vector resized to the batch's row count grew to the widest batch the server ever batched (a 2048-row
// prefill) and kept that capacity for the life of the server, ~42 MB a sequence for a 5120-wide nextn head. This
// holds n_max + 1 rows sized once at init, and a batch wider than that is not stashed: the caller takes its last
// row straight from the batch.

#include <algorithm>
#include <cstdint>
#include <vector>

struct common_spec_verify_rows {
    int32_t            cap    = 0; // rows this store holds, fixed at init
    int32_t            n_rows = 0; // rows the last batch asked for
    int32_t            stride = 0; // floats in a row
    std::vector<float> data;

    // allocate once: (n_max + 1) rows of n_embd floats
    void init(int32_t n_max, int32_t n_embd) {
        cap    = std::max(n_max, 0) + 1;
        n_rows = 0;
        stride = std::max(n_embd, 0);
        data.assign((size_t) cap * stride, 0.0f);
    }

    // a batch of `batch_rows` rows arrived: this many of its first rows are where accept() can read them
    void batch(int32_t batch_rows) {
        n_rows = std::max(batch_rows, 0);
    }

    int32_t keep() const {
        return std::min(n_rows, cap);
    }

    // the row accept() reads for i, inside what was stashed
    int32_t index(int32_t i) const {
        return cap > 0 ? std::min(std::max(i, 0), cap - 1) : 0;
    }

    float * row(int32_t i) {
        return data.data() + (size_t) i * stride;
    }

    const float * row(int32_t i) const {
        return data.data() + (size_t) i * stride;
    }
};
