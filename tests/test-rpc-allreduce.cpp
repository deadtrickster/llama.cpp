// Pairwise allreduce between two RPC servers: after the reduction every rank must hold
// bit-identical data. The server reduces F32 tensors of >= 32768 elements over a BF16 wire,
// so the own partial has to be rounded like the peer's, not added at full precision.
// Usage: test-rpc-allreduce <endpoint-a> <endpoint-b> [ne]

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-rpc.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static uint64_t splitmix64(uint64_t & state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <endpoint-a> <endpoint-b> [ne]\n", argv[0]);
        return 1;
    }
    const int64_t ne = argc > 3 ? atoll(argv[3]) : 65536;

    ggml_time_init();
    ggml_backend_load_all();

    std::vector<ggml_backend_ptr> backends;
    backends.emplace_back(ggml_backend_rpc_init(argv[1], 0));
    backends.emplace_back(ggml_backend_rpc_init(argv[2], 0));
    if (!backends[0] || !backends[1]) {
        fprintf(stderr, "error: cannot connect to the RPC servers\n");
        return 1;
    }

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backends[0].get()));
    auto comm_init   = (ggml_backend_comm_init_t)            ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_init");
    auto comm_free   = (ggml_backend_comm_free_t)            ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_free");
    auto allreduce   = (ggml_backend_comm_allreduce_tensor_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_tensor");
    if (comm_init == nullptr || comm_free == nullptr || allreduce == nullptr) {
        fprintf(stderr, "error: the RPC backend has no communicator\n");
        return 1;
    }

    const size_t nbytes = (size_t) ne*sizeof(float);
    std::vector<ggml_context_ptr>     ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;
    std::vector<ggml_tensor *>        tensors;
    std::vector<std::vector<float>>   inputs(2, std::vector<float>(ne));

    for (int r = 0; r < 2; r++) {
        ggml_init_params params = {
            /* .mem_size   = */ ggml_tensor_overhead() + 16,
            /* .mem_buffer = */ nullptr,
            /* .no_alloc   = */ true,
        };
        ctxs.emplace_back(ggml_init(params));
        ggml_tensor * t = ggml_new_tensor_1d(ctxs.back().get(), GGML_TYPE_F32, ne);
        ggml_format_name(t, "allreduce_%d", r);
        bufs.emplace_back(ggml_backend_alloc_ctx_tensors(ctxs.back().get(), backends[r].get()));
        GGML_ASSERT(bufs.back() != nullptr);
        t->flags |= GGML_TENSOR_FLAG_COMPUTE;

        uint64_t state = (uint64_t) ne * 1000003u + (uint64_t) r;
        for (int64_t i = 0; i < ne; i++) {
            inputs[r][i] = (float) (splitmix64(state) >> 40) * (2.0f / (1 << 24)) - 1.0f;
        }
        ggml_backend_tensor_set(t, inputs[r].data(), 0, nbytes);
        tensors.push_back(t);
    }

    // one communicator across the two servers; CPU has no backend communicator so this is pairwise
    std::vector<ggml_backend_t> backend_list = { backends[0].get(), backends[1].get() };
    void * comm = comm_init(backend_list.data(), backend_list.size());
    if (comm == nullptr) {
        fprintf(stderr, "error: comm init failed\n");
        return 1;
    }
    const bool ok = allreduce(comm, tensors.data());
    comm_free(comm);
    if (!ok) {
        fprintf(stderr, "error: allreduce failed\n");
        return 1;
    }

    std::vector<std::vector<float>> results(2, std::vector<float>(ne));
    for (int r = 0; r < 2; r++) {
        ggml_backend_tensor_get(tensors[r], results[r].data(), 0, nbytes);
    }

    if (memcmp(results[0].data(), results[1].data(), nbytes) != 0) {
        int64_t n_differ = 0;
        int64_t first = -1;
        for (int64_t i = 0; i < ne; i++) {
            if (memcmp(&results[0][i], &results[1][i], sizeof(float)) != 0) {
                if (first < 0) {
                    first = i;
                }
                n_differ++;
            }
        }
        fprintf(stderr, "FAIL: ranks differ in %lld of %lld values, first at %lld: rank0 %.9g rank1 %.9g\n",
            (long long) n_differ, (long long) ne, (long long) first,
            (double) results[0][first], (double) results[1][first]);
        return 1;
    }

    // the result must also be close to the exact sum: a bound of 2 bf16 roundings
    const double bound_scale = 2.0 * std::ldexp(1.0, -8);
    for (int64_t i = 0; i < ne; i++) {
        const double ref = (double) inputs[0][i] + (double) inputs[1][i];
        const double err = std::fabs((double) results[0][i] - ref);
        if (!std::isfinite(results[0][i]) || err > bound_scale*(std::fabs((double) inputs[0][i]) + std::fabs((double) inputs[1][i]))) {
            fprintf(stderr, "FAIL: value %lld is %.9g, expected %.9g (err %.3g)\n",
                (long long) i, (double) results[0][i], ref, err);
            return 1;
        }
    }

    printf("OK: %lld elements, ranks bit-identical\n", (long long) ne);
    return 0;
}
