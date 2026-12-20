#include "hc-wide.cuh"

#include "common-math.cuh"
#include "skinny-reduce.cuh"

#include <algorithm>
#include <cstdlib>

int ggml_cuda_hc_dec_max_rows() {
    static const int rows = [] {
#if defined(GGML_USE_HIP)
        const char * on = getenv("GGML_HIP_HC_DEC_WIDE");
        const char * mx = getenv("GGML_HIP_HC_DEC_WIDE_MAX");
#else
        const char * on = getenv("GGML_CUDA_HC_DEC_WIDE");
        const char * mx = getenv("GGML_CUDA_HC_DEC_WIDE_MAX");
#endif
        if (on == nullptr || atoi(on) == 0) {
            return 8;
        }
        return mx != nullptr ? std::min(128, std::max(8, atoi(mx))) : 32;
    }();
    return rows;
}

static constexpr int HCW_HC  = 4;  // streams
static constexpr int HCW_UCB = 8;  // channels per block, of all streams: 32 weight rows
static constexpr int HCW_RW  = 4;  // rows per warp
static constexpr int HCW_MW  = 4;  // words per lane and row, n_lo <= 512
static constexpr int HCW_TT  = 32; // graph rows per block

// a block takes 8 channels of all 4 streams for 32 graph rows; the weights stay in registers while the rows pass
// in groups of 8, whose 4x8 sums per warp end one per lane after the reduce-scatter
static __global__ void __launch_bounds__(256) hc_dec_wide_up(const char * __restrict__ w_up, int64_t nb_up,
        const block_q8_1 * __restrict__ ql, int64_t sql, int n_lo, const float * __restrict__ xn, int n_embd,
        float * __restrict__ mixed, int64_t sd1, float pre_scale, int nt) {
    __shared__ int   qlo[HCW_TT][512/4];
    __shared__ float dlo[HCW_TT][512/QK8_0];
    __shared__ float g[HCW_TT][HCW_HC][HCW_UCB];

    const int warp  = threadIdx.x / 32;
    const int lane  = threadIdx.x % 32;
    const int nb_lo = n_lo / QK8_0;
    const int nw    = nb_lo*8;
    const int c0    = blockIdx.x*HCW_UCB;
    const int t0    = blockIdx.y*HCW_TT;
    const int ntt   = min(HCW_TT, nt - t0);

    int   qw[HCW_RW][HCW_MW];
    float dw[HCW_RW][HCW_MW];
#pragma unroll
    for (int i = 0; i < HCW_RW; ++i) {
        const int q = warp*HCW_RW + i;
        const block_q8_0 * wr = (const block_q8_0 *) (w_up + ((int64_t) (q / HCW_UCB)*n_embd + c0 + q % HCW_UCB)*nb_up);
#pragma unroll
        for (int j = 0; j < HCW_MW; ++j) {
            const int w = lane + 32*j;
            qw[i][j] = 0;
            dw[i][j] = 0.0f;
            if (w < nw) {
                const uint16_t * p = (const uint16_t *) (wr[w / 8].qs + 4*(w % 8));
                qw[i][j] = (int) (p[0] | ((uint32_t) p[1] << 16));
                dw[i][j] = __half2float(wr[w / 8].d);
            }
        }
    }
#pragma unroll 4
    for (int e = threadIdx.x; e < HCW_TT*nw; e += blockDim.x) {
        const int t = e / nw;
        const int w = e - t*nw;
        const bool ok = t < ntt;
        const block_q8_1 * b = ql + (int64_t) (t0 + t)*sql + w / 8;
        qlo[t][w] = ok ? ((const int *) b->qs)[w % 8] : 0;
        if (w % 8 == 0) {
            dlo[t][w / 8] = ok ? __low2float(b->ds) : 0.0f;
        }
    }
    __syncthreads();

    for (int tc = 0; tc < ntt; tc += 8) {
        float acc[HCW_RW*8];
#pragma unroll
        for (int k = 0; k < HCW_RW*8; ++k) {
            acc[k] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < HCW_MW; ++j) {
            const int w = lane + 32*j;
            if (w < nw) {
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const int   y  = qlo[tc + t][w];
                    const float dy = dlo[tc + t][w / 8];
#pragma unroll
                    for (int i = 0; i < HCW_RW; ++i) {
                        acc[i*8 + t] += dw[i][j]*dy * (float) ggml_cuda_dp4a(qw[i][j], y, 0);
                    }
                }
            }
        }
        sk_reduce_scatter<HCW_RW*8>(acc, lane);
        const int i = lane / 8;
        const int t = lane % 8;
        const int q = warp*HCW_RW + i;
        if (tc + t < ntt) {
            g[tc + t][q / HCW_UCB][q % HCW_UCB] = acc[0];
        }
    }
    __syncthreads();

    for (int e = threadIdx.x; e < ntt*HCW_UCB; e += blockDim.x) {
        const int t = e / HCW_UCB;
        const int c = e % HCW_UCB;
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < HCW_HC; ++s) {
            sum += xn[((int64_t) (t0 + t)*HCW_HC + s)*n_embd + c0 + c] * (1.0f / (1.0f + expf(-g[t][s][c])));
        }
        mixed[(int64_t) (t0 + t)*sd1 + c0 + c] = pre_scale * sum;
    }
}

void ggml_cuda_hc_dec_wide_up(cudaStream_t stream, const char * w_up, int64_t nb_up, const void * ql, int64_t sql, int n_lo,
        const float * xn, int n_embd, float * mixed, int64_t sd1, float pre_scale, int nt) {
    GGML_ASSERT(n_lo % QK8_0 == 0 && n_lo <= 512 && n_embd % HCW_UCB == 0 && nt >= 1);
    const dim3 grid((unsigned) (n_embd / HCW_UCB), (unsigned) ((nt + HCW_TT - 1) / HCW_TT), 1);
    hc_dec_wide_up<<<grid, 256, 0, stream>>>(w_up, nb_up, (const block_q8_1 *) ql, sql, n_lo, xn, n_embd, mixed, sd1, pre_scale, nt);
    CUDA_CHECK(cudaGetLastError());
}
