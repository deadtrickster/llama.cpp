// What an exec graph update does to GTT on HIP, and what a new exec for the same capture costs instead: re-captures
// a graph into an existing exec both ways and prints mem_info_gtt_used and the host time of each. Run it after a
// ROCm upgrade: on 7.14 the update keeps the argument buffers it replaces until the exec is destroyed.
// Build: hipcc --offload-arch=<gfx> -O2 -o hip-graph-exec-probe hip-graph-exec-probe.cpp
// Run: LD_LIBRARY_PATH=/opt/rocm/lib ./hip-graph-exec-probe [cycles] [nodes]

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include <hip/hip_runtime.h>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); exit(2); } } while (0)

static long g_prev = 0;

static long gtt() {
    for (int c = 0; c < 16; c++) {
        FILE * f = fopen(("/sys/class/drm/card" + std::to_string(c) + "/device/mem_info_gtt_used").c_str(), "r");
        if (!f) {
            continue;
        }
        long v = -1;
        if (fscanf(f, "%ld", &v) != 1) {
            v = -1;
        }
        fclose(f);
        if (v > 0) {
            return v;
        }
    }
    return -1;
}

static void report(const char * what, long & base) {
    const long g = gtt();
    printf("%-40s gtt %+9ld KiB (from %.1f MiB)\n", what, (g - base) / 1024, g / 1048576.0);
    base = g;
    fflush(stdout);
}

static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Big {
    float f[48];
    int   i[16];
};

__global__ void k_args(Big b, float * a, float * c, float * d, const float * e) {
    if (threadIdx.x == 99999) {
        a[0] = b.f[0] + c[0] + d[0] + e[0];
    }
}

static hipGraph_t capture(hipStream_t s, float * a, float * b, float * c, int nnodes, int variant) {
    hipGraph_t g = nullptr;
    CK(hipStreamBeginCapture(s, hipStreamCaptureModeRelaxed));
    for (int i = 0; i < nnodes; i++) {
        Big bg{};
        bg.i[3] = variant + i; // every node's arguments change from one capture to the next
        k_args<<<8, 64, 0, s>>>(bg, a, b, c, b);
    }
    CK(hipStreamEndCapture(s, &g));
    return g;
}

int main(int argc, char ** argv) {
    const int cycles = argc > 1 ? atoi(argv[1]) : 300;
    const int nnodes = argc > 2 ? atoi(argv[2]) : 500;
    CK(hipInit(0));
    float * a, * b, * c;
    CK(hipMalloc(&a, 8 << 20));
    CK(hipMalloc(&b, 8 << 20));
    CK(hipMalloc(&c, 8 << 20));
    hipStream_t s;
    CK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    k_args<<<1, 1, 0, s>>>(Big{}, a, b, c, b);
    CK(hipStreamSynchronize(s));

    for (int mode = 0; mode < 2; mode++) {
        long base = gtt();
        hipGraphExec_t ge = nullptr;
        hipGraph_t g = capture(s, a, b, c, nnodes, 0);
        CK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        CK(hipGraphDestroy(g));
        CK(hipGraphLaunch(ge, s));
        CK(hipStreamSynchronize(s));
        report(mode == 0 ? "update: first exec" : "recreate: first exec", base);
        double t_apply = 0;
        for (int i = 0; i < cycles; i++) {
            g = capture(s, a, b, c, nnodes, i + 1);
            const double t0 = now_us();
            if (mode == 0) {
                hipGraphNode_t errn = nullptr;
                hipGraphExecUpdateResult res = hipGraphExecUpdateSuccess;
                CK(hipGraphExecUpdate(ge, g, &errn, &res));
            } else {
                hipGraphExec_t old = ge;
                CK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
                CK(hipGraphExecDestroy(old));
            }
            t_apply += now_us() - t0;
            CK(hipGraphDestroy(g));
            CK(hipGraphLaunch(ge, s));
            CK(hipStreamSynchronize(s));
            if (i == 9 || i == 49) {
                char what[64];
                snprintf(what, sizeof what, "%s: after %d", mode == 0 ? "update" : "recreate", i + 1);
                report(what, base);
            }
        }
        char what[64];
        snprintf(what, sizeof what, "%s: after %d, %.3f ms each", mode == 0 ? "update" : "recreate", cycles, t_apply / cycles / 1000);
        report(what, base);
        CK(hipGraphExecDestroy(ge));
        CK(hipStreamSynchronize(s));
        report("   after destroying the exec", base);
    }
    return 0;
}
