// graph-probe.cpp - what does a captured HIP graph hand back: node types, and for a kernel node
// its func, geometry and kernelParams. Run on lab1x3 next to aql-bench.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

extern "C" void bench_launch_tiny(float* p, int n, unsigned blocks, unsigned threads, hipStream_t s);
extern "C" void bench_launch_touch(unsigned* x, hipStream_t s);

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    printf("%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1); } } while (0)

int main() {
    CK(hipSetDevice(0));
    float* d_p = nullptr;
    unsigned* d_x = nullptr;
    CK(hipMalloc(&d_p, 4096 * sizeof(float)));
    CK(hipMalloc(&d_x, sizeof(unsigned)));
    hipStream_t stream;
    CK(hipStreamCreate(&stream));
    hipGraph_t graph = nullptr;
    CK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    bench_launch_tiny(d_p, 4096, 16, 256, stream);
    bench_launch_touch(d_x, stream);
    CK(hipMemsetAsync(d_p, 0, 16, stream));
    CK(hipStreamEndCapture(stream, &graph));

    size_t n = 0;
    CK(hipGraphGetNodes(graph, nullptr, &n));
    std::vector<hipGraphNode_t> nodes(n);
    CK(hipGraphGetNodes(graph, nodes.data(), &n));
    printf("graph nodes: %zu\n", n);
    for (size_t i = 0; i < n; ++i) {
        hipGraphNodeType type;
        CK(hipGraphNodeGetType(nodes[i], &type));
        if (type == hipGraphNodeTypeKernel) {
            hipKernelNodeParams p{};
            CK(hipGraphKernelNodeGetParams(nodes[i], &p));
            printf("node %zu kernel: func %p grid (%u,%u,%u) block (%u,%u,%u) shm %u extra %p params %p\n",
                   i, p.func, p.gridDim.x, p.gridDim.y, p.gridDim.z, p.blockDim.x, p.blockDim.y,
                   p.blockDim.z, p.sharedMemBytes, (void*)p.extra, (void*)p.kernelParams);
            Dl_info di{};
            if (dladdr(p.func, &di)) printf("  dladdr: %s in %s\n", di.dli_sname ? di.dli_sname : "?",
                                             di.dli_fname ? di.dli_fname : "?");
            else printf("  dladdr: no symbol\n");
            if (p.kernelParams) {
                printf("  params[0] %p -> %p\n", (void*)p.kernelParams[0], *(void**)p.kernelParams[0]);
                printf("  params[1] %p -> %d\n", (void*)p.kernelParams[1], *(int*)p.kernelParams[1]);
            }
        } else if (type == hipGraphNodeTypeMemcpy) {
            hipMemcpyNodeParams p{};
            printf("node %zu memcpy\n", i);
        } else if (type == hipGraphNodeTypeMemset) {
            hipMemsetParams p{};
            printf("node %zu memset\n", i);
        } else {
            printf("node %zu type %d\n", i, (int)type);
        }
    }
    return 0;
}
