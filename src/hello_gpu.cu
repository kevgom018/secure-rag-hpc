// Toolchain check for the GPU machine (M0).
// Prints the device properties used later in the report (SM count, memory,
// bandwidth inputs) and runs a vector add whose result is checked on the host.

#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                         cudaGetErrorString(err_), __FILE__, __LINE__);         \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

// One thread per element.
__global__ void vec_add(const float* a, const float* b, float* c, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    std::printf("CUDA devices: %d\n", count);
    for (int dev = 0; dev < count; ++dev) {
        cudaDeviceProp p;
        CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
        int mem_clock_khz = 0, bus_width = 0;
        cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev);
        cudaDeviceGetAttribute(&bus_width, cudaDevAttrGlobalMemoryBusWidth, dev);
        std::printf("  [%d] %s, compute %d.%d, %d SMs, %.1f GB, L2 %d KB, "
                    "shared/block %zu KB, memory clock %d MHz, bus %d bits\n",
                    dev, p.name, p.major, p.minor, p.multiProcessorCount,
                    p.totalGlobalMem / 1e9, p.l2CacheSize / 1024,
                    p.sharedMemPerBlock / 1024, mem_clock_khz / 1000, bus_width);
    }
    int runtime = 0, driver = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    CUDA_CHECK(cudaDriverGetVersion(&driver));
    std::printf("CUDA runtime %d, driver %d\n", runtime, driver);

    const size_t n = 1 << 24;  // 16M elements, 64 MB per array
    std::vector<float> a(n), b(n), c(n);
    for (size_t i = 0; i < n; ++i) {
        a[i] = (float)(i % 1000);
        b[i] = 2.0f * (float)(i % 7);
    }

    float *da, *db, *dc;
    CUDA_CHECK(cudaMalloc(&da, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&db, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dc, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(da, a.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, b.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    const int block = 256;
    const int grid = (int)((n + block - 1) / block);

    // Warm-up launch, so the timed launch excludes one-time setup.
    vec_add<<<grid, block>>>(da, db, dc, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    vec_add<<<grid, block>>>(da, db, dc, n);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaGetLastError());
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    CUDA_CHECK(cudaMemcpy(c.data(), dc, n * sizeof(float), cudaMemcpyDeviceToHost));
    size_t errors = 0;
    for (size_t i = 0; i < n; ++i)
        if (c[i] != a[i] + b[i]) ++errors;

    // 3 arrays x n floats move through memory: 2 reads + 1 write.
    double gbps = 3.0 * n * sizeof(float) / (ms / 1e3) / 1e9;
    std::printf("vec_add: n = %zu, %.3f ms, %.1f GB/s effective, %zu errors -> %s\n", n, ms, gbps, errors, errors ? "FAIL" : "PASS");

    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);
    return errors ? 1 : 0;
}
