// C interface to the search backends, built as bin/libsearch.so and loaded
// with ctypes by scripts/mpi_search.py. Each MPI rank opens one handle on its
// shard of the corpus, then calls ls_search once per repetition. The GPU
// backends are included only when the library is built with nvcc (WITH_CUDA).

#include <omp.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "cpu_backends.h"
#ifdef WITH_CUDA
#include "gpu_backends.h"
#endif

namespace {
struct Handle {
    bool use_omp = false;
    const float* corpus = nullptr;  // CPU backends read the caller's array directly
    size_t n = 0, d = 0, k = 0;
    std::vector<float> scores;      // CPU work buffer, kQueryBlock x n
    std::vector<Hit> results;       // max_b x k
#ifdef WITH_CUDA
    GpuSearch* gpu = nullptr;
#endif
};
}  // namespace

extern "C" {

// Opens a search over corpus (n x d, row-major, unit-length rows) for batches
// of up to max_b queries with k results each. CPU backends keep a pointer to
// corpus, so the caller must keep the array alive until ls_close. threads is
// used by cpu-openmp, device by the GPU backends. Returns null, after
// printing the reason, if an argument is invalid.
void* ls_open(const char* backend, const float* corpus, int64_t n, int d, int max_b, int k,
              int threads, int device) {
    const std::string be = backend;
    Handle* h = new Handle;
    h->n = n;
    h->d = d;
    h->k = k;
    h->results.resize((size_t)max_b * k);
    if (be == "cpu-scalar" || be == "cpu-simd" || be == "cpu-openmp") {
        if (k >= 1 && k <= n) {
            h->use_omp = be != "cpu-scalar";
            omp_set_num_threads(be == "cpu-openmp" ? threads : 1);
            h->corpus = corpus;
            h->scores.resize(kQueryBlock * n);
            return h;
        }
        std::fprintf(stderr, "k must be in [1, n]\n");
    } else {
#ifdef WITH_CUDA
        GpuSetup setup;
        h->gpu = gpu_open(be, corpus, (int)n, d, max_b, k, 256, device, &setup);
        if (h->gpu) return h;
#else
        (void)device;
        std::fprintf(stderr, "backend %s is not available in this build\n", backend);
#endif
    }
    delete h;
    return nullptr;
}

// Searches b <= max_b queries (b x d, row-major). Writes b x k document
// indices (0-based within this corpus) and scores, best first.
void ls_search(void* handle, const float* queries, int b, int32_t* ids, float* scores) {
    Handle* h = static_cast<Handle*>(handle);
#ifdef WITH_CUDA
    if (h->gpu) {
        GpuStages st;
        gpu_search(h->gpu, queries, b, h->results.data(), &st);
    } else
#endif
    {
        double score_ms = 0.0, select_ms = 0.0;
        cpu_search(h->use_omp, h->corpus, h->n, h->d, queries, b, h->k, h->scores.data(),
                   h->results.data(), score_ms, select_ms);
    }
    for (size_t i = 0; i < (size_t)b * h->k; ++i) {
        ids[i] = h->results[i].id;
        scores[i] = h->results[i].score;
    }
}

void ls_close(void* handle) {
    Handle* h = static_cast<Handle*>(handle);
#ifdef WITH_CUDA
    if (h->gpu) gpu_close(h->gpu);
#endif
    delete h;
}

}  // extern "C"
