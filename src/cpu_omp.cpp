// cpu-simd and cpu-openmp: OpenMP + SIMD backend.

#include <omp.h>

#include "cpu_backends.h"

void score_omp(const float* corpus, size_t n, size_t d, const float* queries, size_t qb,
               float* scores) {
    // Documents are split into contiguous chunks, one per thread. For each
    // document, the row (d floats, 1.5 KB at d = 384) is read from memory once
    // and then stays in L1 cache while it is scored against every query in
    // the block.
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        const float* x = corpus + i * d;
        for (size_t q = 0; q < qb; ++q) {
            const float* qv = queries + q * d;
            float s = 0.0f;
            // The reduction clause allows the compiler to split the sum
            // across SIMD lanes, which reorders the additions.
#pragma omp simd reduction(+ : s)
            for (size_t j = 0; j < d; ++j) s += qv[j] * x[j];
            scores[q * n + i] = s;
        }
    }
}

std::vector<Hit> select_omp(const float* row, size_t n, size_t k) {
    const int threads = omp_get_max_threads();
    std::vector<std::vector<Hit>> partial(threads);

#pragma omp parallel
    {
        // Same static split of documents as the scoring loop.
        const int t = omp_get_thread_num();
        const int nt = omp_get_num_threads();
        const size_t begin = n * t / nt;
        const size_t end = n * (t + 1) / nt;
        partial[t] = topk_range(row, begin, end, k);
    }

    TopK merged(k);
    for (const auto& p : partial)
        for (const Hit& h : p) merged.push(h);
    return merged.sorted();
}
