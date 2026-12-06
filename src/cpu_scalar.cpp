// cpu-scalar: sequential baseline.
// This file is compiled with auto-vectorization turned off (see Makefile), so
// each dot product is a scalar loop that adds the D products in order.
//
// The loop order (documents outside, queries inside) is the same as in cpu-simd/cpu-openmp,
// so each document row is read once per block of queries in both. The only
// difference between cpu-scalar and cpu-simd is then SIMD.

#include "cpu_backends.h"

void score_scalar(const float* corpus, size_t n, size_t d, const float* queries, size_t qb,
              float* scores) {
    for (size_t i = 0; i < n; ++i) {
        const float* x = corpus + i * d;
        for (size_t q = 0; q < qb; ++q) {
            const float* qv = queries + q * d;
            float s = 0.0f;
            for (size_t j = 0; j < d; ++j) s += qv[j] * x[j];
            scores[q * n + i] = s;
        }
    }
}

std::vector<Hit> select_scalar(const float* row, size_t n, size_t k) {
    return topk_range(row, 0, n, k);
}
