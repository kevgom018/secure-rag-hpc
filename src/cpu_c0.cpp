// C0: sequential baseline.
// This file is compiled with auto-vectorization turned off (see Makefile), so
// each dot product is a scalar loop that adds the D products in order.
//
// The loop order (documents outside, queries inside) is the same as in C1/C2,
// so each document row is read once per block of queries in both. The only
// difference between C0 and C1 is then SIMD.

#include "cpu_backends.h"

void score_c0(const float* corpus, size_t n, size_t d, const float* queries, size_t qb,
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

std::vector<Hit> select_c0(const float* row, size_t n, size_t k) {
    return topk_range(row, 0, n, k);
}
