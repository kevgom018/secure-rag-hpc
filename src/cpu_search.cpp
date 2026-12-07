// The CPU search loop shared by search_cpu and libsearch.so.

#include "common.h"
#include "cpu_backends.h"

void cpu_search(bool use_omp, const float* corpus, size_t n, size_t d, const float* queries,
                size_t b, size_t k, float* scores, Hit* results, double& score_ms,
                double& select_ms) {
    for (size_t q0 = 0; q0 < b; q0 += kQueryBlock) {
        const size_t qb = std::min(kQueryBlock, b - q0);
        const float* qptr = queries + q0 * d;

        auto t = Clock::now();
        if (use_omp)
            score_omp(corpus, n, d, qptr, qb, scores);
        else
            score_scalar(corpus, n, d, qptr, qb, scores);
        score_ms += ms_since(t);

        t = Clock::now();
        for (size_t q = 0; q < qb; ++q) {
            const float* row = scores + q * n;
            std::vector<Hit> top = use_omp ? select_omp(row, n, k) : select_scalar(row, n, k);
            std::copy(top.begin(), top.end(), results + (q0 + q) * k);
        }
        select_ms += ms_since(t);
    }
}
