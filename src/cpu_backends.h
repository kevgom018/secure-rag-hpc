// CPU scoring and selection backends.
//
// Scoring writes one row of n scores per query: scores[q * n + i] is the dot
// product of query q with document i. Selection then reduces each row to its
// top k hits. Keeping the two phases separate lets the timing report scoring
// and selection on their own, the same split the GPU version uses.
#pragma once

#include <cstddef>
#include <vector>

#include "topk.h"

// cpu-scalar: plain sequential loops, compiled with auto-vectorization disabled.
void score_scalar(const float* corpus, size_t n, size_t d, const float* queries, size_t qb,
              float* scores);
std::vector<Hit> select_scalar(const float* row, size_t n, size_t k);

// cpu-simd/cpu-openmp: SIMD dot products, documents split across OpenMP threads, each
// document row reused for every query in the block while it is in cache.
// cpu-simd is this code run with one thread.
void score_omp(const float* corpus, size_t n, size_t d, const float* queries, size_t qb,
               float* scores);
// Each thread keeps a top-k list for its share of the row; the lists are
// merged at the end. The merge uses the same ordering as select_scalar, so the
// result does not depend on the thread count.
std::vector<Hit> select_omp(const float* row, size_t n, size_t k);
