// GPU search backends (CUDA), used by the search_gpu program and by
// libsearch.so for the MPI version. No CUDA types appear here, so plain C++
// files can include this header.
//
//   gpu-basic      naive scoring kernel, corpus row-major (N x D), top-K on the host
//   gpu-coalesced  coalesced scoring kernel, corpus transposed (D x N), query in
//                  shared memory, top-K on the host
//   gpu-topk       gpu-coalesced scoring, then a second kernel selects top-K candidates on the GPU,
//                  so only a few candidates per query are copied back (K <= 32)
//   gpu-batched    gpu-topk, but each thread scores its document against 8 queries,
//                  so the corpus is read once per 8 queries instead of once per query
#pragma once

#include <string>

#include "topk.h"

constexpr int GPU_TOPK_MAX_K = 32;  // largest K for gpu-topk and gpu-batched

// One-time setup costs, reported separately from search time.
struct GpuSetup {
    double init_ms;     // CUDA context creation
    double upload_ms;   // layout change, allocation and corpus copy
    double gpu_mem_mb;  // device memory taken by the buffers
};

// Stage times of one search, in milliseconds: query copy to the GPU, scoring
// kernel, top-K kernel (gpu-topk, gpu-batched), copy of scores or candidates
// back, and top-K or merge on the CPU.
struct GpuStages {
    float h2d_ms, score_ms, topk_ms, d2h_ms;
    double host_select_ms;
};

struct GpuSearch;  // device buffers and settings, defined in gpu_backends.cu

// Checks the arguments, then copies the corpus (n x d, row-major) to GPU
// number `device` (taken modulo the GPU count). Searches can then use up to
// max_b queries each and return k results per query. Returns null, after
// printing the reason, if an argument is invalid.
GpuSearch* gpu_open(const std::string& backend, const float* corpus, int n, int d, int max_b,
                    int k, int block, int device, GpuSetup* setup);

// Searches b <= max_b queries (b x d, row-major). results gets b x k hits,
// best first. Returns once all GPU work is finished.
void gpu_search(GpuSearch* g, const float* queries, int b, Hit* results, GpuStages* stages);

void gpu_close(GpuSearch* g);
