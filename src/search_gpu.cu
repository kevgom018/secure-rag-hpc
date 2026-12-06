// GPU search program: exact top-K cosine similarity with CUDA.
//
// Backends:
//   gpu-basic      naive scoring kernel, corpus row-major (N x D), top-K on the host
//   gpu-coalesced  coalesced scoring kernel, corpus transposed (D x N), query in
//                  shared memory, top-K on the host
//   gpu-topk       gpu-coalesced scoring, then a second kernel selects top-K candidates on the GPU,
//                  so only a few candidates per query are copied back (K <= 32)
//   gpu-batched    gpu-topk, but each thread scores its document against 8 queries,
//                  so the corpus is read once per 8 queries instead of once per query
//
// Usage:
//   search_gpu --backend gpu-basic|gpu-coalesced|gpu-topk|gpu-batched --corpus FILE --queries FILE
//              --n N --d D --b B [--k 10] [--block 256]
//              [--warmup 5] [--reps 20] [--out-ids FILE] [--out-scores FILE]
//
// stdout: one CSV header line, then one line per measured repetition.
// Columns (milliseconds): init = first CUDA call; upload = layout change,
// allocation and corpus copy; h2d = query copy; score = scoring kernel;
// topk = selection kernel (gpu-topk and gpu-batched); d2h = copy of scores or candidates back;
// host_select = top-K or merge on the CPU; search = h2d through final IDs.

#include <cuda_runtime.h>

#include "common.h"
#include "cpu_backends.h"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                         cudaGetErrorString(err_), __FILE__, __LINE__);         \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------------------
// Scoring kernels. Grid: x covers documents, y is the query index.
// Each thread computes the score of one document for one query.
// ---------------------------------------------------------------------------

// gpu-basic: corpus row-major, corpus[i * d + j]. In one loop iteration the 32
// threads of a warp read 32 different rows, d floats apart in memory, so
// every thread needs its own memory transaction (uncoalesced).
__global__ void score_basic(const float* __restrict__ corpus, const float* __restrict__ queries,
                         float* __restrict__ scores, int n, int d) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;  // document
    const size_t q = blockIdx.y;                                       // query
    if (i >= (size_t)n) return;
    const float* x = corpus + i * d;
    const float* qv = queries + q * d;
    float s = 0.0f;
    for (int j = 0; j < d; ++j) s += qv[j] * x[j];
    scores[q * n + i] = s;
}

// gpu-coalesced: corpus transposed, corpusT[j * n + i]. In one loop iteration the 32
// threads of a warp read 32 consecutive floats (one 128-byte line), so the
// warp's reads combine into a single transaction (coalesced).
// The query is read by every thread, so the block loads it once into shared
// memory and all threads read it from there.
__global__ void score_coalesced(const float* __restrict__ corpusT, const float* __restrict__ queries,
                         float* __restrict__ scores, int n, int d) {
    extern __shared__ float qs[];  // d floats, size set at launch
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t q = blockIdx.y;

    // All threads help load the query, including those past the end of the
    // corpus, and wait until the load is complete before anyone reads it.
    for (int j = threadIdx.x; j < d; j += blockDim.x) qs[j] = queries[q * d + j];
    __syncthreads();

    if (i >= (size_t)n) return;
    float s = 0.0f;
    for (int j = 0; j < d; ++j) s += qs[j] * corpusT[(size_t)j * n + i];
    scores[q * n + i] = s;
}

// gpu-batched: same memory layout as gpu-coalesced, but grid y is a group of
// QB queries and each thread scores its document against all of them. Every
// corpus value read from global memory is used QB times instead of once,
// the same reuse the CPU versions get from scoring 8 queries per pass.
// The sums are added in the same order as gpu-coalesced, so the scores are
// identical.
constexpr int QB = 8;

__global__ void score_batched(const float* __restrict__ corpusT, const float* __restrict__ queries,
                              float* __restrict__ scores, int n, int d, int b) {
    // The group's queries are stored interleaved, qs[j * QB + q], so the 8
    // values needed for dimension j sit next to each other and are read as
    // two float4 (16-byte) loads. float4 also gives the 16-byte alignment.
    extern __shared__ float4 qs4[];  // d * QB floats, size set at launch
    float* qs = reinterpret_cast<float*>(qs4);
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int q0 = blockIdx.y * QB;
    const int nq = min(QB, b - q0);  // the last group can have fewer queries

    // Missing queries in the last group are filled with zeros and never written.
    for (int t = threadIdx.x; t < d * QB; t += blockDim.x) {
        const int j = t / QB, q = t % QB;
        qs[t] = q < nq ? queries[(size_t)(q0 + q) * d + j] : 0.0f;
    }
    __syncthreads();

    if (i >= (size_t)n) return;
    float s[QB] = {};
    for (int j = 0; j < d; ++j) {
        const float x = corpusT[(size_t)j * n + i];
        const float4 a = qs4[2 * j], c = qs4[2 * j + 1];
        s[0] += a.x * x; s[1] += a.y * x; s[2] += a.z * x; s[3] += a.w * x;
        s[4] += c.x * x; s[5] += c.y * x; s[6] += c.z * x; s[7] += c.w * x;
    }
    // Fully unrolled, so s[] stays in registers.
#pragma unroll
    for (int q = 0; q < QB; ++q)
        if (q < nq) scores[(size_t)(q0 + q) * n + i] = s[q];
}

// ---------------------------------------------------------------------------
// gpu-topk and gpu-batched: top-K selection on the GPU.
// Grid: x = chunk of documents, y = query. Each block finds the top K of its
// chunk; the host merges the per-chunk lists (a few thousand candidates
// instead of N scores per query).
// ---------------------------------------------------------------------------

constexpr int TK_THREADS = 128;    // threads per block
constexpr int TK_CHUNK = 4096;     // documents per block (32 per thread)
constexpr int TK_MAX_K = 32;       // largest supported K

// Same ordering as the host: higher score first, then lower ID.
__device__ __forceinline__ bool better_dev(float sa, int ia, float sb, int ib) {
    return sa > sb || (sa == sb && ia < ib);
}

// Insert (s, id) into a list sorted best-first, keeping at most k entries.
__device__ void insert_sorted(float* ls, int* li, int& count, int k, float s, int id) {
    if (count == k && !better_dev(s, id, ls[k - 1], li[k - 1])) return;
    int pos = (count < k) ? count++ : k - 1;
    while (pos > 0 && better_dev(s, id, ls[pos - 1], li[pos - 1])) {
        ls[pos] = ls[pos - 1];
        li[pos] = li[pos - 1];
        --pos;
    }
    ls[pos] = s;
    li[pos] = id;
}

__global__ void topk_chunks(const float* __restrict__ scores, int n, int k,
                            float* __restrict__ out_s, int* __restrict__ out_i) {
    // Each thread's sorted list lives in shared memory so the block can
    // merge the lists afterwards. 128 threads x 32 entries x 8 bytes = 32 KB.
    __shared__ float sh_s[TK_THREADS * TK_MAX_K];
    __shared__ int sh_i[TK_THREADS * TK_MAX_K];
    __shared__ int sh_count[TK_THREADS];

    const int t = threadIdx.x;
    const size_t q = blockIdx.y;
    const int chunk = blockIdx.x;
    const int begin = chunk * TK_CHUNK;
    const int end = min(begin + TK_CHUNK, n);
    const float* row = scores + q * n;

    float* my_s = sh_s + t * TK_MAX_K;
    int* my_i = sh_i + t * TK_MAX_K;
    int count = 0;

    // Step 1: each thread scans every 128th document of the chunk. Neighbouring
    // threads read neighbouring scores, so these reads are coalesced.
    for (int i = begin + t; i < end; i += TK_THREADS) insert_sorted(my_s, my_i, count, k, row[i], i);
    sh_count[t] = count;
    __syncthreads();

    // Step 2: tree merge. At each step, thread t merges its list with the list
    // of thread t + stride, keeping the best k. After log2(128) = 7 steps,
    // thread 0 holds the block's top k. The barrier after each step makes sure
    // a list is complete before another thread reads it.
    for (int stride = 1; stride < TK_THREADS; stride *= 2) {
        if (t % (2 * stride) == 0) {
            float* os = sh_s + (t + stride) * TK_MAX_K;
            int* oi = sh_i + (t + stride) * TK_MAX_K;
            int na = sh_count[t], nb = sh_count[t + stride];
            float ms[TK_MAX_K];
            int mi[TK_MAX_K];
            int a = 0, b = 0, m = 0;
            while (m < k && (a < na || b < nb)) {
                bool take_a = b >= nb || (a < na && better_dev(my_s[a], my_i[a], os[b], oi[b]));
                if (take_a) { ms[m] = my_s[a]; mi[m] = my_i[a]; ++a; }
                else        { ms[m] = os[b];   mi[m] = oi[b];   ++b; }
                ++m;
            }
            for (int r = 0; r < m; ++r) { my_s[r] = ms[r]; my_i[r] = mi[r]; }
            sh_count[t] = m;
        }
        __syncthreads();
    }

    // Step 3: thread 0 writes the block's list. Unused slots get id -1.
    if (t == 0) {
        const size_t base = (q * gridDim.x + chunk) * (size_t)k;
        for (int r = 0; r < k; ++r) {
            bool valid = r < sh_count[0];
            out_s[base + r] = valid ? sh_s[r] : 0.0f;
            out_i[base + r] = valid ? sh_i[r] : -1;
        }
    }
}

// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    Args args{argc, argv};
    const std::string backend = args.str("--backend");
    const std::string corpus_path = args.str("--corpus");
    const std::string queries_path = args.str("--queries");
    const int n = (int)args.num("--n");
    const int d = (int)args.num("--d");
    const int b = (int)args.num("--b");
    const int k = (int)args.num("--k", 10);
    const int block = (int)args.num("--block", 256);
    const int warmup = (int)args.num("--warmup", 5);
    const int reps = (int)args.num("--reps", 20);
    const std::string out_ids = args.str("--out-ids", "");
    const std::string out_scores = args.str("--out-scores", "");

    if (backend != "gpu-basic" && backend != "gpu-coalesced" && backend != "gpu-topk" &&
        backend != "gpu-batched") {
        std::fprintf(stderr, "--backend must be gpu-basic, gpu-coalesced, gpu-topk or gpu-batched\n");
        return 2;
    }
    const bool transposed = backend != "gpu-basic";
    const bool batched = backend == "gpu-batched";
    const bool use_tk = backend == "gpu-topk" || batched;
    if (k < 1 || k > n) {
        std::fprintf(stderr, "k must be in [1, n]\n");
        return 2;
    }
    if (use_tk && k > TK_MAX_K) {
        std::fprintf(stderr, "%s supports k <= %d\n", backend.c_str(), TK_MAX_K);
        return 2;
    }
    if (block < 32 || block > 1024 || block % 32 != 0 || reps < 1 || warmup < 0) {
        std::fprintf(stderr, "invalid --block, --reps or --warmup\n");
        return 2;
    }

    std::vector<float> corpus = load_matrix(corpus_path, n, d);
    std::vector<float> queries = load_matrix(queries_path, b, d);
    size_t bad = count_non_unit_rows(corpus, n, d) + count_non_unit_rows(queries, b, d);
    if (bad) {
        std::fprintf(stderr, "%zu rows are not unit length\n", bad);
        return 1;
    }

    // ---- initialization (timed separately, not part of search) ------------
    auto t0 = Clock::now();
    CUDA_CHECK(cudaFree(0));  // forces context creation
    const double init_ms = ms_since(t0);

    size_t free_before = 0, total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total_mem));

    t0 = Clock::now();
    if (transposed) {
        // corpusT[j * n + i] = corpus[i * d + j]. Done for 32 documents at a
        // time: their rows (48 KB at d = 384) stay in cache while each
        // dimension j writes 32 consecutive floats. Groups are split across
        // OpenMP threads.
        std::vector<float> ct((size_t)n * d);
        constexpr int T = 32;
#pragma omp parallel for schedule(static)
        for (int i0 = 0; i0 < n; i0 += T) {
            const int i1 = std::min(i0 + T, n);
            for (int j = 0; j < d; ++j)
                for (int i = i0; i < i1; ++i) ct[(size_t)j * n + i] = corpus[(size_t)i * d + j];
        }
        corpus.swap(ct);
    }
    const int chunks = (n + TK_CHUNK - 1) / TK_CHUNK;
    const size_t n_scores = (size_t)b * n;
    const size_t n_cand = (size_t)b * chunks * k;

    float *d_corpus, *d_queries, *d_scores, *d_cand_s = nullptr;
    int* d_cand_i = nullptr;
    CUDA_CHECK(cudaMalloc(&d_corpus, (size_t)n * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_queries, (size_t)b * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scores, n_scores * sizeof(float)));
    if (use_tk) {
        CUDA_CHECK(cudaMalloc(&d_cand_s, n_cand * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cand_i, n_cand * sizeof(int)));
    }
    CUDA_CHECK(cudaMemcpy(d_corpus, corpus.data(), (size_t)n * d * sizeof(float),
                          cudaMemcpyHostToDevice));
    const double upload_ms = ms_since(t0);

    size_t free_after = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total_mem));
    const double gpu_mem_mb = (double)(free_before - free_after) / 1e6;

    // Pinned (page-locked) host buffers, so copies run at full PCIe speed.
    float *h_queries, *h_scores = nullptr, *h_cand_s = nullptr;
    int* h_cand_i = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_queries, (size_t)b * d * sizeof(float)));
    std::copy(queries.begin(), queries.end(), h_queries);
    if (use_tk) {
        CUDA_CHECK(cudaMallocHost(&h_cand_s, n_cand * sizeof(float)));
        CUDA_CHECK(cudaMallocHost(&h_cand_i, n_cand * sizeof(int)));
    } else {
        CUDA_CHECK(cudaMallocHost(&h_scores, n_scores * sizeof(float)));
    }

    cudaEvent_t ev[5];
    for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));

    // Grid y: one row of blocks per query, or per group of QB queries.
    const dim3 score_grid((n + block - 1) / block, batched ? (b + QB - 1) / QB : b);
    const dim3 tk_grid(chunks, b);
    std::vector<Hit> results((size_t)b * k);

    std::fprintf(stderr, "backend %s, n %d, d %d, b %d, k %d, block %d\n",
                 backend.c_str(), n, d, b, k, block);
    std::printf("backend,n,d,b,k,block,rep,init_ms,upload_ms,gpu_mem_mb,"
                "h2d_ms,score_ms,topk_ms,d2h_ms,host_select_ms,search_ms\n");

    for (int rep = -warmup; rep < reps; ++rep) {
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t_search = Clock::now();

        // Events: 0 before h2d, 1 after h2d / before scoring, 2 after scoring,
        // 3 after top-K kernel, 4 after d2h.
        CUDA_CHECK(cudaEventRecord(ev[0]));
        CUDA_CHECK(cudaMemcpy(d_queries, h_queries, (size_t)b * d * sizeof(float),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(ev[1]));
        if (batched)
            score_batched<<<score_grid, block, d * QB * sizeof(float)>>>(d_corpus, d_queries, d_scores, n, d, b);
        else if (transposed)
            score_coalesced<<<score_grid, block, d * sizeof(float)>>>(d_corpus, d_queries, d_scores, n, d);
        else
            score_basic<<<score_grid, block>>>(d_corpus, d_queries, d_scores, n, d);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev[2]));
        if (use_tk) {
            topk_chunks<<<tk_grid, TK_THREADS>>>(d_scores, n, k, d_cand_s, d_cand_i);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaEventRecord(ev[3]));
        if (use_tk) {
            CUDA_CHECK(cudaMemcpy(h_cand_s, d_cand_s, n_cand * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_cand_i, d_cand_i, n_cand * sizeof(int), cudaMemcpyDeviceToHost));
        } else {
            CUDA_CHECK(cudaMemcpy(h_scores, d_scores, n_scores * sizeof(float), cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaEventRecord(ev[4]));
        CUDA_CHECK(cudaEventSynchronize(ev[4]));

        // Host side: full top-K over N scores (gpu-basic, gpu-coalesced) or merge of the
        // per-chunk candidate lists (gpu-topk, gpu-batched). Same ordering rule either way.
        auto t_sel = Clock::now();
        for (int q = 0; q < b; ++q) {
            std::vector<Hit> top;
            if (use_tk) {
                TopK merged(k);
                const size_t base = (size_t)q * chunks * k;
                for (size_t c = 0; c < (size_t)chunks * k; ++c)
                    if (h_cand_i[base + c] >= 0) merged.push(h_cand_s[base + c], h_cand_i[base + c]);
                top = merged.sorted();
            } else {
                top = select_omp(h_scores + (size_t)q * n, n, k);
            }
            std::copy(top.begin(), top.end(), results.begin() + (size_t)q * k);
        }
        const double host_select_ms = ms_since(t_sel);
        const double search_ms = ms_since(t_search);

        float h2d_ms, score_ms, topk_ms, d2h_ms;
        CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, ev[0], ev[1]));
        CUDA_CHECK(cudaEventElapsedTime(&score_ms, ev[1], ev[2]));
        CUDA_CHECK(cudaEventElapsedTime(&topk_ms, ev[2], ev[3]));
        CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, ev[3], ev[4]));

        if (rep >= 0)
            std::printf("%s,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.1f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                        backend.c_str(), n, d, b, k, block, rep, init_ms, upload_ms, gpu_mem_mb,
                        h2d_ms, score_ms, topk_ms, d2h_ms, host_select_ms, search_ms);
    }

    if (!out_ids.empty()) {
        std::vector<int32_t> ids(results.size());
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = results[i].id;
        save_matrix(out_ids, ids);
    }
    if (!out_scores.empty()) {
        std::vector<float> s(results.size());
        for (size_t i = 0; i < s.size(); ++i) s[i] = results[i].score;
        save_matrix(out_scores, s);
    }

    for (auto& e : ev) cudaEventDestroy(e);
    cudaFreeHost(h_queries);
    if (h_scores) cudaFreeHost(h_scores);
    if (h_cand_s) cudaFreeHost(h_cand_s);
    if (h_cand_i) cudaFreeHost(h_cand_i);
    cudaFree(d_corpus);
    cudaFree(d_queries);
    cudaFree(d_scores);
    if (d_cand_s) cudaFree(d_cand_s);
    if (d_cand_i) cudaFree(d_cand_i);
    return 0;
}
