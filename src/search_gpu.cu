// GPU search program: exact top-K cosine similarity with CUDA. The kernels and
// the GPU steps are in gpu_backends.cu; this file reads the inputs, repeats the
// search and prints the timings.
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
// host_select = top-K or merge on the CPU; search = whole search, end to end.

#include "common.h"
#include "gpu_backends.h"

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

    if (reps < 1 || warmup < 0) {
        std::fprintf(stderr, "invalid --reps or --warmup\n");
        return 2;
    }

    std::vector<float> corpus = load_matrix(corpus_path, n, d);
    std::vector<float> queries = load_matrix(queries_path, b, d);
    size_t bad = count_non_unit_rows(corpus, n, d) + count_non_unit_rows(queries, b, d);
    if (bad) {
        std::fprintf(stderr, "%zu rows are not unit length\n", bad);
        return 1;
    }

    // Initialization and upload, timed separately from search.
    GpuSetup setup;
    GpuSearch* g = gpu_open(backend, corpus.data(), n, d, b, k, block, 0, &setup);
    if (!g) return 2;

    std::vector<Hit> results((size_t)b * k);
    std::fprintf(stderr, "backend %s, n %d, d %d, b %d, k %d, block %d\n",
                 backend.c_str(), n, d, b, k, block);
    std::printf("backend,n,d,b,k,block,rep,init_ms,upload_ms,gpu_mem_mb,"
                "h2d_ms,score_ms,topk_ms,d2h_ms,host_select_ms,search_ms\n");

    for (int rep = -warmup; rep < reps; ++rep) {
        GpuStages st;
        auto t_search = Clock::now();
        gpu_search(g, queries.data(), b, results.data(), &st);
        const double search_ms = ms_since(t_search);

        if (rep >= 0)
            std::printf("%s,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.1f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                        backend.c_str(), n, d, b, k, block, rep, setup.init_ms, setup.upload_ms,
                        setup.gpu_mem_mb, st.h2d_ms, st.score_ms, st.topk_ms, st.d2h_ms,
                        st.host_select_ms, search_ms);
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
    gpu_close(g);
    return 0;
}
