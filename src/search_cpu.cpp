// CPU search program: exact top-K cosine similarity with the cpu-scalar, cpu-simd or cpu-openmp
// backend.
//
// Usage:
//   search_cpu --backend cpu-scalar|cpu-simd|cpu-openmp --corpus FILE --queries FILE
//              --n N --d D --b B [--k 10] [--threads T]
//              [--warmup 5] [--reps 20] [--limit-queries L]
//              [--out-ids FILE] [--out-scores FILE]
//
// stdout: one CSV header line, then one line per measured repetition.
// stderr: setup information.
// --limit-queries uses only the first L queries (for large batches, where
// the CPU is timed on a subset and reported per query).
// --out-ids / --out-scores write the final B x K results (int32 / float32,
// row-major) for verification.

#include <omp.h>

#include "common.h"
#include "cpu_backends.h"

// Queries scored per pass over the corpus.
static const size_t kQueryBlock = 8;

int main(int argc, char** argv) {
    Args args{argc, argv};
    const std::string backend = args.str("--backend");
    const std::string corpus_path = args.str("--corpus");
    const std::string queries_path = args.str("--queries");
    const size_t n = (size_t)args.num("--n");
    const size_t d = (size_t)args.num("--d");
    const size_t b_file = (size_t)args.num("--b");
    const size_t k = (size_t)args.num("--k", 10);
    const int warmup = (int)args.num("--warmup", 5);
    const int reps = (int)args.num("--reps", 20);
    const size_t limit = (size_t)args.num("--limit-queries", (long long)b_file);
    const std::string out_ids = args.str("--out-ids", "");
    const std::string out_scores = args.str("--out-scores", "");

    if (backend != "cpu-scalar" && backend != "cpu-simd" && backend != "cpu-openmp") {
        std::fprintf(stderr, "--backend must be cpu-scalar, cpu-simd or cpu-openmp\n");
        return 2;
    }
    if (k == 0 || k > n) {
        std::fprintf(stderr, "k must be in [1, n]\n");
        return 2;
    }
    if (limit == 0 || limit > b_file || reps < 1 || warmup < 0) {
        std::fprintf(stderr, "invalid --limit-queries, --reps or --warmup\n");
        return 2;
    }

    // cpu-scalar is sequential by definition and cpu-simd is the OpenMP code on one thread.
    int threads = (int)args.num("--threads", omp_get_max_threads());
    if (backend != "cpu-openmp") threads = 1;
    omp_set_num_threads(threads);
    const bool use_omp = backend != "cpu-scalar";

    std::vector<float> corpus = load_matrix(corpus_path, n, d);
    std::vector<float> queries = load_matrix(queries_path, b_file, d);
    size_t bad = count_non_unit_rows(corpus, n, d) + count_non_unit_rows(queries, b_file, d);
    if (bad) {
        std::fprintf(stderr, "%zu rows are not unit length\n", bad);
        return 1;
    }

    const size_t b = limit;
    std::fprintf(stderr, "backend %s, n %zu, d %zu, b %zu, k %zu, threads %d\n",
                 backend.c_str(), n, d, b, k, threads);

    std::vector<float> scores(kQueryBlock * n);
    std::vector<Hit> results(b * k);

    std::printf("backend,n,d,b,k,threads,rep,score_ms,select_ms,search_ms\n");
    for (int rep = -warmup; rep < reps; ++rep) {
        double score_ms = 0.0, select_ms = 0.0;
        auto t_search = Clock::now();

        for (size_t q0 = 0; q0 < b; q0 += kQueryBlock) {
            const size_t qb = std::min(kQueryBlock, b - q0);
            const float* qptr = queries.data() + q0 * d;

            auto t = Clock::now();
            if (use_omp)
                score_omp(corpus.data(), n, d, qptr, qb, scores.data());
            else
                score_scalar(corpus.data(), n, d, qptr, qb, scores.data());
            score_ms += ms_since(t);

            t = Clock::now();
            for (size_t q = 0; q < qb; ++q) {
                const float* row = scores.data() + q * n;
                std::vector<Hit> top = use_omp ? select_omp(row, n, k) : select_scalar(row, n, k);
                std::copy(top.begin(), top.end(), results.begin() + (q0 + q) * k);
            }
            select_ms += ms_since(t);
        }

        double search_ms = ms_since(t_search);
        if (rep >= 0)
            std::printf("%s,%zu,%zu,%zu,%zu,%d,%d,%.4f,%.4f,%.4f\n", backend.c_str(), n, d, b, k,
                        threads, rep, score_ms, select_ms, search_ms);
    }

    if (!out_ids.empty()) {
        std::vector<int32_t> ids(b * k);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = results[i].id;
        save_matrix(out_ids, ids);
    }
    if (!out_scores.empty()) {
        std::vector<float> s(b * k);
        for (size_t i = 0; i < s.size(); ++i) s[i] = results[i].score;
        save_matrix(out_scores, s);
    }
    return 0;
}
