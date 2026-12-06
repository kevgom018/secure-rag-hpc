// CPU search program.
// M0: loads and validates the inputs and reports the OpenMP setup.
// M1 adds the C0, C1 and C2 backends.
//
// Usage:
//   search_cpu --corpus data/corpus.bin --queries data/queries.bin \
//              --n N --d D --b B [--k K] [--threads T]

#include <omp.h>

#include "common.h"

int main(int argc, char** argv) {
    Args args{argc, argv};
    const std::string corpus_path = args.str("--corpus");
    const std::string queries_path = args.str("--queries");
    const size_t n = (size_t)args.num("--n");
    const size_t d = (size_t)args.num("--d");
    const size_t b = (size_t)args.num("--b");
    const size_t k = (size_t)args.num("--k", 10);
    const int threads = (int)args.num("--threads", omp_get_max_threads());

    if (k == 0 || k > n) {
        std::fprintf(stderr, "k must be in [1, n]\n");
        return 2;
    }
    omp_set_num_threads(threads);

    auto t0 = Clock::now();
    std::vector<float> corpus = load_matrix(corpus_path, n, d);
    std::vector<float> queries = load_matrix(queries_path, b, d);
    double load_ms = ms_since(t0);

    size_t bad = count_non_unit_rows(corpus, n, d) + count_non_unit_rows(queries, b, d);
    if (bad) {
        std::fprintf(stderr, "%zu rows are not unit length\n", bad);
        return 1;
    }

    int team = 0;
#pragma omp parallel
    {
#pragma omp single
        team = omp_get_num_threads();
    }

    std::printf("loaded corpus %zu x %zu and queries %zu x %zu in %.1f ms\n", n, d, b, d, load_ms);
    std::printf("all rows unit length; k = %zu\n", k);
    std::printf("OpenMP %d: requested %d threads, team of %d, %d processors\n", _OPENMP, threads, team, omp_get_num_procs());
    return 0;
}
