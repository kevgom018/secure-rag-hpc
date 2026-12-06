// Shared helpers for the CPU and GPU search programs:
// command-line parsing, binary matrix I/O, input validation and timing.
#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Command-line arguments: --name value
// ---------------------------------------------------------------------------
struct Args {
    int argc;
    char** argv;

    const char* get(const char* name) const {
        for (int i = 1; i + 1 < argc; ++i)
            if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
        return nullptr;
    }
    std::string str(const char* name, const char* def = nullptr) const {
        const char* v = get(name);
        if (v) return v;
        if (def) return def;
        std::fprintf(stderr, "missing required argument %s\n", name);
        std::exit(2);
    }
    long long num(const char* name, long long def = -1) const {
        const char* v = get(name);
        if (v) return std::atoll(v);
        if (def >= 0) return def;
        std::fprintf(stderr, "missing required argument %s\n", name);
        std::exit(2);
    }
};

// ---------------------------------------------------------------------------
// Binary I/O. Matrices are raw row-major float32 with no header; the shape
// comes from the command line and is checked against the file size.
// ---------------------------------------------------------------------------
inline std::vector<float> load_matrix(const std::string& path, size_t rows, size_t cols) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(1);
    }
    std::fseek(f, 0, SEEK_END);
    long long bytes = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    size_t expected = rows * cols * sizeof(float);
    if (bytes < 0 || (size_t)bytes != expected) {
        std::fprintf(stderr, "%s: size %lld bytes, expected %zu (%zu x %zu float32)\n",
                     path.c_str(), bytes, expected, rows, cols);
        std::exit(1);
    }
    std::vector<float> m(rows * cols);
    if (std::fread(m.data(), sizeof(float), m.size(), f) != m.size()) {
        std::fprintf(stderr, "short read on %s\n", path.c_str());
        std::exit(1);
    }
    std::fclose(f);
    return m;
}

template <typename T>
inline void save_matrix(const std::string& path, const std::vector<T>& m) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        std::exit(1);
    }
    std::fwrite(m.data(), sizeof(T), m.size(), f);
    std::fclose(f);
}

// Every stored vector must be unit length, since scoring uses the dot product
// as cosine similarity. Returns the number of rows that fail the check.
inline size_t count_non_unit_rows(const std::vector<float>& m, size_t rows, size_t cols,
                                  double tol = 1e-3) {
    size_t bad = 0;
    for (size_t r = 0; r < rows; ++r) {
        double s = 0.0;
        const float* row = m.data() + r * cols;
        for (size_t j = 0; j < cols; ++j) s += (double)row[j] * row[j];
        if (std::fabs(std::sqrt(s) - 1.0) > tol) ++bad;
    }
    return bad;
}

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------
using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
