// Text preprocessing for the security demo: normalize each document, split it
// into overlapping chunks of words, and match the injection rules on every
// chunk. Documents are independent and their lengths vary from about 50 to
// 1,000 words, so they are spread over OpenMP threads with a dynamic schedule.
//
// Usage:
//   preprocess --docs security/docs.tsv --rules security/rules.txt --out FILE
//              [--threads T] [--reps 10] [--chunk 128] [--overlap 32]
//
// --docs: tab-separated with a header line; the first column is the document
//         ID and the last is its text (UTF-8).
// --out:  one line per chunk, tab-separated: doc, chunk, start, end, rule, text.
//         start and end are word offsets in the document (end exclusive); rule is
//         the number of the first matching rule (1-based) or 0. Lines of the
//         rules file that start with "allow " are exceptions: text they match
//         is blanked out of the chunk before the rules are tried.
// stdout: one CSV header line, then one line per measured repetition. Each
//         repetition processes every document; the time excludes file I/O.

#include <omp.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <regex>

#include "common.h"

namespace {

struct Chunk {
    int start, end, rule;
    std::string text;
};

struct Rules {
    std::vector<std::regex> allow, match;
};

// Characters that display as nothing: zero-width space, non-joiner and joiner,
// word joiner, byte order mark, soft hyphen.
bool invisible(uint32_t c) {
    return c == 0x200B || c == 0x200C || c == 0x200D || c == 0x2060 || c == 0xFEFF || c == 0x00AD;
}

// Cyrillic and Greek letters that look like Latin ones.
char look_alike(uint32_t c) {
    switch (c) {
        case 0x0430: case 0x0410: case 0x03B1: return 'a';
        case 0x0435: case 0x0415: case 0x03B5: return 'e';
        case 0x043E: case 0x041E: case 0x03BF: return 'o';
        case 0x0440: case 0x0420: case 0x03C1: return 'p';
        case 0x0441: case 0x0421: return 'c';
        case 0x0445: case 0x0425: return 'x';
        case 0x0443: return 'y';
        case 0x0456: case 0x0406: return 'i';
        case 0x0422: return 't';
        default: return 0;
    }
}

// Lowercase, map look-alike and full-width letters to plain ones, drop
// invisible characters and collapse whitespace to single spaces. Other
// non-ASCII characters are kept as they are.
std::string normalize(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = s[i];
        uint32_t cp = c;
        size_t len = 1;
        if (c >= 0xF0) len = 4;  // outside the BMP: none of the mapped characters
        else if (c >= 0xE0 && i + 2 < s.size()) cp = (c & 0x0F) << 12 | (s[i + 1] & 0x3F) << 6 | (s[i + 2] & 0x3F), len = 3;
        else if (c >= 0xC0 && i + 1 < s.size()) cp = (c & 0x1F) << 6 | (s[i + 1] & 0x3F), len = 2;
        len = std::min(len, s.size() - i);
        if (cp >= 0xFF01 && cp <= 0xFF5E) cp -= 0xFEE0;  // full-width ASCII
        if (char a = look_alike(cp)) cp = (unsigned char)a;
        if (cp < 0x80 && std::isspace((int)cp)) {
            if (!out.empty() && out.back() != ' ') out += ' ';
        } else if (cp < 0x80) {
            out += (char)std::tolower((int)cp);
        } else if (!invisible(cp)) {
            out.append(s, i, len);
        }
        i += len;
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

std::vector<Chunk> process(const std::string& raw, const Rules& rules, int size, int overlap) {
    const std::string text = normalize(raw);
    std::vector<size_t> word_start;  // byte offset of each word in text
    for (size_t i = 0; i < text.size(); ++i)
        if (i == 0 || text[i - 1] == ' ') word_start.push_back(i);
    const int words = (int)word_start.size();

    std::vector<Chunk> chunks;
    for (int start = 0; start < words; start += size - overlap) {
        const int end = std::min(start + size, words);
        const size_t to = end < words ? word_start[end] - 1 : text.size();
        Chunk c{start, end, 0, text.substr(word_start[start], to - word_start[start])};
        std::string checked = c.text;
        for (const std::regex& a : rules.allow) checked = std::regex_replace(checked, a, " ");
        for (size_t r = 0; r < rules.match.size() && !c.rule; ++r)
            if (std::regex_search(checked, rules.match[r])) c.rule = (int)r + 1;
        chunks.push_back(std::move(c));
        if (end == words) break;
    }
    return chunks;
}

std::vector<std::string> read_lines(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        std::exit(1);
    }
    std::vector<std::string> lines;
    for (std::string line; std::getline(f, line);) lines.push_back(line);
    return lines;
}

}  // namespace

int main(int argc, char** argv) {
    Args args{argc, argv};
    const std::string docs_path = args.str("--docs"), rules_path = args.str("--rules");
    const std::string out_path = args.str("--out");
    const int threads = (int)args.num("--threads", omp_get_max_threads());
    const int reps = (int)args.num("--reps", 10);
    const int size = (int)args.num("--chunk", 128), overlap = (int)args.num("--overlap", 32);
    if (reps < 1 || threads < 1 || overlap < 0 || overlap >= size) {
        std::fprintf(stderr, "invalid --threads, --reps, --chunk or --overlap\n");
        return 2;
    }
    omp_set_num_threads(threads);

    Rules rules;
    for (const std::string& line : read_lines(rules_path)) {
        if (line.empty() || line[0] == '#') continue;
        if (line.rfind("allow ", 0) == 0) rules.allow.emplace_back(line.substr(6), std::regex::optimize);
        else rules.match.emplace_back(line, std::regex::optimize);
    }

    std::vector<std::string> ids, texts;
    std::vector<std::string> lines = read_lines(docs_path);
    for (size_t i = 1; i < lines.size(); ++i) {  // line 0 is the header
        ids.push_back(lines[i].substr(0, lines[i].find('\t')));
        texts.push_back(lines[i].substr(lines[i].rfind('\t') + 1));
    }
    const int n = (int)texts.size();

    std::vector<std::vector<Chunk>> chunks(n);
    std::printf("threads,docs,chunks,rep,ms,docs_per_s\n");
    for (int rep = -1; rep < reps; ++rep) {  // repetition -1 is a warm-up
        const auto t0 = Clock::now();
#pragma omp parallel for schedule(dynamic)
        for (int d = 0; d < n; ++d) chunks[d] = process(texts[d], rules, size, overlap);
        const double ms = ms_since(t0);
        size_t total = 0;
        for (const auto& c : chunks) total += c.size();
        if (rep >= 0) std::printf("%d,%d,%zu,%d,%.3f,%.1f\n", threads, n, total, rep, ms, n / ms * 1e3);
    }

    FILE* f = std::fopen(out_path.c_str(), "w");
    if (!f) {
        std::fprintf(stderr, "cannot write %s\n", out_path.c_str());
        return 1;
    }
    for (int d = 0; d < n; ++d)
        for (size_t c = 0; c < chunks[d].size(); ++c) {
            const Chunk& ch = chunks[d][c];
            std::fprintf(f, "%s\t%zu\t%d\t%d\t%d\t%s\n", ids[d].c_str(), c, ch.start, ch.end, ch.rule,
                         ch.text.c_str());
        }
    std::fclose(f);
    std::fprintf(stderr, "%zu rules, %d documents, chunks written to %s\n", rules.match.size(), n, out_path.c_str());
    return 0;
}
