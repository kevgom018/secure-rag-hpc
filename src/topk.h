// Top-K selection shared by every backend.
//
// Results are ordered by score descending, then by document ID ascending, so
// ties always resolve the same way and different backends can be compared
// exactly.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

struct Hit {
    float score;
    int32_t id;
};

// True if a ranks ahead of b.
inline bool better(const Hit& a, const Hit& b) {
    return a.score > b.score || (a.score == b.score && a.id < b.id);
}

// Keeps the k best hits seen so far in a binary heap whose front is the
// worst hit kept, so a new candidate is compared against one element.
class TopK {
public:
    explicit TopK(size_t k) : k_(k) { heap_.reserve(k); }

    void push(float score, int32_t id) {
        Hit h{score, id};
        if (heap_.size() < k_) {
            heap_.push_back(h);
            std::push_heap(heap_.begin(), heap_.end(), better);
        } else if (better(h, heap_.front())) {
            std::pop_heap(heap_.begin(), heap_.end(), better);
            heap_.back() = h;
            std::push_heap(heap_.begin(), heap_.end(), better);
        }
    }

    void push(const Hit& h) { push(h.score, h.id); }

    // The kept hits in final order.
    std::vector<Hit> sorted() const {
        std::vector<Hit> v = heap_;
        std::sort(v.begin(), v.end(), better);
        return v;
    }

private:
    size_t k_;
    std::vector<Hit> heap_;
};

// Top-K of scores[begin, end), where the document ID is the index.
inline std::vector<Hit> topk_range(const float* scores, size_t begin, size_t end, size_t k) {
    TopK t(k);
    for (size_t i = begin; i < end; ++i) t.push(scores[i], (int32_t)i);
    return t.sorted();
}
