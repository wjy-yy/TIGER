#pragma once

#include "search/node.h"
#include "search/visited_list.h"

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>
#include <xmmintrin.h>

namespace tigerlib {

class SearchList {
  public:
    virtual float get_dist_bound() = 0;
    virtual void push(id_t id, float dist, bool is_delete) = 0;
    virtual std::pair<float, id_t> get_next_id() = 0;
    virtual bool is_empty() = 0;
    virtual std::vector<std::pair<float, id_t>> get_result(size_t k) = 0;
    virtual bool is_visited(id_t) = 0;
    virtual void set_visited(id_t) = 0;
    virtual void prefetch_visited_list(id_t) = 0;
    virtual void releaseVisitedList() = 0;
};

class Search_QuadHeap : public SearchList {
    template <typename Item> struct QuadHeap {
        std::vector<Item> data;
        size_t sz;
        static constexpr size_t HEAP_ARY = 4;

        explicit QuadHeap(size_t ef) : sz(0) {
            data.reserve(ef);
        }

        void push(const Item &item) {
            if (sz < data.size()) {
                data[sz] = item;
            } else {
                data.push_back(item);
            }
            heapify_up(sz);
            ++sz;
        }

        void pop() {
            --sz;
            if (sz > 0) {
                data[0] = data[sz];
                heapify_down(0);
            }
        }

        const Item &top() const {
            return data[0];
        }

        size_t size() const {
            return sz;
        }

        bool empty() const {
            return sz == 0;
        }

      private:
        void heapify_up(size_t idx) {
            while (idx > 0) {
                size_t parent = (idx - 1) / HEAP_ARY;
                if (data[parent] < data[idx]) {
                    std::swap(data[parent], data[idx]);
                    idx = parent;
                } else {
                    break;
                }
            }
        }

        void heapify_down(size_t idx) {
            while (true) {
                size_t first_child = HEAP_ARY * idx + 1;
                if (first_child >= sz) {
                    break;
                }

                size_t largest = idx;
                if (data[largest] < data[first_child]) {
                    largest = first_child;
                }
                if (first_child + 1 < sz && data[largest] < data[first_child + 1]) {
                    largest = first_child + 1;
                }
                if (first_child + 2 < sz && data[largest] < data[first_child + 2]) {
                    largest = first_child + 2;
                }
                if (first_child + 3 < sz && data[largest] < data[first_child + 3]) {
                    largest = first_child + 3;
                }

                if (largest != idx) {
                    std::swap(data[idx], data[largest]);
                    idx = largest;
                } else {
                    break;
                }
            }
        }
    };

  public:
    uint32_t L;
    QuadHeap<std::pair<float, id_t>> top_candidates;
    QuadHeap<std::pair<float, id_t>> candidate_set;
    std::shared_ptr<VisitedListPool> visited_list_pool;
    VisitedList *vl;
    vl_type *visited_array;
    vl_type visited_array_tag;

    Search_QuadHeap(uint32_t L, std::shared_ptr<VisitedListPool> visited_list_pool_)
        : top_candidates(L), candidate_set(L) {
        this->visited_list_pool = visited_list_pool_;
        this->L = L;
        vl = visited_list_pool_->getFreeVisitedList();
        visited_array = vl->mass;
        visited_array_tag = vl->curV;
    }

    float get_dist_bound() override {
        return top_candidates.top().first;
    }

    inline bool should_consider(float dist) {
        return top_candidates.size() < L || top_candidates.top().first > dist;
    }

    inline bool push_admitted_fast(id_t candidate_id, float dist, bool is_delete) {
        if (!should_consider(dist)) {
            return false;
        }

        candidate_set.push({-dist, candidate_id});
        if (!is_delete) {
            top_candidates.push({dist, candidate_id});
            if (top_candidates.size() > L) {
                top_candidates.pop();
            }
        }
        return true;
    }

    void push(id_t candidate_id, float dist, bool is_delete) override {
        (void)push_admitted_fast(candidate_id, dist, is_delete);
    }

    std::pair<float, id_t> get_next_id() override {
        auto current_node_pair = candidate_set.top();
        candidate_set.pop();
        return current_node_pair;
    }

    bool is_empty() override {
        return candidate_set.empty();
    }

    std::vector<std::pair<float, id_t>> get_result(size_t k) override {
        while (top_candidates.size() > k) {
            top_candidates.pop();
        }

        std::vector<std::pair<float, id_t>> res;
        while (top_candidates.size()) {
            res.push_back(top_candidates.top());
            top_candidates.pop();
        }
        std::reverse(res.begin(), res.end());
        return res;
    }

    bool is_visited(id_t id) override {
        return visited_array[id] == visited_array_tag;
    }

    void set_visited(id_t id) override {
        visited_array[id] = visited_array_tag;
    }

    void prefetch_visited_list(id_t id) override {
        _mm_prefetch((char *)(visited_array + id), _MM_HINT_T0);
    }

    void releaseVisitedList() override {
        visited_list_pool->releaseVisitedList(vl);
    }
};

} // namespace tigerlib
