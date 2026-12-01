#pragma once
#include "builder/node.h"
#include "visited_list.h"
#include <queue>
#include <algorithm>
#include <memory>
#include <cstdint>
#include <limits>
#include <xmmintrin.h>

namespace tigerlib {

class SearchList {
  public:
    virtual float get_dist_bound() = 0;
    virtual void push(id_t id, float dist, bool is_delete) = 0;
    virtual std::pair<float, id_t> get_next_id() = 0; // also pop
    virtual bool is_empty() = 0;
    virtual std::vector<std::pair<float, id_t>> get_result(size_t k) = 0;
    virtual bool is_visited(id_t) = 0;
    virtual void set_visited(id_t) = 0;
    virtual void prefetch_visited_list(id_t) = 0;
    virtual void releaseVisitedList() = 0;
};

class Search_QuadHeap final : public SearchList {

    template <typename T> struct QuadHeap {
        std::vector<T> data;
        size_t sz;
#if !defined(NGFIX_SEARCH_HEAP_ARY)
#define NGFIX_SEARCH_HEAP_ARY 4
#endif
        static constexpr size_t HEAP_ARY = NGFIX_SEARCH_HEAP_ARY;
        QuadHeap(size_t ef) {
            sz = 0;
            data.reserve(ef);
        }

        void reset(size_t ef) {
            sz = 0;
            if (data.capacity() < ef) {
                data.reserve(ef);
            }
        }

        void push(const T &item) {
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

        const T &top() const {
            return data[0];
        }

        size_t size() const {
            return sz;
        }

        bool empty() const {
            return sz == 0;
        }

        inline std::pair<float, id_t> peek_next_id() const {
            return candidate_set.top();
        }

        inline float peek_next_dist() const {
            return -candidate_set.top().first;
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

                const size_t child_end = std::min(sz, first_child + HEAP_ARY);
                for (size_t child = first_child; child < child_end; ++child) {
                    if (data[largest] < data[child]) {
                        largest = child;
                    }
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
#if defined(NGFIX_LOCAL_VISITED_HASH)
#if !defined(NGFIX_LOCAL_VISITED_CAPACITY_MULTIPLIER)
#define NGFIX_LOCAL_VISITED_CAPACITY_MULTIPLIER 128
#endif
    std::vector<id_t> local_visited_ids;
    std::vector<uint16_t> local_visited_generations;
    size_t local_visited_mask = 0;
    size_t local_visited_size = 0;
    uint16_t local_visited_generation = 1;
#endif

    Search_QuadHeap(uint32_t L, std::shared_ptr<VisitedListPool> visited_list_pool_)
        : top_candidates(L), candidate_set(L) {
        this->visited_list_pool = visited_list_pool_;
        this->L = L;
#if defined(NGFIX_LOCAL_VISITED_HASH)
        vl = nullptr;
        visited_array = nullptr;
        visited_array_tag = 0;
        initializeLocalVisited(L);
#else
        vl = visited_list_pool_->getFreeVisitedList();
        visited_array = vl->mass;
        visited_array_tag = vl->curV;
#endif
    }

    void resetForReuse(uint32_t new_L) {
        L = new_L;
        top_candidates.reset(new_L);
        candidate_set.reset(new_L);
#if defined(NGFIX_LOCAL_VISITED_HASH)
        const size_t required = localVisitedCapacity(new_L);
        if (local_visited_ids.size() < required) {
            initializeLocalVisited(new_L);
        } else {
            local_visited_size = 0;
            if (++local_visited_generation == 0) {
                std::fill(local_visited_generations.begin(), local_visited_generations.end(), 0);
                local_visited_generation = 1;
            }
        }
#else
        if (vl == nullptr) {
            vl = visited_list_pool->getFreeVisitedList();
        } else {
            vl->reset();
        }
        visited_array = vl->mass;
        visited_array_tag = vl->curV;
#endif
    }

    virtual float get_dist_bound() {
        return top_candidates.top().first;
    }

    inline bool should_consider(float dist) {
        return top_candidates.size() < L || top_candidates.top().first > dist;
    }

    // Return whether the candidate enters the expansion queue.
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

    inline bool push_admitted_fast_alive(id_t candidate_id, float dist) {
        if (!should_consider(dist)) {
            return false;
        }

        candidate_set.push({-dist, candidate_id});
        top_candidates.push({dist, candidate_id});

        if (top_candidates.size() > L) {
            top_candidates.pop();
        }

        return true;
    }

    virtual void push(id_t candidate_id, float dist, bool is_delete) override {
        (void)push_admitted_fast(candidate_id, dist, is_delete);
    }

    virtual std::pair<float, id_t> get_next_id() {
        auto current_node_pair = candidate_set.top();
        candidate_set.pop();
        return current_node_pair;
    }

    virtual bool is_empty() {
        return candidate_set.empty();
    }

    virtual std::vector<std::pair<float, id_t>> get_result(size_t k) {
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

    virtual bool is_visited(id_t id) {
#if defined(NGFIX_LOCAL_VISITED_HASH)
        size_t slot = localVisitedHash(id) & local_visited_mask;
        while (local_visited_generations[slot] == local_visited_generation) {
            if (local_visited_ids[slot] == id) {
                return true;
            }
            slot = (slot + 1) & local_visited_mask;
        }
        return false;
#else
        return visited_array[id] == visited_array_tag;
#endif
    }

    virtual void set_visited(id_t id) {
#if defined(NGFIX_LOCAL_VISITED_HASH)
        if ((local_visited_size + 1) * 10 >= local_visited_ids.size() * 7) {
            growLocalVisited();
        }
        (void)localVisitedTestAndSet(id);
#else
        visited_array[id] = visited_array_tag;
#endif
    }

    inline bool test_and_set_visited(id_t id) {
#if defined(NGFIX_LOCAL_VISITED_HASH)
        if ((local_visited_size + 1) * 10 >= local_visited_ids.size() * 7) {
            growLocalVisited();
        }
        return localVisitedTestAndSet(id);
#else
        if (visited_array[id] == visited_array_tag) {
            return true;
        }
        visited_array[id] = visited_array_tag;
        return false;
#endif
    }

    virtual void prefetch_visited_list(id_t id) {
#if defined(NGFIX_LOCAL_VISITED_HASH)
        (void)id;
#else
        _mm_prefetch((char *)(visited_array + id), _MM_HINT_T0);
#endif
    }

    virtual void releaseVisitedList() {
#if !defined(NGFIX_LOCAL_VISITED_HASH)
        if (vl != nullptr) {
            visited_list_pool->releaseVisitedList(vl);
            vl = nullptr;
            visited_array = nullptr;
        }
#endif
    };

#if defined(NGFIX_LOCAL_VISITED_HASH)
  private:
    static size_t localVisitedCapacity(uint32_t search_width) {
        const size_t requested = std::max<size_t>(
            1024, static_cast<size_t>(search_width) *
                      static_cast<size_t>(NGFIX_LOCAL_VISITED_CAPACITY_MULTIPLIER));
        size_t capacity = 1;
        while (capacity < requested) {
            capacity <<= 1;
        }
        return capacity;
    }

    static uint64_t localVisitedHash(id_t id) {
        return static_cast<uint64_t>(id) * 11400714819323198485ull;
    }

    void initializeLocalVisited(uint32_t search_width) {
        const size_t capacity = localVisitedCapacity(search_width);
        local_visited_ids.resize(capacity);
        local_visited_generations.assign(capacity, 0);
        local_visited_mask = capacity - 1;
        local_visited_size = 0;
        local_visited_generation = 1;
    }

    bool localVisitedTestAndSet(id_t id) {
        size_t slot = localVisitedHash(id) & local_visited_mask;
        while (local_visited_generations[slot] == local_visited_generation) {
            if (local_visited_ids[slot] == id) {
                return true;
            }
            slot = (slot + 1) & local_visited_mask;
        }
        local_visited_ids[slot] = id;
        local_visited_generations[slot] = local_visited_generation;
        ++local_visited_size;
        return false;
    }

    void growLocalVisited() {
        std::vector<id_t> old_ids = std::move(local_visited_ids);
        std::vector<uint16_t> old_generations = std::move(local_visited_generations);
        const uint16_t old_generation = local_visited_generation;
        const size_t new_capacity = std::max<size_t>(1024, old_ids.size() * 2);
        local_visited_ids.resize(new_capacity);
        local_visited_generations.assign(new_capacity, 0);
        local_visited_mask = new_capacity - 1;
        local_visited_size = 0;
        local_visited_generation = 1;
        for (size_t slot = 0; slot < old_ids.size(); ++slot) {
            if (old_generations[slot] == old_generation) {
                (void)localVisitedTestAndSet(old_ids[slot]);
            }
        }
    }
#endif
};
} // namespace tigerlib
