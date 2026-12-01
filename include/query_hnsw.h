#include "index_storage.h"
#pragma once
// Multi-level HNSW over historical-query vectors.
#include "hnswlib/hnswlib.h"
#include <atomic>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <memory>
#include <stdexcept>
#include <vector>

struct QueryHNSWSpace : hnswlib::SpaceInterface<float> {
    size_t dim;
    tigerlib::IPSpace_float fp32;
    const char *storage = nullptr;
    size_t stride = 0, data_offset = 0;
    std::unique_ptr<uint16_t[]> half_owner;
    uint16_t *half = nullptr;
    inline static thread_local size_t *active_count = nullptr;
    explicit QueryHNSWSpace(size_t d) : dim(d), fp32(d) {
    }
    size_t get_data_size() override {
        return dim * sizeof(float);
    }
    void *get_dist_func_param() override {
        return this;
    }
    hnswlib::DISTFUNC<float> get_dist_func() override {
        return distance;
    }
    static float distance(const void *query, const void *stored, const void *param) {
        auto &s = *const_cast<QueryHNSWSpace *>(static_cast<const QueryHNSWSpace *>(param));
        if (active_count)
            ++*active_count;
        if (!s.half)
            return s.fp32.dist_func(static_cast<const float *>(stored),
                                    static_cast<const float *>(query));
        const size_t id =
            (static_cast<const char *>(stored) - s.storage - s.data_offset) / s.stride;
        const uint16_t *x = s.half + id * s.dim;
        const float *y = static_cast<const float *>(query);
        size_t i = 0;
        __m512 sum = _mm512_setzero_ps();
        for (; i + 16 <= s.dim; i += 16) {
            const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + i));
            sum = _mm512_fmadd_ps(_mm512_cvtph_ps(packed), _mm512_loadu_ps(y + i), sum);
        }
        float dot = _mm512_reduce_add_ps(sum);
        for (; i < s.dim; ++i)
            dot += _cvtsh_ss(x[i]) * y[i];
        return 1.f - dot;
    }
};

class QueryHNSW {
  public:
    std::atomic<size_t> n{0};
    size_t dim = 0, max_elements = 0;
    std::unique_ptr<QueryHNSWSpace> space;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> graph;
    template <class Metric> QueryHNSW(Metric, const std::string &path) {
        std::ifstream f(path, std::ios::binary);
        size_t h[6]{};
        f.read(reinterpret_cast<char *>(h), sizeof(h));
        if (!f || h[4] <= h[5] || (h[4] - h[5]) % 4)
            throw std::runtime_error("Invalid HNSW header");
        dim = (h[4] - h[5]) / 4;
        space = std::make_unique<QueryHNSWSpace>(dim);
        graph = std::make_unique<hnswlib::HierarchicalNSW<float>>(space.get(), path);
        n = graph->cur_element_count.load();
        max_elements = graph->max_elements_;
        std::vector<bool> seen(n.load(), false);
        for (size_t i = 0; i < n; ++i) {
            auto label = graph->getExternalLabel(i);
            if (label >= n || seen[label])
                throw std::runtime_error("HNSW labels not a row-ID permutation");
            seen[label] = true;
        }
        if (graph->maxlevel_ < 1)
            throw std::runtime_error("Expected a genuinely multi-level Query HNSW");
    }
    size_t countDeletedElements() const {
        return graph->num_deleted_.load();
    }
    void enableFloat16QueryData() {
        space->half_owner = std::make_unique<uint16_t[]>(n.load() * dim + 32);
        space->half = reinterpret_cast<uint16_t *>(
            (reinterpret_cast<uintptr_t>(space->half_owner.get()) + 63) & ~uintptr_t(63));
        space->storage = graph->data_level0_memory_;
        space->stride = graph->size_data_per_element_;
        space->data_offset = graph->offsetData_;
        for (size_t id = 0; id < n; ++id) {
            const float *src = reinterpret_cast<float *>(graph->getDataByInternalId(id));
            uint16_t *dst = space->half + id * dim;
            size_t i = 0;
            for (; i + 16 <= dim; i += 16)
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i *>(dst + i),
                    _mm512_cvtps_ph(_mm512_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
            for (; i < dim; ++i)
                dst[i] = _cvtss_sh(src[i], _MM_FROUND_TO_NEAREST_INT);
        }
    }
    template <class... Extra>
    std::vector<std::pair<float, uint32_t>> searchKnn(float *query, size_t k, size_t ef,
                                                      size_t &ndc, Extra &&...) const {
        ndc = 0;
        struct CountScope {
            size_t *previous;
            explicit CountScope(size_t &count) : previous(QueryHNSWSpace::active_count) {
                QueryHNSWSpace::active_count = &count;
            }
            ~CountScope() {
                QueryHNSWSpace::active_count = previous;
            }
        } count(ndc);
        auto heap = graph->template searchKnnImpl<false>(query, k, nullptr, ef);
        std::vector<std::pair<float, uint32_t>> result;
        while (!heap.empty()) {
            result.emplace_back(heap.top().first, static_cast<uint32_t>(heap.top().second));
            heap.pop();
        }
        std::sort(result.begin(), result.end());
        return result;
    }
};
