#pragma once

#include "index_storage.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <limits>
#include <memory>
#include <queue>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "search/metric/ip.h"
#include "search/metric/l2.h"
#include "search/node.h"
#include "search/search_list.h"
#include "search/visited_list.h"

namespace tigerlib {

using NodeReadLock = std::shared_lock<std::shared_mutex>;

struct QueryIndexSearchStats {
    size_t historical_gt_ndc = 0;
    size_t historical_gt_heap_insertions = 0;
    size_t search_hops = 0;
    size_t unique_seed_count = 0;
    size_t selected_seed_count = 0;
    bool stopped_by_seed_radius = false;
    bool stopped_by_stagnation = false;
};

enum Metric {
    L2_float = 1,
    IP_float = 2,
};

template <typename T> class HNSW_NGFix {
  private:
    std::vector<std::shared_mutex> node_locks;
    size_t M0 = 0;
    size_t M = 0;
    size_t MEX = 0;

  public:
    std::vector<node> Graph;
    char *vecdata;
    Space<T> *space;
    Space<T> *query_space;
    size_t dim;
    size_t entry_point = 0;
    size_t max_elements;
    std::atomic<size_t> n = 0;
    std::shared_ptr<VisitedListPool> visited_list_pool_{nullptr};
    size_t size_per_element = 0;
    HNSW_NGFix(Metric metric, std::string path) : HNSW_NGFix(metric, path, false) {
    }

    HNSW_NGFix(Metric metric, std::string path, bool score_is_float) {
        std::ifstream input(path, std::ios::binary);
        const auto storage = index_storage::read_main_prefix(input);

        input.read((char *)&M, sizeof(M));
        input.read((char *)&M0, sizeof(M0));
        input.read((char *)&MEX, sizeof(MEX));
        input.read((char *)&n, sizeof(n));
        input.read((char *)&entry_point, sizeof(entry_point));
        input.read((char *)&dim, sizeof(dim));
        input.read((char *)&max_elements, sizeof(max_elements));
        index_storage::validate_main_header(input, M, M0, MEX, n.load(), entry_point, dim,
                                            max_elements);
        this->size_per_element = dim * sizeof(T) + 1;
        if constexpr (std::is_same_v<T, float>) {
            if (metric == L2_float) {
                space = new L2Space_float(dim);
                query_space = new L2Space_float(dim);
            } else if (metric == IP_float) {
                space = new IPSpace_float(dim);
                query_space = new IPSpace_float(dim);
            } else {
                throw std::runtime_error("Error: Unsupported metric type.");
            }
        } else {
            throw std::runtime_error("This frozen search package supports float vectors only.");
        }

        vecdata = new char[size_per_element * max_elements];
        input.read(vecdata, max_elements * size_per_element);

        std::vector<std::shared_mutex>(this->max_elements).swap(node_locks);
        Graph.resize(this->max_elements);
        visited_list_pool_ =
            std::shared_ptr<VisitedListPool>(new VisitedListPool(1, this->max_elements));

        for (int i = 0; i < n; ++i) {
            Graph[i].LoadIndex(input, score_is_float, storage.omit_weights);
        }
        index_storage::validate_main_end(input, storage, max_elements, dim, Graph, n.load());
    }

    ~HNSW_NGFix() {
        delete[] vecdata;
        delete space;
        delete query_space;
    }

    T *getData(id_t u) {
        return (T *)(vecdata + u * size_per_element + 1);
    }

    auto getNeighbors(id_t u) {
        auto tmp = Graph[u].get_neighbors();
        return std::tuple{tmp, GET_SZ((uint8_t *)tmp),
                          GET_REPAIR_CAPACITY((uint8_t *)tmp) - GET_REPAIR_SZ((uint8_t *)tmp) + 1};
    }

    float getQueryDist(id_t u, T *query_data) {
        return query_space->dist_func(getData(u), query_data);
    }

    bool is_deleted(id_t id) {
        return (vecdata + id * size_per_element)[0];
    }

    std::vector<std::pair<float, id_t>>
    searchKnn(T *query_data, size_t k, size_t ef, size_t &ndc,
              const std::vector<id_t> &historical_gt_points, size_t requested_seed_count,
              size_t stagnation_hops, bool prefetch_data, size_t initial_seed_prefetch_lookahead,
              size_t initial_seed_prefetch_cache_lines, size_t graph_prefetch_lookahead,
              size_t graph_prefetch_cache_lines, QueryIndexSearchStats &stats) {
        stats = QueryIndexSearchStats{};
        if (k == 0) {
            return {};
        }

        size_t hop_limit = std::numeric_limits<size_t>::max();
        size_t hop = 0;
        if (ef < k) {
            hop_limit = ef;
            ef = k;
        }

        Search_QuadHeap q0(ef, visited_list_pool_);
        auto q = &q0;
        auto graph_query_distance = [&](id_t point) { return getQueryDist(point, query_data); };

        static thread_local std::vector<std::pair<float, id_t>> seeds;
        seeds.clear();
        if (seeds.capacity() < historical_gt_points.size()) {
            seeds.reserve(historical_gt_points.size());
        }
        requested_seed_count = std::max(k, requested_seed_count);

        for (size_t historical_pos = 0; historical_pos < historical_gt_points.size();
             ++historical_pos) {
            const id_t historical_gt = historical_gt_points[historical_pos];
            if (prefetch_data && initial_seed_prefetch_lookahead > 0 &&
                historical_pos + initial_seed_prefetch_lookahead < historical_gt_points.size()) {
                const id_t next_historical_gt =
                    historical_gt_points[historical_pos + initial_seed_prefetch_lookahead];
                if (next_historical_gt < max_elements) {
                    const char *next_data =
                        reinterpret_cast<const char *>(getData(next_historical_gt));
                    const size_t vector_bytes = dim * sizeof(T);
                    const size_t available_cache_lines = (vector_bytes + 63) / 64;
                    const size_t cache_lines = std::max<size_t>(
                        1, std::min(initial_seed_prefetch_cache_lines, available_cache_lines));
                    for (size_t line = 0; line < cache_lines; ++line) {
                        const size_t offset =
                            cache_lines == 1 ? 0 : line * (vector_bytes - 64) / (cache_lines - 1);
                        _mm_prefetch(next_data + offset, _MM_HINT_T0);
                    }
                }
            }
            if (historical_gt >= max_elements || q->is_visited(historical_gt)) {
                continue;
            }
            q->set_visited(historical_gt);
            const float dist = getQueryDist(historical_gt, query_data);
            seeds.push_back({dist, historical_gt});
            ++ndc;
            ++stats.historical_gt_ndc;
        }
        stats.unique_seed_count = seeds.size();

        const size_t selected_seed_count = std::min(requested_seed_count, seeds.size());
        if (selected_seed_count < seeds.size()) {
            std::nth_element(seeds.begin(), seeds.begin() + selected_seed_count, seeds.end());
        }
        stats.selected_seed_count = selected_seed_count;

        const auto selected_end = seeds.begin() + selected_seed_count;
        float selected_seed_radius = std::numeric_limits<float>::max();
        if (selected_seed_count >= k) {
            selected_seed_radius = std::max_element(seeds.begin(), selected_end)->first;
        }

        std::priority_queue<std::pair<float, id_t>> top_k_candidates;
        auto update_top_k = [&](id_t id, float dist, bool deleted) {
            if (deleted) {
                return false;
            }
            if (top_k_candidates.size() < k) {
                top_k_candidates.emplace(dist, id);
                return true;
            }
            if (top_k_candidates.top().first <= dist) {
                return false;
            }
            top_k_candidates.pop();
            top_k_candidates.emplace(dist, id);
            return true;
        };

        bool selected_contains_global_entry = false;
        for (auto it = seeds.begin(); it != selected_end; ++it) {
            const id_t id = it->second;
            const bool deleted = is_deleted(id);
            const bool admitted = q->push_admitted_fast(id, it->first, deleted);
            if (admitted) {
                ++stats.historical_gt_heap_insertions;
            }
            update_top_k(id, it->first, deleted);
            selected_contains_global_entry =
                selected_contains_global_entry || id == static_cast<id_t>(entry_point);
        }

        if (!selected_contains_global_entry) {
            const id_t global_entry = static_cast<id_t>(entry_point);
            const float entry_dist = graph_query_distance(global_entry);
            const bool deleted = is_deleted(global_entry);
            q->push(global_entry, entry_dist, deleted);
            q->set_visited(global_entry);
            update_top_k(global_entry, entry_dist, deleted);
        }

        if (q->is_empty()) {
            q->releaseVisitedList();
            return {};
        }

        static thread_local std::vector<size_t> progress_by_hop;
        progress_by_hop.clear();
        if (stagnation_hops > 0) {
            progress_by_hop.assign(stagnation_hops, 0);
        }
        size_t progress_window_size = 0;
        size_t progress_window_pos = 0;
        size_t recent_progress_updates = 0;

        while (!q->is_empty()) {
            const std::pair<float, id_t> current_node_pair = q->get_next_id();
            const id_t current_node_id = current_node_pair.second;
            const float candidate_dist = -current_node_pair.first;

            if (candidate_dist > q->get_dist_bound()) {
                break;
            }
            if (candidate_dist > selected_seed_radius) {
                stats.stopped_by_seed_radius = true;
                break;
            }

            ++hop;
            if (hop > hop_limit) {
                break;
            }
            stats.search_hops = hop;
            size_t progress_updates_this_hop = 0;

            NodeReadLock lock(node_locks[current_node_id]);
            auto [outs, sz, st] = getNeighbors(current_node_id);
            for (int i = st; i < st + sz; ++i) {
                const id_t candidate_id = outs[i];
                for (size_t lookahead = 1;
                     lookahead <= graph_prefetch_lookahead &&
                     static_cast<size_t>(i - st) + lookahead < static_cast<size_t>(sz);
                     ++lookahead) {
                    const id_t next_id = outs[i + lookahead];
                    q->prefetch_visited_list(next_id);
                    if (prefetch_data) {
                        const char *next_data = reinterpret_cast<const char *>(getData(next_id));
                        for (size_t cache_line = 0; cache_line < graph_prefetch_cache_lines;
                             ++cache_line) {
                            _mm_prefetch(next_data + cache_line * 64, _MM_HINT_T0);
                        }
                    }
                }
                if (q->is_visited(candidate_id)) {
                    continue;
                }

                q->set_visited(candidate_id);
                const float dist = graph_query_distance(candidate_id);
                const bool within_seed_radius = dist < selected_seed_radius;
                bool top_k_updated = false;
                bool admitted = false;
                if (within_seed_radius) {
                    const bool deleted = is_deleted(candidate_id);
                    admitted = q->push_admitted_fast(candidate_id, dist, deleted);
                    if (admitted) {
                        top_k_updated = update_top_k(candidate_id, dist, deleted);
                    }
                }

                const bool path_progress = dist < candidate_dist;
                if (top_k_updated || path_progress) {
                    ++progress_updates_this_hop;
                }
                ++ndc;
            }

            if (stagnation_hops > 0 && top_k_candidates.size() == k) {
                if (progress_window_size == stagnation_hops) {
                    recent_progress_updates -= progress_by_hop[progress_window_pos];
                } else {
                    ++progress_window_size;
                }
                progress_by_hop[progress_window_pos] = progress_updates_this_hop;
                recent_progress_updates += progress_updates_this_hop;
                progress_window_pos = (progress_window_pos + 1) % stagnation_hops;

                if (progress_window_size == stagnation_hops && recent_progress_updates == 0) {
                    stats.stopped_by_stagnation = true;
                    break;
                }
            }
        }

        q->releaseVisitedList();
        return q->get_result(k);
    }
};

} // namespace tigerlib
