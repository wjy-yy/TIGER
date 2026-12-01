#pragma once

#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "index_storage.h"
#include "builder/node.h"
#include "builder/search_list.h"
#include "builder/visited_list.h"
#include "builder/metric/l2.h"
#include "builder/metric/ip.h"

namespace tigerlib {

enum Metric {
    L2_float = 1,
    IP_float = 2,
};

template <typename T> class HNSW_NGFix {
  private:
    std::vector<std::shared_mutex> node_locks;
    size_t M0 = 0; // base-layer degree limit
    size_t M = 0;  // used for insertion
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

    HNSW_NGFix(Metric metric, size_t dimension, size_t max_elements, size_t M_ = 16,
               size_t MEX_ = 48)
        : node_locks(max_elements), M(M_), MEX(MEX_) {
        M0 = 2 * M;
        this->dim = dimension;
        this->max_elements = max_elements;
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
            throw std::runtime_error("Error: only float indexes are supported.");
        }

        vecdata = new char[size_per_element * max_elements];
        Graph.resize(this->max_elements);
        visited_list_pool_ =
            std::shared_ptr<VisitedListPool>(new VisitedListPool(1, this->max_elements));
    }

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
            throw std::runtime_error("Error: only float indexes are supported.");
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

    size_t countDeletedElements() const {
        size_t count = 0;
        const size_t element_count = n.load();
        for (size_t i = 0; i < element_count; ++i) {
            count += static_cast<unsigned char>(vecdata[i * size_per_element]) != 0;
        }
        return count;
    }

    void StoreIndexNative(std::string path) {
        std::ofstream output(path, std::ios::binary);

        output.write((char *)&M, sizeof(M));
        output.write((char *)&M0, sizeof(M0));
        output.write((char *)&MEX, sizeof(MEX));
        output.write((char *)&n, sizeof(n));
        output.write((char *)&entry_point, sizeof(entry_point));
        output.write((char *)&dim, sizeof(dim));
        output.write((char *)&max_elements, sizeof(max_elements));

        output.write(vecdata, max_elements * size_per_element);
        for (int i = 0; i < n; ++i) {
            Graph[i].StoreIndex(output);
        }
    }

    void StoreIndex(std::string path) {
        index_storage::save_main(path, M, M0, MEX, n.load(), entry_point, dim, max_elements,
                                 vecdata, Graph);
    }

    T *getData(id_t u) {
        return (T *)(vecdata + u * size_per_element + 1);
    }

    void SetData(id_t u, T *data) {
        memcpy(getData(u), data, sizeof(T) * dim);
    }

    auto getNeighbors(id_t u) {
        auto tmp = Graph[u].get_neighbors();
        return std::tuple{tmp, GET_SZ((uint8_t *)tmp),
                          GET_REPAIR_CAPACITY((uint8_t *)tmp) - GET_REPAIR_SZ((uint8_t *)tmp) + 1};
    }

    auto getBaseGraphNeighbors(id_t u) {
        auto tmp = Graph[u].get_neighbors();
        return std::tuple{tmp, GET_SZ((uint8_t *)tmp) - GET_REPAIR_SZ((uint8_t *)tmp),
                          GET_REPAIR_CAPACITY((uint8_t *)tmp) + 1};
    }

    float getDist(id_t u, id_t v) {
        return space->dist_func(getData(u), getData(v));
    }

    float getDist(id_t u, T *data) {
        return space->dist_func(getData(u), data);
    }

    float getQueryDist(id_t u, T *query_data) {
        return query_space->dist_func(getData(u), query_data);
    }

    void getQueryDistBatch16(const id_t *ids, size_t count, T *query_data, float *distances) {
        const T *vectors[16]{};
        for (size_t i = 0; i < count; ++i) {
            vectors[i] = getData(ids[i]);
        }
        query_space->dist_func_batch16(vectors, count, query_data, distances);
    }

    std::vector<std::pair<float, id_t>>
    getNeighborsByHeuristic(std::vector<std::pair<float, id_t>> &neighbor_candidates,
                            const size_t M) {
        if (neighbor_candidates.size() < M) {
            return neighbor_candidates;
        }

        std::vector<std::pair<float, id_t>> return_list;

        for (auto [dist_to_query, cur_id] : neighbor_candidates) {
            if (return_list.size() >= M) {
                break;
            }
            bool good = true;

            for (auto [_, exist_id] : return_list) {
                float curdist = getDist(exist_id, cur_id);
                if (curdist < dist_to_query) {
                    good = false;
                    break;
                }
            }
            if (good) {
                return_list.push_back({dist_to_query, cur_id});
            }
        }

        return return_list;
    }

    void HNSWBottomLayerInsertion(T *data, id_t cur_id, size_t efC) {
        size_t NDC = 0;
        auto res = searchKnnBaseGraphConstruction(data, efC, efC, NDC);
        auto neighbors = getNeighborsByHeuristic(res, M);

        { // add edge (cur_id, neighbor_id)
            std::unique_lock<std::shared_mutex> lock(node_locks[cur_id]);
            Graph[cur_id].replace_base_graph_neighbors(neighbors);
        }

        // add edge (neighbor_id, cur_id)
        for (auto [_, neighbor_id] : neighbors) {
            std::unique_lock<std::shared_mutex> lock(node_locks[neighbor_id]);
            auto [ids, sz, st] = getBaseGraphNeighbors(neighbor_id);
            if (sz < M0) {
                Graph[neighbor_id].add_base_graph_neighbors(cur_id);
            } else {
                float d_max = getDist(neighbor_id, cur_id);
                std::vector<std::pair<float, id_t>> candidates;
                candidates.push_back({d_max, cur_id});
                for (int j = st; j < st + sz; j++) {
                    candidates.push_back({getDist(ids[j], neighbor_id), ids[j]});
                }
                std::sort(candidates.begin(), candidates.end());
                auto neighbors = getNeighborsByHeuristic(candidates, M0);

                Graph[neighbor_id].replace_base_graph_neighbors(neighbors);
            }
        }
    }

    void InsertPoint(id_t id, size_t efC, T *vec) {
        if (id >= max_elements) {
            throw std::runtime_error("Error: id > max_elements.");
        }
        SetData(id, vec);
        auto data = getData(id);

        if (n != 0) {
            HNSWBottomLayerInsertion(data, id, efC);
        }
        ++n;
        if (n % 100000 == 0) {
            SetEntryPoint();
        }
    }

    bool is_deleted(id_t id) {
        return (vecdata + id * size_per_element)[0];
    }

    void SetEntryPoint() {
        T *centroid = new T[dim];
        memset(centroid, 0, sizeof(T) * dim);
        for (int i = 0; i < n; ++i) {
            if (is_deleted(i)) {
                continue;
            }
            auto data = getData(i);
            for (int d = 0; d < dim; ++d) {
                centroid[d] += data[d];
            }
        }

        for (int d = 0; d < dim; ++d) {
            centroid[d] /= n;
        }

        id_t ep = 0;
        float min_dis = std::numeric_limits<float>::max();
        for (int i = 0; i < n; ++i) {
            auto dis = space->dist_func(centroid, getData(i));
            if (dis < min_dis) {
                min_dis = dis;
                ep = i;
            }
        }
        entry_point = ep;
        delete[] centroid;
    }

    std::vector<std::pair<float, id_t>> searchKnnBaseGraphConstruction(T *query_data, size_t k,
                                                                       size_t ef, size_t &ndc) {
        if (ef < k) {
            throw std::runtime_error("Error: efs < k.");
        }
        Search_QuadHeap q0(ef, visited_list_pool_);
        auto q = &q0;

        float dist = getDist(entry_point, query_data);
#if defined(NGFIX_CERTIFIED_NO_DELETED_BUILD_SEARCH)
        q->push_admitted_fast_alive(entry_point, dist);
#else
        q->push(entry_point, dist, is_deleted(entry_point));
#endif
        q->set_visited(entry_point);
        while (!q->is_empty()) {
            std::pair<float, id_t> current_node_pair = q->get_next_id();
            id_t current_node_id = current_node_pair.second;

            float candidate_dist = -current_node_pair.first;
            bool flag_stop_search;
            flag_stop_search = candidate_dist > q->get_dist_bound();

            if (flag_stop_search) {
                break;
            }

            std::shared_lock<std::shared_mutex> lock(node_locks[current_node_id]);
            auto [outs, sz, st] = getBaseGraphNeighbors(current_node_id);

            for (int i = st; i < st + sz; ++i) {
                id_t candidate_id = outs[i];
                if (i < st + sz - 1) {
                    q->prefetch_visited_list(outs[i + 1]);
                }

                if (!q->is_visited(candidate_id)) {
                    q->set_visited(candidate_id);
                    float dist = getDist(candidate_id, query_data);
                    q->push(candidate_id, dist, is_deleted(candidate_id));

                    ndc += 1;
                }
            }
        }
        q->releaseVisitedList();
        auto res = q->get_result(k);

        return res;
    }

    void printGraphInfo() {
        double avg_outdegree = 0;
        double avg_capacity = 0;

        std::cout << "current number of elements: " << n << "\n";
        std::cout << "max number of elements: " << max_elements << "\n";

        for (int i = 0; i < n; ++i) {
            avg_outdegree += GET_SZ((uint8_t *)Graph[i].neighbors);
            avg_capacity += GET_CAPACITY((uint8_t *)Graph[i].neighbors);
        }
        avg_outdegree /= n;
        avg_capacity /= n;
        std::cout << "Average out-degree: " << avg_outdegree << "\n";
        std::cout << "Average Capacity: " << avg_capacity << "\n";
        std::cout << "entry point: " << entry_point << "\n";
    }
};

} // namespace tigerlib
