#pragma once

#include <vector>
#include <stdint.h>
#include <fstream>
#include <iostream>
#include <cstring>
#include <cmath>
#include <limits>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace tigerlib {

typedef unsigned int id_t;
const int CAPACITY_INC = 4;
const int SCORE_INF = std::numeric_limits<uint16_t>::max();
const float INF_RATIO = 0.5;

enum class ExistingNeighborKind : uint8_t {
    kNone = 0,
    kRepair = 1,
    kBottom = 2,
};

uint8_t GET_CAPACITY(uint8_t *array) {
    return *(array);
}

uint8_t GET_SZ(uint8_t *array) {
    return *(array + 1);
}

uint8_t GET_REPAIR_CAPACITY(uint8_t *array) { return *(array + 2); }

uint8_t GET_REPAIR_SZ(uint8_t *array) { return *(array + 3); }

void SET_CAPACITY(uint8_t *array, uint8_t val) {
    *array = val;
}

void SET_SZ(uint8_t *array, uint8_t val) {
    *(array + 1) = val;
}

void SET_REPAIR_CAPACITY(uint8_t *array, uint8_t val) { *(array + 2) = val; }

void SET_REPAIR_SZ(uint8_t *array, uint8_t val) { *(array + 3) = val; }

struct node {

    id_t *neighbors = nullptr;
    uint16_t *scores = nullptr;

    static size_t find_neighbor_offset(const id_t *values, size_t count, id_t target) {
        size_t i = 0;
#if defined(__AVX512F__)
        static_assert(sizeof(id_t) == sizeof(uint32_t),
                      "AVX-512 neighbor lookup requires 32-bit node IDs");
        const __m512i needle = _mm512_set1_epi32(static_cast<int32_t>(target));
        for (; i + 16 <= count; i += 16) {
            const __m512i block = _mm512_loadu_si512(reinterpret_cast<const void *>(values + i));
            const __mmask16 matches = _mm512_cmpeq_epi32_mask(block, needle);
            if (matches != 0) {
                return i + static_cast<size_t>(__builtin_ctz(static_cast<unsigned>(matches)));
            }
        }
#endif
        for (; i < count; ++i) {
            if (values[i] == target) {
                return i;
            }
        }
        return count;
    }

    node() {
        neighbors = new id_t[CAPACITY_INC + 1]();
        neighbors[0] = 0;
        SET_CAPACITY((uint8_t *)neighbors, CAPACITY_INC);
    }

    ~node() {
        delete[] neighbors;
        if (scores != nullptr) {
            delete[] scores;
        }
    }

    id_t *get_neighbors() {
        return neighbors;
    }

    void add_base_graph_neighbors(id_t v) {
        uint8_t sz = GET_SZ((uint8_t *)neighbors);
        uint8_t capacity = GET_CAPACITY((uint8_t *)neighbors);
        uint8_t ngfix_capacity = GET_REPAIR_CAPACITY((uint8_t *)neighbors);
        uint8_t base_sz = sz - GET_REPAIR_SZ((uint8_t *)neighbors);
        uint8_t base_capacity = capacity - ngfix_capacity;

        sz += 1;
        base_sz += 1;

        if (base_sz > base_capacity) {
            capacity += CAPACITY_INC;

            auto n = new id_t[capacity + 1]();
            memcpy(n, neighbors, sizeof(id_t) * (capacity - CAPACITY_INC + 1));
            n[ngfix_capacity + base_sz] = v;
            SET_SZ((uint8_t *)n, sz);
            SET_CAPACITY((uint8_t *)n, capacity);

            auto tmp = neighbors;
            neighbors = n;
            delete[] tmp;
        } else {
            neighbors[ngfix_capacity + base_sz] = v;
            SET_SZ((uint8_t *)neighbors, sz);
        }
    }

    void replace_base_graph_neighbors(std::vector<std::pair<float, id_t>> &new_neighbors) {
        uint8_t ngfix_sz = GET_REPAIR_SZ((uint8_t *)neighbors);
        uint8_t ngfix_capacity = GET_REPAIR_CAPACITY((uint8_t *)neighbors);
        uint8_t base_sz = new_neighbors.size();
        uint8_t sz = base_sz + ngfix_sz;
        uint8_t capacity =
            ((base_sz + CAPACITY_INC - 1) / CAPACITY_INC) * CAPACITY_INC + ngfix_capacity;

        auto n = new id_t[capacity + 1]();
        memcpy(n, neighbors, sizeof(id_t) * (ngfix_capacity + 1));
        for (int i = 0; i < new_neighbors.size(); ++i) {
            n[ngfix_capacity + i + 1] = new_neighbors[i].second;
        }
        SET_SZ((uint8_t *)n, sz);
        SET_CAPACITY((uint8_t *)n, capacity);

        auto tmp = neighbors;
        neighbors = n;
        delete[] tmp;
    }

    void add_repair_neighbor(id_t v, uint16_t score, size_t MEX) {
        uint8_t sz = GET_SZ((uint8_t *)neighbors);
        uint8_t capacity = GET_CAPACITY((uint8_t *)neighbors);
        uint8_t ngfix_sz = GET_REPAIR_SZ((uint8_t *)neighbors);
        uint8_t ngfix_capacity = GET_REPAIR_CAPACITY((uint8_t *)neighbors);
        if (ngfix_sz == MEX) { // prune edges
            size_t inf_cnt = 0;
            size_t min_idx = 0;
            size_t min_score = SCORE_INF;
            for (int i = 0; i < MEX; ++i) {
                if (scores[i] < min_score) {
                    min_score = scores[i];
                    min_idx = i;
                }
                if (scores[i] == SCORE_INF) {
                    ++inf_cnt;
                }
            }
            // Limit the fraction of repair edges with saturated scores.
            if (score == SCORE_INF && inf_cnt >= (float)MEX * INF_RATIO) {
                return;
            }
            if (score < min_score) {
                return;
            }
            scores[min_idx] = score;
            neighbors[min_idx + 1] = v;

        } else {
            ngfix_sz += 1;
            sz += 1;
            if (ngfix_sz > ngfix_capacity) {
                capacity += CAPACITY_INC;
                ngfix_capacity += CAPACITY_INC;

                auto n = new id_t[capacity + 1]();
                memcpy(n + 1 + CAPACITY_INC, neighbors + 1,
                       sizeof(id_t) * (capacity - CAPACITY_INC));
                n[ngfix_capacity - ngfix_sz + 1] = v;

                SET_SZ((uint8_t *)n, sz);
                SET_CAPACITY((uint8_t *)n, capacity);
                SET_REPAIR_SZ((uint8_t *)n, ngfix_sz);
                SET_REPAIR_CAPACITY((uint8_t *)n, ngfix_capacity);

                auto tmp = neighbors;
                neighbors = n;
                delete[] tmp;

                auto new_scores = new uint16_t[ngfix_capacity]();
                memcpy(new_scores + CAPACITY_INC, scores,
                       sizeof(uint16_t) * (ngfix_capacity - CAPACITY_INC));
                new_scores[ngfix_capacity - ngfix_sz] = score;

                auto tmp2 = scores;
                scores = new_scores;
                if (tmp2 != nullptr) {
                    delete[] tmp2;
                }
            } else {
                scores[ngfix_capacity - ngfix_sz] = score;
                neighbors[ngfix_capacity - ngfix_sz + 1] = v;
                SET_SZ((uint8_t *)neighbors, sz);
                SET_REPAIR_SZ((uint8_t *)neighbors, ngfix_sz);
            }
        }
    }

    // Update repair-edge scores and distinguish repair edges from base edges.
    ExistingNeighborKind update_repair_neighbor_score(id_t v, uint16_t score) {
        const uint8_t sz = GET_SZ((uint8_t *)neighbors);
        const uint8_t ngfix_sz = GET_REPAIR_SZ((uint8_t *)neighbors);
        const uint8_t ngfix_capacity = GET_REPAIR_CAPACITY((uint8_t *)neighbors);
        const size_t ngfix_begin = static_cast<size_t>(ngfix_capacity) - ngfix_sz;
        const size_t repair_offset = find_neighbor_offset(neighbors + ngfix_begin + 1, ngfix_sz, v);
        if (repair_offset != ngfix_sz) {
            const size_t score_index = ngfix_begin + repair_offset;
            if (scores != nullptr && score > scores[score_index]) {
                scores[score_index] = score;
            }
            return ExistingNeighborKind::kRepair;
        }

        const size_t base_sz = static_cast<size_t>(sz) - ngfix_sz;
        const size_t bottom_offset =
            find_neighbor_offset(neighbors + static_cast<size_t>(ngfix_capacity) + 1, base_sz, v);
        if (bottom_offset != base_sz) {
            return ExistingNeighborKind::kBottom;
        }
        return ExistingNeighborKind::kNone;
    }

    void StoreIndex(std::ofstream &s) {
        uint8_t capacity = GET_CAPACITY((uint8_t *)neighbors);
        uint8_t ngfix_capacity = GET_REPAIR_CAPACITY((uint8_t *)neighbors);
        s.write((char *)neighbors, sizeof(id_t) * (capacity + 1));
        if (ngfix_capacity > 0) {
            s.write((char *)scores, sizeof(uint16_t) * ngfix_capacity);
        }
    }

    void LoadIndex(std::ifstream &s, bool score_is_float, bool omit_weights = false) {
        id_t meta;
        s.read((char *)(&meta), sizeof(id_t));

        uint8_t *meta_bytes = (uint8_t *)(&meta);
        uint8_t capacity = meta_bytes[0];
        uint8_t sz = meta_bytes[1];
        uint8_t ngfix_capacity = meta_bytes[2];
        uint8_t ngfix_sz = meta_bytes[3];
        if (ngfix_capacity > capacity || ngfix_sz > ngfix_capacity || sz < ngfix_sz ||
            sz - ngfix_sz > capacity - ngfix_capacity) {
            throw std::runtime_error("Invalid index neighbor metadata");
        }

        delete[] neighbors;
        neighbors = new id_t[capacity + 1]();
        neighbors[0] = meta;

        if (capacity > 0) {
            s.read((char *)(neighbors + 1), sizeof(id_t) * capacity);
        }

        if (ngfix_capacity > 0) {
            if (scores != nullptr) {
                delete[] scores;
            }
            scores = new uint16_t[ngfix_capacity]();
            if (omit_weights) {
            } else if (score_is_float) {
                std::vector<float> scores_float(ngfix_capacity);
                s.read((char *)(scores_float.data()), sizeof(float) * ngfix_capacity);
                for (uint8_t i = 0; i < ngfix_capacity; ++i) {
                    float v = scores_float[i];
                    if (!std::isfinite(v)) {
                        scores[i] = SCORE_INF;
                    } else if (v <= 0.0f) {
                        scores[i] = 0;
                    } else if (v >= static_cast<float>(SCORE_INF)) {
                        scores[i] = SCORE_INF;
                    } else {
                        scores[i] = static_cast<uint16_t>(v + 0.5f);
                    }
                }
            } else {
                s.read((char *)(scores), sizeof(uint16_t) * ngfix_capacity);
            }
        }
    }

};
} // namespace tigerlib
