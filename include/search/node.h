#pragma once

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace tigerlib {

using id_t = unsigned int;
const int CAPACITY_INC = 4;
const int SCORE_INF = std::numeric_limits<uint16_t>::max();
const float INF_RATIO = 0.5;

uint8_t GET_CAPACITY(uint8_t *array) {
    return *array;
}

uint8_t GET_SZ(uint8_t *array) {
    return *(array + 1);
}

uint8_t GET_REPAIR_CAPACITY(uint8_t *array) { return *(array + 2); }

uint8_t GET_REPAIR_SZ(uint8_t *array) { return *(array + 3); }

void SET_CAPACITY(uint8_t *array, uint8_t val) {
    *array = val;
}

struct node {
    id_t *neighbors = nullptr;
    uint16_t *scores = nullptr;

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
