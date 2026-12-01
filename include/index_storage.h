#pragma once

#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace index_storage {
static_assert(sizeof(size_t) == 8, "The index format requires a 64-bit platform");
inline constexpr char scoreless_magic[8] = {'N', 'G', 'N', 'O', 'E', 'H', '0', '1'};

inline double ms(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
inline void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
template <class T> inline void put(std::ostream &out, const T &value) {
    out.write(reinterpret_cast<const char *>(&value), sizeof(value));
}

struct MainFormat {
    bool omit_weights = false;
    uint64_t native_size = 0;
};

inline MainFormat read_main_prefix(std::ifstream &input) {
    require(input.is_open(), "Cannot open base index");
    input.exceptions(std::ios::badbit | std::ios::failbit);
    char magic[8];
    input.read(magic, sizeof(magic));
    MainFormat format;
    if (std::memcmp(magic, scoreless_magic, 8) == 0) {
        uint64_t kind;
        input.read(reinterpret_cast<char *>(&kind), sizeof(kind));
        input.read(reinterpret_cast<char *>(&format.native_size), sizeof(format.native_size));
        require(kind == 3, "Expected a native-slot index (NGNOEH01, kind 3)");
        require(format.native_size >= 56, "Invalid base index length");
        format.omit_weights = true;
    } else {
        input.seekg(0);
    }
    return format;
}

inline void validate_main_header(std::ifstream &input, size_t m, size_t m0, size_t mex, size_t n,
                                 size_t ep, size_t dim, size_t maximum) {
    require(m > 0 && m0 == 2 * m && m0 <= 255 && mex <= 255 - m0,
            "Invalid base index degree limits");
    require(n > 0 && n <= maximum && maximum <= 200000000 && ep < n && dim > 0 && dim <= 16384 &&
                dim % 4 == 0,
            "Invalid base index dimensions or entrypoint");
    const auto pos = input.tellg();
    input.seekg(0, std::ios::end);
    const uint64_t remaining = static_cast<uint64_t>(input.tellg() - pos);
    input.seekg(pos);
    require(uint64_t(maximum) * (dim * 4 + 1) + uint64_t(n) * 4 <= remaining,
            "Truncated base index");
}

template <class Graph>
void validate_main_end(std::ifstream &input, const MainFormat &format, size_t maximum, size_t dim,
                       const Graph &graph, size_t n) {
    uint64_t native_size = 56 + uint64_t(maximum) * (dim * 4 + 1);
    for (size_t i = 0; i < n; ++i) {
        const auto *meta = reinterpret_cast<const uint8_t *>(graph[i].neighbors);
        native_size += 4 + uint64_t(meta[0]) * 4 + uint64_t(meta[2]) * 2;
    }
    if (format.omit_weights)
        require(native_size == format.native_size, "Base index size metadata mismatch");
    const auto pos = input.tellg();
    input.seekg(0, std::ios::end);
    require(input.tellg() == pos, "Unexpected trailing data in base index");
}

template <class Graph>
void save_main(const std::string &path, size_t m, size_t m0, size_t mex, size_t n, size_t ep,
               size_t dim, size_t maximum, const char *vectors, const Graph &graph) {
    std::ofstream out(path, std::ios::binary);
    require(out.is_open(), "Cannot open base index output");
    out.exceptions(std::ios::badbit | std::ios::failbit);
    uint64_t native_size = 56 + uint64_t(maximum) * (dim * 4 + 1);
    for (size_t i = 0; i < n; ++i) {
        const auto *meta = reinterpret_cast<const uint8_t *>(graph[i].neighbors);
        const size_t cap = meta[0], size = meta[1], rc = meta[2], rs = meta[3];
        require(cap >= rc && rc >= rs && size >= rs && size - rs <= cap - rc,
                "Invalid base index adjacency");
        native_size += 4 + cap * 4 + rc * 2;
    }
    out.write(scoreless_magic, 8);
    put(out, uint64_t(3));
    put(out, native_size);
    for (size_t value : {m, m0, mex, n, ep, dim, maximum})
        put(out, value);
    out.write(vectors, uint64_t(maximum) * (dim * 4 + 1));
    for (size_t i = 0; i < n; ++i) {
        const auto *meta = reinterpret_cast<const uint8_t *>(graph[i].neighbors);
        out.write(reinterpret_cast<const char *>(graph[i].neighbors), 4 + size_t(meta[0]) * 4);
    }
    out.flush();
    out.close();
}
} // namespace index_storage
