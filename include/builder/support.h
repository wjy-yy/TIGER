#pragma once

#include "builder/hnsw_index.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace tigerlib {

struct MatrixHeader {
    uint32_t rows = 0;
    uint32_t cols = 0;
};

template <typename T> class BinaryMatrixReader {
  public:
    explicit BinaryMatrixReader(const std::string &path) : path_(path) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) {
            throw std::runtime_error("Failed to open file: " + path);
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0 || st.st_size < 8) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("Failed to stat matrix file: " + path);
        }
        mapped_bytes_ = static_cast<size_t>(st.st_size);
        void *mapping = ::mmap(nullptr, mapped_bytes_, PROT_READ, MAP_SHARED, fd_, 0);
        if (mapping == MAP_FAILED) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("Failed to mmap matrix file: " + path);
        }
        mapped_ = static_cast<const uint8_t *>(mapping);
        std::memcpy(&header_.rows, mapped_, sizeof(header_.rows));
        std::memcpy(&header_.cols, mapped_ + sizeof(header_.rows), sizeof(header_.cols));
        row_bytes_ = static_cast<uint64_t>(header_.cols) * sizeof(T);
        const uint64_t expected = 8ULL + static_cast<uint64_t>(header_.rows) * row_bytes_;
        if (expected > mapped_bytes_) {
            ::munmap(const_cast<uint8_t *>(mapped_), mapped_bytes_);
            ::close(fd_);
            mapped_ = nullptr;
            fd_ = -1;
            throw std::runtime_error("Matrix payload is truncated relative to its header: " + path);
        }
    }

    BinaryMatrixReader(const BinaryMatrixReader &) = delete;
    BinaryMatrixReader &operator=(const BinaryMatrixReader &) = delete;

    ~BinaryMatrixReader() {
        if (mapped_ != nullptr) {
            ::munmap(const_cast<uint8_t *>(mapped_), mapped_bytes_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }

    MatrixHeader header() const {
        return header_;
    }

    void readRow(uint32_t row_id, T *buffer) {
        if (row_id >= header_.rows) {
            throw std::out_of_range("Row id out of range for file: " + path_);
        }
        const uint64_t offset = 8ULL + static_cast<uint64_t>(row_id) * row_bytes_;
        std::memcpy(buffer, mapped_ + offset, static_cast<size_t>(row_bytes_));
    }

    const T *rowData(uint32_t row_id) const {
        if (row_id >= header_.rows) {
            throw std::out_of_range("Row id out of range for file: " + path_);
        }
        const uint64_t offset = 8ULL + static_cast<uint64_t>(row_id) * row_bytes_;
        return reinterpret_cast<const T *>(mapped_ + offset);
    }

  private:
    std::string path_;
    int fd_ = -1;
    const uint8_t *mapped_ = nullptr;
    size_t mapped_bytes_ = 0;
    MatrixHeader header_;
    uint64_t row_bytes_ = 0;
};

inline uint64_t encodeDirectedEdge(tigerlib::id_t from, tigerlib::id_t to) {
    return (static_cast<uint64_t>(from) << 32) | static_cast<uint64_t>(to);
}

inline tigerlib::id_t decodeEdgeFrom(uint64_t edge) {
    return static_cast<tigerlib::id_t>(edge >> 32);
}

inline tigerlib::id_t decodeEdgeTo(uint64_t edge) {
    return static_cast<tigerlib::id_t>(edge & 0xffffffffULL);
}

} // namespace tigerlib
