#pragma once

namespace tigerlib {

template <typename T> class Space {
  public:
    size_t dim;
    virtual float dist_func(const T *vec0, const T *vec1) = 0;
    virtual void dist_func_batch16(const T *const *vecs, size_t count, const T *query,
                                   float *distances) {
        for (size_t i = 0; i < count; ++i) {
            distances[i] = dist_func(vecs[i], query);
        }
    }
    Space(size_t _dimension_) : dim(_dimension_) {
    }
};

} // namespace tigerlib
