#pragma once

namespace tigerlib {

template <typename T> class Space {
  public:
    size_t dim;
    virtual float dist_func(const T *vec0, const T *vec1) = 0;
    Space(size_t _dimension_) : dim(_dimension_) {
    }
};

} // namespace tigerlib
