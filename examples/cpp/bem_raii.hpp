// bem_raii.hpp — minimal header-only RAII/span-style wrapper over bem.h.
//
// FloatSpan is a non-owning (data, size) view; BemVector owns its
// storage in a std::vector and exposes a span for FFI calls. Status
// returns from bem_gemm/bem_gemv become std::runtime_error exceptions
// at this boundary. Copy the two classes below into your project and
// include bem.h; no other dependency is required.

#ifndef BEM_RAII_HPP
#define BEM_RAII_HPP

#include "bem.h"

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace bem_demo {

/// Non-owning contiguous view over float/double storage.
template <typename T>
class Span {
public:
    Span() : data_(nullptr), size_(0) {}
    Span(T *data, std::size_t size) : data_(data), size_(size) {}
    Span(std::vector<T> &v) : data_(v.data()), size_(v.size()) {}

    T *data() const { return data_; }
    std::size_t size() const { return size_; }
    T *begin() const { return data_; }
    T *end() const { return data_ + size_; }

private:
    T *data_;
    std::size_t size_;
};

/// Owning float vector with checked FFI calls.
class FloatVector {
public:
    explicit FloatVector(std::size_t n = 0) : data_(n, 0.0f) {}
    explicit FloatVector(const std::vector<float> &values) : data_(values) {}

    Span<float> span() { return Span<float>(data_.data(), data_.size()); }
    Span<const float> span() const {
        return Span<const float>(data_.data(), data_.size());
    }
    const std::vector<float> &values() const { return data_; }

    float dot(Span<const float> other) const {
        if (other.size() != data_.size()) {
            throw std::invalid_argument("dot: length mismatch");
        }
        return bem_dot_f32(data_.data(), other.data(), data_.size(),
                           BEM_MODE_STRICT_SEP);
    }

    /// out = A * x for matrix A (rows x cols, row-major) held by *this.
    FloatVector gemv(Span<const float> x, std::size_t rows, std::size_t cols) const {
        if (data_.size() != rows * cols || x.size() != cols) {
            throw std::invalid_argument("gemv: shape mismatch");
        }
        FloatVector out(rows);
        const int32_t rc = bem_gemv_f32(data_.data(), x.data(), rows, cols,
                                        BEM_MODE_STRICT_SEP, out.span().data());
        if (rc != BEM_OK) {
            throw std::runtime_error("bem_gemv_f32 failed");
        }
        return out;
    }

    /// out = A * B for A (m x k, *this) and B (k x n).
    FloatVector gemm(Span<const float> b, std::size_t m, std::size_t k,
                     std::size_t n) const {
        if (data_.size() != m * k || b.size() != k * n) {
            throw std::invalid_argument("gemm: shape mismatch");
        }
        FloatVector out(m * n);
        const int32_t rc = bem_gemm_f32(data_.data(), b.data(), m, k, n,
                                        BEM_MODE_STRICT_SEP, out.span().data());
        if (rc != BEM_OK) {
            throw std::runtime_error("bem_gemm_f32 failed");
        }
        return out;
    }

private:
    std::vector<float> data_;
};

} // namespace bem_demo

#endif // BEM_RAII_HPP
