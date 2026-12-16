
#pragma once

#include "dot_product.h"

#include <vector>
#include <cstddef>
#include <stdexcept>
#if defined(_OPENMP)
    #include <omp.h>
#endif

template <typename T>
class Tensor {
private:
    std::vector<T> data_;
    std::vector<std::size_t> shape_;

public:
    Tensor() = default;

    explicit Tensor(const std::vector<std::size_t>& shape)
        : shape_(shape) {

        if (shape_.empty()) {
            throw std::invalid_argument("Tensor shape cannot be empty");
        }

        std::size_t total = 1;

        for (std::size_t dim : shape_) {
            if (dim == 0) {
                throw std::invalid_argument("Tensor dimensions must be non-zero");
            }

            total *= dim;
        }

        data_.resize(total, T(0));
    }

    Tensor(const std::vector<std::size_t>& shape, const T& initial_value)
        : Tensor(shape) {
        fill(initial_value);
    }

    std::size_t size() const {
        return data_.size();
    }

    std::size_t rank() const {
        return shape_.size();
    }

    const std::vector<std::size_t>& shape() const {
        return shape_;
    }

    std::size_t dimension(std::size_t index) const {
        if (index >= shape_.size()) {
            throw std::out_of_range("Tensor dimension index out of range");
        }

        return shape_[index];
    }

    T& operator[](std::size_t index) {
        return data_.at(index);
    }

    const T& operator[](std::size_t index) const {
        return data_.at(index);
    }

    void fill(const T& value) {
#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if(data_.size() >= 4096 && omp_get_max_threads() > 1)
#endif
        for (std::size_t i = 0; i < data_.size(); ++i) {
            data_[i] = value;
        }
    }

    std::vector<T>& data() {
        return data_;
    }

    const std::vector<T>& data() const {
        return data_;
    }

    // Element-wise addition
    Tensor<T> operator+(const Tensor<T>& other) const {
        if (shape_ != other.shape_) {
            throw std::invalid_argument("Tensor shapes must match for addition");
        }

        Tensor<T> result(shape_);

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if(size() >= 4096 && omp_get_max_threads() > 1)
#endif
        for (std::size_t i = 0; i < size(); ++i) {
            result[i] = data_[i] + other.data_[i];
        }

        return result;
    }

    // Element-wise subtraction
    Tensor<T> operator-(const Tensor<T>& other) const {
        if (shape_ != other.shape_) {
            throw std::invalid_argument("Tensor shapes must match for subtraction");
        }

        Tensor<T> result(shape_);

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if(size() >= 4096 && omp_get_max_threads() > 1)
#endif
        for (std::size_t i = 0; i < size(); ++i) {
            result[i] = data_[i] - other.data_[i];
        }

        return result;
    }

    // Scalar multiplication
    Tensor<T> operator*(const T& scalar) const {
        Tensor<T> result(shape_);

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if(size() >= 4096 && omp_get_max_threads() > 1)
#endif
        for (std::size_t i = 0; i < size(); ++i) {
            result[i] = data_[i] * scalar;
        }

        return result;
    }

    // Scalar division
    Tensor<T> operator/(const T& scalar) const {
        if (scalar == T(0)) {
            throw std::invalid_argument("Cannot divide tensor by zero");
        }

        Tensor<T> result(shape_);

#if defined(_OPENMP)
        #pragma omp parallel for schedule(static) if(size() >= 4096 && omp_get_max_threads() > 1)
#endif
        for (std::size_t i = 0; i < size(); ++i) {
            result[i] = data_[i] / scalar;
        }

        return result;
    }
};

// Matrix multiplication: (M x K) * (K x N) = (M x N)
template <typename T, bool UseQuire = false>
Tensor<T> matmul(const Tensor<T>& A, const Tensor<T>& B) {

    if (A.rank() != 2 || B.rank() != 2) {
        throw std::invalid_argument(
            "Matrix multiplication requires 2D tensors"
        );
    }

    const std::size_t M = A.dimension(0);
    const std::size_t K = A.dimension(1);
    const std::size_t K2 = B.dimension(0);
    const std::size_t N = B.dimension(1);

    if (K != K2) {
        throw std::invalid_argument(
            "Matrix dimensions are incompatible for multiplication"
        );
    }

    Tensor<T> result({M, N});

#if defined(_OPENMP)
    #pragma omp parallel for collapse(2) schedule(static) if(result.size() >= 256 && omp_get_max_threads() > 1)
#endif
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {

            result[i * N + j] = sum_of_products<T, UseQuire>(
                A.data().data() + i * K, 1,
                B.data().data() + j, N,
                K
            );
        }
    }

    return result;
}
