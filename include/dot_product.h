#pragma once

#include <cstddef>

#include <sw/universal/number/posit/posit.hpp>

template <typename T, bool UseQuire>
T sum_of_products(
    const T* lhs,
    std::size_t lhs_stride,
    const T* rhs,
    std::size_t rhs_stride,
    std::size_t count
) {
    if constexpr (UseQuire) {
        sw::universal::quire<T> accumulator;
        for (std::size_t i = 0; i < count; ++i) {
            accumulator += sw::universal::quire_mul(
                lhs[i * lhs_stride], rhs[i * rhs_stride]
            );
        }
        return sw::universal::quire_resolve(accumulator);
    } else {
        T sum = T(0);
        for (std::size_t i = 0; i < count; ++i) {
            sum = sum + lhs[i * lhs_stride] * rhs[i * rhs_stride];
        }
        return sum;
    }
}
