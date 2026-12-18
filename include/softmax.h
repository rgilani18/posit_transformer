
#pragma once

#include "fast_math.h"

#include <vector>
#include <cmath>
#include <stdexcept>
#include <algorithm>

template <typename T>
void softmax_into(
    const T* input,
    std::size_t count,
    T* output,
    T* exp_scratch
) {
    if (count == 0) {
        throw std::invalid_argument(
            "Softmax input cannot be empty"
        );
    }

    // Find maximum in the original numerical type.
    T max_value = input[0];

    for (std::size_t i = 1; i < count; ++i) {
        if (input[i] > max_value) {
            max_value = input[i];
        }
    }

    // Calculate exponentials using T arithmetic.
    T sum = T(0);

    for (std::size_t i = 0; i < count; ++i) {
        const T shifted_value = input[i] - max_value;
        exp_scratch[i] = fast_math::exp(shifted_value);
        sum += exp_scratch[i];
    }

    if (!(sum > T(0))) {
        throw std::runtime_error(
            "Softmax normalization sum is not positive"
        );
    }

    // Normalize using T arithmetic.
    for (std::size_t i = 0; i < count; ++i) {
        output[i] = exp_scratch[i] / sum;
    }
}

template <typename T>
std::vector<T> softmax(const std::vector<T>& input) {

    if (input.empty()) {
        throw std::invalid_argument(
            "Softmax input cannot be empty"
        );
    }

    std::vector<T> exponentials(input.size());
    std::vector<T> result(input.size());
    softmax_into(input.data(), input.size(), result.data(), exponentials.data());
    return result;
}
