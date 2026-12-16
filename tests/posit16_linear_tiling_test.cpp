#include "linear.h"
#include "numeric_types.h"

#include <cstddef>
#include <iostream>

int main() {
    constexpr std::size_t sequence_length = 3;
    constexpr std::size_t input_features = 7;
    constexpr std::size_t output_features = 19;

    Linear<Posit16_Type> linear(input_features, output_features);
    Tensor<Posit16_Type> input({sequence_length, input_features});

    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = Posit16_Type(static_cast<int>(i % 9) - 4) /
                   Posit16_Type(8);
    }

    for (std::size_t i = 0; i < linear.weights().size(); ++i) {
        linear.weights()[i] =
            Posit16_Type(static_cast<int>(i % 11) - 5) / Posit16_Type(16);
    }
    for (std::size_t j = 0; j < output_features; ++j) {
        linear.bias()[j] =
            Posit16_Type(static_cast<int>(j % 7) - 3) / Posit16_Type(8);
    }

    const Tensor<Posit16_Type> output = linear.forward(input);
    for (std::size_t i = 0; i < sequence_length; ++i) {
        for (std::size_t j = 0; j < output_features; ++j) {
            Posit16_Type expected = linear.bias()[j];
            for (std::size_t k = 0; k < input_features; ++k) {
                expected += input[i * input_features + k] *
                    linear.weights()[k * output_features + j];
            }

            if (output[i * output_features + j] != expected) {
                std::cerr << "Posit16 tiled linear output mismatch at ("
                          << i << ", " << j << ")\n";
                return 1;
            }
        }
    }

    std::cout << "Posit16 tiled linear outputs match sequential accumulation.\n";
    return 0;
}
