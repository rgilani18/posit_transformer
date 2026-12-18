
#pragma once

#include "dot_product.h"
#include "profile_timing.h"
#include "tensor.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>
#include <random>
#include <cmath>
#include <stdexcept>

template <typename T, bool UseQuire = false>
class Linear {
private:
    std::size_t in_features_;
    std::size_t out_features_;

    // Shape: [input features, output features]
    Tensor<T> weights_;

    // Shape: [output features]
    std::vector<T> bias_;

public:
    Linear(
        std::size_t in_features,
        std::size_t out_features,
        unsigned int seed = 42,
        double init_stddev = -1.0
    )
        : in_features_(in_features),
          out_features_(out_features),
          weights_({in_features, out_features}),
          bias_(out_features, T(0)) {

        if (in_features == 0 || out_features == 0) {
            throw std::invalid_argument(
                "Linear layer dimensions must be positive"
            );
        }

        // Use explicit stddev when provided (e.g., 0.02 for GPT-1);
        // otherwise default to Xavier-style normal initialization.
        const double stddev = (init_stddev > 0.0)
            ? init_stddev
            : std::sqrt(2.0 / static_cast<double>(
                  in_features + out_features
              ));

        std::mt19937 generator(seed);
        std::normal_distribution<double> distribution(0.0, stddev);

        for (std::size_t i = 0; i < weights_.size(); ++i) {
            weights_[i] = T(distribution(generator));
        }
    }

    // Input shape: [sequence length, input features]
    // Output shape: [sequence length, output features]
    Tensor<T> forward(const Tensor<T>& input) const {

        if (input.rank() != 2) {
            throw std::invalid_argument(
                "Linear layer expects a 2D input tensor"
            );
        }

        if (input.dimension(1) != in_features_) {
            throw std::invalid_argument(
                "Linear layer input feature mismatch"
            );
        }

        ScopedProfileTimer profile_timer(ProfileSection::LinearForward);
        const std::size_t sequence_length = input.dimension(0);

        Tensor<T> output({
            sequence_length,
            out_features_
        });

        constexpr std::size_t output_tile_size = 8;
        const std::size_t output_tiles =
            (out_features_ + output_tile_size - 1) / output_tile_size;

        if constexpr (UseQuire) {
#if defined(_OPENMP)
            #pragma omp parallel for collapse(2) schedule(static)
#endif
            for (std::size_t i = 0; i < sequence_length; ++i) {
                for (std::size_t j = 0; j < out_features_; ++j) {
                    T sum = bias_[j];
                    sum += sum_of_products<T, true>(
                        input.data().data() + i * in_features_, 1,
                        weights_.data().data() + j, out_features_,
                        in_features_
                    );
                    output[i * out_features_ + j] = sum;
                }
            }
        } else {
#if defined(_OPENMP)
            #pragma omp parallel for collapse(2) schedule(static)
#endif
            for (std::size_t i = 0; i < sequence_length; ++i) {
                for (std::size_t tile = 0; tile < output_tiles; ++tile) {
                    const std::size_t first_output = tile * output_tile_size;
                    const std::size_t active_outputs =
                        std::min(output_tile_size, out_features_ - first_output);
                    std::array<T, output_tile_size> sums;

                    for (std::size_t lane = 0; lane < active_outputs; ++lane) {
                        sums[lane] = bias_[first_output + lane];
                    }

                    for (std::size_t k = 0; k < in_features_; ++k) {
                        const T input_value = input[i * in_features_ + k];
                        const std::size_t weight_row = k * out_features_;
                        for (std::size_t lane = 0; lane < active_outputs; ++lane) {
                            const std::size_t j = first_output + lane;
                            sums[lane] += input_value * weights_[weight_row + j];
                        }
                    }

                    for (std::size_t lane = 0; lane < active_outputs; ++lane) {
                        output[i * out_features_ + first_output + lane] = sums[lane];
                    }
                }
            }
        }

        return output;
    }

    Tensor<T>& weights() {
        return weights_;
    }

    const Tensor<T>& weights() const {
        return weights_;
    }

    std::vector<T>& bias() {
        return bias_;
    }

    const std::vector<T>& bias() const {
        return bias_;
    }

    std::size_t in_features() const {
        return in_features_;
    }

    std::size_t out_features() const {
        return out_features_;
    }

    Tensor<T> backward(
        const Tensor<T>& input,
        const Tensor<T>& d_output,
        Tensor<T>& d_weights,
        std::vector<T>& d_bias,
        bool accumulate = true
    ) const {

        if (input.rank() != 2 || d_output.rank() != 2) {
            throw std::invalid_argument(
                "Linear backward expects 2D input and d_output tensors"
            );
        }

        const std::size_t seq_len = input.dimension(0);
        if (input.dimension(1) != in_features_ ||
            d_output.dimension(0) != seq_len ||
            d_output.dimension(1) != out_features_) {
            throw std::invalid_argument(
                "Linear backward dimension mismatch"
            );
        }

        ScopedProfileTimer profile_timer(ProfileSection::LinearBackward);
        if (d_weights.shape() != weights_.shape()) {
            d_weights = Tensor<T>(weights_.shape(), T(0));
        } else if (!accumulate) {
            d_weights.fill(T(0));
        }

        if (d_bias.size() != out_features_) {
            d_bias.assign(out_features_, T(0));
        } else if (!accumulate) {
            std::fill(d_bias.begin(), d_bias.end(), T(0));
        }

        // d_bias[j] += sum_i d_output[i, j]
        for (std::size_t i = 0; i < seq_len; ++i) {
            for (std::size_t j = 0; j < out_features_; ++j) {
                d_bias[j] += d_output[i * out_features_ + j];
            }
        }

        // d_weights[k, j] += sum_i input[i, k] * d_output[i, j]
        if constexpr (UseQuire) {
#if defined(_OPENMP)
            #pragma omp parallel for collapse(2) schedule(static)
#endif
            for (std::size_t k = 0; k < in_features_; ++k) {
                for (std::size_t j = 0; j < out_features_; ++j) {
                    d_weights[k * out_features_ + j] +=
                        sum_of_products<T, true>(
                            input.data().data() + k, in_features_,
                            d_output.data().data() + j, out_features_,
                            seq_len
                        );
                }
            }
        } else {
            constexpr std::size_t out_tile_size = 8;
            const std::size_t out_tiles =
                (out_features_ + out_tile_size - 1) / out_tile_size;
#if defined(_OPENMP)
            #pragma omp parallel for collapse(2) schedule(static)
#endif
            for (std::size_t k = 0; k < in_features_; ++k) {
                for (std::size_t tile = 0; tile < out_tiles; ++tile) {
                    const std::size_t first_j = tile * out_tile_size;
                    const std::size_t active_j =
                        std::min(out_tile_size, out_features_ - first_j);
                    std::array<T, out_tile_size> sums;
                    sums.fill(T(0));

                    for (std::size_t i = 0; i < seq_len; ++i) {
                        const T in_val = input[i * in_features_ + k];
                        const std::size_t d_out_row = i * out_features_ + first_j;
                        for (std::size_t lane = 0; lane < active_j; ++lane) {
                            sums[lane] += in_val * d_output[d_out_row + lane];
                        }
                    }

                    const std::size_t w_row = k * out_features_ + first_j;
                    for (std::size_t lane = 0; lane < active_j; ++lane) {
                        d_weights[w_row + lane] += sums[lane];
                    }
                }
            }
        }

        // d_input[i, k] = sum_j d_output[i, j] * weights_[k, j]
        Tensor<T> d_input({seq_len, in_features_}, T(0));
        if constexpr (UseQuire) {
#if defined(_OPENMP)
            #pragma omp parallel for collapse(2) schedule(static)
#endif
            for (std::size_t i = 0; i < seq_len; ++i) {
                for (std::size_t k = 0; k < in_features_; ++k) {
                    d_input[i * in_features_ + k] =
                        sum_of_products<T, true>(
                            d_output.data().data() + i * out_features_, 1,
                            weights_.data().data() + k * out_features_, 1,
                            out_features_
                        );
                }
            }
        } else {
            constexpr std::size_t in_tile_size = 8;
            const std::size_t in_tiles =
                (in_features_ + in_tile_size - 1) / in_tile_size;
#if defined(_OPENMP)
            #pragma omp parallel for collapse(2) schedule(static)
#endif
            for (std::size_t i = 0; i < seq_len; ++i) {
                for (std::size_t tile = 0; tile < in_tiles; ++tile) {
                    const std::size_t first_k = tile * in_tile_size;
                    const std::size_t active_k =
                        std::min(in_tile_size, in_features_ - first_k);
                    std::array<T, in_tile_size> sums;
                    sums.fill(T(0));

                    const std::size_t d_out_row = i * out_features_;
                    for (std::size_t j = 0; j < out_features_; ++j) {
                        const T dout = d_output[d_out_row + j];
                        for (std::size_t lane = 0; lane < active_k; ++lane) {
                            sums[lane] +=
                                dout * weights_[(first_k + lane) * out_features_ + j];
                        }
                    }

                    const std::size_t d_in_row = i * in_features_ + first_k;
                    for (std::size_t lane = 0; lane < active_k; ++lane) {
                        d_input[d_in_row + lane] = sums[lane];
                    }
                }
            }
        }

        return d_input;
    }
};

template <typename T>
struct LinearGrads {
    Tensor<T> d_weights;
    std::vector<T> d_bias;

    LinearGrads() = default;
    LinearGrads(std::size_t in_features, std::size_t out_features)
        : d_weights({in_features, out_features}, T(0)),
          d_bias(out_features, T(0)) {}

    void zero_grad() {
        if (d_weights.size() > 0) {
            d_weights.fill(T(0));
        }
        std::fill(d_bias.begin(), d_bias.end(), T(0));
    }
};
