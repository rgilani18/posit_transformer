#pragma once

#include "attention.h"
#include "ett_dataset.h"
#include "linear.h"
#include "numeric_types.h"
#include "transformer_block.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

inline constexpr std::size_t forecast_d_model = 32;
inline constexpr std::size_t forecast_heads = 4;
inline constexpr std::size_t forecast_d_ff = 64;

template <typename T>
struct ForecastCache {
    Tensor<T> features;
    Tensor<T> positioned_input;
    TransformerBlockCache<T> block;
    Tensor<T> last_hidden;
};

template <typename T>
struct ForecastGrads {
    LinearGrads<T> input_projection;
    TransformerBlockGrads<T> block;
    LinearGrads<T> forecast_head;

    explicit ForecastGrads(std::size_t horizon)
        : input_projection(ETTDataset::feature_count, forecast_d_model),
          block(forecast_d_model, forecast_d_ff),
          forecast_head(forecast_d_model, horizon) {}

    void zero_grad() {
        input_projection.zero_grad();
        block.zero_grad();
        forecast_head.zero_grad();
    }
};

template <typename T>
struct ParameterView {
    std::vector<T>* parameter;
    std::vector<T>* gradient;
};

template <typename T>
void add_linear_parameter_views(
    Linear<T>& linear,
    LinearGrads<T>& grads,
    std::vector<ParameterView<T>>& views
) {
    views.push_back({&linear.weights().data(), &grads.d_weights.data()});
    views.push_back({&linear.bias(), &grads.d_bias});
}

template <typename T>
class ForecastModel {
private:
    std::size_t context_length_;
    std::size_t horizon_;
    Linear<T> input_projection_;
    TransformerBlock<T> block_;
    Linear<T> forecast_head_;

    T positional_value(std::size_t position, std::size_t dimension) const {
        const double pair_index = static_cast<double>(dimension / 2);
        const double scale = std::pow(
            10000.0,
            (2.0 * pair_index) / static_cast<double>(forecast_d_model)
        );
        const double angle = static_cast<double>(position) / scale;
        return T(dimension % 2 == 0 ? std::sin(angle) : std::cos(angle));
    }

public:
    ForecastModel(
        std::size_t context_length,
        std::size_t horizon,
        unsigned int seed = 42
    )
        : context_length_(context_length),
          horizon_(horizon),
          input_projection_(
              ETTDataset::feature_count, forecast_d_model, seed
          ),
          block_(
              forecast_d_model, forecast_heads, forecast_d_ff,
              seed + 100, 0.02, 1e-5, 0.0
          ),
          forecast_head_(forecast_d_model, horizon, seed + 200, 0.02) {
        if (context_length_ == 0 || horizon_ == 0) {
            throw std::invalid_argument(
                "Forecast context length and horizon must be positive."
            );
        }
    }

    Tensor<T> forward(
        const Tensor<T>& features,
        ForecastCache<T>& cache
    ) const {
        if (features.rank() != 2 ||
            features.dimension(0) != context_length_ ||
            features.dimension(1) != ETTDataset::feature_count) {
            throw std::invalid_argument("Forecast input shape mismatch.");
        }

        cache.features = features;
        cache.positioned_input = input_projection_.forward(features);
        for (std::size_t time = 0; time < context_length_; ++time) {
            for (std::size_t dimension = 0;
                 dimension < forecast_d_model;
                 ++dimension) {
                cache.positioned_input[time * forecast_d_model + dimension] +=
                    positional_value(time, dimension);
            }
        }

        const Tensor<T> hidden =
            block_.forward_with_cache(cache.positioned_input, cache.block, false);
        cache.last_hidden = Tensor<T>({1, forecast_d_model});
        const std::size_t last_row = (context_length_ - 1) * forecast_d_model;
        for (std::size_t dimension = 0;
             dimension < forecast_d_model;
             ++dimension) {
            cache.last_hidden[dimension] = hidden[last_row + dimension];
        }
        Tensor<T> prediction = forecast_head_.forward(cache.last_hidden);
        const T last_observed_target = features[
            (context_length_ - 1) * ETTDataset::feature_count +
            ETTDataset::target_index
        ];
        for (std::size_t step = 0; step < horizon_; ++step) {
            prediction[step] += last_observed_target;
        }
        return prediction;
    }

    void backward(
        const ForecastCache<T>& cache,
        const Tensor<T>& prediction_gradient,
        ForecastGrads<T>& grads
    ) {
        const Tensor<T> d_last = forecast_head_.backward(
            cache.last_hidden,
            prediction_gradient,
            grads.forecast_head.d_weights,
            grads.forecast_head.d_bias,
            true
        );

        Tensor<T> d_hidden({context_length_, forecast_d_model}, T(0));
        const std::size_t last_row = (context_length_ - 1) * forecast_d_model;
        for (std::size_t dimension = 0;
             dimension < forecast_d_model;
             ++dimension) {
            d_hidden[last_row + dimension] = d_last[dimension];
        }

        const Tensor<T> d_positioned =
            block_.backward(cache.block, d_hidden, grads.block, true);
        (void)input_projection_.backward(
            cache.features,
            d_positioned,
            grads.input_projection.d_weights,
            grads.input_projection.d_bias,
            true
        );
    }

    std::vector<ParameterView<T>> parameter_views(ForecastGrads<T>& grads) {
        std::vector<ParameterView<T>> views;
        add_linear_parameter_views(
            input_projection_, grads.input_projection, views
        );

        auto& attention = block_.attention();
        add_linear_parameter_views(attention.q_proj(), grads.block.attn.q, views);
        add_linear_parameter_views(attention.k_proj(), grads.block.attn.k, views);
        add_linear_parameter_views(attention.v_proj(), grads.block.attn.v, views);
        add_linear_parameter_views(attention.out_proj(), grads.block.attn.out, views);

        auto& feed_forward = block_.feed_forward();
        add_linear_parameter_views(feed_forward.fc1(), grads.block.ffn.fc1, views);
        add_linear_parameter_views(feed_forward.fc2(), grads.block.ffn.fc2, views);

        views.push_back({&block_.ln1().gamma(), &grads.block.ln1.d_gamma});
        views.push_back({&block_.ln1().beta(), &grads.block.ln1.d_beta});
        views.push_back({&block_.ln2().gamma(), &grads.block.ln2.d_gamma});
        views.push_back({&block_.ln2().beta(), &grads.block.ln2.d_beta});

        add_linear_parameter_views(
            forecast_head_, grads.forecast_head, views
        );
        return views;
    }
};
