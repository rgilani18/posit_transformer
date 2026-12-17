#pragma once

#include "forecast_model.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

template <typename T>
class ForecastAdam {
private:
    struct Slot {
        ParameterView<T> view;
        std::vector<T> first_moment;
        std::vector<T> second_moment;
    };

    std::vector<Slot> slots_;
    std::size_t step_ = 0;
    const T learning_rate_ = T(1e-3);
    const T beta1_ = T(0.9);
    const T beta2_ = T(0.99);
    const T epsilon_ = T(1e-4);
    T beta1_power_ = T(1);
    T beta2_power_ = T(1);

public:
    explicit ForecastAdam(std::vector<ParameterView<T>> views) {
        slots_.reserve(views.size());
        for (const ParameterView<T>& view : views) {
            if (view.parameter == nullptr || view.gradient == nullptr ||
                view.parameter->size() != view.gradient->size()) {
                throw std::invalid_argument(
                    "Forecast optimizer received incompatible parameter views."
                );
            }
            slots_.push_back({
                view,
                std::vector<T>(view.parameter->size(), T(0)),
                std::vector<T>(view.parameter->size(), T(0))
            });
        }
    }

    void average_gradients(std::size_t batch_size) {
        if (batch_size == 0) {
            throw std::invalid_argument("Cannot average an empty batch.");
        }
        const T divisor(batch_size);
        for (Slot& slot : slots_) {
            for (T& gradient : *slot.view.gradient) {
                gradient /= divisor;
            }
        }
    }

    void step() {
        ++step_;
        beta1_power_ *= beta1_;
        beta2_power_ *= beta2_;
        const T one = T(1);
        const T one_minus_beta1 = one - beta1_;
        const T one_minus_beta2 = one - beta2_;
        const T bias1 = one - beta1_power_;
        const T bias2 = one - beta2_power_;
        using std::sqrt;

        for (Slot& slot : slots_) {
            for (std::size_t i = 0; i < slot.view.parameter->size(); ++i) {
                const T gradient = (*slot.view.gradient)[i];
                if (!numeric_utils::is_finite(gradient)) {
                    throw std::runtime_error(
                        "Non-finite gradient encountered in ForecastAdam."
                    );
                }

                slot.first_moment[i] =
                    beta1_ * slot.first_moment[i] +
                    one_minus_beta1 * gradient;
                slot.second_moment[i] =
                    beta2_ * slot.second_moment[i] +
                    one_minus_beta2 * gradient * gradient;

                const T first_hat = slot.first_moment[i] / bias1;
                const T second_hat = slot.second_moment[i] / bias2;
                const T update =
                    learning_rate_ * first_hat / (sqrt(second_hat) + epsilon_);
                (*slot.view.parameter)[i] -= update;
            }
        }
    }
};
