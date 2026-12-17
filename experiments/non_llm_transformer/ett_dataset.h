#pragma once

#include "tensor.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

class ETTDataset {
public:
    static constexpr std::size_t feature_count = 7;
    static constexpr std::size_t target_index = 6;

    template <typename T>
    struct Example {
        Tensor<T> features;
        std::vector<T> target_normalized;
        std::vector<double> target_raw;
    };

private:
    std::vector<std::array<double, feature_count>> rows_;
    std::array<double, feature_count> mean_{};
    std::array<double, feature_count> stddev_{};
    std::size_t train_end_ = 0;
    std::size_t valid_end_ = 0;

    explicit ETTDataset(
        std::vector<std::array<double, feature_count>> rows
    )
        : rows_(std::move(rows)) {
        if (rows_.size() < 512) {
            throw std::runtime_error(
                "ETTh1 dataset is too small; expected at least 512 rows."
            );
        }

        train_end_ = rows_.size() * 70 / 100;
        valid_end_ = rows_.size() * 85 / 100;
        for (std::size_t feature = 0; feature < feature_count; ++feature) {
            for (std::size_t row = 0; row < train_end_; ++row) {
                mean_[feature] += rows_[row][feature];
            }
            mean_[feature] /= static_cast<double>(train_end_);

            double squared_deviation = 0.0;
            for (std::size_t row = 0; row < train_end_; ++row) {
                const double difference = rows_[row][feature] - mean_[feature];
                squared_deviation += difference * difference;
            }
            stddev_[feature] =
                std::sqrt(squared_deviation / static_cast<double>(train_end_));
            if (stddev_[feature] < 1e-12) {
                stddev_[feature] = 1.0;
            }
        }
    }

public:
    static ETTDataset load_csv(const std::string& path) {
        std::ifstream input(path);
        if (!input.is_open()) {
            throw std::runtime_error(
                "Could not open ETTh1 CSV: " + path +
                ". Download ETTh1.csv as described in the experiment README."
            );
        }

        std::string line;
        if (!std::getline(input, line)) {
            throw std::runtime_error("ETTh1 CSV is empty: " + path);
        }

        std::vector<std::array<double, feature_count>> rows;
        std::size_t line_number = 1;
        while (std::getline(input, line)) {
            ++line_number;
            if (line.empty()) {
                continue;
            }

            std::stringstream row_stream(line);
            std::string field;
            if (!std::getline(row_stream, field, ',')) {
                throw std::runtime_error(
                    "Malformed date field at ETTh1 line " +
                    std::to_string(line_number)
                );
            }

            std::array<double, feature_count> values{};
            for (std::size_t feature = 0; feature < feature_count; ++feature) {
                if (!std::getline(row_stream, field, ',')) {
                    throw std::runtime_error(
                        "Expected 7 numeric ETTh1 features at line " +
                        std::to_string(line_number)
                    );
                }
                try {
                    values[feature] = std::stod(field);
                } catch (const std::exception&) {
                    throw std::runtime_error(
                        "Invalid numeric value at ETTh1 line " +
                        std::to_string(line_number)
                    );
                }
                if (!std::isfinite(values[feature])) {
                    throw std::runtime_error(
                        "Non-finite numeric value at ETTh1 line " +
                        std::to_string(line_number)
                    );
                }
            }
            rows.push_back(values);
        }

        return ETTDataset(std::move(rows));
    }

    std::vector<std::size_t> window_starts(
        std::size_t target_begin,
        std::size_t target_end,
        std::size_t context_length,
        std::size_t horizon
    ) const {
        if (target_begin < context_length || target_end > rows_.size() ||
            target_begin >= target_end) {
            throw std::invalid_argument("Invalid ETTh1 window split.");
        }

        std::vector<std::size_t> starts;
        for (std::size_t target = target_begin;
             target + horizon <= target_end;
             ++target) {
            starts.push_back(target - context_length);
        }
        return starts;
    }

    std::vector<std::size_t> train_windows(
        std::size_t context_length,
        std::size_t horizon
    ) const {
        return window_starts(context_length, train_end_, context_length, horizon);
    }

    std::vector<std::size_t> valid_windows(
        std::size_t context_length,
        std::size_t horizon
    ) const {
        return window_starts(train_end_, valid_end_, context_length, horizon);
    }

    std::vector<std::size_t> test_windows(
        std::size_t context_length,
        std::size_t horizon
    ) const {
        return window_starts(valid_end_, rows_.size(), context_length, horizon);
    }

    template <typename T>
    Example<T> make_example(
        std::size_t start,
        std::size_t context_length,
        std::size_t horizon
    ) const {
        if (start + context_length + horizon > rows_.size()) {
            throw std::out_of_range("ETTh1 window extends beyond the dataset.");
        }

        Example<T> example{
            Tensor<T>({context_length, feature_count}),
            std::vector<T>(horizon, T(0)),
            std::vector<double>(horizon, 0.0)
        };

        for (std::size_t time = 0; time < context_length; ++time) {
            for (std::size_t feature = 0; feature < feature_count; ++feature) {
                const double normalized =
                    (rows_[start + time][feature] - mean_[feature]) /
                    stddev_[feature];
                example.features[time * feature_count + feature] = T(normalized);
            }
        }

        for (std::size_t step = 0; step < horizon; ++step) {
            const double raw =
                rows_[start + context_length + step][target_index];
            example.target_raw[step] = raw;
            example.target_normalized[step] =
                T((raw - mean_[target_index]) / stddev_[target_index]);
        }
        return example;
    }

    double target_mean() const {
        return mean_[target_index];
    }

    double target_stddev() const {
        return stddev_[target_index];
    }

    double target_value(std::size_t row) const {
        if (row >= rows_.size()) {
            throw std::out_of_range("ETTh1 target row is out of range.");
        }
        return rows_[row][target_index];
    }

    std::size_t row_count() const {
        return rows_.size();
    }

    std::size_t train_end() const {
        return train_end_;
    }

    std::size_t valid_end() const {
        return valid_end_;
    }
};
