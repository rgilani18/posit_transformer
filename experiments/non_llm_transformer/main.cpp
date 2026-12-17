#include "adam.h"
#include "ett_dataset.h"
#include "forecast_model.h"
#include "numeric_types.h"
#include "profile_timing.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <omp.h>
#include <sw/universal/number/bposit/bposit.hpp>

namespace {

using BPosit16 = sw::universal::bposit16;
using Clock = std::chrono::steady_clock;

struct RunConfig {
    std::string data_path = "experiments/non_llm_transformer/data/ETTh1.csv";
    std::string output_dir = "experiments/non_llm_transformer/results";
    std::string format = "all";
    std::size_t epochs = 1;
    std::size_t max_train_windows = 64;
    std::size_t max_eval_windows = 32;
    std::size_t batch_size = 4;
    std::size_t context_length = 96;
    std::size_t horizon = 24;
    int parallel_threads = 4;
};

struct Metrics {
    double mae = 0.0;
    double rmse = 0.0;
    std::size_t values = 0;
};

template <typename T>
struct Evaluation {
    Metrics metrics;
    std::vector<T> normalized_predictions;
    std::vector<double> raw_predictions;
    std::vector<double> actual_values;
};

template <typename T>
struct RunResult {
    std::string format;
    int threads = 1;
    double train_seconds = 0.0;
    double final_train_mse = 0.0;
    Metrics validation;
    Metrics test;
    std::vector<T> test_predictions;
    std::vector<double> test_predictions_raw;
    std::vector<double> test_actuals;
    std::vector<std::pair<std::size_t, double>> epoch_records;
};

std::string make_run_id() {
    const auto now = std::chrono::system_clock::now();
    const auto milliseconds =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            now.time_since_epoch()
        ) % 1000;
    const std::time_t time_value = std::chrono::system_clock::to_time_t(now);
    const std::tm* local_time = std::localtime(&time_value);
    if (local_time == nullptr) {
        throw std::runtime_error("Could not create the run timestamp.");
    }

    std::ostringstream result;
    result << std::put_time(local_time, "%Y%m%d_%H%M%S")
           << "_" << std::setw(3) << std::setfill('0') << milliseconds.count();
    return result.str();
}

std::size_t parse_size(const std::string& value, const std::string& option) {
    if (value.empty() || value.front() == '-') {
        throw std::invalid_argument("Invalid value for " + option + ": " + value);
    }
    std::size_t parsed_chars = 0;
    const unsigned long long parsed = std::stoull(value, &parsed_chars);
    if (parsed_chars != value.size()) {
        throw std::invalid_argument("Invalid value for " + option + ": " + value);
    }
    return static_cast<std::size_t>(parsed);
}

RunConfig parse_args(int argc, char* argv[]) {
    RunConfig config;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help") {
            std::cout
                << "Options: --data CSV --output-dir DIR --format all|fp16|posit16|bposit16\n"
                << "         --epochs N --max-train-windows N --max-eval-windows N\n"
                << "         --batch-size N --context N --horizon N --threads N\n"
                << "Set a window cap to 0 to use every window in that split.\n";
            std::exit(0);
        }
        if (i + 1 >= argc) {
            throw std::invalid_argument("Missing value after " + arg);
        }

        const std::string value = argv[++i];
        if (arg == "--data") {
            config.data_path = value;
        } else if (arg == "--output-dir") {
            config.output_dir = value;
        } else if (arg == "--format") {
            config.format = value;
        } else if (arg == "--epochs") {
            config.epochs = parse_size(value, arg);
        } else if (arg == "--max-train-windows") {
            config.max_train_windows = parse_size(value, arg);
        } else if (arg == "--max-eval-windows") {
            config.max_eval_windows = parse_size(value, arg);
        } else if (arg == "--batch-size") {
            config.batch_size = parse_size(value, arg);
        } else if (arg == "--context") {
            config.context_length = parse_size(value, arg);
        } else if (arg == "--horizon") {
            config.horizon = parse_size(value, arg);
        } else if (arg == "--threads") {
            config.parallel_threads = static_cast<int>(parse_size(value, arg));
        } else {
            throw std::invalid_argument("Unknown option: " + arg);
        }
    }

    if (config.epochs == 0 || config.batch_size == 0 ||
        config.context_length == 0 || config.horizon == 0 ||
        config.parallel_threads < 2) {
        throw std::invalid_argument(
            "Epochs, batch, context, horizon must be positive and --threads "
            "must be at least 2."
        );
    }
    if (config.format != "all" && config.format != "fp16" &&
        config.format != "posit16" && config.format != "bposit16") {
        throw std::invalid_argument("Unsupported format: " + config.format);
    }
    return config;
}

Metrics evaluate_persistence(
    const ETTDataset& dataset,
    const std::vector<std::size_t>& starts,
    std::size_t max_windows,
    std::size_t context_length,
    std::size_t horizon
) {
    const std::size_t count = max_windows == 0
        ? starts.size()
        : std::min(max_windows, starts.size());
    Metrics metrics;
    double absolute_error_sum = 0.0;
    double squared_error_sum = 0.0;

    for (std::size_t index = 0; index < count; ++index) {
        const double prediction =
            dataset.target_value(starts[index] + context_length - 1);
        const auto example = dataset.make_example<double>(
            starts[index], context_length, horizon
        );
        for (double actual : example.target_raw) {
            const double error = prediction - actual;
            absolute_error_sum += std::abs(error);
            squared_error_sum += error * error;
            ++metrics.values;
        }
    }
    if (metrics.values != 0) {
        const double denominator = static_cast<double>(metrics.values);
        metrics.mae = absolute_error_sum / denominator;
        metrics.rmse = std::sqrt(squared_error_sum / denominator);
    }
    return metrics;
}

template <typename T>
Evaluation<T> evaluate(
    const ETTDataset& dataset,
    const ForecastModel<T>& model,
    const std::vector<std::size_t>& all_starts,
    std::size_t max_windows,
    std::size_t context_length,
    std::size_t horizon
) {
    const std::size_t count = max_windows == 0
        ? all_starts.size()
        : std::min(max_windows, all_starts.size());

    Evaluation<T> result;
    double absolute_error_sum = 0.0;
    double squared_error_sum = 0.0;
    for (std::size_t index = 0; index < count; ++index) {
        const auto example = dataset.make_example<T>(
            all_starts[index], context_length, horizon
        );
        ForecastCache<T> cache;
        const Tensor<T> prediction = model.forward(example.features, cache);
        for (std::size_t step = 0; step < horizon; ++step) {
            const T normalized_prediction = prediction[step];
            if (!numeric_utils::is_finite(normalized_prediction)) {
                throw std::runtime_error(
                    "Non-finite prediction during evaluation."
                );
            }

            const double prediction_raw =
                numeric_utils::to_double_for_logging(normalized_prediction) *
                    dataset.target_stddev() +
                dataset.target_mean();
            const double error = prediction_raw - example.target_raw[step];
            absolute_error_sum += std::abs(error);
            squared_error_sum += error * error;
            result.normalized_predictions.push_back(normalized_prediction);
            result.raw_predictions.push_back(prediction_raw);
            result.actual_values.push_back(example.target_raw[step]);
            ++result.metrics.values;
        }
    }

    if (result.metrics.values != 0) {
        const double denominator =
            static_cast<double>(result.metrics.values);
        result.metrics.mae = absolute_error_sum / denominator;
        result.metrics.rmse = std::sqrt(squared_error_sum / denominator);
    }
    return result;
}

template <typename T>
RunResult<T> run_format(
    const std::string& format_name,
    const ETTDataset& dataset,
    const RunConfig& config,
    int threads
) {
    omp_set_num_threads(threads);
    ForecastModel<T> model(config.context_length, config.horizon, 42);
    ForecastGrads<T> grads(config.horizon);
    ForecastAdam<T> optimizer(model.parameter_views(grads));

    std::vector<std::size_t> train_starts =
        dataset.train_windows(config.context_length, config.horizon);
    const std::vector<std::size_t> valid_starts =
        dataset.valid_windows(config.context_length, config.horizon);
    const std::vector<std::size_t> test_starts =
        dataset.test_windows(config.context_length, config.horizon);

    RunResult<T> result;
    result.format = format_name;
    result.threads = threads;
    const std::size_t selected_train_count = config.max_train_windows == 0
        ? train_starts.size()
        : std::min(config.max_train_windows, train_starts.size());

    std::cout << "\n" << format_name << " | " << threads << " CPU threads"
              << " | train windows=" << selected_train_count
              << " | context=" << config.context_length
              << " | forecast horizon=" << config.horizon << "\n";

    for (std::size_t epoch = 1; epoch <= config.epochs; ++epoch) {
        std::mt19937 shuffle_rng(
            static_cast<unsigned int>(42 + epoch)
        );
        std::shuffle(train_starts.begin(), train_starts.end(), shuffle_rng);
        if (config.max_train_windows != 0 &&
            train_starts.size() > config.max_train_windows) {
            train_starts.resize(config.max_train_windows);
        }

        if (profile_timing_enabled()) {
            reset_profile_timings();
        }
        const auto epoch_start = Clock::now();
        double train_loss_sum = 0.0;
        std::size_t batches = 0;

        for (std::size_t batch_begin = 0;
             batch_begin < train_starts.size();
             batch_begin += config.batch_size) {
            const std::size_t batch_end =
                std::min(batch_begin + config.batch_size, train_starts.size());
            const std::size_t actual_batch_size = batch_end - batch_begin;
            grads.zero_grad();
            double batch_loss_sum = 0.0;

            for (std::size_t sample = batch_begin;
                 sample < batch_end;
                 ++sample) {
                const auto example = dataset.make_example<T>(
                    train_starts[sample],
                    config.context_length,
                    config.horizon
                );
                ForecastCache<T> cache;
                const Tensor<T> prediction =
                    model.forward(example.features, cache);
                Tensor<T> prediction_gradient({1, config.horizon});
                T loss = T(0);

                for (std::size_t step = 0; step < config.horizon; ++step) {
                    const T error =
                        prediction[step] - example.target_normalized[step];
                    loss += error * error;
                    prediction_gradient[step] =
                        (error * T(2)) / T(config.horizon);
                }
                loss /= T(config.horizon);
                if (!numeric_utils::is_finite(loss)) {
                    throw std::runtime_error(
                        "Non-finite training loss in " + format_name + "."
                    );
                }
                batch_loss_sum +=
                    numeric_utils::to_double_for_logging(loss);
                model.backward(cache, prediction_gradient, grads);
            }

            optimizer.average_gradients(actual_batch_size);
            optimizer.step();
            train_loss_sum +=
                batch_loss_sum / static_cast<double>(actual_batch_size);
            ++batches;
        }

        const double epoch_seconds =
            std::chrono::duration<double>(Clock::now() - epoch_start).count();
        result.train_seconds += epoch_seconds;
        result.final_train_mse = train_loss_sum / static_cast<double>(batches);
        result.epoch_records.push_back(
            {epoch, result.final_train_mse}
        );

        std::cout << "  epoch " << epoch
                  << ": normalized train MSE=" << std::scientific
                  << std::setprecision(6) << result.final_train_mse
                  << ", train time=" << std::fixed << std::setprecision(3)
                  << epoch_seconds << " s\n";
        if (profile_timing_enabled()) {
            print_profile_report(std::cout, epoch_seconds);
        }
    }

    const Evaluation<T> validation = evaluate(
        dataset, model, valid_starts, config.max_eval_windows,
        config.context_length, config.horizon
    );
    const Evaluation<T> test = evaluate(
        dataset, model, test_starts, config.max_eval_windows,
        config.context_length, config.horizon
    );
    result.validation = validation.metrics;
    result.test = test.metrics;
    result.test_predictions = test.normalized_predictions;
    result.test_predictions_raw = test.raw_predictions;
    result.test_actuals = test.actual_values;

    std::cout << "  validation MAE=" << std::fixed << std::setprecision(4)
              << result.validation.mae
              << ", RMSE=" << result.validation.rmse
              << " | test MAE=" << result.test.mae
              << ", RMSE=" << result.test.rmse << "\n";
    return result;
}

template <typename T>
bool same_predictions(
    const std::vector<T>& lhs,
    const std::vector<T>& rhs
) {
    if (lhs.size() != rhs.size()) {
        return false;
    }
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        if (lhs[i] != rhs[i]) {
            return false;
        }
    }
    return true;
}

template <typename T>
void write_run_files(
    const std::filesystem::path& run_dir,
    const RunResult<T>& result
) {
    std::filesystem::create_directories(run_dir);
    std::ofstream epoch_file(run_dir / "epochs.csv");
    if (!epoch_file.is_open()) {
        throw std::runtime_error(
            "Could not write " + (run_dir / "epochs.csv").string()
        );
    }
    epoch_file << "epoch,normalized_train_mse\n";
    epoch_file << std::scientific << std::setprecision(10);
    for (const auto& record : result.epoch_records) {
        epoch_file << record.first << "," << record.second << "\n";
    }

    std::ofstream prediction_file(run_dir / "test_predictions.csv");
    if (!prediction_file.is_open()) {
        throw std::runtime_error(
            "Could not write " + (run_dir / "test_predictions.csv").string()
        );
    }
    prediction_file << "index,predicted_ot,actual_ot\n";
    prediction_file << std::fixed << std::setprecision(8);
    for (std::size_t i = 0; i < result.test_predictions.size(); ++i) {
        prediction_file << i << ","
                        << result.test_predictions_raw[i] << ","
                        << result.test_actuals[i] << "\n";
    }
}

template <typename T>
void run_and_record_format(
    const std::string& format_name,
    const std::string& format_directory,
    const ETTDataset& dataset,
    const RunConfig& config,
    const std::string& run_id,
    const Metrics& validation_baseline,
    const Metrics& test_baseline,
    std::ofstream& comparison
) {
    const RunResult<T> serial =
        run_format<T>(format_name, dataset, config, 1);
    const RunResult<T> parallel =
        run_format<T>(format_name, dataset, config, config.parallel_threads);
    const bool predictions_match =
        same_predictions(serial.test_predictions, parallel.test_predictions);

    const std::filesystem::path run_root =
        std::filesystem::path(config.output_dir) / run_id / format_directory;
    write_run_files(run_root / "threads_1", serial);
    write_run_files(
        run_root / ("threads_" + std::to_string(config.parallel_threads)),
        parallel
    );

    comparison << format_name << ",1," << serial.train_seconds << ","
               << serial.validation.mae << "," << serial.validation.rmse << ","
               << serial.test.mae << "," << serial.test.rmse << ","
               << validation_baseline.mae << "," << validation_baseline.rmse
               << "," << test_baseline.mae << "," << test_baseline.rmse << ","
               << (predictions_match ? "MATCH" : "MISMATCH") << "\n";
    comparison << format_name << "," << config.parallel_threads << ","
               << parallel.train_seconds << ","
               << parallel.validation.mae << "," << parallel.validation.rmse
               << "," << parallel.test.mae << "," << parallel.test.rmse
               << "," << validation_baseline.mae << ","
               << validation_baseline.rmse << "," << test_baseline.mae << ","
               << test_baseline.rmse
               << "," << (predictions_match ? "MATCH" : "MISMATCH") << "\n";

    const double speedup = parallel.train_seconds > 0.0
        ? serial.train_seconds / parallel.train_seconds
        : 0.0;
    std::cout << "  serial/parallel test predictions: "
              << (predictions_match ? "MATCH" : "MISMATCH")
              << " | training speedup: " << std::fixed
              << std::setprecision(3) << speedup << "x\n";
    if (!predictions_match) {
        throw std::runtime_error(
            "Serial and parallel test predictions differ for " + format_name
        );
    }
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        omp_set_dynamic(0);
        const RunConfig config = parse_args(argc, argv);
        const ETTDataset dataset = ETTDataset::load_csv(config.data_path);
        const std::string run_id = make_run_id();
        const std::vector<std::size_t> validation_starts =
            dataset.valid_windows(config.context_length, config.horizon);
        const std::vector<std::size_t> test_starts =
            dataset.test_windows(config.context_length, config.horizon);
        const Metrics validation_baseline = evaluate_persistence(
            dataset, validation_starts, config.max_eval_windows,
            config.context_length, config.horizon
        );
        const Metrics test_baseline = evaluate_persistence(
            dataset, test_starts, config.max_eval_windows,
            config.context_length, config.horizon
        );
        const std::filesystem::path run_root =
            std::filesystem::path(config.output_dir) / run_id;
        std::filesystem::create_directories(run_root);

        std::ofstream comparison(run_root / "comparison.csv");
        if (!comparison.is_open()) {
            throw std::runtime_error(
                "Could not write " + (run_root / "comparison.csv").string()
            );
        }
        comparison << "format,threads,train_seconds,valid_mae,valid_rmse,"
                   << "test_mae,test_rmse,valid_persistence_mae,"
                   << "valid_persistence_rmse,test_persistence_mae,"
                   << "test_persistence_rmse,thread_prediction_check\n";
        comparison << std::scientific << std::setprecision(10);

        std::cout << "ETTh1 hourly forecasting experiment\n"
                  << "  rows=" << dataset.row_count()
                  << ", chronological split ends: train="
                  << dataset.train_end() << ", validation="
                  << dataset.valid_end() << "\n"
                  << "  features=7, target=OT, context="
                  << config.context_length << ", horizon="
                  << config.horizon << "\n"
                  << "  model: one causal Pre-LayerNorm block, d_model="
                  << forecast_d_model << ", heads=" << forecast_heads
                  << ", d_ff=" << forecast_d_ff << "\n"
                  << "  seed=42, batch size=" << config.batch_size
                  << ", epochs=" << config.epochs
                  << ", comparison threads=1 and "
                  << config.parallel_threads << "\n"
                  << "  output=" << run_root.string() << "\n";
        std::cout << "  persistence baseline: validation MAE="
                  << validation_baseline.mae
                  << ", RMSE=" << validation_baseline.rmse
                  << " | test MAE=" << test_baseline.mae
                  << ", RMSE=" << test_baseline.rmse << "\n";

        if (config.format == "all" || config.format == "fp16") {
            run_and_record_format<FP16_Type>(
                "FP16 (Universal half)", "fp16", dataset, config, run_id,
                validation_baseline, test_baseline,
                comparison
            );
        }
        if (config.format == "all" || config.format == "posit16") {
            run_and_record_format<Posit16_Type>(
                "Posit16 (posit<16,1>)", "posit16", dataset, config, run_id,
                validation_baseline, test_baseline,
                comparison
            );
        }
        if (config.format == "all" || config.format == "bposit16") {
            run_and_record_format<BPosit16>(
                "BPosit16 (bposit<16,6,5>)", "bposit16", dataset, config,
                run_id, validation_baseline, test_baseline, comparison
            );
        }
        comparison.close();
        std::cout << "\nResults saved under " << run_root.string() << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Experiment failed: " << error.what() << "\n";
        return 1;
    }
}
