#include "tensor.h"
#include "numeric_types.h"

#include <chrono>
#include <iostream>
#include <string>
#include <utility>

#include <omp.h>

namespace {

using Clock = std::chrono::steady_clock;

template <typename T>
struct TimedTensor {
    Tensor<T> result;
    double milliseconds;
};

template <typename T, typename Operation>
TimedTensor<T> benchmark(Operation operation, std::size_t repetitions) {
    Tensor<T> result = operation();
    const auto start = Clock::now();
    for (std::size_t i = 0; i < repetitions; ++i) {
        result = operation();
    }
    const auto stop = Clock::now();

    return {
        std::move(result),
        std::chrono::duration<double, std::milli>(stop - start).count()
    };
}

template <typename T>
bool same_values(const Tensor<T>& lhs, const Tensor<T>& rhs) {
    if (lhs.shape() != rhs.shape()) {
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
void print_result(
    const std::string& name,
    const TimedTensor<T>& serial,
    const TimedTensor<T>& parallel,
    bool outputs_match
) {
    std::cout << name << " (" << serial.result.size() << " values)\n"
              << "  1 thread: " << serial.milliseconds << " ms\n"
              << "  4 threads: " << parallel.milliseconds << " ms\n"
              << "  speedup: "
              << serial.milliseconds / parallel.milliseconds << "x\n"
              << "  outputs: " << (outputs_match ? "MATCH" : "MISMATCH") << "\n";
}

template <typename T>
bool benchmark_type(const std::string& type_name) {
    constexpr std::size_t vector_size = 1U << 20;
    constexpr std::size_t vector_repetitions = 6;
    constexpr std::size_t matrix_size = 128;
    constexpr std::size_t matrix_repetitions = 3;

    Tensor<T> left({vector_size});
    Tensor<T> right({vector_size});
    for (std::size_t i = 0; i < vector_size; ++i) {
        left[i] = T(static_cast<int>(i % 101)) / T(10);
        right[i] = T(static_cast<int>(i % 73)) / T(7);
    }

    Tensor<T> matrix_left({matrix_size, matrix_size});
    Tensor<T> matrix_right({matrix_size, matrix_size});
    for (std::size_t i = 0; i < matrix_left.size(); ++i) {
        matrix_left[i] = T(static_cast<int>(i % 13)) / T(13);
        matrix_right[i] = T(static_cast<int>(i % 17)) / T(17);
    }

    omp_set_num_threads(1);
    const TimedTensor<T> serial_add = benchmark<T>(
        [&] { return left + right; },
        vector_repetitions
    );
    const TimedTensor<T> serial_matmul = benchmark<T>(
        [&] { return matmul(matrix_left, matrix_right); },
        matrix_repetitions
    );

    omp_set_num_threads(4);
    const TimedTensor<T> parallel_add = benchmark<T>(
        [&] { return left + right; },
        vector_repetitions
    );
    const TimedTensor<T> parallel_matmul = benchmark<T>(
        [&] { return matmul(matrix_left, matrix_right); },
        matrix_repetitions
    );

    const bool add_matches = same_values(serial_add.result, parallel_add.result);
    const bool matmul_matches = same_values(serial_matmul.result, parallel_matmul.result);

    std::cout << "\n" << type_name << " CPU tensor benchmark:\n";
    print_result("Element-wise addition", serial_add, parallel_add, add_matches);
    print_result("Matrix multiplication", serial_matmul, parallel_matmul, matmul_matches);
    return add_matches && matmul_matches;
}

}

int main() {
    omp_set_dynamic(0);
    const bool double_ok = benchmark_type<double>("double");
    const bool posit16_ok = benchmark_type<Posit16_Type>("Posit16");
    return double_ok && posit16_ok ? 0 : 1;
}
