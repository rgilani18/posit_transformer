#include <mpblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    constexpr int n = 32;
    constexpr double tolerance = 1e-4;

    std::vector<REAL> a(n * n);
    std::vector<REAL> b(n * n);
    std::vector<REAL> cpu(n * n, REAL(0.0));
    std::vector<REAL> gpu(n * n, REAL(0.0));

    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < n; ++row) {
            a[row + col * n] = REAL((row - col) * 0.03125);
            b[row + col * n] = REAL((row + 2 * col + 1) * 0.015625);
        }
    }

    const REAL alpha = 1.0;
    const REAL beta = 0.0;
    Rgemm("N", "N", n, n, n, alpha, a.data(), n, b.data(), n, beta, cpu.data(), n);

    // RgemmG uses the CPU path below 32 rows or columns; n=32 exercises OpenCL.
    RgemmG("N", "N", n, n, n, alpha, a.data(), n, b.data(), n, beta, gpu.data(), n);
    std::fill(gpu.begin(), gpu.end(), REAL(0.0));

    const auto start = std::chrono::steady_clock::now();
    RgemmG("N", "N", n, n, n, alpha, a.data(), n, b.data(), n, beta, gpu.data(), n);
    const auto elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start);

    double max_abs_error = 0.0;
    for (std::size_t i = 0; i < cpu.size(); ++i) {
        const double error = std::fabs(cpu[i].toDouble() - gpu[i].toDouble());
        max_abs_error = std::max(max_abs_error, error);
    }

    std::printf("device GEMM: %dx%d Posit32; warm GPU call %.3f ms\n", n, n, elapsed.count());
    std::printf("CPU/GPU max absolute error: %.9g (tolerance %.1e)\n",
                max_abs_error, tolerance);
    return max_abs_error <= tolerance ? 0 : 1;
}
