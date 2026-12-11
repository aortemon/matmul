#include "matmul.hpp"

#include <gtest/gtest.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <random>
#include <vector>

#ifdef MATMUL_USE_CUDA
#include <cuda_runtime.h>
#endif

namespace {

bool is_cuda_impl(const std::string& name) {
    return name.rfind("cuda_", 0) == 0;
}

// Лёгкий smoke-тест для CI: проверяем, что каждая реализация вообще
// запускается и показывает положительные time_ms / GFLOPS.
// Это не отчётный замер (там 3 warmup + 10 итераций и медиана).
TEST(MatmulPerformanceSmoke, AllImplsN256) {
    constexpr int N = 256;
    const std::size_t count = static_cast<std::size_t>(N) * N;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.01f);
    std::vector<float> A(count);
    std::vector<float> B(count);
    std::vector<float> C(count, 0.0f);
    for (auto& x : A) {
        x = dist(rng);
    }
    for (auto& x : B) {
        x = dist(rng);
    }

    const auto impls = get_matmul_impls();
    for (const auto& impl : impls) {
#ifdef MATMUL_USE_CUDA
        const bool cuda = is_cuda_impl(impl.name);
#else
        const bool cuda = false;
#endif

        if (cuda) {
#ifdef MATMUL_USE_CUDA
            impl.fn(A.data(), B.data(), C.data(), N, N, N);  // warmup
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
#endif
        } else {
            impl.fn(A.data(), B.data(), C.data(), N, N, N);  // warmup
        }

        double best = 0.0;
        for (int it = 0; it < 3; ++it) {
            using Clock = std::chrono::high_resolution_clock;
            const auto t0 = Clock::now();
            impl.fn(A.data(), B.data(), C.data(), N, N, N);
            if (cuda) {
#ifdef MATMUL_USE_CUDA
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
#endif
            }
            const auto t1 = Clock::now();
            const double ms =
                std::chrono::duration<double, std::milli>(t1 - t0).count();
            best = (it == 0) ? ms : std::min(best, ms);
        }

        const double gflops =
            (2.0 * N * N * N) / (best * 1e-3) / 1e9;
        EXPECT_GT(best, 0.0) << impl.name;
        EXPECT_GT(gflops, 0.0) << impl.name;
    }
}

}  // namespace

int main(int argc, char** argv) {
    omp_set_num_threads(1);

#ifdef MATMUL_USE_CUDA
    register_cuda_impls();
#endif

    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
