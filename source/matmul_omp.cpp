#include "matmul.hpp"

#include <cstddef>
#include <omp.h>

void matmul_omp(const float* A, const float* B, float* C,
                int M, int K, int N) {
    const long long work =
        static_cast<long long>(M) * static_cast<long long>(K) *
        static_cast<long long>(N);
    constexpr long long kParallelThreshold = 1000000;

#pragma omp parallel for schedule(static) if (work >= kParallelThreshold)
    for (int i = 0; i < M; ++i) {
        float* crow = C + static_cast<std::size_t>(i) * N;
        for (int j = 0; j < N; ++j) {
            crow[j] = 0.0f;
        }
        for (int k = 0; k < K; ++k) {
            const float a = A[static_cast<std::size_t>(i) * K + k];
            const float* brow = B + static_cast<std::size_t>(k) * N;
            for (int j = 0; j < N; ++j) {
                crow[j] += a * brow[j];
            }
        }
    }
}
