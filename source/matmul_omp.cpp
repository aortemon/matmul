#include "matmul.hpp"

#include <cstddef>
#include <omp.h>

// ---------------------------------------------------------------------------
// omp: OpenMP parallel for по i, внутри — тот же i-k-j, что и в naive.
//
// Число потоков не задаётся в коде: используется значение OMP_NUM_THREADS
// (или значение по умолчанию, если переменная не установлена).
// Векторизация здесь не форсируется — это "честная" OpenMP-версия.
// ---------------------------------------------------------------------------
void matmul_omp(const float* A, const float* B, float* C,
                int M, int K, int N) {
    // Для очень маленьких матриц накладные расходы на пробуждение потоков
    // больше полезной работы; в этом случае OpenMP выполняет регион
    // последовательно. Начиная с ~1e6 операций умножения-сложения
    // параллельная версия выигрывает.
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
