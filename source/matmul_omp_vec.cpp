#include "matmul.hpp"

#include <algorithm>
#include <cstddef>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define MATMUL_HAVE_AVX2 1
#else
#define MATMUL_HAVE_AVX2 0
#endif

// ---------------------------------------------------------------------------
// omp_vec: OpenMP по блокам i + AVX2/FMA по j.
//
// Используются два микроядра; выбор зависит от того, помещается ли матрица B
// в L3 (у i5-11260H L3 = 12 MiB):
//
// 1) B помещается в кэш (K*N*4 <= 12 MiB): микроядро 4x16.
//    Блок из 4 строк A и 16 столбцов B; для каждого k два вектора B
//    загружаются один раз и переиспользуются четырьмя строками. Внутренний
//    цикл — k, A[i][k] скалярно broadcast'ится в __m256 (8 FMA на k).
//    Это даёт лучшую арифметическую интенсивность, пока B живёт в кэше.
//
// 2) B не помещается в L3: потоковый вариант 4 строки x весь j.
//    Порядок циклов i-block -> k -> j: B читается последовательно, что
//    критично для DRAM. Четыре строки C аккумулируются в памяти (блок C
//    размером 4*N float помещается в L2), B загружается один раз на 4 строки.
//    A[i][k] также скалярно broadcast'ится в __m256.
//
// В обоих случаях j идёт векторами по 8 float, хвост (N % 8) — скалярно.
// ---------------------------------------------------------------------------
void matmul_omp_vec(const float* A, const float* B, float* C,
                    int M, int K, int N) {
    constexpr int kRows = 4;  // строк A на микроядро
    // Для очень маленьких матриц накладные расходы OpenMP больше полезной
    // работы; тогда регион выполняется последовательно.
    const long long work =
        static_cast<long long>(M) * static_cast<long long>(K) *
        static_cast<long long>(N);
    constexpr long long kParallelThreshold = 1000000;
#if MATMUL_HAVE_AVX2
    constexpr int kCols = 16;  // 2 x __m256
    // Порог выбора микроядра: B целиком помещается в L3.
    constexpr std::size_t kL3Bytes = 12u * 1024u * 1024u;
    const std::size_t b_bytes =
        static_cast<std::size_t>(K) * static_cast<std::size_t>(N) * sizeof(float);

    if (b_bytes <= kL3Bytes) {
        // ---------------------------------------------------------------
        // Микроядро 4x16, внутренний цикл k.
        // ---------------------------------------------------------------
#pragma omp parallel for schedule(static) if (work >= kParallelThreshold)
        for (int i0 = 0; i0 < M; i0 += kRows) {
            const int rows = std::min(kRows, M - i0);
            if (rows == kRows) {
                const float* a0 = A + static_cast<std::size_t>(i0 + 0) * K;
                const float* a1 = A + static_cast<std::size_t>(i0 + 1) * K;
                const float* a2 = A + static_cast<std::size_t>(i0 + 2) * K;
                const float* a3 = A + static_cast<std::size_t>(i0 + 3) * K;
                float* c0 = C + static_cast<std::size_t>(i0 + 0) * N;
                float* c1 = C + static_cast<std::size_t>(i0 + 1) * N;
                float* c2 = C + static_cast<std::size_t>(i0 + 2) * N;
                float* c3 = C + static_cast<std::size_t>(i0 + 3) * N;

                int j = 0;
                for (; j + kCols <= N; j += kCols) {
                    __m256 acc00 = _mm256_setzero_ps();
                    __m256 acc01 = _mm256_setzero_ps();
                    __m256 acc10 = _mm256_setzero_ps();
                    __m256 acc11 = _mm256_setzero_ps();
                    __m256 acc20 = _mm256_setzero_ps();
                    __m256 acc21 = _mm256_setzero_ps();
                    __m256 acc30 = _mm256_setzero_ps();
                    __m256 acc31 = _mm256_setzero_ps();

                    for (int k = 0; k < K; ++k) {
                        const float* brow =
                            B + static_cast<std::size_t>(k) * N + j;
                        const __m256 b0 = _mm256_loadu_ps(brow);
                        const __m256 b1 = _mm256_loadu_ps(brow + 8);

                        const __m256 va0 = _mm256_set1_ps(a0[k]);
                        acc00 = _mm256_fmadd_ps(va0, b0, acc00);
                        acc01 = _mm256_fmadd_ps(va0, b1, acc01);

                        const __m256 va1 = _mm256_set1_ps(a1[k]);
                        acc10 = _mm256_fmadd_ps(va1, b0, acc10);
                        acc11 = _mm256_fmadd_ps(va1, b1, acc11);

                        const __m256 va2 = _mm256_set1_ps(a2[k]);
                        acc20 = _mm256_fmadd_ps(va2, b0, acc20);
                        acc21 = _mm256_fmadd_ps(va2, b1, acc21);

                        const __m256 va3 = _mm256_set1_ps(a3[k]);
                        acc30 = _mm256_fmadd_ps(va3, b0, acc30);
                        acc31 = _mm256_fmadd_ps(va3, b1, acc31);
                    }

                    _mm256_storeu_ps(c0 + j, acc00);
                    _mm256_storeu_ps(c0 + j + 8, acc01);
                    _mm256_storeu_ps(c1 + j, acc10);
                    _mm256_storeu_ps(c1 + j + 8, acc11);
                    _mm256_storeu_ps(c2 + j, acc20);
                    _mm256_storeu_ps(c2 + j + 8, acc21);
                    _mm256_storeu_ps(c3 + j, acc30);
                    _mm256_storeu_ps(c3 + j + 8, acc31);
                }

                // Хвост кратности 8: один вектор на строку.
                if (j + 8 <= N) {
                    __m256 acc0 = _mm256_setzero_ps();
                    __m256 acc1 = _mm256_setzero_ps();
                    __m256 acc2 = _mm256_setzero_ps();
                    __m256 acc3 = _mm256_setzero_ps();
                    for (int k = 0; k < K; ++k) {
                        const __m256 b = _mm256_loadu_ps(
                            B + static_cast<std::size_t>(k) * N + j);
                        acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), b, acc0);
                        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k]), b, acc1);
                        acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k]), b, acc2);
                        acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k]), b, acc3);
                    }
                    _mm256_storeu_ps(c0 + j, acc0);
                    _mm256_storeu_ps(c1 + j, acc1);
                    _mm256_storeu_ps(c2 + j, acc2);
                    _mm256_storeu_ps(c3 + j, acc3);
                    j += 8;
                }

                // Остаток (N % 8) — скалярно.
                for (; j < N; ++j) {
                    float s0 = 0.0f;
                    float s1 = 0.0f;
                    float s2 = 0.0f;
                    float s3 = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        const float bv =
                            B[static_cast<std::size_t>(k) * N + j];
                        s0 += a0[k] * bv;
                        s1 += a1[k] * bv;
                        s2 += a2[k] * bv;
                        s3 += a3[k] * bv;
                    }
                    c0[j] = s0;
                    c1[j] = s1;
                    c2[j] = s2;
                    c3[j] = s3;
                }
            } else {
                // Последний неполный блок (M % 4): построчно.
                for (int r = 0; r < rows; ++r) {
                    const float* arow =
                        A + static_cast<std::size_t>(i0 + r) * K;
                    float* crow =
                        C + static_cast<std::size_t>(i0 + r) * N;
                    int j = 0;
                    for (; j + 8 <= N; j += 8) {
                        __m256 acc = _mm256_setzero_ps();
                        for (int k = 0; k < K; ++k) {
                            const __m256 b = _mm256_loadu_ps(
                                B + static_cast<std::size_t>(k) * N + j);
                            acc = _mm256_fmadd_ps(
                                _mm256_set1_ps(arow[k]), b, acc);
                        }
                        _mm256_storeu_ps(crow + j, acc);
                    }
                    for (; j < N; ++j) {
                        float acc = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            acc += arow[k] *
                                   B[static_cast<std::size_t>(k) * N + j];
                        }
                        crow[j] = acc;
                    }
                }
            }
        }
    } else {
        // ---------------------------------------------------------------
        // Потоковый вариант: i-block -> k -> j, B читается последовательно.
        // ---------------------------------------------------------------
        const auto stream_one_row = [&](const float* arow, float* crow) {
            int j = 0;
            for (; j + 8 <= N; j += 8) {
                _mm256_storeu_ps(crow + j, _mm256_setzero_ps());
            }
            for (; j < N; ++j) {
                crow[j] = 0.0f;
            }
            for (int k = 0; k < K; ++k) {
                const __m256 va = _mm256_set1_ps(arow[k]);
                const float* brow = B + static_cast<std::size_t>(k) * N;
                j = 0;
                for (; j + 8 <= N; j += 8) {
                    const __m256 b = _mm256_loadu_ps(brow + j);
                    __m256 x = _mm256_loadu_ps(crow + j);
                    x = _mm256_fmadd_ps(va, b, x);
                    _mm256_storeu_ps(crow + j, x);
                }
                for (; j < N; ++j) {
                    crow[j] += arow[k] * brow[j];
                }
            }
        };

#pragma omp parallel for schedule(static) if (work >= kParallelThreshold)
        for (int i0 = 0; i0 < M; i0 += kRows) {
            const int rows = std::min(kRows, M - i0);
            if (rows != kRows) {
                for (int r = 0; r < rows; ++r) {
                    stream_one_row(A + static_cast<std::size_t>(i0 + r) * K,
                                   C + static_cast<std::size_t>(i0 + r) * N);
                }
                continue;
            }

            const float* a0 = A + static_cast<std::size_t>(i0 + 0) * K;
            const float* a1 = A + static_cast<std::size_t>(i0 + 1) * K;
            const float* a2 = A + static_cast<std::size_t>(i0 + 2) * K;
            const float* a3 = A + static_cast<std::size_t>(i0 + 3) * K;
            float* c0 = C + static_cast<std::size_t>(i0 + 0) * N;
            float* c1 = C + static_cast<std::size_t>(i0 + 1) * N;
            float* c2 = C + static_cast<std::size_t>(i0 + 2) * N;
            float* c3 = C + static_cast<std::size_t>(i0 + 3) * N;

            int j = 0;
            for (; j + 8 <= N; j += 8) {
                const __m256 z = _mm256_setzero_ps();
                _mm256_storeu_ps(c0 + j, z);
                _mm256_storeu_ps(c1 + j, z);
                _mm256_storeu_ps(c2 + j, z);
                _mm256_storeu_ps(c3 + j, z);
            }
            for (; j < N; ++j) {
                c0[j] = 0.0f;
                c1[j] = 0.0f;
                c2[j] = 0.0f;
                c3[j] = 0.0f;
            }

            for (int k = 0; k < K; ++k) {
                const __m256 va0 = _mm256_set1_ps(a0[k]);
                const __m256 va1 = _mm256_set1_ps(a1[k]);
                const __m256 va2 = _mm256_set1_ps(a2[k]);
                const __m256 va3 = _mm256_set1_ps(a3[k]);
                const float* brow = B + static_cast<std::size_t>(k) * N;

                j = 0;
                for (; j + 8 <= N; j += 8) {
                    const __m256 b = _mm256_loadu_ps(brow + j);
                    __m256 x0 = _mm256_loadu_ps(c0 + j);
                    __m256 x1 = _mm256_loadu_ps(c1 + j);
                    __m256 x2 = _mm256_loadu_ps(c2 + j);
                    __m256 x3 = _mm256_loadu_ps(c3 + j);
                    x0 = _mm256_fmadd_ps(va0, b, x0);
                    x1 = _mm256_fmadd_ps(va1, b, x1);
                    x2 = _mm256_fmadd_ps(va2, b, x2);
                    x3 = _mm256_fmadd_ps(va3, b, x3);
                    _mm256_storeu_ps(c0 + j, x0);
                    _mm256_storeu_ps(c1 + j, x1);
                    _mm256_storeu_ps(c2 + j, x2);
                    _mm256_storeu_ps(c3 + j, x3);
                }
                for (; j < N; ++j) {
                    const float bv = brow[j];
                    c0[j] += a0[k] * bv;
                    c1[j] += a1[k] * bv;
                    c2[j] += a2[k] * bv;
                    c3[j] += a3[k] * bv;
                }
            }
        }
    }
#else
    // Скалярный fallback: каждая строка обрабатывается отдельно.
#pragma omp parallel for schedule(static) if (work >= kParallelThreshold)
    for (int i0 = 0; i0 < M; i0 += kRows) {
        const int rows = std::min(kRows, M - i0);
        for (int r = 0; r < rows; ++r) {
            const float* arow = A + static_cast<std::size_t>(i0 + r) * K;
            float* crow = C + static_cast<std::size_t>(i0 + r) * N;
            for (int j = 0; j < N; ++j) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += arow[k] * B[static_cast<std::size_t>(k) * N + j];
                }
                crow[j] = acc;
            }
        }
    }
#endif
}
