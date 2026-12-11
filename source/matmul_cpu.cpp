#include "matmul.hpp"

#include <cstddef>
#include <vector>

// ---------------------------------------------------------------------------
// naive: CPU, порядок циклов i-k-j.
//
// Порядок i-k-j выбран специально: во внутреннем цикле мы идём по j и
// читаем B[k][j] и C[i][j] последовательно, что даёт cache-friendly
// доступ к B и C. Накопитель — float (как требует ТЗ).
// ---------------------------------------------------------------------------
void matmul_naive(const float* A, const float* B, float* C,
                  int M, int K, int N) {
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

// Реализации из других translation unit (нужны, чтобы линковщик
// гарантированно вытащил соответствующие объектные файлы из статической
// библиотеки).
void matmul_omp(const float* A, const float* B, float* C,
                int M, int K, int N);
void matmul_omp_vec(const float* A, const float* B, float* C,
                    int M, int K, int N);

namespace {

std::vector<MatmulImpl>& impl_registry() {
    static std::vector<MatmulImpl> impls = {
        {"naive", matmul_naive, true},
        {"omp", matmul_omp, false},
        {"omp_vec", matmul_omp_vec, false},
    };
    return impls;
}

}  // namespace

std::vector<MatmulImpl> get_matmul_impls() {
    return impl_registry();
}

void matmul_detail::add_impl(const MatmulImpl& impl) {
    auto& impls = impl_registry();
    for (const auto& existing : impls) {
        if (existing.name == impl.name) {
            return;
        }
    }
    impls.push_back(impl);
}

#ifndef MATMUL_USE_CUDA
// Заглушка, чтобы benchmark/tests могли вызывать register_cuda_impls()
// независимо от того, включена ли CUDA-сборка.
void register_cuda_impls() {}
#endif
