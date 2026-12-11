#pragma once

#include <string>
#include <vector>

// Общий интерфейс всех реализаций.
// A: M x K, B: K x N, C: M x N, все матрицы row-major.
using MatmulFn = void (*)(const float* A, const float* B, float* C,
                          int M, int K, int N);

struct MatmulImpl {
    std::string name;
    MatmulFn fn;
    bool is_reference;
};

// Возвращает реестр реализаций. Базовые CPU-реализации (naive, omp,
// omp_vec) зарегистрированы всегда. CUDA-реализации добавляются
// отдельным вызовом register_cuda_impls().
std::vector<MatmulImpl> get_matmul_impls();

// Добавляет cuda_naive, cuda_shared и cuda_regblock в реестр.
// Реализация находится в matmul_cuda.cu и доступна только при
// MATMUL_USE_CUDA; без CUDA объявлена пустая заглушка.
void register_cuda_impls();

namespace matmul_detail {
// Внутренняя функция для добавления реализации в общий реестр.
// Повторная регистрация реализации с тем же именем игнорируется.
void add_impl(const MatmulImpl& impl);
}  // namespace matmul_detail
