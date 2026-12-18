#pragma once

#include <string>
#include <vector>

using MatmulFn = void (*)(const float* A, const float* B, float* C,
                          int M, int K, int N);

struct MatmulImpl {
    std::string name;
    MatmulFn fn;
    bool is_reference;
};

std::vector<MatmulImpl> get_matmul_impls();

void register_cuda_impls();

namespace matmul_detail {
void add_impl(const MatmulImpl& impl);
}
