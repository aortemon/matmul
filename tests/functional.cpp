#include "matmul.hpp"

#include <gtest/gtest.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <string>
#include <vector>

#ifndef MATMUL_TEST_DATA_DIR
#define MATMUL_TEST_DATA_DIR "tests/data"
#endif

namespace {

struct TestCase {
    int M;
    int K;
    int N;
};

// Квадратные и неквадратные размеры из ТЗ.
const std::vector<TestCase>& test_cases() {
    static const std::vector<TestCase> cases = {
        {128, 128, 128},
        {256, 256, 256},
        {512, 512, 512},
        {1024, 1024, 1024},
        {127, 129, 131},
        {1, 1, 1},
        {1, 1024, 1024},
        {1024, 1024, 1},
    };
    return cases;
}

std::string case_tag(int M, int K, int N) {
    return std::to_string(M) + "_" + std::to_string(K) + "_" +
           std::to_string(N);
}

std::string data_path(const std::string& prefix, int M, int K, int N) {
    return std::string(MATMUL_TEST_DATA_DIR) + "/" + prefix + "_" +
           case_tag(M, K, N) + ".bin";
}

bool read_floats(const std::string& path, std::size_t count,
                 std::vector<float>& out) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        ADD_FAILURE() << "Cannot open " << path
                      << " (run: python scripts/make_ref.py)";
        return false;
    }
    const std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    const std::streamsize expected =
        static_cast<std::streamsize>(count * sizeof(float));
    if (size != expected) {
        ADD_FAILURE() << "Bad size of " << path << ": expected " << expected
                      << " bytes, got " << size;
        return false;
    }
    out.resize(count);
    if (!file.read(reinterpret_cast<char*>(out.data()), size)) {
        ADD_FAILURE() << "Cannot read " << path;
        return false;
    }
    return true;
}

// max_abs_err считается по всем элементам.
// max_rel_err = |diff| / (|ref| + 1e-6) — но только для элементов с
// |ref| >= 1e-3. Для значений, близких к нулю, относительная ошибка
// теряет смысл (любая абсолютная погрешность даёт огромное отношение),
// и они покрываются абсолютным порогом. Это стандартная практика для
// сравнения float-результатов поэлементно.
void compute_errors(const std::vector<float>& got,
                    const std::vector<float>& ref,
                    double& max_abs, double& max_rel) {
    max_abs = 0.0;
    max_rel = 0.0;
    constexpr double kRelFloor = 1e-3;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double diff =
            std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        const double abs_ref = std::fabs(static_cast<double>(ref[i]));
        max_abs = std::max(max_abs, diff);
        if (abs_ref >= kRelFloor) {
            max_rel = std::max(max_rel, diff / (abs_ref + 1e-6));
        }
    }
}

TEST(MatmulFunctional, MatchesNumpyReference) {
    const auto impls = get_matmul_impls();

    for (const TestCase& c : test_cases()) {
        const std::size_t a_count = static_cast<std::size_t>(c.M) * c.K;
        const std::size_t b_count = static_cast<std::size_t>(c.K) * c.N;
        const std::size_t c_count = static_cast<std::size_t>(c.M) * c.N;

        std::vector<float> A;
        std::vector<float> B;
        std::vector<float> ref;
        if (!read_floats(data_path("A", c.M, c.K, c.N), a_count, A) ||
            !read_floats(data_path("B", c.M, c.K, c.N), b_count, B) ||
            !read_floats(data_path("C_ref", c.M, c.K, c.N), c_count, ref)) {
            continue;
        }

        // Порог абсолютной ошибки растёт с K: float-накопление даёт
        // погрешность порядка O(K * eps * sum|a*b|). Для K <= 256
        // достаточно 1e-3, для больших K — 1e-2.
        const double abs_tol = (c.K <= 256) ? 1e-3 : 1e-2;
        constexpr double kRelTol = 1e-3;

        for (const auto& impl : impls) {
            SCOPED_TRACE("case " + case_tag(c.M, c.K, c.N) +
                         ", impl " + impl.name);

            std::vector<float> C(c_count, 0.0f);
            impl.fn(A.data(), B.data(), C.data(), c.M, c.K, c.N);

            double max_abs = 0.0;
            double max_rel = 0.0;
            compute_errors(C, ref, max_abs, max_rel);

            EXPECT_LT(max_abs, abs_tol)
                << "max_abs_err=" << max_abs << " (tol=" << abs_tol << ")";
            EXPECT_LT(max_rel, kRelTol)
                << "max_rel_err=" << max_rel << " (tol=" << kRelTol << ")";
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    // Детерминизм: тесты не должны зависеть от OMP_NUM_THREADS.
    omp_set_num_threads(1);

#ifdef MATMUL_USE_CUDA
    register_cuda_impls();
#endif

    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
