#include "matmul.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <omp.h>

#ifdef MATMUL_USE_CUDA
#include <cuda_runtime.h>
#endif

#ifndef MATMUL_RESULTS_DIR
#define MATMUL_RESULTS_DIR "results"
#endif

namespace {

struct Row {
    std::string impl;
    int N = 0;
    int threads = 0;
    double time_ms = 0.0;
    double gflops = 0.0;
    double gbs = 0.0;
    double speedup = 0.0;
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
};

constexpr int kWarmup = 3;
constexpr int kIters = 10;

bool is_cuda_impl(const std::string& name) {
    return name.rfind("cuda_", 0) == 0;
}

bool is_omp_impl(const std::string& name) {
    return name == "omp" || name == "omp_vec";
}

double median_of(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t n = values.size();
    if (n == 0) {
        return 0.0;
    }
    if (n % 2 == 1) {
        return values[n / 2];
    }
    return 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

std::vector<float> make_random(std::size_t count, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.01f);
    std::vector<float> data(count);
    for (auto& x : data) {
        x = dist(rng);
    }
    return data;
}

void compute_errors(const std::vector<float>& out,
                    const std::vector<float>& ref,
                    double& max_abs, double& max_rel) {
    max_abs = 0.0;
    max_rel = 0.0;
    constexpr double kRelFloor = 1e-3;  // значения ниже шума покрыты abs-ошибкой
    for (std::size_t idx = 0; idx < out.size(); ++idx) {
        const double diff =
            std::fabs(static_cast<double>(out[idx]) - static_cast<double>(ref[idx]));
        const double abs_ref = std::fabs(static_cast<double>(ref[idx]));
        max_abs = std::max(max_abs, diff);
        if (abs_ref >= kRelFloor) {
            max_rel = std::max(max_rel, diff / (abs_ref + 1e-6));
        }
    }
}

void run_cpu(MatmulFn fn, const float* A, const float* B, float* C,
             int M, int K, int N, std::vector<double>& times) {
    for (int w = 0; w < kWarmup; ++w) {
        fn(A, B, C, M, K, N);
    }

    times.clear();
    times.reserve(kIters);
    using Clock = std::chrono::high_resolution_clock;
    for (int it = 0; it < kIters; ++it) {
        const auto t0 = Clock::now();
        fn(A, B, C, M, K, N);
        const auto t1 = Clock::now();
        const std::chrono::duration<double, std::milli> elapsed = t1 - t0;
        times.push_back(elapsed.count());
    }
}

#ifdef MATMUL_USE_CUDA
void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::cerr << "CUDA error in " << what << ": "
                  << cudaGetErrorString(err) << std::endl;
        std::exit(1);
    }
}

void run_cuda(MatmulFn fn, const float* A, const float* B, float* C,
              int M, int K, int N, std::vector<double>& times) {
    for (int w = 0; w < kWarmup; ++w) {
        fn(A, B, C, M, K, N);
    }
    // Обязательная синхронизация после warmup.
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize (warmup)");

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    check_cuda(cudaEventCreate(&start), "cudaEventCreate(start)");
    check_cuda(cudaEventCreate(&stop), "cudaEventCreate(stop)");

    times.clear();
    times.reserve(kIters);
    for (int it = 0; it < kIters; ++it) {
        check_cuda(cudaEventRecord(start), "cudaEventRecord(start)");
        fn(A, B, C, M, K, N);
        check_cuda(cudaEventRecord(stop), "cudaEventRecord(stop)");
        check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");

        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, start, stop),
                   "cudaEventElapsedTime");
        times.push_back(static_cast<double>(ms));
    }

    check_cuda(cudaEventDestroy(start), "cudaEventDestroy(start)");
    check_cuda(cudaEventDestroy(stop), "cudaEventDestroy(stop)");
}
#endif  // MATMUL_USE_CUDA

Row make_row(const MatmulImpl& impl, int N, int threads,
             const std::vector<double>& times,
             const std::vector<float>& out,
             const std::vector<float>& ref, bool is_ref) {
    Row row;
    row.impl = impl.name;
    row.N = N;
    row.threads = threads;
    row.time_ms = median_of(times);

    const double M = static_cast<double>(N);
    const double K = static_cast<double>(N);
    const double seconds = row.time_ms * 1e-3;
    row.gflops = (2.0 * M * K * static_cast<double>(N)) / seconds / 1e9;
    row.gbs = (4.0 * (M * K + K * static_cast<double>(N) + M * static_cast<double>(N)))
              / seconds / 1e9;

    if (is_ref) {
        row.max_abs_err = 0.0;
        row.max_rel_err = 0.0;
    } else {
        compute_errors(out, ref, row.max_abs_err, row.max_rel_err);
    }
    return row;
}

std::string trim(std::string s) {
    const auto not_space = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    return s;
}

std::string cpu_model() {
    std::ifstream file("/proc/cpuinfo");
    std::string line;
    while (std::getline(file, line)) {
        if (line.rfind("model name", 0) == 0) {
            const auto pos = line.find(':');
            if (pos != std::string::npos) {
                return trim(line.substr(pos + 1));
            }
        }
    }
    return "unknown";
}

std::string run_command(const char* command) {
    FILE* pipe = popen(command, "r");
    if (pipe == nullptr) {
        return "";
    }
    std::string result;
    char buffer[512];
    while (std::fgets(buffer, sizeof(buffer), pipe) != nullptr) {
        result += buffer;
    }
    pclose(pipe);
    return trim(result);
}

std::string json_escape(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 8);
    for (const char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += c; break;
        }
    }
    return out;
}

void write_env_json(const std::filesystem::path& path) {
    std::string gpu_model = "not available";
    std::string cuda_version = "";

#ifdef MATMUL_USE_CUDA
    int device = 0;
    if (cudaGetDevice(&device) == cudaSuccess) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
            gpu_model = prop.name;
        }
    }
    int runtime_version = 0;
    if (cudaRuntimeGetVersion(&runtime_version) == cudaSuccess) {
        const int major = runtime_version / 1000;
        const int minor = (runtime_version % 1000) / 10;
        cuda_version = std::to_string(major) + "." + std::to_string(minor);
    }
#endif

    const char* omp_env = std::getenv("OMP_NUM_THREADS");
    const std::string omp_threads_env = omp_env != nullptr ? omp_env : "";

    // Версия nvcc берётся из командной строки, если компилятор доступен.
    const std::string nvcc_version =
        run_command("nvcc --version 2>/dev/null | tail -n 1");

    std::ofstream out(path);
    out << "{\n"
        << "  \"cpu_model\": \"" << json_escape(cpu_model()) << "\",\n"
        << "  \"gpu_model\": \"" << json_escape(gpu_model) << "\",\n"
        << "  \"gcc_version\": \"" << json_escape(__VERSION__) << "\",\n"
        << "  \"nvcc_version\": \"" << json_escape(nvcc_version) << "\",\n"
        << "  \"cuda_version\": \"" << json_escape(cuda_version) << "\",\n"
        << "  \"omp_num_threads_env\": \"" << json_escape(omp_threads_env)
        << "\"\n"
        << "}\n";
}

std::vector<int> benchmark_sizes() {
    const char* env = std::getenv("MATMUL_BENCH_SIZES");
    if (env == nullptr || *env == '\0') {
        return {64, 128, 256, 512, 1024, 2048, 4096};
    }
    std::vector<int> sizes;
    std::stringstream ss(env);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (!token.empty()) {
            sizes.push_back(std::stoi(token));
        }
    }
    return sizes;
}

}  // namespace

int main() {
    try {
#ifdef MATMUL_USE_CUDA
        register_cuda_impls();
#endif

        auto impls = get_matmul_impls();
        // reference (naive) всегда первым, чтобы C_ref был готов до
        // проверки остальных реализаций.
        std::stable_sort(impls.begin(), impls.end(),
                         [](const MatmulImpl& a, const MatmulImpl& b) {
                             return a.is_reference && !b.is_reference;
                         });

        const MatmulImpl* ref_impl = nullptr;
        for (const auto& impl : impls) {
            if (impl.is_reference) {
                ref_impl = &impl;
                break;
            }
        }
        if (ref_impl == nullptr) {
            std::cerr << "No reference implementation found" << std::endl;
            return 1;
        }

        const int baseline_threads = std::max(1, omp_get_max_threads());

        const std::filesystem::path results_dir(MATMUL_RESULTS_DIR);
        std::filesystem::create_directories(results_dir);

        // thread=0 для не-OMP CPU-реализаций, -1 для CUDA.
        const auto threads_for = [&](const std::string& name) {
            if (is_cuda_impl(name)) {
                return -1;
            }
            if (is_omp_impl(name)) {
                return baseline_threads;
            }
            return 0;
        };

        std::vector<Row> rows;
        const std::vector<int> sizes = benchmark_sizes();

        for (const int N : sizes) {
            const std::size_t count =
                static_cast<std::size_t>(N) * N;
            std::vector<float> A = make_random(count, 0xA111u + N);
            std::vector<float> B = make_random(count, 0xB222u + N);
            std::vector<float> C(count, 0.0f);
            std::vector<float> ref(count, 0.0f);

            std::cout << "N=" << N << " (" << count << " elements)" << std::endl;

            for (const auto& impl : impls) {
                std::vector<double> times;
                if (is_cuda_impl(impl.name)) {
#ifdef MATMUL_USE_CUDA
                    run_cuda(impl.fn, A.data(), B.data(), C.data(),
                             N, N, N, times);
#else
                    continue;
#endif
                } else {
                    run_cpu(impl.fn, A.data(), B.data(), C.data(),
                            N, N, N, times);
                }

                const bool is_ref = impl.name == ref_impl->name;
                if (is_ref) {
                    ref = C;
                }

                Row row = make_row(impl, N, threads_for(impl.name), times,
                                   C, ref, is_ref);
                std::cout << "  " << std::setw(14) << std::left << impl.name
                          << " threads=" << std::setw(3) << row.threads
                          << " time=" << std::setw(10) << std::right
                          << std::fixed << std::setprecision(3)
                          << row.time_ms << " ms"
                          << "  " << std::setprecision(2) << row.gflops
                          << " GFLOPS" << std::endl;
                rows.push_back(row);
            }
        }

        // -----------------------------------------------------------------
        // Отдельный прогон масштабируемости OMP.
        // N in {512, 1024, 2048}, threads in {1, 2, 4}. Число потоков
        // дополнительно ограничивается omp_get_num_procs().
        // -----------------------------------------------------------------
        const int max_procs = std::max(1, omp_get_num_procs());
        std::vector<int> omp_threads;
        for (const int t : {1, 2, 4}) {
            if (t <= max_procs) {
                omp_threads.push_back(t);
            }
        }

        for (const int N : {512, 1024, 2048}) {
            if (std::find(sizes.begin(), sizes.end(), N) == sizes.end()) {
                // При пользовательском подмножестве размеров (env
                // MATMUL_BENCH_SIZES) не тратим время на лишние прогоны.
                continue;
            }
            const std::size_t count = static_cast<std::size_t>(N) * N;
            std::vector<float> A = make_random(count, 0xA111u + N);
            std::vector<float> B = make_random(count, 0xB222u + N);
            std::vector<float> C(count, 0.0f);
            std::vector<float> ref(count, 0.0f);

            // Один прогон эталона для контроля ошибки.
            ref_impl->fn(A.data(), B.data(), ref.data(), N, N, N);

            std::cout << "OMP scaling N=" << N << std::endl;

            for (const std::string impl_name : {"omp", "omp_vec"}) {
                const auto it = std::find_if(
                    impls.begin(), impls.end(),
                    [&](const MatmulImpl& i) { return i.name == impl_name; });
                if (it == impls.end()) {
                    continue;
                }

                for (const int t : omp_threads) {
                    if (t == baseline_threads) {
                        // Такая точка уже измерена в основном прогоне.
                        continue;
                    }
                    omp_set_num_threads(t);

                    std::vector<double> times;
                    run_cpu(it->fn, A.data(), B.data(), C.data(),
                            N, N, N, times);

                    Row row = make_row(*it, N, t, times, C, ref, false);
                    std::cout << "  " << std::setw(10) << std::left
                              << impl_name << " threads=" << std::setw(3)
                              << t << " time=" << std::setw(10)
                              << std::right << std::fixed
                              << std::setprecision(3) << row.time_ms
                              << " ms" << std::endl;
                    rows.push_back(row);
                }
            }

            omp_set_num_threads(baseline_threads);
        }

        // -----------------------------------------------------------------
        // speedup = time_naive / time_impl (отдельный проход после прогона)
        // -----------------------------------------------------------------
        std::vector<double> naive_time_by_n(sizes.size(), 0.0);
        const auto n_index = [&](int N) -> int {
            const auto it = std::find(sizes.begin(), sizes.end(), N);
            return it == sizes.end() ? -1
                                     : static_cast<int>(it - sizes.begin());
        };
        for (const auto& row : rows) {
            if (row.impl == "naive") {
                const int idx = n_index(row.N);
                if (idx >= 0) {
                    naive_time_by_n[static_cast<std::size_t>(idx)] = row.time_ms;
                }
            }
        }
        for (auto& row : rows) {
            const int idx = n_index(row.N);
            const double naive_ms =
                idx >= 0 ? naive_time_by_n[static_cast<std::size_t>(idx)] : 0.0;
            row.speedup = (naive_ms > 0.0 && row.time_ms > 0.0)
                              ? naive_ms / row.time_ms
                              : 0.0;
        }

        const std::filesystem::path csv_path =
            results_dir / "matmul_bench.csv";
        std::ofstream csv(csv_path);
        csv << "impl,N,threads,time_ms,gflops,gbs,speedup,max_abs_err,"
               "max_rel_err\n";
        csv << std::setprecision(10);
        for (const auto& row : rows) {
            csv << row.impl << ',' << row.N << ',' << row.threads << ','
                << row.time_ms << ',' << row.gflops << ',' << row.gbs << ','
                << row.speedup << ',' << row.max_abs_err << ','
                << row.max_rel_err << '\n';
        }

        write_env_json(results_dir / "env.json");

        std::cout << "Wrote " << csv_path << "\n";
        std::cout << "Wrote " << (results_dir / "env.json") << std::endl;
    } catch (const std::exception& ex) {
        std::cerr << "Fatal error: " << ex.what() << std::endl;
        return 1;
    }
    return 0;
}
