#include "matmul.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

// ---------------------------------------------------------------------------
// CUDA-реализации.
//
// cuda_naive    : один поток на элемент C, без shared memory.
// cuda_shared   : block-per-tile, TILE = 32, shared memory для As/Bs.
// cuda_regblock : TILE = 32, thread tile 4x4 (blockDim 8x8 = 64 потока),
//                 shared memory + регистровые аккумуляторы.
//
// Хост-обёртки копируют A/B на устройство, запускают ядро и копируют C
// обратно. Все ошибки CUDA проверяются, после запуска ядра обязательно
// вызывается cudaGetLastError().
// ---------------------------------------------------------------------------

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + \
                                     ":" + std::to_string(__LINE__) + " (" +   \
                                     #call + "): " +                            \
                                     cudaGetErrorString(err__));                \
        }                                                                       \
    } while (0)

namespace {

constexpr int NAIVE_BLOCK = 16;
constexpr int SHARED_TILE = 32;
constexpr int RB_TILE = 32;
constexpr int RB_TT = 4;                       // thread tile 4x4
constexpr int RB_THREADS = RB_TILE / RB_TT;    // 8 -> blockDim 8x8

// -------------------------------------------------------------------------
// Кэш device-буферов. Повторно используем выделенную память между
// запусками, чтобы cudaMalloc не попадал в замер. Буферы растут по мере
// необходимости; в рамках этой лабораторной все вызовы последовательные.
// -------------------------------------------------------------------------
struct DeviceBuffer {
    float* ptr = nullptr;
    std::size_t capacity = 0;
};

DeviceBuffer g_buf_a;
DeviceBuffer g_buf_b;
DeviceBuffer g_buf_c;

void ensure_buffer(DeviceBuffer& buf, std::size_t bytes) {
    if (buf.capacity >= bytes) {
        return;
    }
    if (buf.ptr != nullptr) {
        CUDA_CHECK(cudaFree(buf.ptr));
    }
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buf.ptr), bytes));
    buf.capacity = bytes;
}

// -------------------------------------------------------------------------
// Ядра
// -------------------------------------------------------------------------

// Один поток — один элемент C.
__global__ void naive_kernel(const float* __restrict__ A,
                             const float* __restrict__ B,
                             float* __restrict__ C,
                             int M, int K, int N) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) {
        return;
    }

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += A[static_cast<std::size_t>(row) * K + k] *
               B[static_cast<std::size_t>(k) * N + col];
    }
    C[static_cast<std::size_t>(row) * N + col] = acc;
}

// Block-per-tile: каждый блок считает TILE x TILE элементов C,
// подгружая соответствующие тайлы A и B в shared memory.
__global__ void shared_kernel(const float* __restrict__ A,
                              const float* __restrict__ B,
                              float* __restrict__ C,
                              int M, int K, int N) {
    __shared__ float As[SHARED_TILE][SHARED_TILE];
    __shared__ float Bs[SHARED_TILE][SHARED_TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * SHARED_TILE + ty;
    const int col = blockIdx.x * SHARED_TILE + tx;

    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += SHARED_TILE) {
        const int ak = k0 + tx;
        As[ty][tx] = (row < M && ak < K)
                         ? A[static_cast<std::size_t>(row) * K + ak]
                         : 0.0f;

        const int bk = k0 + ty;
        Bs[ty][tx] = (bk < K && col < N)
                         ? B[static_cast<std::size_t>(bk) * N + col]
                         : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < SHARED_TILE; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[static_cast<std::size_t>(row) * N + col] = acc;
    }
}

// Shared memory + register blocking: каждый поток считает RB_TT x RB_TT
// элементов C. Shared-массивы дополнены одним столбцом, чтобы уменьшить
// bank conflicts при чтении фиксированного k разными потоками.
__global__ void regblock_kernel(const float* __restrict__ A,
                                const float* __restrict__ B,
                                float* __restrict__ C,
                                int M, int K, int N) {
    __shared__ float As[RB_TILE][RB_TILE + 1];
    __shared__ float Bs[RB_TILE][RB_TILE + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row0 = blockIdx.y * RB_TILE + ty * RB_TT;
    const int col0 = blockIdx.x * RB_TILE + tx * RB_TT;

    float acc[RB_TT][RB_TT];
    #pragma unroll
    for (int i = 0; i < RB_TT; ++i) {
        #pragma unroll
        for (int j = 0; j < RB_TT; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < K; k0 += RB_TILE) {
        // Загрузка тайлов A и B всеми потоками блока (64 потока).
        for (int idx = ty * RB_THREADS + tx; idx < RB_TILE * RB_TILE;
             idx += RB_THREADS * RB_THREADS) {
            const int r = idx / RB_TILE;
            const int c = idx % RB_TILE;

            const int gr = blockIdx.y * RB_TILE + r;
            const int gc = k0 + c;
            As[r][c] = (gr < M && gc < K)
                           ? A[static_cast<std::size_t>(gr) * K + gc]
                           : 0.0f;

            const int br = k0 + r;
            const int bc = blockIdx.x * RB_TILE + c;
            Bs[r][c] = (br < K && bc < N)
                           ? B[static_cast<std::size_t>(br) * N + bc]
                           : 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < RB_TILE; ++kk) {
            float a[RB_TT];
            float b[RB_TT];
            #pragma unroll
            for (int i = 0; i < RB_TT; ++i) {
                a[i] = As[ty * RB_TT + i][kk];
            }
            #pragma unroll
            for (int j = 0; j < RB_TT; ++j) {
                b[j] = Bs[kk][tx * RB_TT + j];
            }
            #pragma unroll
            for (int i = 0; i < RB_TT; ++i) {
                #pragma unroll
                for (int j = 0; j < RB_TT; ++j) {
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
                }
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < RB_TT; ++i) {
        const int gr = row0 + i;
        if (gr >= M) {
            continue;
        }
        #pragma unroll
        for (int j = 0; j < RB_TT; ++j) {
            const int gc = col0 + j;
            if (gc < N) {
                C[static_cast<std::size_t>(gr) * N + gc] = acc[i][j];
            }
        }
    }
}

void upload_inputs(const float* A, const float* B, int M, int K, int N) {
    const std::size_t a_bytes = static_cast<std::size_t>(M) * K * sizeof(float);
    const std::size_t b_bytes = static_cast<std::size_t>(K) * N * sizeof(float);
    const std::size_t c_bytes = static_cast<std::size_t>(M) * N * sizeof(float);

    ensure_buffer(g_buf_a, a_bytes);
    ensure_buffer(g_buf_b, b_bytes);
    ensure_buffer(g_buf_c, c_bytes);

    CUDA_CHECK(cudaMemcpy(g_buf_a.ptr, A, a_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g_buf_b.ptr, B, b_bytes, cudaMemcpyHostToDevice));
}

void download_output(float* C, int M, int N) {
    const std::size_t c_bytes = static_cast<std::size_t>(M) * N * sizeof(float);
    CUDA_CHECK(cudaMemcpy(C, g_buf_c.ptr, c_bytes, cudaMemcpyDeviceToHost));
}

}  // namespace

// -------------------------------------------------------------------------
// Хост-обёртки с общим интерфейсом MatmulFn
// -------------------------------------------------------------------------
void matmul_cuda_naive(const float* A, const float* B, float* C,
                       int M, int K, int N) {
    upload_inputs(A, B, M, K, N);

    const dim3 block(NAIVE_BLOCK, NAIVE_BLOCK);
    const dim3 grid((N + NAIVE_BLOCK - 1) / NAIVE_BLOCK,
                    (M + NAIVE_BLOCK - 1) / NAIVE_BLOCK);

    naive_kernel<<<grid, block>>>(g_buf_a.ptr, g_buf_b.ptr, g_buf_c.ptr,
                                  M, K, N);
    CUDA_CHECK(cudaGetLastError());
    download_output(C, M, N);
}

void matmul_cuda_shared(const float* A, const float* B, float* C,
                        int M, int K, int N) {
    upload_inputs(A, B, M, K, N);

    const dim3 block(SHARED_TILE, SHARED_TILE);
    const dim3 grid((N + SHARED_TILE - 1) / SHARED_TILE,
                    (M + SHARED_TILE - 1) / SHARED_TILE);

    shared_kernel<<<grid, block>>>(g_buf_a.ptr, g_buf_b.ptr, g_buf_c.ptr,
                                   M, K, N);
    CUDA_CHECK(cudaGetLastError());
    download_output(C, M, N);
}

void matmul_cuda_regblock(const float* A, const float* B, float* C,
                          int M, int K, int N) {
    upload_inputs(A, B, M, K, N);

    const dim3 block(RB_THREADS, RB_THREADS);
    const dim3 grid((N + RB_TILE - 1) / RB_TILE,
                    (M + RB_TILE - 1) / RB_TILE);

    regblock_kernel<<<grid, block>>>(g_buf_a.ptr, g_buf_b.ptr, g_buf_c.ptr,
                                     M, K, N);
    CUDA_CHECK(cudaGetLastError());
    download_output(C, M, N);
}

void register_cuda_impls() {
    static std::once_flag once;
    std::call_once(once, [] {
        matmul_detail::add_impl({"cuda_naive", matmul_cuda_naive, false});
        matmul_detail::add_impl({"cuda_shared", matmul_cuda_shared, false});
        matmul_detail::add_impl({"cuda_regblock", matmul_cuda_regblock, false});
    });
}
