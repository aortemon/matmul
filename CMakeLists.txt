cmake_minimum_required(VERSION 3.20)
project(matmul LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(USE_CUDA "Build CUDA implementations" OFF)

find_package(OpenMP REQUIRED)

# ---------------------------------------------------------------------------
# CPU implementations + common registry
# ---------------------------------------------------------------------------
add_library(matmul_impls STATIC
    source/matmul_cpu.cpp
    source/matmul_omp.cpp
    source/matmul_omp_vec.cpp
)
target_include_directories(matmul_impls PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(matmul_impls PUBLIC OpenMP::OpenMP_CXX)
target_compile_options(matmul_impls PRIVATE -O3 -march=native -fno-math-errno)

# ---------------------------------------------------------------------------
# Optional CUDA implementations
# ---------------------------------------------------------------------------
if(USE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    add_library(matmul_cuda STATIC source/matmul_cuda.cu)
    target_include_directories(matmul_cuda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    set_target_properties(matmul_cuda PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_ARCHITECTURES 86
    )
    target_link_libraries(matmul_cuda PUBLIC CUDA::cudart matmul_impls)
    target_compile_definitions(matmul_impls PUBLIC MATMUL_USE_CUDA=1)
endif()

# ---------------------------------------------------------------------------
# GoogleTest
# ---------------------------------------------------------------------------
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.tar.gz
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()
include(GoogleTest)

# ---------------------------------------------------------------------------
# Functional tests
# ---------------------------------------------------------------------------
add_executable(functional tests/functional.cpp)
target_link_libraries(functional PRIVATE matmul_impls GTest::gtest)
target_compile_definitions(functional PRIVATE
    MATMUL_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data"
)
if(USE_CUDA)
    target_link_libraries(functional PRIVATE matmul_cuda CUDA::cudart)
    target_include_directories(functional PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
endif()
gtest_discover_tests(functional)

# ---------------------------------------------------------------------------
# Performance smoke test
# ---------------------------------------------------------------------------
add_executable(performance tests/performance.cpp)
target_link_libraries(performance PRIVATE matmul_impls GTest::gtest)
if(USE_CUDA)
    target_link_libraries(performance PRIVATE matmul_cuda CUDA::cudart)
    target_include_directories(performance PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
endif()
gtest_discover_tests(performance)

# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------
add_executable(benchmark benchmark/benchmark.cpp)
target_link_libraries(benchmark PRIVATE matmul_impls)
target_compile_definitions(benchmark PRIVATE
    MATMUL_RESULTS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/results"
)
if(USE_CUDA)
    target_link_libraries(benchmark PRIVATE matmul_cuda CUDA::cudart)
    target_include_directories(benchmark PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
endif()
