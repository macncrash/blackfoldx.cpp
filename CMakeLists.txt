cmake_minimum_required(VERSION 3.24)
project(blackfold VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(BLACKFOLD_ENABLE_CUDA "Build NVIDIA Blackwell (SM120a / SM121a) CUDA kernels" OFF)
option(BLACKFOLD_BUILD_TESTS "Build unit tests and loopback latency benchmark" ON)

add_library(blackfold_core STATIC
    src/transport/tcp_transport.cpp
)
target_include_directories(blackfold_core PUBLIC include)
target_compile_options(blackfold_core PRIVATE -Wall -Wextra -Wpedantic)

if(BLACKFOLD_ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    # Blackwell-only AOT SASS: sm_120a (RTX PRO 6000) and sm_121a (DGX Spark GB10/GX10).
    set(CMAKE_CUDA_ARCHITECTURES "120a;121a" CACHE STRING "Blackwell CUDA architectures" FORCE)
    add_library(blackfold_cuda STATIC
        kernels/cuda/blackwell_probe.cu
    )
    target_include_directories(blackfold_cuda PUBLIC include kernels/cuda)
    target_compile_options(blackfold_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math=false;-lineinfo>
    )
    target_link_libraries(blackfold_core PUBLIC blackfold_cuda)
    target_compile_definitions(blackfold_core PUBLIC BLACKFOLD_HAS_CUDA=1)
endif()

add_executable(blackfold-worker
    src/worker/worker_main.cpp
)
target_link_libraries(blackfold-worker PRIVATE blackfold_core)
target_compile_options(blackfold-worker PRIVATE -Wall -Wextra -Wpedantic)

add_executable(blackfold-router
    src/router/router_main.cpp
)
target_link_libraries(blackfold-router PRIVATE blackfold_core)
target_compile_options(blackfold-router PRIVATE -Wall -Wextra -Wpedantic)

if(BLACKFOLD_BUILD_TESTS)
    enable_testing()

    add_executable(blackfold_wire_test tests/wire_test.cpp)
    target_link_libraries(blackfold_wire_test PRIVATE blackfold_core)
    target_compile_options(blackfold_wire_test PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME wire_test COMMAND blackfold_wire_test)

    add_executable(blackfold_loopback_bench tests/loopback_bench.cpp)
    target_link_libraries(blackfold_loopback_bench PRIVATE blackfold_core)
    target_compile_options(blackfold_loopback_bench PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME loopback_bench COMMAND blackfold_loopback_bench --iters 200)
endif()
