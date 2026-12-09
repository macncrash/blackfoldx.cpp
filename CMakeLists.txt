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
    src/loader/safetensors.cpp
    src/loader/dflash2_loader.cpp
    src/tokenizer/bpe_tokenizer.cpp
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
        kernels/cuda/qwen4_gemv.cu
        kernels/cuda/qwen4_layers.cu
        kernels/cuda/dflash2_kernels.cu
    )
    target_include_directories(blackfold_cuda PUBLIC include kernels/cuda)
    target_compile_options(blackfold_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    )
    target_link_libraries(blackfold_core PUBLIC blackfold_cuda)
    target_compile_definitions(blackfold_core PUBLIC BLACKFOLD_HAS_CUDA=1)

    add_library(blackfold_engine STATIC
        src/engine/parallel_upload.cu
        src/engine/qwen4_engine.cu
    )
    target_link_libraries(blackfold_engine PUBLIC blackfold_core)

    add_executable(blackfold-qwen4-cli tools/qwen4_cli.cpp)
    target_link_libraries(blackfold-qwen4-cli PRIVATE blackfold_engine)
    target_compile_options(blackfold-qwen4-cli PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(blackfold-worker
    src/worker/worker_main.cpp
)
if(BLACKFOLD_ENABLE_CUDA)
    target_link_libraries(blackfold-worker PRIVATE blackfold_engine)
else()
    target_link_libraries(blackfold-worker PRIVATE blackfold_core)
endif()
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

    add_executable(blackfold_loader_tokenizer_test tests/loader_tokenizer_test.cpp)
    target_link_libraries(blackfold_loader_tokenizer_test PRIVATE blackfold_core)
    target_compile_options(blackfold_loader_tokenizer_test PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME loader_tokenizer_test COMMAND blackfold_loader_tokenizer_test)

    add_executable(blackfold_dflash2_loader_test tests/dflash2_loader_test.cpp)
    target_link_libraries(blackfold_dflash2_loader_test PRIVATE blackfold_core)
    target_compile_options(blackfold_dflash2_loader_test PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME dflash2_loader_test COMMAND blackfold_dflash2_loader_test)

    add_executable(blackfold_loopback_bench tests/loopback_bench.cpp)
    target_link_libraries(blackfold_loopback_bench PRIVATE blackfold_core)
    target_compile_options(blackfold_loopback_bench PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME loopback_bench COMMAND blackfold_loopback_bench --iters 200)

    add_executable(blackfold_router_worker_e2e_test tests/router_worker_e2e_test.cpp)
    target_link_libraries(blackfold_router_worker_e2e_test PRIVATE blackfold_core)
    target_compile_options(blackfold_router_worker_e2e_test PRIVATE -Wall -Wextra -Wpedantic)
    add_test(
        NAME router_worker_e2e_test
        COMMAND blackfold_router_worker_e2e_test
                --worker-bin $<TARGET_FILE:blackfold-worker>
                --router-bin $<TARGET_FILE:blackfold-router>
    )

    if(BLACKFOLD_ENABLE_CUDA)
        add_executable(blackfold_qwen4_kernels_test tests/qwen4_kernels_test.cu)
        target_link_libraries(blackfold_qwen4_kernels_test PRIVATE blackfold_core)
        add_test(NAME qwen4_kernels_test COMMAND blackfold_qwen4_kernels_test)

        add_executable(blackfold_dflash2_kernels_test tests/dflash2_kernels_test.cu)
        target_link_libraries(blackfold_dflash2_kernels_test PRIVATE blackfold_core)
        add_test(NAME dflash2_kernels_test COMMAND blackfold_dflash2_kernels_test)
    endif()
endif()
