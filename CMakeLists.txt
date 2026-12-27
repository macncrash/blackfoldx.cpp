cmake_minimum_required(VERSION 3.24)
project(blackfold VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(BLACKFOLD_ENABLE_CUDA "Build NVIDIA CUDA kernels (SM86 Ampere / SM89 Ada / SM120a+ Blackwell)" OFF)
option(BLACKFOLD_QWEN4_ONLY "Build only Qwen4 CUDA kernels and tools (fast targeted builds)" OFF)
option(BLACKFOLD_ENABLE_XPU "Build Intel Arc Pro B65 (Battlemage Xe2 / Level Zero) XPU backend" OFF)
option(BLACKFOLD_BUILD_TESTS "Build unit tests and loopback latency benchmark" ON)

if(BLACKFOLD_ENABLE_CUDA AND BLACKFOLD_ENABLE_XPU)
    message(FATAL_ERROR "Enable only one engine backend at a time: BLACKFOLD_ENABLE_CUDA or BLACKFOLD_ENABLE_XPU")
endif()

add_library(blackfold_core STATIC
    src/transport/tcp_transport.cpp
    src/loader/safetensors.cpp
    src/loader/dflash2_loader.cpp
    src/tokenizer/bpe_tokenizer.cpp
    src/engine/image_decode.cpp
    src/engine/dual_sam.cpp
    src/engine/prefix_snapshot.cpp
    src/engine/session_pool.cpp
    src/engine/kv_quant_hadamard_host.cpp
    src/engine/mem_planner.cpp
    src/quant/quant_planner.cpp
    src/router/anthropic_api.cpp
    src/dsv41/dsv41_config.cpp
    src/dsv41/dsv41_engram.cpp
    src/inkling2/inkling2_config.cpp
    src/glm5/glm5_config.cpp
)
target_include_directories(blackfold_core PUBLIC include)
target_include_directories(blackfold_core SYSTEM PRIVATE third_party)
target_compile_options(blackfold_core PRIVATE -Wall -Wextra -Wpedantic)

if(BLACKFOLD_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    find_library(IBVERBS_LIB ibverbs)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    # Configurable AOT SASS architectures: Ampere (86), Ada (89), Blackwell (120a, 121a).
    set(BLACKFOLD_CUDA_ARCHS "86;89;120a;121a" CACHE STRING "CUDA architectures to compile")
    set(CMAKE_CUDA_ARCHITECTURES "${BLACKFOLD_CUDA_ARCHS}" CACHE STRING "CUDA architectures" FORCE)
    set(BLACKFOLD_CUDA_SOURCES
        kernels/cuda/blackwell_probe.cu
        kernels/cuda/qwen4_gemv.cu
        kernels/cuda/qwen4_layers.cu
        kernels/cuda/qwen4_prefill_mxf4.cu
        kernels/cuda/qwen4_qsa_tc.cu
        kernels/cuda/nvfp4_lora.cu
        kernels/cuda/steering.cu
        kernels/cuda/kv_quant_hadamard.cu
        kernels/cuda/exl3_linear.cu
        kernels/cuda/dflash2_kernels.cu
    )
    if(NOT BLACKFOLD_QWEN4_ONLY)
        list(APPEND BLACKFOLD_CUDA_SOURCES
            kernels/cuda/dsv41_rdma.cu
            kernels/cuda/dsv41_ops.cu
            kernels/cuda/dsv41_mxfp4.cu
            kernels/cuda/inkling2/ops.cu
            kernels/cuda/inkling2/rows.cu
            kernels/cuda/inkling2/attention.cu
            kernels/cuda/inkling2/prompt_attention.cu
            kernels/cuda/inkling2/modelopt.cu
            kernels/cuda/inkling2/loop_math.cu
            kernels/cuda/inkling2/dspark.cu
        )
    endif()
    add_library(blackfold_cuda STATIC ${BLACKFOLD_CUDA_SOURCES})
    target_include_directories(blackfold_cuda PUBLIC include kernels/cuda kernels/cuda/inkling2)
    target_compile_options(blackfold_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    )

    if(NOT BLACKFOLD_QWEN4_ONLY)
        add_library(blackfold_glm5_cuda STATIC
            kernels/cuda/glm5/glm_glue.cu
            kernels/cuda/glm5/glm_kda.cu
            kernels/cuda/glm5/glm_ops.cu
            kernels/cuda/glm5/exl3_experts.cu
            kernels/cuda/glm5/glm_dflash.cu
        )
        set_source_files_properties(kernels/cuda/glm5/glm_kda.cu PROPERTIES COMPILE_OPTIONS "--fmad=false")
        target_include_directories(blackfold_glm5_cuda PRIVATE include kernels/cuda/glm5)
        target_compile_options(blackfold_glm5_cuda PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;--expt-relaxed-constexpr>
        )
        target_link_libraries(blackfold_core PUBLIC blackfold_cuda blackfold_glm5_cuda)
    else()
        target_link_libraries(blackfold_core PUBLIC blackfold_cuda)
    endif()
    target_compile_definitions(blackfold_core PUBLIC BLACKFOLD_HAS_CUDA=1 BLACKFOLD_HAS_ENGINE=1)
    if(BLACKFOLD_QWEN4_ONLY)
        target_compile_definitions(blackfold_core PUBLIC BLACKFOLD_QWEN4_ONLY=1)
    endif()

    set(BLACKFOLD_ENGINE_SOURCES
        src/engine/parallel_upload.cu
        src/engine/qwen4_vision.cu
        src/engine/qwen4_engine.cu
    )
    if(NOT BLACKFOLD_QWEN4_ONLY)
        list(APPEND BLACKFOLD_ENGINE_SOURCES
            src/dsv41/dsv41_rdma.cpp
            src/dsv41/dsv41_rank_cache.cpp
            src/dsv41/dsv41_aot.cpp
            src/dsv41/dsv41_exl3.cpp
            src/dsv41/dsv41_engine.cpp
            src/inkling2/inkling2_vision.cu
            src/inkling2/inkling2_engine.cpp
            src/glm5/glm5_engine.cpp
        )
    endif()
    add_library(blackfold_engine STATIC ${BLACKFOLD_ENGINE_SOURCES})
    target_link_libraries(blackfold_engine PUBLIC blackfold_core CUDA::cublas CUDA::cuda_driver ${CMAKE_DL_LIBS})
    if(IBVERBS_LIB)
        target_compile_definitions(blackfold_engine PUBLIC BLACKFOLD_HAS_IBVERBS=1)
        target_link_libraries(blackfold_engine PUBLIC ${IBVERBS_LIB})
    endif()

    add_executable(blackfold-qwen4-cli tools/qwen4_cli.cpp)
    target_link_libraries(blackfold-qwen4-cli PRIVATE blackfold_engine)
    target_compile_options(blackfold-qwen4-cli PRIVATE -Wall -Wextra -Wpedantic)

    if(NOT BLACKFOLD_QWEN4_ONLY)
        add_executable(blackfold-dsv41-cli tools/dsv41_cli.cpp)
        target_link_libraries(blackfold-dsv41-cli PRIVATE blackfold_engine)
        target_compile_options(blackfold-dsv41-cli PRIVATE -Wall -Wextra -Wpedantic)

        add_executable(blackfold-inkling2-cli tools/inkling2_cli.cpp)
        target_link_libraries(blackfold-inkling2-cli PRIVATE blackfold_engine)
        target_compile_options(blackfold-inkling2-cli PRIVATE -Wall -Wextra -Wpedantic)

        add_executable(blackfold-glm5-cli tools/glm5_cli.cpp)
        target_link_libraries(blackfold-glm5-cli PRIVATE blackfold_engine)
        target_compile_options(blackfold-glm5-cli PRIVATE -Wall -Wextra -Wpedantic)

        add_executable(blackfold-dsv41-smoke tests/dsv41_hw_smoke.cpp)
        target_link_libraries(blackfold-dsv41-smoke PRIVATE blackfold_engine)
        target_compile_options(blackfold-dsv41-smoke PRIVATE -Wall -Wextra -Wpedantic)

        add_executable(blackfold_dsv41_mxfp4_test tests/dsv41_mxfp4_test.cu)
        target_link_libraries(blackfold_dsv41_mxfp4_test PRIVATE blackfold_cuda CUDA::cublas)
    endif()
elseif(BLACKFOLD_ENABLE_XPU)
    add_library(blackfold_xpu STATIC
        backends/xpu/ze_runtime.cpp
        backends/xpu/qwen4_xpu_engine.cpp
        backends/xpu/inkling2_xpu_engine.cpp
    )
    target_include_directories(blackfold_xpu PUBLIC include)
    target_compile_options(blackfold_xpu PRIVATE -Wall -Wextra)
    target_compile_definitions(blackfold_xpu PUBLIC
        BLACKFOLD_HAS_XPU=1
        BLACKFOLD_HAS_ENGINE=1
        BLACKFOLD_XPU_KERNEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/backends/xpu/kernels"
    )
    target_link_libraries(blackfold_xpu PUBLIC blackfold_core ${CMAKE_DL_LIBS})

    add_library(blackfold_engine INTERFACE)
    target_link_libraries(blackfold_engine INTERFACE blackfold_xpu)

    add_executable(blackfold-xpu-probe backends/xpu/xpu_probe.cpp)
    target_link_libraries(blackfold-xpu-probe PRIVATE blackfold_xpu)
    target_compile_options(blackfold-xpu-probe PRIVATE -Wall -Wextra)

    add_executable(blackfold-qwen4-cli tools/qwen4_cli.cpp)
    target_link_libraries(blackfold-qwen4-cli PRIVATE blackfold_engine)
    target_compile_options(blackfold-qwen4-cli PRIVATE -Wall -Wextra -Wpedantic)

    add_executable(blackfold-inkling2-cli tools/inkling2_cli.cpp)
    target_link_libraries(blackfold-inkling2-cli PRIVATE blackfold_engine)
    target_compile_options(blackfold-inkling2-cli PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(blackfold-worker
    src/worker/worker_main.cpp
)
if(BLACKFOLD_ENABLE_CUDA OR BLACKFOLD_ENABLE_XPU)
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

add_executable(blackfold-doctor
    tools/doctor_main.cpp
)
if(BLACKFOLD_ENABLE_CUDA)
    target_link_libraries(blackfold-doctor PRIVATE blackfold_core CUDA::cudart)
else()
    target_link_libraries(blackfold-doctor PRIVATE blackfold_core)
endif()
target_compile_options(blackfold-doctor PRIVATE -Wall -Wextra -Wpedantic)

add_executable(blackfold-quant
    tools/quant_main.cpp
)
target_link_libraries(blackfold-quant PRIVATE blackfold_core)
target_compile_options(blackfold-quant PRIVATE -Wall -Wextra -Wpedantic)

find_package(Threads REQUIRED)
add_executable(blackfold-convert-ple
    tools/convert_ple_nvfp4.cpp
)
target_link_libraries(blackfold-convert-ple PRIVATE Threads::Threads)
target_compile_options(blackfold-convert-ple PRIVATE -Wall -Wextra -Wpedantic)

add_executable(blackfold-requant-inkling2-nf3
    tools/requant_inkling2_nf3.cpp
)
target_link_libraries(blackfold-requant-inkling2-nf3 PRIVATE Threads::Threads)
target_compile_options(blackfold-requant-inkling2-nf3 PRIVATE -Wall -Wextra -Wpedantic)

add_executable(build_dsv41_mxfp4_cache
    tools/build_dsv41_mxfp4_cache.cpp
)
target_link_libraries(build_dsv41_mxfp4_cache PRIVATE blackfold_core Threads::Threads)
target_compile_options(build_dsv41_mxfp4_cache PRIVATE -Wall -Wextra -Wpedantic)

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

    add_executable(blackfold_dual_sam_snapshot_test tests/dual_sam_snapshot_test.cpp)
    target_link_libraries(blackfold_dual_sam_snapshot_test PRIVATE blackfold_core)
    target_compile_options(blackfold_dual_sam_snapshot_test PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME dual_sam_snapshot_test COMMAND blackfold_dual_sam_snapshot_test)

    add_executable(blackfold_anthropic_api_test tests/anthropic_api_test.cpp)
    target_link_libraries(blackfold_anthropic_api_test PRIVATE blackfold_core)
    target_compile_options(blackfold_anthropic_api_test PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME anthropic_api_test COMMAND blackfold_anthropic_api_test)

    add_executable(blackfold_session_pool_test tests/session_pool_test.cpp)
    target_link_libraries(blackfold_session_pool_test PRIVATE blackfold_core)
    target_compile_options(blackfold_session_pool_test PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME session_pool_test COMMAND blackfold_session_pool_test)

    add_executable(blackfold_kv_prefix_cache_test tests/kv_prefix_cache_test.cpp)
    target_link_libraries(blackfold_kv_prefix_cache_test PRIVATE blackfold_core)
    target_compile_options(blackfold_kv_prefix_cache_test PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME kv_prefix_cache_test COMMAND blackfold_kv_prefix_cache_test)

    add_executable(blackfold_pro6000_workstation_opt_test tests/pro6000_workstation_opt_test.cpp)
    target_link_libraries(blackfold_pro6000_workstation_opt_test PRIVATE blackfold_core Threads::Threads)
    target_compile_options(blackfold_pro6000_workstation_opt_test PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME pro6000_workstation_opt_test COMMAND blackfold_pro6000_workstation_opt_test)

    add_executable(blackfold_quant_planner_test tests/quant_planner_test.cpp)
    target_link_libraries(blackfold_quant_planner_test PRIVATE blackfold_core)
    target_compile_options(blackfold_quant_planner_test PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME quant_planner_test COMMAND blackfold_quant_planner_test)

    add_executable(blackfold_mem_planner_test tests/mem_planner_test.cpp)
    target_link_libraries(blackfold_mem_planner_test PRIVATE blackfold_core)
    target_compile_options(blackfold_mem_planner_test PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME mem_planner_test COMMAND blackfold_mem_planner_test)

    if(BLACKFOLD_ENABLE_CUDA)
        add_executable(blackfold_qwen4_kernels_test tests/qwen4_kernels_test.cu)
        target_link_libraries(blackfold_qwen4_kernels_test PRIVATE blackfold_core)
        add_test(NAME qwen4_kernels_test COMMAND blackfold_qwen4_kernels_test)

        add_executable(blackfold_dflash2_kernels_test tests/dflash2_kernels_test.cu)
        target_link_libraries(blackfold_dflash2_kernels_test PRIVATE blackfold_core)
        add_test(NAME dflash2_kernels_test COMMAND blackfold_dflash2_kernels_test)

        add_executable(blackfold_qwen4_prefill_mxf4_test tests/qwen4_prefill_mxf4_test.cu)
        target_link_libraries(blackfold_qwen4_prefill_mxf4_test PRIVATE blackfold_core)
        add_test(NAME qwen4_prefill_mxf4_test COMMAND blackfold_qwen4_prefill_mxf4_test)

        add_executable(blackfold_qwen4_qsa_tc_test tests/qwen4_qsa_tc_test.cu)
        target_link_libraries(blackfold_qwen4_qsa_tc_test PRIVATE blackfold_core)
        add_test(NAME qwen4_qsa_tc_test COMMAND blackfold_qwen4_qsa_tc_test)

        if(NOT BLACKFOLD_QWEN4_ONLY)
            add_executable(blackfold_inkling2_nf3_test tests/inkling2_nf3_test.cu)
            target_link_libraries(blackfold_inkling2_nf3_test PRIVATE blackfold_core)
            add_test(NAME inkling2_nf3_test COMMAND blackfold_inkling2_nf3_test)
        endif()

        add_executable(blackfold_nvfp4_lora_test tests/nvfp4_lora_test.cu)
        target_link_libraries(blackfold_nvfp4_lora_test PRIVATE blackfold_core)
        add_test(NAME nvfp4_lora_test COMMAND blackfold_nvfp4_lora_test)

        add_executable(blackfold_kv_quant_hadamard_test tests/kv_quant_hadamard_test.cu)
        target_link_libraries(blackfold_kv_quant_hadamard_test PRIVATE blackfold_core)
        add_test(NAME kv_quant_hadamard_test COMMAND blackfold_kv_quant_hadamard_test)
    endif()
endif()
