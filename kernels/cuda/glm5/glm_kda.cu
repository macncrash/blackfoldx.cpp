// GLM keeps its existing image, entry points, bounds and compiler flags.
#include "common/kda.cuh"
#include "glm_pdl.cuh"

extern "C" __global__ void __launch_bounds__(1024) tf_glm_kda_chain(
        int H, const __nv_bfloat16* __restrict__ P, int p_stride, int b_off, const __nv_bfloat16* __restrict__ A,
        int a_stride, const __nv_bfloat16* __restrict__ G, int g_stride, const __nv_bfloat16* __restrict__ cs,
        const float* __restrict__ cw, const float* __restrict__ state_in, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, const __nv_bfloat16* __restrict__ norm_w, float eps, float lower, int rows,
        __nv_bfloat16* __restrict__ out, float* __restrict__ state_out, float* __restrict__ k_save,
        __nv_bfloat16* __restrict__ v_save, float* __restrict__ g_save, float* __restrict__ b_save) {
    glm_pdl::enter();
    chain_kernel_body(
        H, P, p_stride, b_off, A, a_stride, G, g_stride, cs, cw, state_in, a_log, dt_bias, norm_w, eps, lower, rows,
        out, state_out, k_save, v_save, g_save, b_save);
}

extern "C" __global__ void __launch_bounds__(1024) tf_glm_kda_replay(
        int H, const float* __restrict__ state_in, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save, const float* __restrict__ b_save,
        int rows, float* __restrict__ state_out) {
    glm_pdl::enter();
    replay_kernel_body(H, state_in, k_save, v_save, g_save, b_save, rows, state_out);
}

extern "C" __global__ void __launch_bounds__(1024) tf_glm_kda_replay_layers(
        int H, const float* __restrict__ state_in, size_t state_stride, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save, const float* __restrict__ b_save,
        size_t kv_stride, size_t b_stride, int rows, float* __restrict__ state_out) {
    glm_pdl::enter();
    replay_layers_kernel_body(
        H, state_in, state_stride, k_save, v_save, g_save, b_save, kv_stride, b_stride, rows, state_out);
}

extern "C" __global__ void __launch_bounds__(512) tf_glm_kda_prep(
        int H, const __nv_bfloat16* __restrict__ P, int p_stride, int b_off, const __nv_bfloat16* __restrict__ A,
        int a_stride, const __nv_bfloat16* __restrict__ cs, const float* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias, float lower, float* __restrict__ q_out,
        float* __restrict__ k_save, __nv_bfloat16* __restrict__ v_save, float* __restrict__ g_save,
        float* __restrict__ b_save) {
    glm_pdl::enter();
    prep_kernel_body(
        H, P, p_stride, b_off, A, a_stride, cs, cw, a_log, dt_bias, lower, q_out, k_save, v_save, g_save, b_save);
}

extern "C" __global__ void __launch_bounds__(256) tf_glm_kda_step(
        int H, const float* __restrict__ state_in, const float* __restrict__ q_in, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save, const float* __restrict__ b_save,
        int rows, __nv_bfloat16* __restrict__ y_out, float* __restrict__ state_out) {
    glm_pdl::enter();
    step_kernel_body<8, 16>(H, state_in, q_in, k_save, v_save, g_save, b_save, rows, y_out, state_out);
}

extern "C" __global__ void __launch_bounds__(128) tf_glm_kda_out(
        int H, const __nv_bfloat16* __restrict__ y_in, const __nv_bfloat16* __restrict__ G, int g_stride,
        const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out) {
    glm_pdl::enter();
    out_kernel_body(H, y_in, G, g_stride, norm_w, eps, out);
}

#include "blackfold/glm5_kernels.hpp"

namespace bf::glm5 {

void launch_kda_chain(uint32_t heads, uint64_t p, uint32_t p_stride, uint32_t b_off,
                      uint64_t ka, uint32_t a_stride, uint64_t kg, uint32_t g_stride,
                      uint64_t conv_state, uint64_t conv_w, uint64_t state_in,
                      uint64_t a_log, uint64_t dt_bias, uint64_t norm_w,
                      float eps, float lower, uint32_t rows,
                      uint64_t out, uint64_t state_out,
                      uint64_t k_save, uint64_t v_save, uint64_t g_save, uint64_t b_save,
                      bool wide, uint64_t q_tmp, uint64_t y_tmp, Stream s) {
    const int H = static_cast<int>(heads);
    if (wide || rows >= 64u) {
        const dim3 grid(rows, heads);
        tf_glm_kda_prep<<<grid, dim3(512), 0, s>>>(
            H, reinterpret_cast<const __nv_bfloat16*>(p), static_cast<int>(p_stride),
            static_cast<int>(b_off), reinterpret_cast<const __nv_bfloat16*>(ka),
            static_cast<int>(a_stride), reinterpret_cast<const __nv_bfloat16*>(conv_state),
            reinterpret_cast<const float*>(conv_w), reinterpret_cast<const float*>(a_log),
            reinterpret_cast<const float*>(dt_bias), lower,
            reinterpret_cast<float*>(q_tmp), reinterpret_cast<float*>(k_save),
            reinterpret_cast<__nv_bfloat16*>(v_save), reinterpret_cast<float*>(g_save),
            reinterpret_cast<float*>(b_save));
        tf_glm_kda_step<<<dim3(heads, 4u), dim3(256), 0, s>>>(
            H, reinterpret_cast<const float*>(state_in), reinterpret_cast<const float*>(q_tmp),
            reinterpret_cast<const float*>(k_save), reinterpret_cast<const __nv_bfloat16*>(v_save),
            reinterpret_cast<const float*>(g_save), reinterpret_cast<const float*>(b_save),
            static_cast<int>(rows), reinterpret_cast<__nv_bfloat16*>(y_tmp),
            reinterpret_cast<float*>(state_out));
        tf_glm_kda_out<<<grid, dim3(128), 0, s>>>(
            H, reinterpret_cast<const __nv_bfloat16*>(y_tmp),
            reinterpret_cast<const __nv_bfloat16*>(kg), static_cast<int>(g_stride),
            reinterpret_cast<const __nv_bfloat16*>(norm_w), eps,
            reinterpret_cast<__nv_bfloat16*>(out));
        return;
    }
    tf_glm_kda_chain<<<dim3(heads), dim3(1024), 0, s>>>(
        H, reinterpret_cast<const __nv_bfloat16*>(p), static_cast<int>(p_stride),
        static_cast<int>(b_off), reinterpret_cast<const __nv_bfloat16*>(ka),
        static_cast<int>(a_stride), reinterpret_cast<const __nv_bfloat16*>(kg),
        static_cast<int>(g_stride), reinterpret_cast<const __nv_bfloat16*>(conv_state),
        reinterpret_cast<const float*>(conv_w), reinterpret_cast<const float*>(state_in),
        reinterpret_cast<const float*>(a_log), reinterpret_cast<const float*>(dt_bias),
        reinterpret_cast<const __nv_bfloat16*>(norm_w), eps, lower, static_cast<int>(rows),
        reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<float*>(state_out),
        reinterpret_cast<float*>(k_save), reinterpret_cast<__nv_bfloat16*>(v_save),
        reinterpret_cast<float*>(g_save), reinterpret_cast<float*>(b_save));
}

void launch_kda_replay_layers(uint32_t n_layers, uint32_t heads, uint64_t state_in,
                              size_t state_stride, uint64_t k_save, uint64_t v_save,
                              uint64_t g_save, uint64_t b_save, size_t kv_stride,
                              size_t b_stride, uint32_t rows, uint64_t state_out, Stream s) {
    tf_glm_kda_replay_layers<<<dim3(n_layers * heads), dim3(1024), 0, s>>>(
        static_cast<int>(heads), reinterpret_cast<const float*>(state_in), state_stride,
        reinterpret_cast<const float*>(k_save), reinterpret_cast<const __nv_bfloat16*>(v_save),
        reinterpret_cast<const float*>(g_save), reinterpret_cast<const float*>(b_save),
        kv_stride, b_stride, static_cast<int>(rows), reinterpret_cast<float*>(state_out));
}

}  // namespace bf::glm5
