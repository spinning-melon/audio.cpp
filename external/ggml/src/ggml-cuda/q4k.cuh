#pragma once

#include "common.cuh"

// Products of a Q4_K matrix and 5 to 24 columns, for the shapes of a small decoder. They read the weights straight into
// the tensor cores' operands, a warp for 16 rows, and make every sum in the order the stream-k kernel and its merge pass
// make it on the GPU in use, so the bits are the same. What follows the product runs in the same kernel.

// Whether these kernels can multiply weights by x, and turn the product into its SwiGLU.
bool ggml_cuda_q4k_fits(const ggml_tensor * weights, const ggml_tensor * x);
bool ggml_cuda_q4k_fits_swiglu(const ggml_tensor * weights, const ggml_tensor * x);

// blocks: x as block_q8_1_mmq. stride: from a column of dst to the next, in floats.
void ggml_cuda_q4k_mul_mat(const ggml_tensor * weights, const void * blocks, int columns, float * dst, int64_t stride, cudaStream_t stream);

// How many blocks to allocate for x: the kernels read its columns by eight, so up to seven behind the last.
static inline int64_t ggml_cuda_q4k_blocks(const int64_t rows, const int64_t columns) {
    return rows/128*columns + 7;
}

// The rows of weights are gate and up in halves: writes their bf16-reference SwiGLU as block_q8_1_mmq.
void ggml_cuda_q4k_mul_mat_swiglu(const ggml_tensor * weights, const void * blocks, int columns, void * dst_blocks, cudaStream_t stream);

struct ggml_cuda_q4k_qkv {
    int q_heads, k_heads, steps;                     // a head is 128 rows; steps: positions of a lane
    float * q; int64_t q_head, q_step, q_lane;       // strides in elements
    half * k; int64_t k_stride; const int32_t * k_rows;
    half * v; int64_t v_stride; const int32_t * v_rows;
    const int32_t * pos; const float * freq_factors;
    float freq_scale, ext_factor, attn_factor, theta_scale, corr_low, corr_high;
};

// The rows of weights are Q, K and V: rounds them to bf16, turns Q and K by the rotary, rounds again, and writes Q in the
// attention's order, K and V to their rows of the cache.
void ggml_cuda_q4k_mul_mat_qkv(const ggml_tensor * weights, const void * blocks, int columns, const ggml_cuda_q4k_qkv & to, cudaStream_t stream);
