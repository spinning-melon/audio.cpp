#pragma once

#include "common.cuh"

// Products of a Q4_K matrix and 3 to 24 columns, for the shapes of a small decoder. They read the weights straight into
// the tensor cores' operands, a warp for 16 rows, and make every sum in the order the stream-k kernel and its merge pass
// make it on the GPU in use, so the bits are the same.

// Whether these kernels can multiply weights by x.
bool ggml_cuda_q4k_fits(const ggml_tensor * weights, const ggml_tensor * x);

// blocks: x as block_q8_1_mmq. stride: from a column of dst to the next, in floats.
void ggml_cuda_q4k_mul_mat(const ggml_tensor * weights, const void * blocks, int columns, float * dst, int64_t stride, cudaStream_t stream);
