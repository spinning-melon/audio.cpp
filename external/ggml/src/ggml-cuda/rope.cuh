#include "common.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * set_rows);

// ROPE (neox, f32) with the ROUND_BF16 after it folded in, and the one before it when round_input. The result goes to
// dst with dst's strides, or to the rows of set_rows (i32 slots).
void ggml_cuda_op_rope_round_bf16(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * set_rows, bool round_input);
