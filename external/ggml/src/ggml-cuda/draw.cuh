#include "common.cuh"

void ggml_cuda_op_top_k_soft_max(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_draw(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_block_verify(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
