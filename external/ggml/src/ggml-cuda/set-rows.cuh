#pragma once

#include "common.cuh"

#define CUDA_SET_ROWS_BLOCK_SIZE 256

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// SET_ROWS whose rows are the ROUND_BF16 of this tensor, in one kernel (i32 slots, f16 dst).
void ggml_cuda_op_set_rows_round_bf16(ggml_backend_cuda_context & ctx, const ggml_tensor * unrounded, ggml_tensor * dst);
