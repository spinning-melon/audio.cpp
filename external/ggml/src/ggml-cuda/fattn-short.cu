// The matrix kernel again, taking 32 rows of K and V at a time: for a cache that never holds more, where the usual 128
// would be mostly padding. Zeros add nothing, so the results have the same bits.
#define GGML_CUDA_FATTN_SHORT
#define ggml_cuda_flash_attn_ext_mma_f16_case ggml_cuda_flash_attn_ext_mma_f16_short_case
#include "fattn-mma-f16.cuh"
#include "fattn.cuh"

DECL_FATTN_MMA_F16_CASE(128, 128,  8, 1);
DECL_FATTN_MMA_F16_CASE(128, 128, 16, 1);

bool ggml_cuda_flash_attn_ext_is_short(const ggml_tensor * dst, int cc) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    return cc >= GGML_CUDA_CC_AMPERE && Q->ne[0] == 128 && V->ne[0] == 128 && Q->ne[1] <= 16 && K->ne[1] <= 32 &&
        ggml_get_op_params_f32(dst, 1) == 0.0f && ggml_get_op_params_f32(dst, 2) == 0.0f;
}

void ggml_cuda_flash_attn_ext_short(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->src[0]->ne[1] <= 8) {
        ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 8, 1>(ctx, dst);
    } else {
        ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 16, 1>(ctx, dst);
    }
}
