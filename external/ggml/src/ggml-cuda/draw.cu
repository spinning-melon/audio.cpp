#include "draw.cuh"

// Both kernels give a row to a block of 8 warps, a thread a run of neighbouring columns.
static constexpr int DRAW_WARPS   = 8;
static constexpr int DRAW_THREADS = DRAW_WARPS*WARP_SIZE;

static __device__ __forceinline__ float draw_block_sum(float x, float * __restrict__ warps) {
    warps[threadIdx.y] = warp_reduce_sum(x);
    __syncthreads();
    x = 0.0f;
    for (int w = 0; w < DRAW_WARPS; ++w) {
        x += warps[w];
    }
    __syncthreads();
    return x;
}

static __global__ void top_k_soft_max_f32(
        const float * __restrict__ x, float * __restrict__ dst, const int64_t stride, const int n, const int k, const float scale) {
    extern __shared__ uint32_t keys[]; // a score as an integer that sorts the same way
    __shared__ int   counts[DRAW_WARPS];
    __shared__ float warps[DRAW_WARPS];

    x   += blockIdx.x*stride;
    dst += (int64_t) blockIdx.x*n;
    const int first = threadIdx.y*WARP_SIZE + threadIdx.x;

    float largest = -INFINITY;
    for (int i = first; i < n; i += DRAW_THREADS) {
        const float    xi   = x[i]*scale;
        const uint32_t bits = __float_as_uint(xi);
        keys[i] = bits & 0x80000000u ? ~bits : bits | 0x80000000u;
        largest = fmaxf(largest, xi);
    }
    warps[threadIdx.y] = warp_reduce_max(largest);
    __syncthreads();
    for (int w = 0; w < DRAW_WARPS; ++w) {
        largest = fmaxf(largest, warps[w]);
    }
    __syncthreads();

    // The best k are those above the smallest bar that at most k scores are above.
    uint32_t bar = 0, high = k < n ? 0xFFFFFFFFu : 0;
    while (bar < high) {
        const uint32_t middle = bar + (high - bar)/2;
        int above = 0;
        for (int i = first; i < n; i += DRAW_THREADS) {
            above += keys[i] > middle;
        }
        counts[threadIdx.y] = warp_reduce_sum(above);
        __syncthreads();
        above = 0;
        for (int w = 0; w < DRAW_WARPS; ++w) {
            above += counts[w];
        }
        __syncthreads();
        if (above <= k) {
            high = middle;
        } else {
            bar = middle + 1;
        }
    }

    float sum = 0.0f;
    for (int i = first; i < n; i += DRAW_THREADS) {
        sum += keys[i] > bar || k >= n ? expf(x[i]*scale - largest) : 0.0f;
    }
    sum = draw_block_sum(sum, warps);
    for (int i = first; i < n; i += DRAW_THREADS) {
        dst[i] = keys[i] > bar || k >= n ? expf(x[i]*scale - largest)/sum : 0.0f;
    }
}

void ggml_cuda_op_top_k_soft_max(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const dim3 block(WARP_SIZE, DRAW_WARPS, 1);
    cudaStream_t stream = ctx.stream();
    top_k_soft_max_f32<<<x->ne[1], block, x->ne[0]*sizeof(uint32_t), stream>>>(
        (const float *) x->data, (float *) dst->data, x->nb[1]/sizeof(float), x->ne[0],
        ggml_get_op_params_i32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

static __global__ void draw_f32(
        const float * __restrict__ chance, const float * __restrict__ minus, const float * __restrict__ number,
        int32_t * __restrict__ dst, const int64_t number_stride, const int n, const int minus_rows) {
    __shared__ float warps[DRAW_WARPS];
    __shared__ int   found[DRAW_WARPS];

    const int row   = blockIdx.x;
    const int run   = (n + DRAW_THREADS - 1)/DRAW_THREADS;
    const int first = (threadIdx.y*WARP_SIZE + threadIdx.x)*run;
    const int last  = min(first + run, n);

    const auto at = [&](const int i) {
        const float c = chance[(int64_t) row*n + i];
        return row < minus_rows ? fmaxf(c - minus[(int64_t) row*n + i], 0.0f) : c;
    };

    float own = 0.0f;
    for (int i = first; i < last; ++i) {
        own += at(i);
    }
    float sum = warp_prefix_inclusive_sum(own) - own;
    warps[threadIdx.y] = __shfl_sync(0xFFFFFFFF, sum + own, WARP_SIZE - 1, WARP_SIZE);
    __syncthreads();
    float whole = 0.0f;
    for (int w = 0; w < DRAW_WARPS; ++w) {
        sum   += w < threadIdx.y ? warps[w] : 0.0f;
        whole += warps[w];
    }

    // Rounding can leave the last running sum short of the bar: then it is the last column with a chance. Both are the
    // smallest number found here, the second counted down from beyond the first.
    const float bar = whole*number[row*number_stride];
    int mine = 2*n;
    for (int i = first; i < last; ++i) {
        const float c = at(i);
        sum += c;
        if (c > 0.0f) {
            mine = min(mine, sum > bar ? i : 2*n - 1 - i);
        }
    }
    for (int offset = WARP_SIZE/2; offset > 0; offset /= 2) {
        mine = min(mine, __shfl_xor_sync(0xFFFFFFFF, mine, offset, WARP_SIZE));
    }
    found[threadIdx.y] = mine;
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        for (int w = 1; w < DRAW_WARPS; ++w) {
            mine = min(mine, found[w]);
        }
        dst[row] = mine < n ? mine : mine < 2*n ? 2*n - 1 - mine : 0;
    }
}

void ggml_cuda_op_draw(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * chance = dst->src[0];
    const ggml_tensor * number = dst->src[1];
    const ggml_tensor * minus  = dst->src[2];
    const dim3 block(WARP_SIZE, DRAW_WARPS, 1);
    cudaStream_t stream = ctx.stream();
    draw_f32<<<chance->ne[1], block, 0, stream>>>(
        (const float *) chance->data, minus ? (const float *) minus->data : nullptr, (const float *) number->data,
        (int32_t *) dst->data, number->nb[1]/sizeof(float), chance->ne[0], minus ? minus->ne[1] : 0);
}
