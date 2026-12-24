#include "q4k.cuh"
#include "convert.cuh"
#include "ggml-backend-impl.h"
#include "mmq.cuh"
#include "rope.cuh"
#include "unary.cuh"

static constexpr int Q4K_TILE = 128; // rows; the unit of ggml's stream-k split is 256 columns of a tile

// The 4-bit values and scales a thread holds of 256 columns: of row g and row g + 8 of its warp's 16.
struct q4k_unit {
    int  a[16];
    int4 h0, h1;
};

static __device__ __forceinline__ void q4k_load(q4k_unit & u, const block_q4_K * r0, const block_q4_K * r1, const int q) {
    u.h0 = *(const int4 *) r0;
    u.h1 = *(const int4 *) r1;
    const int * p0 = (const int *) r0->qs + q;
    const int * p1 = (const int *) r1->qs + q;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        u.a[i]     = p0[4*i];
        u.a[8 + i] = p1[4*i];
    }
}

static __device__ __forceinline__ void q4k_scales(half2 (&dm)[8], const int4 & h) {
    const int sc[3] = { h.y, h.z, h.w };
    half2 base;
    memcpy(&base, &h.x, sizeof(base));
    base = base*make_half2(1.0f, -1.0f);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int s32 = unpack_scales_q45_K(sc, k);
        const int m32 = unpack_scales_q45_K(sc, k + 2);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            dm[4*k + l] = base*make_half2((s32 >> 8*l) & 0xFF, (m32 >> 8*l) & 0xFF);
        }
    }
}

// The tensor cores start from the bits of this float, so that what they give, read as a float, is it plus the sum: a
// subtraction instead of a conversion, of which an SM makes few in a clock. Exact for sums below 2^22.
static constexpr float Q4K_START = 12582912.0f;

static __device__ __forceinline__ void q4k_mma(float (&sums)[4], int a0, int a1, int a2, int a3, int b0, int b1) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const int start = __float_as_int(Q4K_START);
    int c[4];
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(start), "r"(start), "r"(start), "r"(start));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sums[i] = __int_as_float(c[i]) - Q4K_START;
    }
#else
    GGML_UNUSED_VARS(sums, a0, a1, a2, a3, b0, b1);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
}

// Adds 256 columns of x to a thread's sums. sum[4*t + 2*r + c]: row g + 8*r, column 8*t + 2*q + c.
template <int T8>
static __device__ __forceinline__ void q4k_add(
        float (&sum)[4*T8], const q4k_unit & u, const int * y, const int ncols, const int g, const int q) {
    constexpr int stride = sizeof(block_q8_1_mmq)/sizeof(int);
    half2 d0[8], d1[8];
    q4k_scales(d0, u.h0);
    q4k_scales(d1, u.h1);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int p = s/2, shift = 4*(s & 1);
        const float2 m0 = __half22float2(d0[s]);
        const float2 m1 = __half22float2(d1[s]);
        const int a0 = (u.a[2*p + 0] >> shift) & 0x0F0F0F0F;
        const int a2 = (u.a[2*p + 1] >> shift) & 0x0F0F0F0F;
        const int a1 = (u.a[2*p + 8] >> shift) & 0x0F0F0F0F;
        const int a3 = (u.a[2*p + 9] >> shift) & 0x0F0F0F0F;
        const int * blocks = y + (s/4)*ncols*stride;
#pragma unroll
        for (int t = 0; t < T8; ++t) {
            const int * qs = blocks + (8*t + g)*stride + 4 + 8*(s & 3) + q;
            float c[4];
            q4k_mma(c, a0, a1, a2, a3, qs[0], qs[4]);
            const half2 * ds = (const half2 *) (blocks + (8*t + 2*q)*stride + (s & 3));
            const float2 e0 = __half22float2(ds[0]);
            const float2 e1 = __half22float2(ds[stride]);
            sum[4*t + 0] += m0.x*e0.x*c[0];
            sum[4*t + 0] += m0.y*e0.y;
            sum[4*t + 1] += m0.x*e1.x*c[1];
            sum[4*t + 1] += m0.y*e1.y;
            sum[4*t + 2] += m1.x*e0.x*c[2];
            sum[4*t + 2] += m1.y*e0.y;
            sum[4*t + 3] += m1.x*e1.x*c[3];
            sum[4*t + 3] += m1.y*e1.y;
        }
    }
}

// Where the stream-k kernel cuts a sum: at the first unit of each of its blocks. What came before a cut is added at the end.
struct q4k_split {
    int units, blocks;
    __device__ __forceinline__ bool at(const int unit) const {
        return (unit*blocks + units - 1)/units*units/blocks == unit;
    }
    // Whether cuts are at least a row of 1024 columns apart.
    bool is_large() const {
        return units >= 4*blocks;
    }
};

// Rows of 1024 columns: a warp makes 16 of them by itself. A small matrix is asked for all at once: its product is over
// after the first answers from memory. A large one keeps the memory busy anyway, so registers are worth more; its rows
// have one cut at most.
template <int T8, bool large>
static __device__ __forceinline__ void q4k_sum_1024(
        float (&sum)[4*T8], const block_q4_K * x, const int * y, const int row, const int ncols, const q4k_split split) {
    constexpr int K = 4, CUTS = large ? 1 : K - 1;
    constexpr int stride = sizeof(block_q8_1_mmq)/sizeof(int);
    const int g = (threadIdx.x & 31) >> 2, q = threadIdx.x & 3, first = row/Q4K_TILE*K;
    const block_q4_K * r0 = x + (int64_t) (row + g)*K;
    const block_q4_K * r1 = r0 + 8*K;
    float before[CUTS][4*T8] = {};
    q4k_unit units[K];
#pragma unroll
    for (int u = 0; u < (large ? 1 : K); ++u) {
        q4k_load(units[u], r0 + u, r1 + u, q);
    }
#pragma unroll
    for (int l = 0; l < 4*T8; ++l) {
        sum[l] = 0.0f;
    }
#pragma unroll
    for (int u = 0; u < K; ++u) {
        if (large && u + 1 < K) {
            q4k_load(units[u + 1], r0 + u + 1, r1 + u + 1, q);
        }
        if (u > 0 && split.at(first + u)) {
#pragma unroll
            for (int l = 0; l < 4*T8; ++l) {
                before[large ? 0 : u - 1][l] = sum[l];
                sum[l] = 0.0f;
            }
        }
        q4k_add<T8>(sum, units[u], y + 2*u*ncols*stride, ncols, g, q);
    }
#pragma unroll
    for (int l = 0; l < 4*T8; ++l) {
        float earlier = before[CUTS - 1][l];
#pragma unroll
        for (int c = CUTS - 2; c >= 0; --c) {
            earlier += before[c][l];
        }
        sum[l] += earlier;
    }
}

// The column of sum[l].
static __device__ __forceinline__ int q4k_column(const int l) {
    return 8*(l/4) + 2*(threadIdx.x & 3) + (l & 1);
}

template <int T8>
static __device__ __forceinline__ void q4k_store(const float (&sum)[4*T8], float * dst, const int row, const int ncols, const int64_t stride) {
#pragma unroll
    for (int l = 0; l < 4*T8; ++l) {
        const int j = q4k_column(l);
        if (j < ncols) {
            dst[j*stride + row + ((threadIdx.x & 31) >> 2) + 8*((l & 3)/2)] = sum[l];
        }
    }
}

template <int T8, bool large>
__launch_bounds__(128, 1)
static __global__ void q4k_mul_mat_1024(
        const block_q4_K * __restrict__ x, const int * __restrict__ y, float * __restrict__ dst,
        const int ncols, const int64_t stride, const q4k_split split) {
    const int row = 16*(4*blockIdx.x + threadIdx.x/32);
    float sum[4*T8];
    q4k_sum_1024<T8, large>(sum, x, y, row, ncols, split);
    q4k_store<T8>(sum, dst, row, ncols, stride);
}

// Longer rows: a block makes 16, each warp the sum between two cuts.
static constexpr int Q4K_PIECES = 6;

template <int T8>
__launch_bounds__(32*Q4K_PIECES, 1)
static __global__ void q4k_mul_mat_long(
        const block_q4_K * __restrict__ x, const int * __restrict__ y, float * __restrict__ dst,
        const int k, const int ncols, const int64_t stride, const q4k_split split) {
    constexpr int ystride = sizeof(block_q8_1_mmq)/sizeof(int);
    __shared__ float pieces[Q4K_PIECES][4*T8][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int row = 16*blockIdx.x, first = row/Q4K_TILE*k;

    int from = 0, to = k, count = 1;
    for (int u = 1; u < k; ++u) {
        if (split.at(first + u)) {
            from = count == warp ? u : from;
            to   = count == warp + 1 ? u : to;
            ++count;
        }
    }
    float sum[4*T8] = {};
    if (warp < count) {
        const block_q4_K * r0 = x + (int64_t) (row + g)*k;
        const block_q4_K * r1 = r0 + 8*k;
        q4k_unit now, next;
        q4k_load(next, r0 + from, r1 + from, q);
        for (int u = from; u < to; ++u) {
            now = next;
            if (u + 1 < to) {
                q4k_load(next, r0 + u + 1, r1 + u + 1, q);
            }
            q4k_add<T8>(sum, now, y + 2*u*ncols*ystride, ncols, g, q);
        }
#pragma unroll
        for (int l = 0; l < 4*T8; ++l) {
            pieces[warp][l][lane] = sum[l];
        }
    }
    __syncthreads();
    if (warp > 0) {
        return;
    }
#pragma unroll
    for (int l = 0; l < 4*T8; ++l) {
        float before = 0.0f;
        for (int p = count - 2; p >= 0; --p) {
            before += pieces[p][l][lane];
        }
        sum[l] = pieces[count - 1][l][lane] + before;
    }
    q4k_store<T8>(sum, dst, row, ncols, stride);
}

// A block makes 32 values of the SwiGLU: warps 0 and 1 read their gate rows, 2 and 3 the up rows, 16 each.
template <int T8>
__launch_bounds__(128, 1)
static __global__ void q4k_mul_mat_swiglu(
        const block_q4_K * __restrict__ x, const int * __restrict__ y, block_q8_1_mmq * __restrict__ dst,
        const int half_rows, const int ncols, const q4k_split split) {
    constexpr int N = 4*T8;
    __shared__ float upper[2][N][32];
    __shared__ float tops[2][8*T8];
    __shared__ int   sums[2][8*T8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, pair = warp & 1;
    const bool up = warp >> 1;
    const int row = 32*blockIdx.x + 16*pair;

    float value[N];
    q4k_sum_1024<T8, true>(value, x, y, row + (up ? half_rows : 0), ncols, split);
    if (up) {
#pragma unroll
        for (int l = 0; l < N; ++l) {
            upper[pair][l][lane] = value[l];
        }
    }
    __syncthreads();
    if (up) {
        return;
    }
#pragma unroll
    for (int l = 0; l < N; ++l) {
        value[l] = ggml_cuda_swiglu_round_bf16(value[l], upper[pair][l][lane]);
    }

    // As quantize_mmq_q8_1: a scale for the 32 values, and the sum of what they were rounded to.
    float top[2*T8];
#pragma unroll
    for (int c = 0; c < 2*T8; ++c) {
        const int l = 4*(c/2) + (c & 1);
        top[c] = fmaxf(fabsf(value[l]), fabsf(value[l + 2]));
#pragma unroll
        for (int offset = 16; offset > 2; offset >>= 1) {
            top[c] = fmaxf(top[c], __shfl_xor_sync(0xFFFFFFFF, top[c], offset));
        }
        if (g == 0) {
            tops[pair][q4k_column(l)] = top[c];
        }
    }
    __barrier_sync_count(1, 64);
    dst += row/Q4K_TILE*ncols;
    int total[2*T8];
#pragma unroll
    for (int c = 0; c < 2*T8; ++c) {
        const int l = 4*(c/2) + (c & 1), j = q4k_column(l);
        top[c] = fmaxf(top[c], tops[1 - pair][j]);
        const float d_inv = 127.0f/top[c];
        const int8_t lo = roundf(value[l]*d_inv);
        const int8_t hi = roundf(value[l + 2]*d_inv);
        if (j < ncols) {
            dst[j].qs[row%Q4K_TILE + g]     = lo;
            dst[j].qs[row%Q4K_TILE + g + 8] = hi;
        }
        total[c] = lo + hi;
#pragma unroll
        for (int offset = 16; offset > 2; offset >>= 1) {
            total[c] += __shfl_xor_sync(0xFFFFFFFF, total[c], offset);
        }
        if (g == 0) {
            sums[pair][j] = total[c];
        }
    }
    __barrier_sync_count(2, 64);
    if (pair != 0 || g != 0) {
        return;
    }
#pragma unroll
    for (int c = 0; c < 2*T8; ++c) {
        const int j = q4k_column(4*(c/2) + (c & 1));
        if (j < ncols) {
            const float d_inv = 127.0f/top[c];
            dst[j].ds4[row%Q4K_TILE/32] = make_half2(1.0f/d_inv, (total[c] + sums[1][j])*(top[c]/127.0f));
        }
    }
}

// A block makes 32 of the 64 pairs of rows the rotary turns in one head: warps 0 and 1 the lower rows, 2 and 3 those 64 on.
template <int T8>
__launch_bounds__(128, 1)
static __global__ void q4k_mul_mat_qkv(
        const block_q4_K * __restrict__ x, const int * __restrict__ y, const ggml_cuda_q4k_qkv to, const int ncols, const q4k_split split) {
    constexpr int N = 4*T8;
    __shared__ float upper[2][N][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, pair = warp & 1;
    const bool up = warp >> 1;
    const int head = blockIdx.x >> 1, at = 32*(blockIdx.x & 1) + 16*pair + (lane >> 2);

    float value[N];
    q4k_sum_1024<T8, false>(value, x, y, Q4K_TILE*head + (up ? 64 : 0) + 32*(blockIdx.x & 1) + 16*pair, ncols, split);
#pragma unroll
    for (int l = 0; l < N; ++l) {
        value[l] = ggml_cuda_round_bf16(value[l]);
    }
    if (head >= to.q_heads + to.k_heads) {
#pragma unroll
        for (int l = 0; l < N; ++l) {
            const int j = q4k_column(l);
            if (j < ncols) {
                to.v[to.v_rows[j]*to.v_stride + Q4K_TILE*(head - to.q_heads - to.k_heads) + (up ? 64 : 0) + at + 8*((l & 3)/2)] = value[l];
            }
        }
        return;
    }
    if (up) {
#pragma unroll
        for (int l = 0; l < N; ++l) {
            upper[pair][l][lane] = value[l];
        }
    }
    __syncthreads();
    if (up) {
        return;
    }
#pragma unroll
    for (int l = 0; l < N; ++l) {
        const int j = q4k_column(l), d = at + 8*((l & 3)/2);
        if (j >= ncols) {
            continue;
        }
        const int step = j%to.steps, line = j/to.steps;
        const float theta = to.pos[step]*powf(to.theta_scale, (float) d)/(to.freq_factors ? to.freq_factors[d] : 1.0f);
        float cos_theta, sin_theta;
        rope_yarn<true>(theta, to.freq_scale, { to.corr_low, to.corr_high }, 2*d, to.ext_factor, to.attn_factor, cos_theta, sin_theta);
        const float x0 = value[l], x1 = upper[pair][l][lane];
        const float y0 = ggml_cuda_round_bf16(x0*cos_theta - x1*sin_theta);
        const float y1 = ggml_cuda_round_bf16(x0*sin_theta + x1*cos_theta);
        if (head < to.q_heads) {
            float * q = to.q + head*to.q_head + step*to.q_step + line*to.q_lane + d;
            q[0]  = y0;
            q[64] = y1;
        } else {
            half * k = to.k + to.k_rows[j]*to.k_stride + Q4K_TILE*(head - to.q_heads) + d;
            k[0]  = y0;
            k[64] = y1;
        }
    }
}

// Tiles of 8 columns as a template argument.
template <typename F>
static void q4k_with_tiles(const int columns, F && launch) {
    if (columns <= 8) {
        launch(std::integral_constant<int, 1>{});
    } else if (columns <= 16) {
        launch(std::integral_constant<int, 2>{});
    } else {
        launch(std::integral_constant<int, 3>{});
    }
}

static q4k_split q4k_split_of(const ggml_tensor * weights) {
    const auto & device = ggml_cuda_info().devices[ggml_cuda_get_device()];
    const int tiles = weights->ne[1]/Q4K_TILE;
    return { int(tiles*(weights->ne[0]/QK_K)), mmq_get_stream_k_blocks(tiles, device.nsm, device.cc) };
}

bool ggml_cuda_q4k_fits(const ggml_tensor * weights, const ggml_tensor * x) {
    const auto & device = ggml_cuda_info().devices[ggml_cuda_get_device()];
    const int64_t columns = ggml_nrows(x), k = weights->ne[0]/QK_K;
    if (weights->type != GGML_TYPE_Q4_K || !ampere_mma_available(device.cc) ||
        columns <= 4 || columns > 24 || x->ne[2] != 1 || x->ne[3] != 1 || weights->ne[2] != 1 || weights->ne[3] != 1 ||
        !ggml_is_contiguous(weights) || weights->ne[1] % Q4K_TILE != 0 ||
        ggml_backend_buffer_get_usage(weights->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    // No row may be cut into more pieces than the kernels have room for.
    const q4k_split split = q4k_split_of(weights);
    return k == 4 || (k > 4 && k <= 32 && k*split.blocks <= (Q4K_PIECES - 1)*(int64_t) split.units);
}

bool ggml_cuda_q4k_fits_swiglu(const ggml_tensor * weights, const ggml_tensor * x) {
    return ggml_cuda_q4k_fits(weights, x) && weights->ne[0] == 1024 && weights->ne[1] % (2*Q4K_TILE) == 0 && q4k_split_of(weights).is_large();
}

void ggml_cuda_q4k_mul_mat(const ggml_tensor * weights, const void * blocks, const int columns, float * dst, const int64_t stride, cudaStream_t stream) {
    const auto * x = (const block_q4_K *) weights->data;
    const auto * y = (const int *) blocks;
    const q4k_split split = q4k_split_of(weights);
    const int k = weights->ne[0]/QK_K, rows = weights->ne[1];
    q4k_with_tiles(columns, [&](auto tiles) {
        constexpr int T8 = decltype(tiles)::value;
        if (k == 4) {
            const auto kernel = split.is_large() ? q4k_mul_mat_1024<T8, true> : q4k_mul_mat_1024<T8, false>;
            kernel<<<rows/64, 128, 0, stream>>>(x, y, dst, columns, stride, split);
        } else {
            q4k_mul_mat_long<T8><<<rows/16, 32*Q4K_PIECES, 0, stream>>>(x, y, dst, k, columns, stride, split);
        }
    });
}

void ggml_cuda_q4k_mul_mat_swiglu(const ggml_tensor * weights, const void * blocks, const int columns, void * dst_blocks, cudaStream_t stream) {
    q4k_with_tiles(columns, [&](auto tiles) {
        q4k_mul_mat_swiglu<decltype(tiles)::value><<<weights->ne[1]/64, 128, 0, stream>>>(
            (const block_q4_K *) weights->data, (const int *) blocks, (block_q8_1_mmq *) dst_blocks, weights->ne[1]/2, columns, q4k_split_of(weights));
    });
}

void ggml_cuda_q4k_mul_mat_qkv(const ggml_tensor * weights, const void * blocks, const int columns, const ggml_cuda_q4k_qkv & to, cudaStream_t stream) {
    q4k_with_tiles(columns, [&](auto tiles) {
        q4k_mul_mat_qkv<decltype(tiles)::value><<<weights->ne[1]/64, 128, 0, stream>>>(
            (const block_q4_K *) weights->data, (const int *) blocks, to, columns, q4k_split_of(weights));
    });
}
