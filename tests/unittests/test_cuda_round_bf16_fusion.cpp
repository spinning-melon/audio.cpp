#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include "engine/framework/core/backend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

// Checks that the CUDA kernels which fold GGML_UNARY_OP_ROUND_BF16 into the
// preceding op (RMS_NORM*w, residual ADD, bf16-reference SwiGLU) are bit-identical
// to the unfused node-by-node evaluation. Marking an intermediate as an output
// disables the fusion, which gives the reference result on the same backend.
// The fusions along a decoder layer (heads split, rotary, cache write, residual sum,
// quantized multiply) are checked on a whole layer, with the fusion on and off.
// Attention that is told how many rows of its cache are filled must not depend on the others, nor on how many there are.

namespace {
enum class Pattern { RmsNormMul, Add, SwiGlu };

std::vector<float> values(size_t count, float scale, float phase, bool exceptional) {
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) {
        out[i] = std::sin(float(i) * 0.37f + phase) * scale;
    }
    if (exceptional && count >= 10) {
        out[0] = 0.0f;
        out[1] = -0.0f;
        out[2] = std::numeric_limits<float>::infinity();
        out[3] = -std::numeric_limits<float>::infinity();
        out[4] = std::numeric_limits<float>::quiet_NaN();
        out[5] = std::numeric_limits<float>::denorm_min();
        out[6] = 1.0e-30f;
        out[7] = 3.0e38f;
        out[8] = 1.00390625f;   // exactly halfway between two bf16 values
        out[9] = -65504.5f;
    }
    return out;
}

std::vector<float> run(ggml_backend_t backend, Pattern pattern, int width, int rows, bool reference) {
    ggml_context * ctx = ggml_init({4 * 1024 * 1024, nullptr, true});
    if (!ctx) throw std::runtime_error("context allocation failed");
    std::vector<ggml_tensor *> inputs;
    std::vector<std::vector<float>> data;
    ggml_tensor * output = nullptr;
    auto input = [&](ggml_tensor * t, float scale, float phase, bool exceptional = true) {
        ggml_set_input(t);
        inputs.push_back(t);
        data.push_back(values(static_cast<size_t>(ggml_nelements(t)), scale, phase, exceptional));
        return t;
    };
    if (pattern == Pattern::RmsNormMul) {
        // Keep the normalized rows finite so the row scale itself is meaningful.
        auto * x = input(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows), 4.0f, 0.1f, false);
        auto * w = input(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width), 1.5f, 0.7f);
        auto * mul = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), w);
        if (reference) ggml_set_output(mul);
        output = ggml_round_bf16(ctx, mul);
    } else if (pattern == Pattern::Add) {
        auto * a = input(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows), 9.0f, 0.2f);
        auto * b = input(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows), 3.0f, 1.3f);
        auto * sum = ggml_add(ctx, a, b);
        if (reference) ggml_set_output(sum);
        output = ggml_round_bf16(ctx, sum);
    } else {
        // Packed [gate | up] rows, as produced by a fused gate_up projection.
        auto * packed = input(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * width, rows), 6.0f, 0.4f);
        auto * gate = ggml_view_2d(ctx, packed, width, rows, packed->nb[1], 0);
        auto * up = ggml_view_2d(ctx, packed, width, rows, packed->nb[1], width * sizeof(float));
        auto * silu = ggml_round_bf16(ctx, ggml_silu(ctx, ggml_round_bf16(ctx, gate)));
        if (reference) ggml_set_output(silu);
        output = ggml_round_bf16(ctx, ggml_mul(ctx, silu, ggml_round_bf16(ctx, up)));
    }
    ggml_set_output(output);
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, output);
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(alloc, graph)) throw std::runtime_error("graph allocation failed");

    for (int repeat = 0; repeat < 3; ++repeat) {
        // The graph allocator may reuse input storage for intermediates.
        for (size_t i = 0; i < inputs.size(); ++i) {
            ggml_backend_tensor_set(inputs[i], data[i].data(), 0, data[i].size() * sizeof(float));
        }
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("CUDA graph failed");
    }
    ggml_backend_synchronize(backend);
    std::vector<float> result(static_cast<size_t>(ggml_nelements(output)));
    ggml_backend_tensor_get(output, result.data(), 0, result.size() * sizeof(float));

    // Clear captured graph resources before freeing the allocator/context.
    auto device = ggml_backend_get_device(backend);
    auto reg = ggml_backend_dev_backend_reg(device);
    auto clear = reinterpret_cast<void (*)(ggml_backend_t, ggml_cgraph *)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_clear_graph"));
    if (clear) clear(backend, graph);
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    return result;
}

struct Layer {
    int  steps;
    int  lanes;
    bool qk_norm;
    bool lane_positions;  // a position per lane (one step each) instead of one per step
    int  rows = 32;       // of the cache
    int  held = 7;        // by the cache before the first step
    bool filled = false;  // whether attention is told where the filled rows end
};

// Made once for each shape: packing takes longer than all the layers.
const std::vector<char> & packed_weights(int64_t columns, int64_t rows) {
    static std::map<std::pair<int64_t, int64_t>, std::vector<char>> made;
    auto & packed = made[{columns, rows}];
    if (packed.empty()) {
        const auto v = values(static_cast<size_t>(columns * rows), 0.05f, float(rows), false);
        packed.resize(ggml_row_size(GGML_TYPE_Q4_K, columns) * rows);
        const int64_t part = 128;
        std::vector<std::thread> threads;
        std::atomic<int64_t> next{0};
        for (unsigned i = 0; i < std::max(1u, std::thread::hardware_concurrency() / 2); ++i) {
            threads.emplace_back([&] {
                for (int64_t row; (row = next.fetch_add(part)) < rows;) {
                    ggml_quantize_chunk(GGML_TYPE_Q4_K, v.data(), packed.data(), row * columns, std::min(part, rows - row), columns, nullptr);
                }
            });
        }
        for (auto & thread : threads) thread.join();
    }
    return packed;
}

// One bf16-reference decoder layer with 4-bit weights and an f16 cache: every byte it leaves behind.
std::vector<char> run_layer(ggml_backend_t backend, const Layer & layer) {
    constexpr int kDim = 128, kHeads = 8, kPairs = 2, kHidden = 1024, kWide = 8192;
    const int steps = layer.steps, lanes = layer.lanes, kSlots = layer.rows;
    ggml_context * state = ggml_init({1024 * 1024, nullptr, true});
    ggml_context * ctx = ggml_init({4 * 1024 * 1024, nullptr, true});
    if (!state || !ctx) throw std::runtime_error("context allocation failed");
    std::vector<ggml_tensor *> floats;
    auto weight = [&](int columns, int rows) { return ggml_new_tensor_2d(state, GGML_TYPE_Q4_K, columns, rows); };
    auto scale = [&](int columns) { return floats.emplace_back(ggml_new_tensor_1d(state, GGML_TYPE_F32, columns)); };
    ggml_tensor * matrices[] = {weight(kHidden, (kHeads + 2 * kPairs) * kDim), weight(kHeads * kDim, kHidden),
                                weight(kHidden, 2 * kWide), weight(kWide, kHidden)};
    ggml_tensor * scales[] = {scale(kHidden), scale(kHidden), scale(kHidden), scale(kDim), scale(kDim)};
    ggml_tensor * keys = ggml_new_tensor_2d(state, GGML_TYPE_F16, kPairs * kDim, kSlots * lanes);
    ggml_tensor * vals = ggml_new_tensor_2d(state, GGML_TYPE_F16, kPairs * kDim, kSlots * lanes);
    ggml_tensor * x = floats.emplace_back(ggml_new_tensor_3d(state, GGML_TYPE_F32, kHidden, steps, lanes));
    ggml_tensor * places = ggml_new_tensor_1d(state, GGML_TYPE_I32, layer.lane_positions ? lanes : steps);
    ggml_tensor * slots = ggml_new_tensor_1d(state, GGML_TYPE_I32, steps * lanes);
    ggml_tensor * mask = ggml_new_tensor_2d(state, GGML_TYPE_F16, kSlots, steps);
    ggml_tensor * filled = ggml_new_tensor_2d(state, GGML_TYPE_I32, steps, lanes);
    auto * weights = ggml_backend_alloc_ctx_tensors(state, backend);
    ggml_backend_buffer_set_usage(weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_clear(weights, 0);
    for (size_t i = 0; i < floats.size(); ++i) {
        const auto v = values(static_cast<size_t>(ggml_nelements(floats[i])), floats[i] == x ? 4.0f : 1.5f, float(i), false);
        ggml_backend_tensor_set(floats[i], v.data(), 0, ggml_nbytes(floats[i]));
    }
    for (ggml_tensor * m : matrices) {
        const auto & packed = packed_weights(m->ne[0], m->ne[1]);
        ggml_backend_tensor_set(m, packed.data(), 0, packed.size());
    }
    std::vector<int32_t> at, slot;
    for (int64_t i = 0; i < places->ne[0]; ++i) at.push_back(static_cast<int32_t>(7 + 3 * i));
    for (int i = 0; i < steps * lanes; ++i) slot.push_back(i / steps * kSlots + layer.held + i % steps);
    std::vector<ggml_fp16_t> seen(static_cast<size_t>(kSlots * steps));
    for (int i = 0; i < kSlots * steps; ++i) seen[i] = ggml_fp32_to_fp16(i % kSlots <= layer.held + i / kSlots ? 0.0f : -INFINITY);
    ggml_backend_tensor_set(places, at.data(), 0, ggml_nbytes(places));
    ggml_backend_tensor_set(slots, slot.data(), 0, ggml_nbytes(slots));
    ggml_backend_tensor_set(mask, seen.data(), 0, ggml_nbytes(mask));
    if (layer.filled) {
        const std::vector<int32_t> count(static_cast<size_t>(steps * lanes), (layer.held + steps + 127) / 128 * 128);
        ggml_backend_tensor_set(filled, count.data(), 0, ggml_nbytes(filled));
        for (ggml_tensor * cache : {keys, vals}) {
            const auto v = values(static_cast<size_t>(kPairs * kDim * kSlots), 2.0f, cache == keys ? 0.3f : 0.9f, false);
            std::vector<ggml_fp16_t> half(v.size());
            ggml_fp32_to_fp16_row(v.data(), half.data(), static_cast<int64_t>(v.size()));
            for (int lane = 0; lane < lanes; ++lane) ggml_backend_tensor_set(cache, half.data(), lane * kSlots * cache->nb[1], kSlots * cache->nb[1]);
        }
    }

    auto rounded = [&](ggml_tensor * t) { return ggml_round_bf16(ctx, t); };
    auto norm = [&](ggml_tensor * t, ggml_tensor * w) { return ggml_mul(ctx, ggml_rms_norm(ctx, t, 1e-6f), w); };
    // Lanes go through a matrix as further columns.
    auto times = [&](ggml_tensor * m, ggml_tensor * t) {
        return ggml_reshape_3d(ctx, ggml_mul_mat(ctx, m, ggml_reshape_2d(ctx, t, m->ne[0], steps * lanes)), m->ne[1], steps, lanes);
    };
    auto * qkv = times(matrices[0], rounded(norm(x, scales[0])));
    auto part = [&](int first, int count) {
        return ggml_reshape_4d(ctx, rounded(ggml_view_3d(ctx, qkv, count * kDim, steps, lanes, qkv->nb[1], qkv->nb[2],
            static_cast<size_t>(first) * kDim * sizeof(float))), kDim, count, steps, lanes);
    };
    auto turned = [&](ggml_tensor * t, ggml_tensor * w) {
        const int64_t count = t->ne[1];
        t = layer.qk_norm ? rounded(norm(t, w)) : t;
        t = layer.lane_positions ? ggml_reshape_4d(ctx, t, kDim, count, lanes, 1) : t;
        t = ggml_rope_ext(ctx, t, places, nullptr, kDim, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        return rounded(layer.lane_positions ? ggml_reshape_4d(ctx, t, kDim, count, steps, lanes) : t);
    };
    auto stored = [&](ggml_tensor * cache, ggml_tensor * t) {
        t = ggml_set_rows(ctx, cache, ggml_reshape_2d(ctx, t, kPairs * kDim, steps * lanes), slots);
        return ggml_permute(ctx, ggml_reshape_4d(ctx, t, kDim, kPairs, kSlots, lanes), 0, 2, 1, 3);
    };
    auto * q = ggml_cont(ctx, ggml_permute(ctx, turned(part(0, kHeads), scales[3]), 0, 2, 1, 3));
    auto * k = stored(keys, turned(part(kHeads, kPairs), scales[4]));
    auto * v = stored(vals, part(kHeads + kPairs, kPairs));
    auto * attention = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f / std::sqrt(float(kDim)), 0.0f, 0.0f);
    if (layer.filled) ggml_flash_attn_ext_set_filled(attention, filled);
    auto * heard = rounded(attention);
    auto * sum = times(matrices[1], heard);
    sum = rounded(ggml_add(ctx, x, rounded(sum)));
    auto * packed = times(matrices[2], rounded(norm(sum, scales[1])));
    auto half = [&](int first) {
        return ggml_view_3d(ctx, packed, kWide, steps, lanes, packed->nb[1], packed->nb[2], static_cast<size_t>(first) * kWide * sizeof(float));
    };
    auto * gate = rounded(ggml_silu(ctx, rounded(half(0))));
    auto * fed = times(matrices[3], rounded(ggml_mul(ctx, gate, rounded(half(1)))));
    fed = rounded(ggml_add(ctx, sum, rounded(fed)));
    auto * output = rounded(norm(fed, scales[2]));
    ggml_set_output(fed);
    ggml_set_output(output);
    auto * graph = ggml_new_graph_custom(ctx, 256, false);
    ggml_build_forward_expand(graph, output);
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(alloc, graph)) throw std::runtime_error("graph allocation failed");
    for (int repeat = 0; repeat < 3; ++repeat) {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("CUDA graph failed");
    }
    ggml_backend_synchronize(backend);
    std::vector<char> result;
    for (const ggml_tensor * t : {keys, vals, fed, output}) {
        const size_t begin = result.size();
        result.resize(begin + ggml_nbytes(t));
        ggml_backend_tensor_get(t, result.data() + begin, 0, ggml_nbytes(t));
    }
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto clear = reinterpret_cast<void (*)(ggml_backend_t, ggml_cgraph *)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_clear_graph"));
    if (clear) clear(backend, graph);
    ggml_gallocr_free(alloc);
    ggml_backend_buffer_free(weights);
    ggml_free(ctx);
    ggml_free(state);
    return result;
}
}

int main() {
    engine::core::ensure_backends_loaded();
    auto reg = ggml_backend_reg_by_name("CUDA");
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) return 77;
    auto backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    if (!backend) return 1;
    // The fusion is opt-in per backend instance.
    auto set_fusion = reinterpret_cast<void (*)(ggml_backend_t, bool)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_round_bf16_fusion"));
    if (!set_fusion) {
        std::cerr << "CUDA backend does not export ggml_backend_cuda_set_round_bf16_fusion\n";
        ggml_backend_free(backend);
        return 1;
    }
    set_fusion(backend, true);
    const char * names[] = {"rms_norm*w", "add", "swiglu"};
    try {
        for (Pattern pattern : {Pattern::RmsNormMul, Pattern::Add, Pattern::SwiGlu}) {
            for (int width : {1, 17, 1024, 2048, 8192}) {
                for (int rows : {1, 4}) {
                    const auto reference = run(backend, pattern, width, rows, true);
                    const auto fused = run(backend, pattern, width, rows, false);
                    for (size_t i = 0; i < reference.size(); ++i) {
                        if (std::isnan(reference[i]) && std::isnan(fused[i])) continue;
                        if (std::memcmp(&reference[i], &fused[i], sizeof(float)) != 0) {
                            std::cerr << names[static_cast<int>(pattern)] << " width=" << width << " rows=" << rows
                                      << " index=" << i << " reference=" << std::hexfloat << reference[i]
                                      << " fused=" << fused[i] << '\n';
                            throw std::runtime_error("fused output differs from unfused CUDA output");
                        }
                    }
                }
            }
        }
        std::cout << "PASS: bf16 rounding fused into rms_norm*w, add and swiglu; odd widths, multiple rows, "
                     "strided gate/up views, exceptional values\n";
        for (int lanes : {1, 2}) {
            for (int steps : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24}) {
                for (bool qk_norm : {false, true}) {
                    for (bool lane_positions : {false, true}) {
                        if (lane_positions && steps != 1) continue;
                        const Layer layer{steps, lanes, qk_norm, lane_positions};
                        set_fusion(backend, false);
                        const auto reference = run_layer(backend, layer);
                        set_fusion(backend, true);
                        const auto fused = run_layer(backend, layer);
                        size_t first = 0;
                        while (first < reference.size() && reference[first] == fused[first]) ++first;
                        if (first != reference.size()) {
                            std::cerr << "layer steps=" << steps << " lanes=" << lanes << " qk_norm=" << qk_norm
                                      << " lane_positions=" << lane_positions << " byte " << first << " of " << reference.size() << '\n';
                            throw std::runtime_error("fused layer differs from the unfused one");
                        }
                    }
                }
            }
        }
        std::cout << "PASS: a decoder layer with every rounding fused, 1 to 24 steps, 1 and 2 lanes\n";
        for (int lanes : {1, 2}) {
            for (int steps : {1, 32}) {
                for (int held : {7, 127, 128, 480}) {
                    std::vector<char> shortest;
                    for (int rows : {512, 768, 1024, 2048}) {
                        auto result = run_layer(backend, {steps, lanes, true, false, rows, held, true});
                        result.erase(result.begin(), result.end() - 2 * 1024 * steps * lanes * sizeof(float));  // without the cache
                        if (rows == 512) shortest = std::move(result);
                        else if (result != shortest) {
                            std::cerr << "filled rows: steps=" << steps << " lanes=" << lanes << " held=" << held << " rows=" << rows << '\n';
                            throw std::runtime_error("attention over the filled rows depends on the cache's length");
                        }
                    }
                }
            }
        }
        std::cout << "PASS: attention over the filled rows of caches of 512 to 2048 rows, 1 and 32 steps, 1 and 2 lanes\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        ggml_backend_free(backend);
        return 1;
    }
    ggml_backend_free(backend);
}
