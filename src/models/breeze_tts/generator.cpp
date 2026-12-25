#include "engine/models/breeze_tts/generator.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/transformers/causal_decoder_runtime.h"
#include "engine/framework/modules/weight_binding.h"
#include "engine/framework/sampling/hf_sampler.h"
#include "engine/framework/sampling/torch_random.h"
#include "engine/models/breeze_tts/parallel.h"
#include "engine/models/breeze_tts/speech_decoder.h"
#include "engine/models/breeze_tts/speech_encoder.h"

#include <ggml-alloc.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace engine::models::breeze_tts {
namespace {

namespace assets = engine::assets;
namespace binding = engine::modules::binding;
namespace core = engine::core;
namespace modules = engine::modules;
namespace runtime = engine::runtime;
namespace sampling = engine::sampling;
using Clock = std::chrono::steady_clock;

constexpr int64_t kCodecCodebookSize = 2048;
constexpr float kRepetitionPenalty = 1.1F;
constexpr size_t kKeptRecordings = 4;
constexpr size_t kLaneFramesPerChunk = 128;  // 10 s: most lines become audio in one piece

struct GgmlContextDeleter {
    void operator()(ggml_context * ctx) const noexcept {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

// The official Breeze-TTS 2 inference runs the backbone and depth decoder with
// bf16 activations and a bf16 KV cache. Pure fp32 activations measurably drift
// into degenerate trajectories on some prompts (mispronunciations, repetition
// collapse), which is why CUDA/HIP/Vulkan match the reference bf16 behavior by
// default. Metal needs the fused round-to-bf16 unary op to make that affordable,
// and even with it the casts cost a visible share of the AR loop there, so on
// Metal the reference path stays opt-in (`bf16_activations=on`).
bool bf16_reference_enabled(Bf16ActivationMode mode, core::BackendType backend_type) {
    switch (mode) {
        case Bf16ActivationMode::On:
            return true;
        case Bf16ActivationMode::Off:
            return false;
        case Bf16ActivationMode::Auto:
            break;
    }
    return backend_type != core::BackendType::Metal;
}

bool gpu_bf16_capable(core::BackendType backend_type) {
    return backend_type == core::BackendType::Cuda || backend_type == core::BackendType::Hip ||
           backend_type == core::BackendType::Vulkan || backend_type == core::BackendType::Metal;
}

modules::DecoderActivationCastPolicy breeze_bf16_activation_policy(core::BackendType backend_type) {
    modules::DecoderActivationCastPolicy policy;
    if (!gpu_bf16_capable(backend_type)) {
        return policy;
    }
    policy.enabled = true;
    policy.type = GGML_TYPE_BF16;
    // CUDA/HIP/Vulkan/Metal all implement the fused round-to-bf16 unary op.
    policy.fused_round = true;
    policy.after_input_norm = true;
    policy.after_qkv_projection = true;
    policy.after_qk_norm = true;
    policy.after_rope = true;
    policy.after_static_cache_update = true;
    policy.after_attention = true;
    policy.after_attention_output = true;
    policy.after_residual = true;
    policy.after_ffn_norm = true;
    policy.after_mlp_projection = true;
    policy.after_mlp_silu = true;
    policy.after_mlp_mul = true;
    policy.after_output = true;
    return policy;
}

// Skip the whole-cache rounding pass only when rows are already bf16-rounded
// and the f16 cache preserves them. Attention may use different kernels for the
// resulting cache path on different backends.
void skip_redundant_cache_round(
    modules::DecoderStackConfig & stack,
    ggml_type static_cache_type,
    bool allow_flash_attention) {
    auto & cast = stack.activation_cast;
    // The last op on K before the cache write must be followed by a rounding point.
    const bool key_rounded = stack.position_encoding == modules::DecoderPositionEncoding::Rotary
        ? cast.after_rope
        : (stack.use_qk_norm ? cast.after_qk_norm : cast.after_qkv_projection);
    const bool rows_prerounded =
        cast.enabled && cast.type == GGML_TYPE_BF16 && cast.after_qkv_projection && key_rounded;
    if (rows_prerounded && allow_flash_attention &&
        static_cache_type == GGML_TYPE_F16) {
        cast.after_static_cache_update = false;
    }
}

modules::CausalDecoderRuntimeConfig backbone_config(
    const BreezeTTSConfig & config,
    core::BackendType backend_type,
    size_t graph_arena_bytes,
    bool allow_flash_attention = true,
    bool bf16_reference = true,
    bool skip_cache_round = false) {
    modules::CausalDecoderRuntimeConfig out;
    out.trace_name = "breeze_tts.backbone";
    out.prefill_graph_arena_bytes = graph_arena_bytes;
    out.decode_graph_arena_bytes = graph_arena_bytes;
    out.decoder.stack.hidden_size = config.hidden_size;
    out.decoder.stack.num_attention_heads = config.heads;
    out.decoder.stack.num_key_value_heads = config.kv_heads;
    out.decoder.stack.head_dim = config.head_dim;
    out.decoder.stack.intermediate_size = config.intermediate_size;
    out.decoder.stack.layers = config.layers;
    out.decoder.stack.rms_norm_eps = config.rms_norm_eps;
    out.decoder.stack.rope_theta = config.rope_theta;
    out.decoder.stack.rope_type = GGML_ROPE_TYPE_NEOX;
    out.decoder.stack.use_qk_norm = true;
    out.decoder.stack.qkv_layout = modules::DecoderQKVLayout::PackedQKV;
    out.decoder.stack.runtime.mlp.mode = modules::DecoderMLPMode::PackedGateUp;
    out.decoder.stack.attention_precision = GGML_PREC_F32;
    out.decoder.stack.projection_precision = GGML_PREC_DEFAULT;
    // Eager graph for GPUs without a flash kernel (e.g. sm70).
    out.decoder.stack.runtime.attention.allow_flash_attention = allow_flash_attention;
    if (allow_flash_attention) {
        out.decoder.stack.runtime.attention.prefill_mode = modules::DecoderAttentionMode::FlashGroupedViewKV;
        out.decoder.stack.runtime.attention.static_mode = modules::DecoderAttentionMode::FlashGroupedViewKV;
    } else {
        out.decoder.stack.runtime.attention.prefill_mode = modules::DecoderAttentionMode::ManualRepeat;
        out.decoder.stack.runtime.attention.static_mode = modules::DecoderAttentionMode::ManualRepeat;
    }
    out.decoder.stack.runtime.static_cache.update_mode = modules::DecoderStaticCacheUpdateMode::DirectSetRows;
    out.decoder.stack.runtime.static_cache.set_rows_mode = modules::DecoderStaticCacheSetRowsMode::BackendViewOptimized;
    if (gpu_bf16_capable(backend_type)) {
        // BF16 KV cache matches the reference implementation, but flash
        // attention only accelerates bf16 cache with native bf16 MMA
        // (sm_80+); on older parts it is ~3x slower, so only HIP always uses it.
        // Metal uses bf16 only on the reference bf16 path (bf16_activations=on).
        out.decoder.static_cache_type =
            (backend_type == core::BackendType::Hip ||
             (backend_type == core::BackendType::Metal && bf16_reference))
                ? GGML_TYPE_BF16 : GGML_TYPE_F16;
        if (bf16_reference) {
            out.decoder.stack.activation_cast = breeze_bf16_activation_policy(backend_type);
            if (skip_cache_round) {
                skip_redundant_cache_round(
                    out.decoder.stack, out.decoder.static_cache_type, allow_flash_attention);
            }
        }
    }
    out.decoder.logits_size = config.lm_head_size;
    out.decoder.logits_mode = modules::CausalDecoderLogitsMode::LastStep;
    out.output_mode = modules::CausalDecoderOutputMode::Logits;
    out.return_hidden = true;
    out.read_filled_rows_only = true;
    out.kept_block_graphs = 8;  // guided and plain, for texts of up to 32, 64, 96 and 128 tokens
    out.decoder.lm_head_input_type = GGML_TYPE_F32;
    return out;
}

modules::CausalDecoderRuntimeConfig depth_config(
    const BreezeTTSConfig & config,
    core::BackendType backend_type,
    size_t graph_arena_bytes,
    bool allow_flash_attention = true,
    bool bf16_reference = true,
    bool skip_cache_round = false) {
    modules::CausalDecoderRuntimeConfig out;
    out.trace_name = "breeze_tts.depth_decoder";
    out.prefill_graph_arena_bytes = graph_arena_bytes;
    out.decode_graph_arena_bytes = graph_arena_bytes;
    out.decoder.stack.hidden_size = config.depth_hidden_size;
    out.decoder.stack.num_attention_heads = config.depth_heads;
    out.decoder.stack.num_key_value_heads = config.depth_kv_heads;
    out.decoder.stack.head_dim = config.depth_head_dim;
    out.decoder.stack.intermediate_size = config.depth_intermediate_size;
    out.decoder.stack.layers = config.depth_layers;
    out.decoder.stack.rms_norm_eps = config.depth_rms_norm_eps;
    out.decoder.stack.rope_theta = config.depth_rope_theta;
    out.decoder.stack.rope_type = GGML_ROPE_TYPE_NEOX;
    out.decoder.stack.use_qk_norm = false;
    out.decoder.stack.qkv_layout = modules::DecoderQKVLayout::PackedQKV;
    out.decoder.stack.runtime.mlp.mode = modules::DecoderMLPMode::PackedGateUp;
    out.decoder.stack.attention_precision = GGML_PREC_F32;
    out.decoder.stack.projection_precision = GGML_PREC_DEFAULT;
    out.decoder.stack.runtime.attention.allow_flash_attention = allow_flash_attention;
    if (allow_flash_attention) {
        out.decoder.stack.runtime.attention.prefill_mode = modules::DecoderAttentionMode::FlashGroupedViewKV;
        out.decoder.stack.runtime.attention.static_mode = modules::DecoderAttentionMode::FlashGroupedViewKV;
    } else {
        out.decoder.stack.runtime.attention.prefill_mode = modules::DecoderAttentionMode::ManualRepeat;
        out.decoder.stack.runtime.attention.static_mode = modules::DecoderAttentionMode::ManualRepeat;
    }
    out.decoder.stack.runtime.static_cache.update_mode = modules::DecoderStaticCacheUpdateMode::DirectSetRows;
    out.decoder.stack.runtime.static_cache.set_rows_mode = modules::DecoderStaticCacheSetRowsMode::BackendViewOptimized;
    if (gpu_bf16_capable(backend_type)) {
        // See backbone_config: only HIP always uses a bf16 KV cache; Metal joins
        // it on the reference bf16 path, CUDA and Vulkan keep F16.
        out.decoder.static_cache_type =
            (backend_type == core::BackendType::Hip ||
             (backend_type == core::BackendType::Metal && bf16_reference))
                ? GGML_TYPE_BF16 : GGML_TYPE_F16;
        if (bf16_reference) {
            out.decoder.stack.activation_cast = breeze_bf16_activation_policy(backend_type);
            if (skip_cache_round) {
                skip_redundant_cache_round(
                    out.decoder.stack, out.decoder.static_cache_type, allow_flash_attention);
            }
        }
    }
    out.decoder.logits_mode = modules::CausalDecoderLogitsMode::LastStep;
    out.output_mode = modules::CausalDecoderOutputMode::Hidden;
    out.return_hidden = true;
    return out;
}

std::vector<float> llama3_rope_factors(
    int64_t head_dim,
    float rope_theta,
    float scaling_factor,
    float low_freq_factor,
    float high_freq_factor,
    int64_t original_max_position_embeddings) {
    constexpr double pi = 3.14159265358979323846;
    const double low_wavelength =
        static_cast<double>(original_max_position_embeddings) /
        static_cast<double>(low_freq_factor);
    const double high_wavelength =
        static_cast<double>(original_max_position_embeddings) /
        static_cast<double>(high_freq_factor);
    std::vector<float> out(static_cast<size_t>(head_dim / 2), 1.0F);
    for (int64_t index = 0; index < head_dim / 2; ++index) {
        const double inv_freq = 1.0 / std::pow(
            static_cast<double>(rope_theta),
            static_cast<double>(2 * index) / static_cast<double>(head_dim));
        const double wavelength = 2.0 * pi / inv_freq;
        double scaled = inv_freq;
        if (wavelength > low_wavelength) {
            scaled = inv_freq / static_cast<double>(scaling_factor);
        } else if (wavelength >= high_wavelength) {
            const double smooth =
                (static_cast<double>(original_max_position_embeddings) / wavelength -
                 static_cast<double>(low_freq_factor)) /
                (static_cast<double>(high_freq_factor) -
                 static_cast<double>(low_freq_factor));
            scaled =
                (1.0 - smooth) * inv_freq / static_cast<double>(scaling_factor) +
                smooth * inv_freq;
        }
        out[static_cast<size_t>(index)] = static_cast<float>(inv_freq / scaled);
    }
    return out;
}

// Pack [a; b; ...] projection rows into a single tensor, matching the
// higgs_audio_tts loader: fewer, larger matmuls per layer. Parts may have
// different row counts (e.g. q vs k/v in GQA models).
core::TensorValue pack_projection_rows(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::vector<std::pair<std::string, int64_t>> & parts,
    assets::TensorStorageType storage_type,
    int64_t in_dim) {
    std::vector<std::byte> packed;
    int64_t total_out = 0;
    ggml_type packed_type = GGML_TYPE_COUNT;
    for (const auto & [name, out_dim] : parts) {
        const auto part = source.require_tensor(name, storage_type, {out_dim, in_dim});
        if (packed_type == GGML_TYPE_COUNT) {
            packed_type = part.type;
        } else if (part.type != packed_type) {
            throw std::runtime_error("BreezeTTS packed projection weights require matching storage types");
        }
        packed.insert(packed.end(), part.bytes.begin(), part.bytes.end());
        total_out += out_dim;
    }
    return store.make_tensor(
        core::TensorShape::from_dims({total_out, in_dim}),
        packed_type,
        packed.data(),
        packed.size());
}

modules::DecoderLayerWeights load_backbone_layer(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const BreezeTTSConfig & config,
    assets::TensorStorageType storage_type,
    const std::optional<core::TensorValue> & rope_factors,
    int64_t layer) {
    const std::string prefix = "backbone_model.layers." + std::to_string(layer);
    const int64_t q_out = config.heads * config.head_dim;
    const int64_t kv_out = config.kv_heads * config.head_dim;
    modules::DecoderLayerWeights out;
    out.input_norm = binding::norm_weight_from_source(store, source, prefix + ".input_layernorm", config.hidden_size);
    // Packed layout is [q; k; v] with row counts q_out, kv_out, kv_out.
    out.self_attention.qkv_weight = pack_projection_rows(
        store,
        source,
        {{prefix + ".self_attn.q_proj.weight", q_out},
         {prefix + ".self_attn.k_proj.weight", kv_out},
         {prefix + ".self_attn.v_proj.weight", kv_out}},
        storage_type,
        config.hidden_size);
    out.self_attention.out_weight = store.load_tensor(source, prefix + ".self_attn.o_proj.weight", storage_type, {config.hidden_size, config.heads * config.head_dim});
    out.q_norm = binding::norm_weight_from_source(store, source, prefix + ".self_attn.q_norm", config.head_dim);
    out.k_norm = binding::norm_weight_from_source(store, source, prefix + ".self_attn.k_norm", config.head_dim);
    out.post_norm = binding::norm_weight_from_source(store, source, prefix + ".post_attention_layernorm", config.hidden_size);
    out.mlp.gate_up_proj = modules::LinearWeights{
        pack_projection_rows(
            store,
            source,
            {{prefix + ".mlp.gate_proj.weight", config.intermediate_size},
             {prefix + ".mlp.up_proj.weight", config.intermediate_size}},
            storage_type,
            config.hidden_size),
        std::nullopt,
    };
    out.mlp.down_proj = binding::linear_from_source(store, source, prefix + ".mlp.down_proj", storage_type, config.hidden_size, config.intermediate_size, false);
    out.rope_frequency_factors = rope_factors;
    return out;
}

modules::DecoderLayerWeights load_depth_layer(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const BreezeTTSConfig & config,
    assets::TensorStorageType storage_type,
    const std::optional<core::TensorValue> & rope_factors,
    int64_t layer) {
    const std::string prefix = "depth_decoder.model.layers." + std::to_string(layer);
    const int64_t q_out = config.depth_heads * config.depth_head_dim;
    const int64_t kv_out = config.depth_kv_heads * config.depth_head_dim;
    modules::DecoderLayerWeights out;
    out.input_norm = binding::norm_weight_from_source(store, source, prefix + ".input_layernorm", config.depth_hidden_size);
    // Packed layout is [q; k; v] with row counts q_out, kv_out, kv_out.
    out.self_attention.qkv_weight = pack_projection_rows(
        store,
        source,
        {{prefix + ".self_attn.q_proj.weight", q_out},
         {prefix + ".self_attn.k_proj.weight", kv_out},
         {prefix + ".self_attn.v_proj.weight", kv_out}},
        storage_type,
        config.depth_hidden_size);
    out.self_attention.out_weight = store.load_tensor(source, prefix + ".self_attn.o_proj.weight", storage_type, {config.depth_hidden_size, config.depth_heads * config.depth_head_dim});
    out.post_norm = binding::norm_weight_from_source(store, source, prefix + ".post_attention_layernorm", config.depth_hidden_size);
    out.mlp.gate_up_proj = modules::LinearWeights{
        pack_projection_rows(
            store,
            source,
            {{prefix + ".mlp.gate_proj.weight", config.depth_intermediate_size},
             {prefix + ".mlp.up_proj.weight", config.depth_intermediate_size}},
            storage_type,
            config.depth_hidden_size),
        std::nullopt,
    };
    out.mlp.down_proj = binding::linear_from_source(store, source, prefix + ".mlp.down_proj", storage_type, config.depth_hidden_size, config.depth_intermediate_size, false);
    out.rope_frequency_factors = rope_factors;
    return out;
}

std::vector<float> frame_embedding(
    const std::vector<float> & table,
    int64_t rows,
    int64_t dim,
    int64_t vocab,
    const std::vector<int32_t> & codes) {
    std::vector<float> out(static_cast<size_t>(dim), 0.0F);
    for (int64_t codebook = 0; codebook < static_cast<int64_t>(codes.size()); ++codebook) {
        const int64_t row = codebook * vocab + codes[static_cast<size_t>(codebook)];
        if (row < 0 || row >= rows) {
            throw std::runtime_error("BreezeTTS audio code is outside embedding table");
        }
        const size_t begin = static_cast<size_t>(row * dim);
        for (int64_t i = 0; i < dim; ++i) {
            out[static_cast<size_t>(i)] += table[begin + static_cast<size_t>(i)];
        }
    }
    return out;
}

void suppress_reserved(std::vector<float> & logits, int64_t codebook_size, int64_t vocab_size) {
    for (int64_t token = codebook_size; token < vocab_size; ++token) {
        if (token >= 0 && token < static_cast<int64_t>(logits.size())) {
            logits[static_cast<size_t>(token)] = -std::numeric_limits<float>::infinity();
        }
    }
}

int32_t sample_logits(
    std::vector<float> logits,
    const std::vector<int32_t> & history,
    const sampling::HfSamplingOptions & options,
    sampling::HfSamplerScratch & scratch,
    std::mt19937 & fallback_rng,
    const sampling::TorchCudaSamplingPolicy * policy,
    uint64_t seed,
    uint64_t & call_index,
    uint64_t & offset_blocks,
    std::string_view context) {
    const sampling::HfTorchSamplingState torch_state{policy, seed, call_index, offset_blocks, true};
    const int32_t token = sampling::HfSampler{}.sample(
        logits,
        history,
        options,
        scratch,
        fallback_rng,
        policy != nullptr && policy->cuda_fast_path ? &torch_state : nullptr,
        context);
    ++call_index;
    if (policy != nullptr && policy->cuda_fast_path) {
        offset_blocks += sampling::torch_cuda_tensor_iterator_offset_blocks(static_cast<uint64_t>(logits.size()), *policy);
    }
    return token;
}

// What each codebook's codes go into a network as, [columns, vocab, codebooks]: made on the device when the model loads,
// not each time a code is used.
class BreezeCodeRows {
public:
    // `make` goes on from the depth decoder's own rows, [depth_hidden, 1, vocab]. With a batch to a row the kernels are
    // those a lone row gets, so a row looked up has the bits it would have if it were made on the spot.
    BreezeCodeRows(
        ggml_backend_t backend,
        ggml_type type,
        const BreezeTTSConfig & config,
        const std::vector<float> & audio_embedding,
        const modules::LinearWeights & projector,
        const std::function<ggml_tensor *(ggml_context *, ggml_tensor *)> & make)
        : ctx_(ggml_init({ggml_tensor_overhead(), nullptr, true})) {
        const int64_t vocab = config.vocab_size;
        rows_ = ggml_new_tensor_3d(ctx_.get(), type, config.depth_hidden_size, vocab, config.num_codebooks - 1);
        buffer_.reset(ggml_backend_alloc_ctx_tensors(ctx_.get(), backend));
        if (buffer_ == nullptr) {
            throw std::runtime_error("failed to allocate BreezeTTS code rows");
        }
        ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (int64_t codebook = 0; codebook < rows_->ne[2]; ++codebook) {
            std::unique_ptr<ggml_context, GgmlContextDeleter> ctx(
                ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}));
            ggml_context * g = ctx.get();
            auto * graph = ggml_new_graph(g);
            auto * heard = ggml_new_tensor_3d(g, GGML_TYPE_F32, config.hidden_size, 1, vocab);
            ggml_set_input(heard);
            auto * made = make(g, ggml_mul_mat(g, projector.weight.tensor, heard));
            ggml_build_forward_expand(graph, ggml_cpy(g, made, ggml_view_3d(
                g, rows_, rows_->ne[0], 1, vocab, rows_->nb[1], rows_->nb[1], static_cast<size_t>(codebook) * rows_->nb[2])));
            const std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(
                ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), ggml_gallocr_free);
            if (allocator == nullptr || !ggml_gallocr_alloc_graph(allocator.get(), graph)) {
                throw std::runtime_error("failed to allocate the graph of BreezeTTS code rows");
            }
            ggml_backend_tensor_set(
                heard, audio_embedding.data() + codebook * vocab * config.hidden_size, 0, ggml_nbytes(heard));
            const auto status = core::compute_backend_graph(backend, graph);
            core::release_backend_graph_resources(backend, graph, true);
            if (status != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("BreezeTTS code rows graph compute failed");
            }
        }
    }

    // [columns, vocab, n]: the tables of n codebooks from `codebook` on.
    ggml_tensor * tables(ggml_context * g, int64_t codebook, int64_t n = 1) const {
        return ggml_view_3d(g, rows_, rows_->ne[0], rows_->ne[1], n, rows_->nb[1], rows_->nb[2],
                            static_cast<size_t>(codebook) * rows_->nb[2]);
    }

private:
    std::unique_ptr<ggml_context, GgmlContextDeleter> ctx_;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer_{nullptr, ggml_backend_buffer_free};
    ggml_tensor * rows_ = nullptr;
};

struct BreezeWeights {
    std::shared_ptr<core::BackendWeightStore> store;
    modules::CausalDecoderRuntimeWeights backbone;
    modules::CausalDecoderRuntimeWeights depth;
    std::vector<float> audio_embedding;
    modules::LinearWeights depth_projector;
    core::TensorValue depth_heads;
    std::unique_ptr<BreezeCodeRows> depth_codes;  // the audio embedding through depth_projector; fused depth only
};

std::shared_ptr<const BreezeWeights> load_weights(
    const BreezeTTSAssets & assets,
    core::ExecutionContext & execution,
    size_t weight_context_bytes,
    assets::TensorStorageType storage_type,
    const modules::CausalDecoderRuntimeConfig & backbone_runtime_config,
    bool fused_depth) {
    auto out = std::make_shared<BreezeWeights>();
    out->store = std::make_shared<core::BackendWeightStore>(
        execution.backend(),
        execution.backend_type(),
        "breeze_tts.generator.weights",
        weight_context_bytes);
    const auto & source = *assets.weights;
    const auto & config = assets.config;
    std::optional<core::TensorValue> backbone_rope_factors;
    if (config.rope_scaling_enabled) {
        backbone_rope_factors = out->store->make_f32(
            core::TensorShape::from_dims({config.head_dim / 2}),
            llama3_rope_factors(
                config.head_dim,
                config.rope_theta,
                config.rope_scaling_factor,
                config.rope_low_freq_factor,
                config.rope_high_freq_factor,
                config.rope_original_max_position_embeddings));
    }
    std::optional<core::TensorValue> depth_rope_factors;
    if (config.depth_rope_scaling_enabled) {
        depth_rope_factors = out->store->make_f32(
            core::TensorShape::from_dims({config.depth_head_dim / 2}),
            llama3_rope_factors(
                config.depth_head_dim,
                config.depth_rope_theta,
                config.depth_rope_scaling_factor,
                config.depth_rope_low_freq_factor,
                config.depth_rope_high_freq_factor,
                config.depth_rope_original_max_position_embeddings));
    }
    out->backbone.stack.layers.reserve(static_cast<size_t>(config.layers));
    for (int64_t layer = 0; layer < config.layers; ++layer) {
        out->backbone.stack.layers.push_back(load_backbone_layer(*out->store, source, config, storage_type, backbone_rope_factors, layer));
    }
    out->backbone.final_norm = binding::norm_weight_from_source(*out->store, source, "backbone_model.norm", config.hidden_size);
    out->backbone.lm_head = binding::linear_from_source(
        *out->store,
        source,
        "lm_head",
        storage_type,
        backbone_runtime_config.decoder.logits_size,
        config.hidden_size,
        false);

    out->depth.stack.layers.reserve(static_cast<size_t>(config.depth_layers));
    for (int64_t layer = 0; layer < config.depth_layers; ++layer) {
        out->depth.stack.layers.push_back(load_depth_layer(*out->store, source, config, storage_type, depth_rope_factors, layer));
    }
    out->depth.final_norm = binding::norm_weight_from_source(*out->store, source, "depth_decoder.model.norm", config.depth_hidden_size);

    out->audio_embedding = source.require_f32("depth_decoder.model.embed_tokens.weight", {config.num_codebooks * config.vocab_size, config.hidden_size});
    out->depth_projector = {
        out->store->load_f32_tensor(
            source,
            "depth_decoder.model.inputs_embeds_projector.weight",
            {config.depth_hidden_size, config.hidden_size}),
        std::nullopt};
    const auto depth_heads = source.require_f32(
        "depth_decoder.codebooks_head.weight",
        {config.num_codebooks - 1, config.depth_hidden_size, config.vocab_size});
    const auto heads_type = source.require_metadata("depth_decoder.codebooks_head.weight").dtype;
    std::vector<float> transposed_depth_heads(
        static_cast<size_t>((config.num_codebooks - 1) * config.vocab_size * config.depth_hidden_size));
    for (int64_t codebook = 0; codebook < config.num_codebooks - 1; ++codebook) {
        const int64_t in_codebook_offset = codebook * config.depth_hidden_size * config.vocab_size;
        const int64_t out_codebook_offset = codebook * config.vocab_size * config.depth_hidden_size;
        for (int64_t row = 0; row < config.depth_hidden_size; ++row) {
            const int64_t in_row_offset = in_codebook_offset + row * config.vocab_size;
            for (int64_t token = 0; token < config.vocab_size; ++token) {
                transposed_depth_heads[static_cast<size_t>(out_codebook_offset + token * config.depth_hidden_size + row)] =
                    depth_heads[static_cast<size_t>(in_row_offset + token)];
            }
        }
    }
    const auto heads_shape = core::TensorShape::from_dims({config.num_codebooks - 1, config.vocab_size, config.depth_hidden_size});
    if (assets::ggml_type_for_tensor_dtype(heads_type) == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> half(transposed_depth_heads.size());
        ggml_fp32_to_fp16_row(transposed_depth_heads.data(), half.data(), static_cast<int64_t>(half.size()));
        out->depth_heads = out->store->make_tensor(heads_shape, GGML_TYPE_F16, half.data(), half.size() * sizeof(ggml_fp16_t));
    } else {
        out->depth_heads = out->store->make_f32(heads_shape, transposed_depth_heads);
    }
    out->store->upload();
    if (fused_depth) {
        out->depth_codes = std::make_unique<BreezeCodeRows>(
            execution.backend(), GGML_TYPE_F32, config, out->audio_embedding, out->depth_projector,
            [](ggml_context *, ggml_tensor * rows) { return rows; });
    }
    return out;
}

class BreezeDepthProjectionRuntime {
public:
    BreezeDepthProjectionRuntime(
        ggml_backend_t backend,
        core::BackendType backend_type,
        int threads,
        size_t graph_arena_bytes,
        const BreezeTTSConfig & config,
        const modules::LinearWeights & projector_weights,
        const core::TensorValue & packed_heads)
        : backend_(backend),
          threads_(std::max(1, threads)),
          hidden_(config.hidden_size),
          depth_hidden_(config.depth_hidden_size),
          vocab_(config.vocab_size) {
        if (backend_ == nullptr || hidden_ <= 0 || depth_hidden_ <= 0 || vocab_ <= 0 || config.num_codebooks <= 1) {
            throw std::runtime_error("BreezeTTS depth projection shape is invalid");
        }
        ctx_.reset(ggml_init({graph_arena_bytes, nullptr, true}));
        if (ctx_ == nullptr) {
            throw std::runtime_error("failed to initialize BreezeTTS depth projection graph context");
        }
        core::ModuleBuildContext ctx{ctx_.get(), "breeze_tts.depth_projection", backend_type};
        projector_single_ = build_linear_graph(
            ctx,
            1,
            hidden_,
            depth_hidden_,
            projector_weights,
            "breeze_tts.depth_projector.single");
        projector_pair_ = build_linear_graph(
            ctx,
            2,
            hidden_,
            depth_hidden_,
            projector_weights,
            "breeze_tts.depth_projector.pair");
        head_graphs_.reserve(static_cast<size_t>(config.num_codebooks - 1));
        for (int64_t codebook = 1; codebook < config.num_codebooks; ++codebook) {
            head_graphs_.push_back(build_head_graph(ctx, packed_heads, codebook));
        }
        head_paired_staging_.assign(static_cast<size_t>(2 * vocab_), 0.0F);
        graph_buffer_ = ggml_backend_alloc_ctx_tensors(ctx_.get(), backend_);
        if (graph_buffer_ == nullptr) {
            throw std::runtime_error("failed to allocate BreezeTTS depth projection graphs");
        }
    }

    ~BreezeDepthProjectionRuntime() {
        release_graph(projector_single_);
        release_graph(projector_pair_);
        for (const auto & graph : head_graphs_) {
            release_graph(graph);
        }
        if (graph_buffer_ != nullptr) {
            ggml_backend_buffer_free(graph_buffer_);
        }
    }

    void project_single(const float * hidden, float * out) const {
        run_graph_direct(projector_single_, hidden, hidden_, out, depth_hidden_);
    }

    std::vector<float> project_single(const std::vector<float> & hidden) const {
        if (static_cast<int64_t>(hidden.size()) != hidden_) {
            throw std::runtime_error("BreezeTTS depth projection input size mismatch");
        }
        std::vector<float> out(static_cast<size_t>(depth_hidden_));
        project_single(hidden.data(), out.data());
        return out;
    }

    void project_pair(
        const float * cond_hidden,
        const float * uncond_hidden,
        float * out) const {
        ggml_backend_tensor_set(projector_pair_.input, cond_hidden, 0, static_cast<size_t>(hidden_) * sizeof(float));
        ggml_backend_tensor_set(
            projector_pair_.input,
            uncond_hidden,
            static_cast<size_t>(hidden_) * sizeof(float),
            static_cast<size_t>(hidden_) * sizeof(float));
        core::set_backend_threads(backend_, threads_);
        if (core::compute_backend_graph(backend_, projector_pair_.graph, nullptr, projector_pair_.label) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("BreezeTTS depth projection graph compute failed");
        }
        ggml_backend_synchronize(backend_);
        ggml_backend_tensor_get(projector_pair_.output, out, 0, static_cast<size_t>(2 * depth_hidden_) * sizeof(float));
    }

    std::vector<float> project_pair(
        const std::vector<float> & cond_hidden,
        const std::vector<float> & uncond_hidden) const {
        if (static_cast<int64_t>(cond_hidden.size()) != hidden_ ||
            static_cast<int64_t>(uncond_hidden.size()) != hidden_) {
            throw std::runtime_error("BreezeTTS depth projector pair input size mismatch");
        }
        std::vector<float> out(static_cast<size_t>(2 * depth_hidden_));
        project_pair(cond_hidden.data(), uncond_hidden.data(), out.data());
        return out;
    }

    void logits_cfg(
        const float * cond_hidden,
        const float * uncond_hidden,
        int64_t codebook,
        float guidance_scale,
        float * out) const {
        if (codebook <= 0 || static_cast<size_t>(codebook) > head_graphs_.size()) {
            throw std::runtime_error("BreezeTTS depth codebook index is invalid");
        }
        const auto & graph = head_graphs_[static_cast<size_t>(codebook - 1)];
        ggml_backend_tensor_set(graph.input, cond_hidden, 0, static_cast<size_t>(depth_hidden_) * sizeof(float));
        ggml_backend_tensor_set(
            graph.input,
            uncond_hidden,
            static_cast<size_t>(depth_hidden_) * sizeof(float),
            static_cast<size_t>(depth_hidden_) * sizeof(float));
        core::set_backend_threads(backend_, threads_);
        if (core::compute_backend_graph(backend_, graph.graph, nullptr, graph.label) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("BreezeTTS depth projection graph compute failed");
        }
        ggml_backend_synchronize(backend_);
        ggml_backend_tensor_get(graph.output, head_paired_staging_.data(), 0, head_paired_staging_.size() * sizeof(float));
        const size_t vocab = static_cast<size_t>(vocab_);
        if (guidance_scale == 1.0F) {
            // CFG is a no-op at scale 1: copy the conditional half directly,
            // avoiding an inexact uncond + 1 * (cond - uncond) round trip.
            std::memcpy(out, head_paired_staging_.data(), vocab * sizeof(float));
            return;
        }
        for (int64_t token = 0; token < vocab_; ++token) {
            const size_t index = static_cast<size_t>(token);
            out[index] = head_paired_staging_[vocab + index] + guidance_scale * (head_paired_staging_[index] - head_paired_staging_[vocab + index]);
        }
    }

    std::vector<float> logits_cfg(
        const std::vector<float> & cond_hidden,
        const std::vector<float> & uncond_hidden,
        int64_t codebook,
        float guidance_scale) const {
        if (static_cast<int64_t>(cond_hidden.size()) != depth_hidden_ ||
            static_cast<int64_t>(uncond_hidden.size()) != depth_hidden_) {
            throw std::runtime_error("BreezeTTS depth head input size mismatch");
        }
        std::vector<float> out(static_cast<size_t>(vocab_));
        logits_cfg(cond_hidden.data(), uncond_hidden.data(), codebook, guidance_scale, out.data());
        return out;
    }

private:
    struct Graph {
        ggml_tensor * input = nullptr;
        ggml_tensor * output = nullptr;
        ggml_cgraph * graph = nullptr;
        int64_t input_size = 0;
        int64_t output_size = 0;
        const char * label = nullptr;
    };

    Graph build_linear_graph(
        core::ModuleBuildContext & ctx,
        int64_t batch,
        int64_t in_features,
        int64_t out_features,
        const modules::LinearWeights & weights,
        const char * label) {
        auto input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({batch, in_features}));
        auto output = modules::LinearModule({in_features, out_features, false})
                          .build(ctx, input, weights)
                          .tensor;
        auto * graph = ggml_new_graph_custom(ctx_.get(), 32768, false);
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
        return {input.tensor, output, graph, batch * in_features, batch * out_features, label};
    }

    Graph build_head_graph(
        core::ModuleBuildContext & ctx,
        const core::TensorValue & packed_heads,
        int64_t codebook) {
        auto input = core::make_tensor(ctx, GGML_TYPE_F32, core::TensorShape::from_dims({2, depth_hidden_}));
        const size_t row_stride = packed_heads.tensor->nb[1];
        const size_t codebook_stride = packed_heads.tensor->nb[2];
        const size_t offset = static_cast<size_t>(codebook - 1) * codebook_stride;
        auto weight = core::wrap_tensor(
            ggml_view_2d(ctx_.get(), packed_heads.tensor, depth_hidden_, vocab_, row_stride, offset),
            core::TensorShape::from_dims({vocab_, depth_hidden_}),
            packed_heads.type);
        auto output = modules::LinearModule({depth_hidden_, vocab_, false})
                          .build(ctx, input, modules::LinearWeights{weight, std::nullopt})
                          .tensor;
        auto * graph = ggml_new_graph_custom(ctx_.get(), 32768, false);
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
        return {input.tensor, output, graph, 2 * depth_hidden_, 2 * vocab_, "breeze_tts.depth_head"};
    }

    void release_graph(const Graph & graph) const {
        core::release_backend_graph_resources(backend_, graph.graph);
    }

    void run_graph_direct(
        const Graph & graph,
        const float * input,
        int64_t in_size,
        float * output,
        int64_t out_size) const {
        if (in_size != graph.input_size || out_size != graph.output_size) {
            throw std::runtime_error("BreezeTTS depth projection input size mismatch");
        }
        ggml_backend_tensor_set(graph.input, input, 0, static_cast<size_t>(in_size) * sizeof(float));
        core::set_backend_threads(backend_, threads_);
        if (core::compute_backend_graph(backend_, graph.graph, nullptr, graph.label) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("BreezeTTS depth projection graph compute failed");
        }
        ggml_backend_synchronize(backend_);
        ggml_backend_tensor_get(graph.output, output, 0, static_cast<size_t>(out_size) * sizeof(float));
    }

    std::vector<float> run_graph(const Graph & graph, const std::vector<float> & input) const {
        if (static_cast<int64_t>(input.size()) != graph.input_size) {
            throw std::runtime_error("BreezeTTS depth projection input size mismatch");
        }
        std::vector<float> output(static_cast<size_t>(graph.output_size));
        run_graph_direct(graph, input.data(), static_cast<int64_t>(input.size()), output.data(), graph.output_size);
        return output;
    }

    ggml_backend_t backend_ = nullptr;
    int threads_ = 1;
    int64_t hidden_ = 0;
    int64_t depth_hidden_ = 0;
    int64_t vocab_ = 0;
    std::unique_ptr<ggml_context, GgmlContextDeleter> ctx_;
    ggml_backend_buffer_t graph_buffer_ = nullptr;
    Graph projector_single_;
    Graph projector_pair_;
    std::vector<Graph> head_graphs_;
    mutable std::vector<float> head_paired_staging_;
};

// Runs the whole depth loop of one frame (15 codebooks) as a single
// fixed-shape graph. The K/V of earlier codebooks are carried inside the graph,
// and CFG, top-k/top-p and Gumbel-max sampling stay on the device. The
// per-step graph sequence used to need 45+ host round trips per frame and its
// changing cache offsets kept the CUDA backend from reusing a captured graph;
// this graph has stable shapes and buffers, so it replays one CUDA graph per
// frame. Per frame it uploads the backbone hidden state(s), the first token and
// the sampling noise, and downloads 15 tokens.
class BreezeFusedDepthRuntime {
public:
    BreezeFusedDepthRuntime(
        ggml_backend_t backend,
        core::BackendType backend_type,
        int threads,
        const BreezeTTSConfig & config,
        const modules::CausalDecoderRuntimeConfig & depth_runtime_config,
        const BreezeWeights & weights)
        : backend_(backend),
          backend_type_(backend_type),
          threads_(std::max(1, threads)),
          graph_arena_bytes_(depth_runtime_config.decode_graph_arena_bytes),
          config_(config),
          projector_(weights.depth_projector),
          heads_(weights.depth_heads),
          codes_(*weights.depth_codes) {
        if (config_.num_codebooks <= 1 || config_.vocab_size < kCodecCodebookSize) {
            throw std::runtime_error("BreezeTTS fused depth shape is invalid");
        }
        hidden_config_.stack = depth_runtime_config.decoder.stack;
        hidden_config_.hidden_mode = depth_runtime_config.decoder.logits_mode;
        hidden_config_.static_cache_type = depth_runtime_config.decoder.static_cache_type;
        // Codebooks after the first attend over the K/V carried in the graph; use
        // the same flash attention as the per-codebook path's cached decode.
        if (hidden_config_.stack.runtime.attention.prefill_mode == modules::DecoderAttentionMode::FlashGroupedViewKV) {
            hidden_config_.stack.runtime.attention.prefix_mode = modules::DecoderPrefixAttentionMode::FlashWithPrefix;
        }
        // Let the decoder hand back the prefix K/V it already concatenated.
        hidden_config_.stack.runtime.attention.prefix_state_returns_full_kv = true;
        hidden_weights_.stack = weights.depth.stack;
        hidden_weights_.final_norm = weights.depth.final_norm;
    }

    ~BreezeFusedDepthRuntime() {
        release();
    }

    static int64_t candidates_for(int64_t top_k) {
        return top_k <= 0 || top_k > kCodecCodebookSize ? kCodecCodebookSize : top_k;
    }

    struct Draw {  // one lane's frame: what it starts from, and where its noise comes from
        const float * cond_hidden = nullptr;
        const float * uncond_hidden = nullptr;
        int32_t first_token = 0;
        float guidance = 1.0F;
        uint64_t seed = 0;
        uint64_t offset_blocks = 0;
        std::mt19937 * rng = nullptr;
        uint64_t next_offset_blocks = 0;  // where this lane's next frame draws from, if it takes one more first token
    };

    std::vector<int32_t> run(
        const float * cond_hidden,
        const float * uncond_hidden,
        int32_t first_token,
        const BreezeGenerationRequest & request,
        bool paired,
        std::mt19937 & rng,
        const sampling::TorchCudaSamplingPolicy & policy,
        uint64_t offset_blocks,
        uint64_t next_offset_blocks) {
        return run({{cond_hidden, uncond_hidden, first_token, request.guidance_scale, request.seed, offset_blocks, &rng,
                     next_offset_blocks}},
                   request, paired, policy)[0];
    }

    // A frame for every lane at once; the sampling settings are the same for all.
    std::vector<std::vector<int32_t>> run(
        const std::vector<Draw> & draws,
        const BreezeGenerationRequest & request,
        bool paired,
        const sampling::TorchCudaSamplingPolicy & policy) {
        const auto lanes = static_cast<int64_t>(draws.size());
        const Key key{lanes, paired, request.depth_temperature, candidates_for(request.top_k), request.top_p};
        if (graph_ == nullptr || !(key == key_)) {
            build(key);
        }
        const size_t hidden_bytes = static_cast<size_t>(config_.hidden_size) * sizeof(float);
        const int64_t steps = config_.num_codebooks - 1;
        for (int64_t lane = 0; lane < lanes; ++lane) {
            const auto & draw = draws[static_cast<size_t>(lane)];
            const auto at = static_cast<size_t>(lane);
            ggml_backend_tensor_set(hidden_in_, draw.cond_hidden, at * hidden_bytes, hidden_bytes);
            if (paired) {
                ggml_backend_tensor_set(hidden_in_, draw.uncond_hidden, (static_cast<size_t>(lanes) + at) * hidden_bytes, hidden_bytes);
            }
            ggml_backend_tensor_set(first_token_in_, &draw.first_token, at * sizeof(int32_t), sizeof(int32_t));
            ggml_backend_tensor_set(guidance_in_, &draw.guidance, at * sizeof(float), sizeof(float));
        }
        std::vector<int64_t> order(draws.size());
        std::iota(order.begin(), order.end(), 0);
        const auto on_cores = [&](const auto & job) {
            if (lanes == 1) {
                job(0);
            } else {
                for_each_on_all_cores(order, job);
            }
        };
        std::vector<Noise> noise(draws.size());
        on_cores([&](int64_t lane) {
            const auto & draw = draws[static_cast<size_t>(lane)];
            auto & own = noise[static_cast<size_t>(lane)];
            if (!policy.cuda_fast_path) {
                own.values.resize(static_cast<size_t>(steps * kCodecCodebookSize));
                for (float & value : own.values) {
                    const double uniform = (static_cast<double>((*draw.rng)()) + 0.5) / 4294967296.0;
                    value = static_cast<float>(-std::log(-std::log(uniform)));
                }
                return;
            }
            const auto made = std::find_if(ahead_.begin(), ahead_.end(), [&](const Noise & other) {
                return other.seed == draw.seed && other.offset_blocks == draw.offset_blocks;
            });
            if (made != ahead_.end()) {
                own = *made;
            } else {
                fill(own, draw.seed, draw.offset_blocks, policy);
            }
        });
        for (int64_t lane = 0; lane < lanes; ++lane) {
            for (int64_t step = 0; step < steps; ++step) {
                std::copy_n(noise[static_cast<size_t>(lane)].values.data() + step * kCodecCodebookSize, kCodecCodebookSize,
                            noise_staging_.data() + (step * lanes + lane) * kCodecCodebookSize);
            }
        }
        ggml_backend_tensor_set(noise_in_, noise_staging_.data(), 0, noise_staging_.size() * sizeof(float));
        core::set_backend_threads(backend_, threads_);
        if (ggml_backend_graph_compute_async(backend_, graph_) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("BreezeTTS fused depth graph compute failed");
        }
        if (policy.cuda_fast_path) {
            // The next frame's noise depends only on the seed and the offset, so it is made while the GPU has this one.
            ahead_.resize(draws.size());
            on_cores([&](int64_t lane) {
                const auto & draw = draws[static_cast<size_t>(lane)];
                fill(ahead_[static_cast<size_t>(lane)], draw.seed, draw.next_offset_blocks, policy);
            });
        }
        ggml_backend_synchronize(backend_);
        std::vector<int32_t> tokens(static_cast<size_t>(steps * lanes));
        ggml_backend_tensor_get(tokens_out_, tokens.data(), 0, tokens.size() * sizeof(int32_t));
        std::vector<std::vector<int32_t>> frames(draws.size());
        for (size_t lane = 0; lane < draws.size(); ++lane) {
            auto & frame = frames[lane];
            frame.push_back(draws[lane].first_token);
            for (int64_t step = 0; step < steps; ++step) {
                const int32_t token = tokens[static_cast<size_t>(step * lanes) + lane];
                if (token < 0 || token >= kCodecCodebookSize) {
                    throw std::runtime_error(
                        "BreezeTTS fused depth sampled an invalid token " + std::to_string(token) + " at codebook " +
                        std::to_string(frame.size()));
                }
                frame.push_back(token);
            }
        }
        return frames;
    }

private:
    struct Noise {  // one lane's frame of sampling noise: a row of the codebook's size per step
        uint64_t seed = 0;
        uint64_t offset_blocks = 0;
        std::vector<float> values;
    };

    // Exponential race: argmax(logits / T - log E) samples softmax(logits / T).
    // With the torch CUDA policy, E is the per-codebook sampler's own draw for
    // each token, so the device picks the token it would have picked.
    void fill(Noise & noise, uint64_t seed, uint64_t offset_blocks, const sampling::TorchCudaSamplingPolicy & policy) const {
        const auto population = static_cast<uint64_t>(config_.vocab_size);
        const uint64_t per_step = sampling::torch_cuda_tensor_iterator_offset_blocks(population, policy);
        noise.seed = seed;
        noise.offset_blocks = offset_blocks;
        noise.values.resize(static_cast<size_t>((config_.num_codebooks - 1) * kCodecCodebookSize));
        float * value = noise.values.data();
        for (int64_t step = 0; step < config_.num_codebooks - 1; ++step) {
            for (int64_t token = 0; token < kCodecCodebookSize; ++token) {
                const float exponential = sampling::torch_cuda_tensor_iterator_exponential_element_at_offset(
                    seed,
                    population,
                    static_cast<uint64_t>(token),
                    offset_blocks + static_cast<uint64_t>(step) * per_step,
                    policy.multiprocessor_count,
                    policy.max_threads_per_multiprocessor);
                *value++ = static_cast<float>(-std::log(static_cast<double>(exponential)));
            }
        }
    }

    struct Key {
        int64_t lanes = 0;
        bool paired = false;
        float temperature = 1.0F;
        int64_t candidates = 0;
        float top_p = 1.0F;

        bool operator==(const Key & other) const {
            return lanes == other.lanes && paired == other.paired && temperature == other.temperature && candidates == other.candidates &&
                   top_p == other.top_p;
        }
    };

    void release() {
        if (graph_ != nullptr) {
            core::release_backend_graph_resources(backend_, graph_);
            graph_ = nullptr;
        }
        if (gallocr_ != nullptr) {
            ggml_gallocr_free(gallocr_);
            gallocr_ = nullptr;
        }
        graph_ctx_.reset();
        if (inputs_buffer_ != nullptr) {
            ggml_backend_buffer_free(inputs_buffer_);
            inputs_buffer_ = nullptr;
        }
        inputs_ctx_.reset();
        masks_in_.clear();
        open_masks_in_.clear();
        tokens_out_ = nullptr;
    }

    void build(const Key & key) {
        release();
        const int64_t lanes = key.lanes;
        const int64_t batch = key.paired ? 2 * lanes : lanes;
        const int64_t hidden = config_.hidden_size;
        const int64_t depth_hidden = config_.depth_hidden_size;
        const int64_t vocab = config_.vocab_size;
        const int64_t candidates = key.candidates;
        const int64_t steps = config_.num_codebooks - 1;

        // Graph inputs live in their own buffer so the graph allocator never
        // reuses them; positions and masks are uploaded once per build.
        inputs_ctx_.reset(ggml_init({ggml_tensor_overhead() * static_cast<size_t>(2 * steps + 8), nullptr, true}));
        if (inputs_ctx_ == nullptr) {
            throw std::runtime_error("failed to initialize BreezeTTS fused depth input context");
        }
        hidden_in_ = ggml_new_tensor_2d(inputs_ctx_.get(), GGML_TYPE_F32, hidden, batch);
        first_token_in_ = ggml_new_tensor_1d(inputs_ctx_.get(), GGML_TYPE_I32, lanes);
        guidance_in_ = ggml_new_tensor_2d(inputs_ctx_.get(), GGML_TYPE_F32, 1, lanes);
        noise_in_ = ggml_new_tensor_3d(inputs_ctx_.get(), GGML_TYPE_F32, kCodecCodebookSize, lanes, steps);
        positions_in_ = ggml_new_tensor_1d(inputs_ctx_.get(), GGML_TYPE_I32, steps + 1);
        tokens_out_ = ggml_new_tensor_2d(inputs_ctx_.get(), GGML_TYPE_I32, lanes, steps);  // every step writes its row: one download
        for (int64_t length = 2; length <= steps + 1; ++length) {
            masks_in_.push_back(ggml_new_tensor_4d(inputs_ctx_.get(), GGML_TYPE_F16, length, length, 1, batch));
        }
        for (int64_t length = 2; length <= steps + 1; ++length) {
            open_masks_in_.push_back(ggml_new_tensor_4d(inputs_ctx_.get(), GGML_TYPE_F16, length, 1, 1, batch));
        }
        for (ggml_tensor * tensor = ggml_get_first_tensor(inputs_ctx_.get()); tensor != nullptr;
             tensor = ggml_get_next_tensor(inputs_ctx_.get(), tensor)) {
            ggml_set_input(tensor);
        }
        inputs_buffer_ = ggml_backend_alloc_ctx_tensors(inputs_ctx_.get(), backend_);
        if (inputs_buffer_ == nullptr) {
            throw std::runtime_error("failed to allocate BreezeTTS fused depth inputs");
        }
        std::vector<int32_t> positions(static_cast<size_t>(steps + 1));
        for (int64_t i = 0; i <= steps; ++i) {
            positions[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        }
        ggml_backend_tensor_set(positions_in_, positions.data(), 0, positions.size() * sizeof(int32_t));
        for (int64_t length = 2; length <= steps + 1; ++length) {
            const auto mask = modules::causal_prefill_mask_values(batch, length);
            ggml_backend_tensor_set(masks_in_[static_cast<size_t>(length - 2)], mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
            // A single new query sees the whole prefix: an all-zero mask.
            const std::vector<ggml_fp16_t> open(static_cast<size_t>(batch * length), ggml_fp32_to_fp16(0.0F));
            ggml_backend_tensor_set(open_masks_in_[static_cast<size_t>(length - 2)], open.data(), 0, open.size() * sizeof(ggml_fp16_t));
        }
        noise_staging_.assign(static_cast<size_t>(kCodecCodebookSize * lanes * steps), 0.0F);

        graph_ctx_.reset(ggml_init({graph_arena_bytes_, nullptr, true}));
        if (graph_ctx_ == nullptr) {
            throw std::runtime_error("failed to initialize BreezeTTS fused depth graph context");
        }
        ggml_context * g = graph_ctx_.get();
        core::ModuleBuildContext ctx{g, "breeze_tts.fused_depth", backend_type_};

        ggml_tensor * prefix = ggml_reshape_3d(
            g,
            modules::LinearModule({hidden, depth_hidden, false})
                .build(ctx, core::wrap_tensor(hidden_in_, core::TensorShape::from_dims({batch, hidden})), projector_)
                .tensor,
            depth_hidden, 1, batch);
        const auto embed = [&](int64_t codebook, ggml_tensor * token) {
            auto * rows = ggml_reshape_3d(
                g, ggml_get_rows(g, codes_.tables(g, codebook), ggml_reshape_1d(g, token, lanes)), depth_hidden, 1, lanes);
            return key.paired ? ggml_repeat(g, rows, prefix) : rows;
        };

        ggml_tensor * sequence = ggml_concat(g, prefix, embed(0, first_token_in_), 1);
        const size_t head_row = heads_.tensor->nb[1];
        const size_t head_stride = heads_.tensor->nb[2];
        // With the in-graph KV state each step after the first feeds a single
        // new token, keeping every projection a narrow mat-vec instead of
        // re-running the whole prefix.
        std::optional<modules::DecoderStackState> state;
        std::vector<ggml_tensor *> tokens;
        for (int64_t codebook = 1; codebook <= steps; ++codebook) {
            const int64_t length = codebook + 1;
            const bool cached = codebook > 1;
            const int64_t step_tokens = cached ? 1 : length;
            std::optional<core::TensorValue> mask = core::wrap_tensor(
                open_masks_in_[static_cast<size_t>(codebook - 1)],
                core::TensorShape::from_dims({batch, 1, 1, length}),
                GGML_TYPE_F16);
            if (!cached) {
                mask = core::wrap_tensor(
                    masks_in_[static_cast<size_t>(codebook - 1)],
                    core::TensorShape::from_dims({batch, 1, length, length}),
                    GGML_TYPE_F16);
            }
            auto positions = core::wrap_tensor(
                ggml_view_1d(g, positions_in_, step_tokens, cached ? static_cast<size_t>(codebook) * sizeof(int32_t) : 0),
                core::TensorShape::from_dims({step_tokens}), GGML_TYPE_I32);
            if (backend_type_ == core::BackendType::Vulkan) {
                // Vulkan RoPE requires base-aligned position buffers.
                positions = core::ensure_backend_addressable_layout(ctx, positions);
            }
            auto out = modules::DecoderHiddenModule(hidden_config_).build(
                ctx,
                core::wrap_tensor(sequence, core::TensorShape::from_dims({batch, step_tokens, depth_hidden})),
                positions,
                hidden_weights_,
                cached ? state : std::nullopt,
                mask);
            if (!cached) {
                state = out.state;
            } else {
                // The decoder already concatenated the prefix K/V; reuse it.
                for (size_t layer = 0; layer < state->layers.size(); ++layer) {
                    state->layers[layer].key = out.state.layers[layer].key;
                    state->layers[layer].value = out.state.layers[layer].value;
                }
            }
            auto * last = ggml_reshape_2d(g, ggml_cont(g, out.hidden.tensor), depth_hidden, batch);
            auto head = core::wrap_tensor(
                ggml_view_2d(g, heads_.tensor, depth_hidden, vocab, head_row, static_cast<size_t>(codebook - 1) * head_stride),
                core::TensorShape::from_dims({vocab, depth_hidden}),
                heads_.type);
            auto * logits = modules::LinearModule({depth_hidden, vocab, false})
                                .build(ctx,
                                       core::wrap_tensor(last, core::TensorShape::from_dims({batch, depth_hidden})),
                                       modules::LinearWeights{head, std::nullopt})
                                .tensor;
            // Reserved ids >= codebook size are suppressed by only looking at
            // the first kCodecCodebookSize logits.
            ggml_tensor * scores = ggml_view_2d(g, logits, kCodecCodebookSize, lanes, logits->nb[1], 0);
            if (key.paired) {
                auto * uncond = ggml_view_2d(
                    g, logits, kCodecCodebookSize, lanes, logits->nb[1], static_cast<size_t>(lanes) * logits->nb[1]);
                scores = ggml_add(g, uncond, ggml_mul(g, ggml_sub(g, scores, uncond), guidance_in_));
            }
            scores = ggml_scale(g, scores, 1.0F / key.temperature);
            auto * order = ggml_cont(g, ggml_argsort_top_k(g, scores, candidates));
            auto * values = ggml_reshape_2d(
                g, ggml_get_rows(g, ggml_reshape_3d(g, scores, 1, kCodecCodebookSize, lanes), order), candidates, lanes);
            if (key.top_p < 1.0F) {
                // Keep a candidate while the mass strictly before it (sorted
                // descending) is below top_p, matching HF TopPLogitsWarper.
                auto * probs = ggml_soft_max(g, values);
                auto * before = ggml_sub(g, ggml_cumsum(g, probs), probs);
                auto * keep = ggml_step(g, ggml_scale_bias(g, before, -1.0F, key.top_p));
                values = ggml_add(g, values, ggml_scale_bias(g, keep, 1.0e30F, -1.0e30F));
            }
            // Noise is indexed by token id; gather it in candidate order.
            auto * noise_row = ggml_view_2d(
                g, noise_in_, kCodecCodebookSize, lanes, noise_in_->nb[1], static_cast<size_t>(codebook - 1) * noise_in_->nb[2]);
            auto * noise = ggml_reshape_2d(
                g, ggml_get_rows(g, ggml_reshape_3d(g, noise_row, 1, kCodecCodebookSize, lanes), order), candidates, lanes);
            auto * choice = ggml_argmax(g, ggml_add(g, values, noise));
            auto * token = ggml_get_rows(g, ggml_reshape_3d(g, order, 1, candidates, lanes), ggml_reshape_2d(g, choice, 1, lanes));
            tokens.push_back(ggml_reshape_1d(g, token, lanes));
            if (codebook < steps) {
                sequence = embed(codebook, token);
            }
        }

        graph_ = ggml_new_graph_custom(g, kGraphNodes, false);
        for (size_t step = 0; step < tokens.size(); ++step) {
            ggml_build_forward_expand(graph_, ggml_cpy(g, tokens[step], ggml_view_1d(g, tokens_out_, lanes, step * tokens_out_->nb[1])));
        }
        gallocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
        if (gallocr_ == nullptr || !ggml_gallocr_reserve(gallocr_, graph_) || !ggml_gallocr_alloc_graph(gallocr_, graph_)) {
            throw std::runtime_error("failed to allocate BreezeTTS fused depth graph");
        }
        key_ = key;
        engine::debug::trace_log_scalar("breeze_tts.fused_depth.graph_nodes", static_cast<int64_t>(ggml_graph_n_nodes(graph_)));
    }

    static constexpr size_t kGraphNodes = 65536;

    ggml_backend_t backend_ = nullptr;
    core::BackendType backend_type_;
    int threads_ = 1;
    size_t graph_arena_bytes_;
    BreezeTTSConfig config_;
    modules::DecoderHiddenConfig hidden_config_;
    modules::DecoderHiddenWeights hidden_weights_;
    modules::LinearWeights projector_;
    core::TensorValue heads_;
    const BreezeCodeRows & codes_;
    std::unique_ptr<ggml_context, GgmlContextDeleter> inputs_ctx_;
    ggml_backend_buffer_t inputs_buffer_ = nullptr;
    std::unique_ptr<ggml_context, GgmlContextDeleter> graph_ctx_;
    ggml_gallocr_t gallocr_ = nullptr;
    ggml_cgraph * graph_ = nullptr;
    ggml_tensor * hidden_in_ = nullptr;
    ggml_tensor * first_token_in_ = nullptr;
    ggml_tensor * guidance_in_ = nullptr;
    ggml_tensor * noise_in_ = nullptr;
    ggml_tensor * positions_in_ = nullptr;
    std::vector<ggml_tensor *> masks_in_;
    std::vector<ggml_tensor *> open_masks_in_;
    ggml_tensor * tokens_out_ = nullptr;
    std::vector<float> noise_staging_;
    std::vector<Noise> ahead_;
    Key key_;
};

// Takes a frame's codes in a few passes instead of one per code: a small network of its own (the guesser) guesses the
// next codes, and the depth decoder checks them all in one pass. ggml_block_verify says how many stay and draws the code
// after them so that the codes are drawn as they are without the guesser; only which codes a seed gives differs. With the
// environment variable BREEZE_CHECK_ONE_BY_ONE a guess stays with the chance min(1, p / q) and the first one refused is
// drawn anew from max(0, p - q) (Leviathan et al. 2023): the same distribution, fewer guesses kept. One sequence, no
// top-p; CUDA.
class BreezeGuessedDepthRuntime {
public:
    BreezeGuessedDepthRuntime(
        const std::filesystem::path & path,
        ggml_backend_t backend,
        core::BackendType backend_type,
        int threads,
        const BreezeTTSConfig & config,
        const modules::CausalDecoderRuntimeConfig & depth_runtime_config,
        const BreezeWeights & weights)
        : backend_(backend),
          backend_type_(backend_type),
          threads_(std::max(1, threads)),
          places_(config.num_codebooks - 1),
          hidden_(config.hidden_size),
          dim_(config.depth_hidden_size),
          vocab_(config.vocab_size),
          stack_(depth_runtime_config.decoder.stack),
          layers_(weights.depth.stack),
          final_norm_(weights.depth.final_norm),
          projector_(weights.depth_projector),
          heads_(weights.depth_heads),
          codes_(*weights.depth_codes),
          store_(backend, backend_type, "breeze_tts.guesser.weights", 1024ull * 1024ull) {
        // Every row is rounded before it goes into the cache.
        stack_.activation_cast.after_static_cache_update = false;
        const auto source = assets::open_tensor_source(path);
        const auto matrix = [&](const std::string & name, int64_t out, int64_t in) {
            return modules::LinearWeights{
                store_.load_tensor(*source, name + ".weight", assets::TensorStorageType::Native, {out, in}), std::nullopt};
        };
        const auto scale = [&](const std::string & name) {
            return binding::norm_weight_from_source(store_, *source, name, dim_);
        };
        const auto rows = [&](const std::string & name) { return source->require_metadata(name + ".weight").shape.front(); };
        guesser_.start = matrix("first", dim_, hidden_);
        guesser_.start_feed = {scale("first_norm"), {}, matrix("first_up", rows("first_up"), dim_), matrix("first_down", dim_, rows("first_up"))};
        guesser_.state = matrix("state", dim_, dim_);
        guesser_.state_norm = scale("state_norm");
        const auto guesser_code = matrix("code", dim_, dim_);
        const auto code_norm = scale("code_norm");
        for (int64_t i = 0; source->has_tensor("feed." + std::to_string(i) + ".gate.weight"); ++i) {
            const std::string at = "feed." + std::to_string(i);
            const int64_t width = rows(at + ".gate");
            guesser_.feed.push_back({scale(at + ".norm"), matrix(at + ".gate", width, dim_), matrix(at + ".up", width, dim_),
                                     matrix(at + ".down", dim_, width)});
        }
        guesser_.scores = matrix("scores", places_ * vocab_, dim_).weight;
        guesser_.place = store_.load_f32_tensor(*source, "place.weight", {places_ * kDistances, dim_});
        guesser_.sharp = source->require_f32("scale", {1}).front();
        for (const bool paired : {false, true}) {
            auto & plan = sides_[paired ? 1 : 0].plan;
            for (const float guesses : source->require_f32(paired ? "plan.guided" : "plan.plain", {places_})) {
                plan.push_back(static_cast<int64_t>(guesses));
                if (plan.back() < 0 || plan.back() >= kDistances || plan.back() > places_ - static_cast<int64_t>(plan.size())) {
                    throw std::runtime_error("BreezeTTS guesser plan does not fit the depth decoder");
                }
            }
        }
        store_.upload();
        guesser_.codes = std::make_unique<BreezeCodeRows>(
            backend, kGuesserRows, config, weights.audio_embedding, projector_, [&](ggml_context * g, ggml_tensor * rows) {
                core::ModuleBuildContext ctx{g, "breeze_tts.guesser.codes", backend_type_};
                return ggml_mul_mat(g, guesser_code.weight.tensor, norm(ctx, rows, code_norm));
            });
    }

    ~BreezeGuessedDepthRuntime() {
        for (auto & side : sides_) {
            release(side);
        }
    }

    std::vector<int32_t> run(const BreezeFusedDepthRuntime::Draw & draw, const BreezeGenerationRequest & request, bool paired) {
        auto & side = sides_[paired ? 1 : 0];
        const float temperature = request.depth_temperature;
        const int64_t candidates = BreezeFusedDepthRuntime::candidates_for(request.top_k);
        if (side.rounds.empty() || side.temperature != temperature || side.candidates != candidates) {
            release(side);
            side.temperature = temperature;
            side.candidates = candidates;
            try {
                build(side, paired);
            } catch (...) {  // the GPU's memory may be full: the next frame starts afresh
                release(side);
                throw;
            }
        }
        const size_t hidden_bytes = static_cast<size_t>(hidden_) * sizeof(float);
        ggml_backend_tensor_set_async(backend_, side.hidden, draw.cond_hidden, 0, hidden_bytes);
        if (paired) {
            ggml_backend_tensor_set_async(backend_, side.hidden, draw.uncond_hidden, hidden_bytes, hidden_bytes);
        }
        ggml_backend_tensor_set_async(backend_, side.last_code, &draw.first_token, 0, sizeof(int32_t));
        std::mt19937_64 rng(draw.seed * 0x9E3779B97F4A7C15ull ^ draw.next_offset_blocks);
        std::vector<float> numbers(static_cast<size_t>(places_ * kUses * kDistances + 1));
        for (float & number : numbers) {
            number = static_cast<float>(rng() >> 40) * 0x1p-24F;  // every multiple of 2^-24 in [0, 1)
        }
        numbers.back() = draw.guidance;
        ggml_backend_tensor_set_async(backend_, side.numbers, numbers.data(), 0, numbers.size() * sizeof(float));
        core::set_backend_threads(backend_, threads_);

        std::vector<int32_t> frame{draw.first_token};
        std::vector<int32_t> out(static_cast<size_t>(ggml_nelements(side.out)));
        while (static_cast<int64_t>(frame.size()) <= places_) {
            const auto & round = side.rounds[frame.size() - 1];
            if (ggml_backend_graph_compute_async(backend_, round.graph) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("BreezeTTS guessed depth graph compute failed");
            }
            ggml_backend_tensor_get_async(backend_, side.out, out.data(), 0, out.size() * sizeof(int32_t));
            ggml_backend_synchronize(backend_);
            const int32_t kept = out[0];
            if (kept < 0 || kept > round.guesses) {
                throw std::runtime_error("BreezeTTS guessed depth kept an impossible number of guesses");
            }
            frame.insert(frame.end(), out.begin() + 2, out.begin() + 2 + kept);
            frame.push_back(out[1]);
        }
        for (const int32_t token : frame) {
            if (token < 0 || token >= kCodecCodebookSize) {
                throw std::runtime_error("BreezeTTS guessed depth sampled an invalid token " + std::to_string(token));
            }
        }
        return frame;
    }

private:
    static constexpr int64_t kDistances = 8;  // the guesser knows a guess's distance from the last code, 1 to 7
    static constexpr int64_t kUses = 3;       // what random numbers are for: to guess, to keep, to draw
    static constexpr size_t kGraphNodes = 4096;
    static constexpr ggml_type kGuesserRows = GGML_TYPE_F16;  // rounds what is guessed, not what is kept

    struct Feed {
        modules::NormWeights norm;
        modules::LinearWeights gate, up, down;
    };
    struct Guesser {
        modules::LinearWeights start, state;
        Feed start_feed;
        modules::NormWeights state_norm;
        std::unique_ptr<BreezeCodeRows> codes;  // the depth decoder's rows, normed and through the guesser's own matrix
        std::vector<Feed> feed;
        core::TensorValue scores, place;
        float sharp = 1.0F;
    };
    struct Round {  // with codes 0 to `last` known, one graph guesses the next ones and checks them
        std::unique_ptr<ggml_context, GgmlContextDeleter> ctx;
        ggml_cgraph * graph = nullptr;
        int64_t guesses = 0;
    };
    struct Side {  // plain or guided: its graphs, and what a frame keeps on the GPU from round to round
        std::vector<int64_t> plan;
        float temperature = 0.0F;
        int64_t candidates = 0;
        std::vector<Round> rounds;
        ggml_gallocr_t gallocr = nullptr;  // one buffer for all rounds: they never run at once
        std::unique_ptr<ggml_context, GgmlContextDeleter> ctx;
        ggml_backend_buffer_t buffer = nullptr;
        ggml_tensor * hidden = nullptr;
        ggml_tensor * numbers = nullptr;    // for the round from each place kUses rows of random numbers, then the guidance
        ggml_tensor * features = nullptr;   // the depth decoder's guided state after each code
        ggml_tensor * out = nullptr;        // how many guesses stay, the last code known, the guesses after it
        ggml_tensor * last_code = nullptr;  // its place in `out`
        ggml_tensor * believed = nullptr;   // the guesser's chances for each guess of a round
        ggml_tensor * countdown = nullptr;  // kDistances to 1: makes the first of several ones the largest
        std::vector<ggml_tensor *> keys, values, positions, slots, masks;
    };

    void build(Side & side, bool paired) {
        const int64_t batch = paired ? 2 : 1;
        const int64_t length = places_ + 1;  // the language model's state, then codes 0 to places_ - 1
        const auto layers = static_cast<size_t>(stack_.layers);
        side.ctx.reset(ggml_init({ggml_tensor_overhead() * (2 * layers + 3 * static_cast<size_t>(places_) + 8), nullptr, true}));
        ggml_context * c = side.ctx.get();
        side.hidden = ggml_new_tensor_2d(c, GGML_TYPE_F32, hidden_, batch);
        side.numbers = ggml_new_tensor_1d(c, GGML_TYPE_F32, places_ * kUses * kDistances + 1);
        side.features = ggml_new_tensor_2d(c, GGML_TYPE_F32, dim_, length);
        side.out = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1 + kDistances);
        side.believed = ggml_new_tensor_2d(c, GGML_TYPE_F32, kCodecCodebookSize, kDistances);
        side.last_code = ggml_view_1d(c, side.out, 1, sizeof(int32_t));
        side.countdown = ggml_new_tensor_1d(c, GGML_TYPE_F32, kDistances);
        for (size_t layer = 0; layer < layers; ++layer) {
            side.keys.push_back(ggml_new_tensor_4d(c, GGML_TYPE_F16, stack_.head_dim, stack_.num_key_value_heads, length, batch));
            side.values.push_back(ggml_new_tensor_4d(c, GGML_TYPE_F16, stack_.head_dim, stack_.num_key_value_heads, length, batch));
        }
        for (int64_t last = 0; last < places_; ++last) {
            const int64_t columns = columns_of(side, last);
            side.positions.push_back(ggml_new_tensor_1d(c, GGML_TYPE_I32, columns));
            side.slots.push_back(ggml_new_tensor_1d(c, GGML_TYPE_I32, batch * columns));
            side.masks.push_back(ggml_new_tensor_4d(c, GGML_TYPE_F16, length, columns, 1, batch));
        }
        side.buffer = ggml_backend_alloc_ctx_tensors(c, backend_);
        if (side.buffer == nullptr) {
            throw std::runtime_error("failed to allocate BreezeTTS guessed depth state");
        }
        ggml_backend_buffer_clear(side.buffer, 0);  // a masked slot still takes part, times zero: it must hold a number
        std::vector<float> countdown(static_cast<size_t>(kDistances));
        for (int64_t i = 0; i < kDistances; ++i) {
            countdown[static_cast<size_t>(i)] = static_cast<float>(kDistances - i);
        }
        ggml_backend_tensor_set(side.countdown, countdown.data(), 0, countdown.size() * sizeof(float));
        for (int64_t last = 0; last < places_; ++last) {
            const int64_t columns = columns_of(side, last);
            const int64_t at = last == 0 ? 0 : last + 1;
            std::vector<int32_t> positions, slots;
            std::vector<ggml_fp16_t> mask;
            for (int64_t b = 0; b < batch; ++b) {
                for (int64_t column = 0; column < columns; ++column) {
                    slots.push_back(static_cast<int32_t>(b * length + at + column));
                    if (b == 0) {
                        positions.push_back(static_cast<int32_t>(at + column));
                    }
                    for (int64_t seen = 0; seen < length; ++seen) {
                        mask.push_back(ggml_fp32_to_fp16(seen <= at + column ? 0.0F : -std::numeric_limits<float>::infinity()));
                    }
                }
            }
            const auto i = static_cast<size_t>(last);
            ggml_backend_tensor_set(side.positions[i], positions.data(), 0, positions.size() * sizeof(int32_t));
            ggml_backend_tensor_set(side.slots[i], slots.data(), 0, slots.size() * sizeof(int32_t));
            ggml_backend_tensor_set(side.masks[i], mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
        }
        for (int64_t last = 0; last < places_; ++last) {
            side.rounds.push_back(build_round(side, last, batch));
        }
        // The largest is reserved first, so the buffer never moves under a graph already placed in it.
        side.gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
        bool ok = side.gallocr != nullptr;
        for (const bool placing : {false, true}) {
            for (auto & round : side.rounds) {
                ok = ok && (placing ? ggml_gallocr_alloc_graph(side.gallocr, round.graph) : ggml_gallocr_reserve(side.gallocr, round.graph));
            }
        }
        if (!ok) {
            throw std::runtime_error("failed to allocate BreezeTTS guessed depth graphs");
        }
        for (const auto & round : side.rounds) {
            ggml_graph_set_fixed(round.graph);
        }
    }

    ggml_tensor * norm(core::ModuleBuildContext & ctx, ggml_tensor * x, const modules::NormWeights & w) const {  // [dim, n, batch]
        auto input = core::wrap_tensor(x, core::TensorShape::from_dims({x->ne[2], x->ne[1], dim_}));
        return modules::RMSNormModule({dim_, stack_.rms_norm_eps, true, false, false, false,
                                       stack_.activation_cast.norm_intermediate_type}).build(ctx, input, w).tensor;
    }

    static int64_t columns_of(const Side & side, int64_t last) {  // the state goes in with code 0
        return side.plan[static_cast<size_t>(last)] + 1 + (last == 0 ? 1 : 0);
    }

    Round build_round(const Side & side, int64_t last, int64_t batch) const {
        Round round;
        const int64_t guesses = round.guesses = side.plan[static_cast<size_t>(last)];
        const bool start = last == 0;
        round.ctx.reset(ggml_init({ggml_tensor_overhead() * kGraphNodes + ggml_graph_overhead_custom(kGraphNodes, false), nullptr, true}));
        ggml_context * g = round.ctx.get();
        core::ModuleBuildContext ctx{g, "breeze_tts.guessed_depth", backend_type_};
        round.graph = ggml_new_graph_custom(g, kGraphNodes, false);
        const auto linear = [&](ggml_tensor * x, const modules::LinearWeights & w) {
            const int64_t out = w.weight.shape.dims[0];
            return modules::LinearModule({x->ne[0], out, false}).build(
                ctx, core::wrap_tensor(x, core::TensorShape::from_dims({x->ne[1], x->ne[0]})), w).tensor;
        };
        const auto row = [&](ggml_tensor * x, int64_t at) {
            return ggml_view_2d(g, x, x->ne[0], 1, x->nb[1], static_cast<size_t>(at) * x->nb[1]);
        };
        const auto flat = [&](ggml_tensor * x) { return ggml_reshape_2d(g, x, dim_, 1); };
        const auto guided = [&](ggml_tensor * both) {  // [n, columns, batch] -> [n, columns]
            auto * cond = ggml_view_2d(g, both, both->ne[0], both->ne[1], both->nb[1], 0);
            if (batch == 1) {
                return ggml_cont(g, cond);
            }
            auto * uncond = ggml_view_2d(g, both, both->ne[0], both->ne[1], both->nb[1], both->nb[2]);
            auto * guidance = ggml_view_1d(g, side.numbers, 1, static_cast<size_t>(places_ * kUses * kDistances) * sizeof(float));
            return ggml_add(g, uncond, ggml_mul(g, ggml_sub(g, cond, uncond), guidance));
        };
        // Every round's own, since with ggml_block_verify where a round ends says something about the numbers behind it.
        const auto numbers = [&](int64_t use, int64_t distance, int64_t n) {  // [1, n]
            const int64_t at = one_by_one_ ? use * places_ + last + distance : (last * kUses + use) * kDistances + distance;
            return ggml_view_2d(g, side.numbers, 1, n, sizeof(float), static_cast<size_t>(at) * sizeof(float));
        };
        // Scores [vocab, 1, n] -> the chance of each code among the best `candidates`, [kCodecCodebookSize, n].
        const auto chances = [&](ggml_tensor * scores, float sharp) {
            return ggml_top_k_soft_max(g, ggml_view_2d(g, scores, kCodecCodebookSize, scores->ne[2], scores->nb[2], 0),
                                       static_cast<int>(side.candidates), sharp / side.temperature);
        };
        const auto chance_of = [&](ggml_tensor * chance, ggml_tensor * tokens) {  // [n]
            const int64_t n = tokens->ne[0];
            return ggml_reshape_1d(g, ggml_get_rows(g, ggml_reshape_3d(g, chance, 1, kCodecCodebookSize, n),
                                                    ggml_reshape_2d(g, tokens, 1, n)), n);
        };
        // Computes `node` straight into the place that `to` views, without a copy.
        const auto keep = [&](ggml_tensor * node, ggml_tensor * to) {
            GGML_ASSERT(node->op != GGML_OP_NONE && node->view_src == nullptr && to->view_src != nullptr);
            GGML_ASSERT(ggml_nbytes(node) == ggml_nbytes(to) && ggml_is_contiguous(node) && ggml_is_contiguous(to));
            node->view_src = to->view_src;
            node->view_offs = to->view_offs;
            ggml_build_forward_expand(round.graph, node);
        };
        const auto believed_from = [&](int64_t first, int64_t n) {
            return ggml_view_2d(g, side.believed, kCodecCodebookSize, n, side.believed->nb[1], static_cast<size_t>(first) * side.believed->nb[1]);
        };
        const auto out = [&](int64_t from, int64_t n) {
            return ggml_view_1d(g, side.out, n, static_cast<size_t>(from) * sizeof(int32_t));
        };
        const auto feed = [&](ggml_tensor * x, const Feed & w, bool gated) {
            auto * y = flat(norm(ctx, x, w.norm));
            auto * inner = gated ? ggml_mul(g, ggml_silu(g, linear(y, w.gate)), linear(y, w.up)) : ggml_silu(g, linear(y, w.up));
            return ggml_add(g, x, linear(inner, w.down));
        };

        ggml_tensor * believed = guesses > 0 ? believed_from(0, guesses) : nullptr;
        if (guesses > 0) {
            ggml_tensor * code = side.last_code;
            ggml_tensor * heard = nullptr;
            if (start) {
                heard = feed(linear(guided(ggml_reshape_3d(g, side.hidden, hidden_, 1, batch)), guesser_.start), guesser_.start_feed, false);
            } else {
                heard = row(side.features, last);
            }
            for (int64_t i = 1; i <= guesses; ++i) {
                auto * x = ggml_add(g, ggml_get_rows(g, guesser_.codes->tables(g, last + i - 1), code),
                                    linear(flat(norm(ctx, heard, guesser_.state_norm)), guesser_.state));
                x = ggml_add(g, x, row(guesser_.place.tensor, last * kDistances + i));
                for (const auto & layer : guesser_.feed) {
                    x = feed(x, layer, true);
                }
                heard = ggml_add(g, x, heard);
                auto * all = guesser_.scores.tensor;
                auto * head = ggml_view_2d(g, all, dim_, vocab_, all->nb[1], static_cast<size_t>((last + i - 1) * vocab_) * all->nb[1]);
                auto * chance = chances(ggml_reshape_3d(g, ggml_mul_mat(g, head, heard), vocab_, 1, 1), guesser_.sharp);
                code = ggml_draw(g, chance, numbers(0, i - 1, 1), nullptr);
                keep(code, out(1 + i, 1));
                keep(chance, believed_from(i - 1, 1));
            }
        }

        const int64_t before = start ? 1 : 0;
        const int64_t columns = guesses + 1 + before;
        // The last code and its guesses side by side in `out`: the guesses were drawn there above, earlier in the graph.
        auto * codes = ggml_get_rows(g, codes_.tables(g, last, guesses + 1), ggml_reshape_2d(g, out(1, guesses + 1), 1, guesses + 1));
        ggml_tensor * x = ggml_reshape_3d(g, codes, dim_, guesses + 1, 1);
        x = batch == 1 ? x : ggml_repeat_4d(g, x, dim_, guesses + 1, batch, 1);
        if (start) {
            x = ggml_concat(g, ggml_reshape_3d(g, linear(side.hidden, projector_), dim_, 1, batch), x, 1);
        }
        const auto i = static_cast<size_t>(last);
        const auto positions = core::wrap_tensor(side.positions[i], core::TensorShape::from_dims({columns}), GGML_TYPE_I32);
        const auto slots = core::wrap_tensor(side.slots[i], core::TensorShape::from_dims({batch * columns}), GGML_TYPE_I32);
        const auto mask = core::wrap_tensor(side.masks[i], core::TensorShape::from_dims({batch, 1, columns, places_ + 1}), GGML_TYPE_F16);
        const auto cache_shape = core::TensorShape::from_dims({batch, places_ + 1, stack_.num_key_value_heads, stack_.head_dim});
        auto state = core::wrap_tensor(x, core::TensorShape::from_dims({batch, columns, dim_}));
        const modules::DecoderLayerModule layer(modules::decoder_layer_config_from_stack(stack_));
        for (size_t l = 0; l < layers_.layers.size(); ++l) {
            state = layer.build_with_static_cache_block(
                ctx, round.graph, state, positions, layers_.layers[l], core::wrap_tensor(side.keys[l], cache_shape, GGML_TYPE_F16),
                core::wrap_tensor(side.values[l], cache_shape, GGML_TYPE_F16), slots, mask).output;
        }
        auto * normed = norm(ctx, ggml_reshape_3d(g, state.tensor, dim_, columns, batch), final_norm_);
        auto * mixed = guided(ggml_view_3d(g, normed, dim_, guesses + 1, batch, normed->nb[1], normed->nb[2], static_cast<size_t>(before) * normed->nb[1]));
        keep(mixed, ggml_view_2d(g, side.features, dim_, guesses + 1, side.features->nb[1], static_cast<size_t>(last + 1) * side.features->nb[1]));

        auto * heads = ggml_view_3d(g, heads_.tensor, dim_, vocab_, guesses + 1, heads_.tensor->nb[1], heads_.tensor->nb[2],
                                    static_cast<size_t>(last) * heads_.tensor->nb[2]);
        auto * real = chances(ggml_mul_mat(g, heads, ggml_reshape_3d(g, mixed, dim_, 1, guesses + 1)), 1.0F);
        if (!one_by_one_) {
            const bool any = guesses > 0;
            keep(ggml_block_verify(g, real, numbers(2, 0, 1), believed, any ? out(2, guesses) : nullptr,
                                   any ? numbers(1, 0, guesses) : nullptr), out(0, 2));
            return round;
        }
        ggml_tensor * kept = nullptr;
        if (guesses > 0) {
            auto * tokens = out(2, guesses);
            auto * checked = ggml_view_2d(g, real, kCodecCodebookSize, guesses, real->nb[1], 0);
            auto * bar = ggml_mul(g, chance_of(believed, tokens), ggml_reshape_1d(g, numbers(1, 0, guesses), guesses));
            auto * refused = ggml_step(g, ggml_sub(g, bar, chance_of(checked, tokens)));
            auto * end = ggml_view_1d(g, side.countdown, 1, static_cast<size_t>(kDistances - 1) * sizeof(float));
            auto * weight = ggml_view_1d(g, side.countdown, guesses + 1, 0);
            kept = ggml_argmax(g, ggml_mul(g, ggml_concat(g, refused, end, 0), weight));
        }
        // A refused guess is redrawn from what the depth decoder's chances have over the guesser's.
        auto * drawn = ggml_draw(g, real, numbers(2, 0, guesses + 1), believed);
        if (kept != nullptr) {
            keep(kept, out(0, 1));
            drawn = ggml_get_rows(g, ggml_reshape_2d(g, drawn, 1, guesses + 1), kept);
        } else {
            keep(ggml_argmax(g, ggml_view_1d(g, side.countdown, 1, 0)), out(0, 1));  // 0
        }
        keep(drawn, side.last_code);
        return round;
    }

    void release(Side & side) {
        for (auto & round : side.rounds) {
            core::release_backend_graph_resources(backend_, round.graph, true);
        }
        if (side.gallocr != nullptr) {
            ggml_gallocr_free(side.gallocr);
        }
        if (side.buffer != nullptr) {
            ggml_backend_buffer_free(side.buffer);
        }
        Side empty;
        empty.plan = std::move(side.plan);
        side = std::move(empty);
    }

    ggml_backend_t backend_ = nullptr;
    core::BackendType backend_type_;
    int threads_ = 1;
    int64_t places_ = 0;  // the codes after the first
    int64_t hidden_ = 0;
    int64_t dim_ = 0;
    int64_t vocab_ = 0;
    modules::DecoderStackConfig stack_;
    modules::DecoderStackWeights layers_;
    modules::NormWeights final_norm_;
    modules::LinearWeights projector_;
    core::TensorValue heads_;
    const BreezeCodeRows & codes_;
    core::BackendWeightStore store_;
    Guesser guesser_;
    const bool one_by_one_ = std::getenv("BREEZE_CHECK_ONE_BY_ONE") != nullptr;
    std::array<Side, 2> sides_;
};

}  // namespace

struct BreezeGeneratorRuntime::Impl {
    Impl(
        std::shared_ptr<const BreezeTTSAssets> assets,
        core::ExecutionContext & execution,
        size_t graph_arena_bytes,
        size_t weight_context_bytes,
        assets::TensorStorageType storage_type,
        core::AttentionPreference attention_preference = core::AttentionPreference::Auto,
        Bf16ActivationMode bf16_activations = Bf16ActivationMode::Auto,
        BreezePerfOptions perf = {})
        : assets(std::move(assets)),
          execution(execution),
          tokenizer(this->assets),
          text_encoder(this->assets, execution, graph_arena_bytes, weight_context_bytes, storage_type),
          sampling_policy(sampling::resolve_torch_cuda_sampling_policy(
              execution.backend_type(),
              execution.config().device,
              "breeze_tts.sampling",
              "BreezeTTS",
              sampling::TorchCudaSamplingPolicyFailureMode::FallbackToDefault)) {
        if (this->assets == nullptr) {
            throw std::runtime_error("BreezeTTS generator requires assets");
        }
        const auto & config = this->assets->config;
        const bool allow_backbone_flash = core::resolve_flash_attention(
            execution.backend(), config.head_dim, attention_preference);
        const bool allow_depth_flash = core::resolve_flash_attention(
            execution.backend(), config.depth_head_dim, attention_preference);
        engine::debug::trace_log_scalar("breeze_tts.attention.allow_backbone_flash", allow_backbone_flash);
        engine::debug::trace_log_scalar("breeze_tts.attention.allow_depth_flash", allow_depth_flash);
        const bool bf16_reference = bf16_reference_enabled(bf16_activations, execution.backend_type());
        engine::debug::trace_log_scalar("breeze_tts.bf16_activations", bf16_reference);
        const bool cuda = execution.backend_type() == core::BackendType::Cuda;
        const bool perf_backend = cuda || execution.backend_type() == core::BackendType::Vulkan ||
            execution.backend_type() == core::BackendType::Metal;
        backbone_runtime_config = backbone_config(
            config, execution.backend_type(), graph_arena_bytes, allow_backbone_flash, bf16_reference,
            perf_backend && perf.skip_cache_round);
        depth_runtime_config = depth_config(
            config, execution.backend_type(), graph_arena_bytes, allow_depth_flash, bf16_reference,
            perf_backend && perf.skip_cache_round);
        const bool fused = perf_backend && perf.fused_depth;
        weights = load_weights(*this->assets, execution, weight_context_bytes, storage_type, backbone_runtime_config, fused);
        backbone_cond = std::make_unique<modules::CausalDecoderRuntime>(execution, backbone_runtime_config, weights->backbone);
        backbone_uncond = std::make_unique<modules::CausalDecoderRuntime>(execution, backbone_runtime_config, weights->backbone);
        direct_prefill = perf_backend && perf.direct_prefill;
        engine::debug::trace_log_scalar("breeze_tts.direct_prefill", direct_prefill);
        if (fused) {
            fused_depth = make_fused_depth();
            if (cuda && !perf.guesser.empty()) {
                guessed_depth = std::make_unique<BreezeGuessedDepthRuntime>(
                    perf.guesser, execution.backend(), execution.backend_type(), execution.config().threads, config,
                    depth_runtime_config, *weights);
            }
        } else {
            // The fused graph replaces the per-codebook depth runtimes entirely.
            depth_pair = std::make_unique<modules::CausalDecoderRuntime>(execution, depth_runtime_config, weights->depth);
            depth_projection = std::make_unique<BreezeDepthProjectionRuntime>(
                execution.backend(),
                execution.backend_type(),
                execution.config().threads,
                graph_arena_bytes,
                config,
                weights->depth_projector,
                weights->depth_heads);
        }
        engine::debug::trace_log_scalar("breeze_tts.fused_depth", fused_depth != nullptr);
        engine::debug::trace_log_scalar("breeze_tts.guessed_depth", guessed_depth != nullptr);
        backbone_batched_cfg = cuda && perf.batched_cfg;
        engine::debug::trace_log_scalar("breeze_tts.backbone_batched_cfg", backbone_batched_cfg);
        speech_encoder = std::make_unique<BreezeSpeechEncoderRuntime>(
            this->assets,
            execution,
            graph_arena_bytes,
            storage_type,
            storage_type,
            attention_preference);
        speech_decoder = std::make_unique<BreezeSpeechDecoderRuntime>(
            this->assets,
            execution,
            graph_arena_bytes,
            weight_context_bytes,
            storage_type,
            storage_type,
            attention_preference);
        depth_first_embed_staging_.assign(static_cast<size_t>(config.depth_hidden_size), 0.0F);
        depth_projected_pair_staging_.assign(static_cast<size_t>(2 * config.depth_hidden_size), 0.0F);
        depth_prefill_staging_.assign(static_cast<size_t>(4 * config.depth_hidden_size), 0.0F);
        depth_next_embed_staging_.assign(static_cast<size_t>(config.depth_hidden_size), 0.0F);
        depth_next_pair_staging_.assign(static_cast<size_t>(2 * config.depth_hidden_size), 0.0F);
        depth_logits_staging_.assign(static_cast<size_t>(config.vocab_size), 0.0F);
        depth_cond_hidden_now_.assign(static_cast<size_t>(config.depth_hidden_size), 0.0F);
        depth_uncond_hidden_now_.assign(static_cast<size_t>(config.depth_hidden_size), 0.0F);
        if (perf.ready_steps > 0 && backbone_batched_cfg) {
            const std::vector<int64_t> places{32, 64, 96};  // of 2,320 lines a model wrote for speech all fit, 97% the second
            for (const int64_t tokens : places) {
                text_encoder.ready(2, tokens);
            }
            backbone_cond->ready(2, places, std::max<int64_t>(perf.ready_steps, places.back()));
        }
    }

    std::unique_ptr<BreezeFusedDepthRuntime> make_fused_depth() const {
        return std::make_unique<BreezeFusedDepthRuntime>(
            execution.backend(),
            execution.backend_type(),
            execution.config().threads,
            assets->config,
            depth_runtime_config,
            *weights);
    }

    // With CFG the conditional and unconditional backbone passes share weights and
    // differ only in their prompt, so they run as one batch-2 decode: each prompt is
    // prefilled into its own lane of the batched cache (lanes keep their own lengths
    // and positions), and every step decodes both lanes with the same frame embedding.
    // Without batching, `direct` prefills straight into the decode cache (streaming,
    // or offline with direct_prefill); otherwise the KV state is exported and imported.
    void prefill_backbone(
        const std::vector<float> & cond_embeddings,
        int64_t cond_steps,
        const std::vector<float> & uncond_embeddings,
        int64_t uncond_steps,
        int64_t max_tokens,
        bool use_cfg,
        bool direct,
        modules::CausalDecoderPrefillIntoDecodeResult & cond,
        std::optional<modules::CausalDecoderPrefillIntoDecodeResult> & uncond,
        double & cond_ms,
        double & uncond_ms) {
        const bool batched = use_cfg && backbone_batched_cfg;
        backbone_batched_active = batched;
        if (batched) {
            std::vector<modules::CausalDecoderStepResult> lanes;
            cond_ms = engine::debug::measure_ms([&] {
                lanes = backbone_cond->prefill_embeddings_into_batched_decode_cache(
                    {cond_embeddings, uncond_embeddings}, std::max(cond_steps, uncond_steps) + max_tokens);
            });
            uncond_ms = 0.0;
            take_lanes(std::move(lanes), cond, uncond);
            return;
        }
        if (!direct) {
            modules::CausalDecoderPrefillResult cond_prefill;
            cond_ms = engine::debug::measure_ms([&] {
                cond_prefill = backbone_cond->prefill_embeddings(cond_embeddings, cond_steps);
            });
            std::optional<modules::CausalDecoderPrefillResult> uncond_prefill;
            if (use_cfg) {
                uncond_prefill.emplace();
                uncond_ms = engine::debug::measure_ms([&] {
                    *uncond_prefill = backbone_uncond->prefill_embeddings(uncond_embeddings, uncond_steps);
                });
            }
            backbone_cond->start_decode_embeddings(cond_prefill.state, cond_steps + max_tokens);
            if (use_cfg) {
                backbone_uncond->start_decode_embeddings(uncond_prefill->state, uncond_steps + max_tokens);
            }
            cond.logits = std::move(cond_prefill.logits);
            cond.hidden = std::move(cond_prefill.hidden);
            if (use_cfg) {
                uncond.emplace();
                uncond->logits = std::move(uncond_prefill->logits);
                uncond->hidden = std::move(uncond_prefill->hidden);
            }
            return;
        }
        cond_ms = engine::debug::measure_ms([&] {
            cond = backbone_cond->prefill_embeddings_into_decode_cache(
                cond_embeddings, cond_steps, cond_steps + max_tokens);
        });
        if (use_cfg) {
            uncond.emplace();
            uncond_ms = engine::debug::measure_ms([&] {
                *uncond = backbone_uncond->prefill_embeddings_into_decode_cache(
                    uncond_embeddings, uncond_steps, uncond_steps + max_tokens);
            });
        }
    }

    void decode_backbone(
        const std::vector<float> & embedding,
        bool use_cfg,
        modules::CausalDecoderPrefillIntoDecodeResult & cond,
        std::optional<modules::CausalDecoderPrefillIntoDecodeResult> & uncond,
        double & cond_ms,
        double & uncond_ms) {
        modules::CausalDecoderStepResult step;
        if (use_cfg && backbone_batched_active) {
            backbone_pair_input_.assign(embedding.begin(), embedding.end());
            backbone_pair_input_.insert(backbone_pair_input_.end(), embedding.begin(), embedding.end());
            cond_ms += engine::debug::measure_ms([&] {
                step = backbone_cond->decode_embeddings_batched(backbone_pair_input_, 2);
            });
            const auto logits_row = static_cast<std::ptrdiff_t>(step.logits.size() / 2);
            const auto hidden_row = static_cast<std::ptrdiff_t>(step.hidden.size() / 2);
            cond.logits.assign(step.logits.begin(), step.logits.begin() + logits_row);
            uncond->logits.assign(step.logits.begin() + logits_row, step.logits.end());
            cond.hidden.assign(step.hidden.begin(), step.hidden.begin() + hidden_row);
            uncond->hidden.assign(step.hidden.begin() + hidden_row, step.hidden.end());
            return;
        }
        cond_ms += engine::debug::measure_ms([&] {
            step = backbone_cond->decode_embedding(embedding);
        });
        cond.logits = std::move(step.logits);
        cond.hidden = std::move(step.hidden);
        if (use_cfg) {
            uncond_ms += engine::debug::measure_ms([&] {
                step = backbone_uncond->decode_embedding(embedding);
            });
            uncond->logits = std::move(step.logits);
            uncond->hidden = std::move(step.hidden);
        }
    }

    // The rows of a prompt from `first` to before `end`.
    std::vector<float> merge_prompt(
        const BreezePromptBranch & branch, const std::vector<int32_t> & reference_codes, size_t first, size_t end) {
        const auto & config = assets->config;
        const int64_t embedding_rows = config.num_codebooks * config.vocab_size;
        std::vector<float> out;
        out.reserve((end - first) * static_cast<size_t>(config.hidden_size));
        size_t text_segment_index = 0;
        int64_t text_segment_offset = 0;
        BreezeProjectedText projected_text;
        int64_t audio_frame = 0;
        for (size_t pos = 0; pos < end; ++pos) {
            if (branch.text_mask[pos] != 0) {
                if (text_segment_index >= branch.text_segments.size()) {
                    throw std::runtime_error("BreezeTTS text segment state mismatch");
                }
                const auto & segment = branch.text_segments[text_segment_index];
                if (pos >= first) {
                    if (text_segment_offset == 0) {
                        projected_text = text_encoder.encode(segment);
                    }
                    const auto begin = projected_text.values.begin() + text_segment_offset * config.hidden_size;
                    out.insert(out.end(), begin, begin + config.hidden_size);
                }
                ++text_segment_offset;
                if (text_segment_offset == static_cast<int64_t>(segment.size())) {
                    ++text_segment_index;
                    text_segment_offset = 0;
                }
                continue;
            }
            const int32_t id = branch.input_ids[pos];
            if (pos < first) {
                audio_frame += id == tokenizer.audio_token_id();
                continue;
            }
            if (id == tokenizer.audio_token_id()) {
                if ((audio_frame + 1) * config.num_codebooks > static_cast<int64_t>(reference_codes.size())) {
                    throw std::runtime_error("BreezeTTS reference audio code count is shorter than prompt placeholders");
                }
                std::vector<int32_t> frame(static_cast<size_t>(config.num_codebooks));
                for (int64_t codebook = 0; codebook < config.num_codebooks; ++codebook) {
                    frame[static_cast<size_t>(codebook)] =
                        reference_codes[static_cast<size_t>(audio_frame * config.num_codebooks + codebook)];
                }
                const auto embedded = frame_embedding(
                    weights->audio_embedding,
                    embedding_rows,
                    config.hidden_size,
                    config.vocab_size,
                    frame);
                out.insert(out.end(), embedded.begin(), embedded.end());
                ++audio_frame;
            } else if (id == tokenizer.audio_eos_token_id()) {
                std::vector<int32_t> eos(static_cast<size_t>(config.num_codebooks), static_cast<int32_t>(config.codebook_eos_token_id));
                const auto embedded = frame_embedding(
                    weights->audio_embedding,
                    embedding_rows,
                    config.hidden_size,
                    config.vocab_size,
                    eos);
                out.insert(out.end(), embedded.begin(), embedded.end());
            } else {
                throw std::runtime_error("BreezeTTS prompt has non-text token that is not audio");
            }
        }
        return out;
    }

    std::vector<int32_t> generate_frame(
        const std::vector<float> & cond_hidden,
        const std::vector<float> & uncond_hidden,
        int32_t first_token,
        const BreezeGenerationRequest & request,
        sampling::HfSamplerScratch & scratch,
        std::mt19937 & fallback_rng,
        uint64_t & call_index,
        uint64_t & offset_blocks,
        bool paired_depth = true) {
        const auto & config = assets->config;
        if (guessed_depth != nullptr && request.top_p >= 1.0F) {
            auto frame = guessed_depth->run(
                {cond_hidden.data(), uncond_hidden.data(), first_token, request.guidance_scale, request.seed, offset_blocks,
                 &fallback_rng, next_frame_offset(offset_blocks)},
                request, paired_depth);
            skip_depth_draws(call_index, offset_blocks);
            return frame;
        }
        if (fused_depth != nullptr) {
            auto frame = fused_depth->run(
                cond_hidden.data(),
                uncond_hidden.data(),
                first_token,
                request,
                paired_depth,
                fallback_rng,
                sampling_policy,
                offset_blocks,
                next_frame_offset(offset_blocks));
            // Advance the torch RNG stream past the depth draws, as the
            // per-codebook sampler would.
            skip_depth_draws(call_index, offset_blocks);
            return frame;
        }
        std::vector<int32_t> frame;
        frame.reserve(static_cast<size_t>(config.num_codebooks));
        frame.push_back(first_token);

        const size_t depth_hidden_size = static_cast<size_t>(config.depth_hidden_size);
        const size_t depth_hidden_bytes = depth_hidden_size * sizeof(float);
        const int64_t depth_batch = paired_depth ? 2 : 1;
        depth_prefill_staging_.resize(static_cast<size_t>(2 * depth_batch) * depth_hidden_size);
        depth_next_pair_staging_.resize(static_cast<size_t>(depth_batch) * depth_hidden_size);

        const auto project_audio_embedding_row = [&](int64_t row, float * out) {
            const int64_t rows = config.num_codebooks * config.vocab_size;
            if (row < 0 || row >= rows) {
                throw std::runtime_error("BreezeTTS embedding row is outside table");
            }
            const size_t begin = static_cast<size_t>(row * config.hidden_size);
            depth_projection->project_single(
                weights->audio_embedding.data() + begin,
                out);
        };

        project_audio_embedding_row(first_token, depth_first_embed_staging_.data());
        if (paired_depth) {
            depth_projection->project_pair(
                cond_hidden.data(), uncond_hidden.data(), depth_projected_pair_staging_.data());
        } else {
            depth_projection->project_single(cond_hidden.data(), depth_projected_pair_staging_.data());
        }

        std::memcpy(depth_prefill_staging_.data(),
                    depth_projected_pair_staging_.data(),
                    depth_hidden_bytes);
        std::memcpy(depth_prefill_staging_.data() + depth_hidden_size,
                    depth_first_embed_staging_.data(),
                    depth_hidden_bytes);
        if (paired_depth) {
            std::memcpy(depth_prefill_staging_.data() + 2 * depth_hidden_size,
                        depth_projected_pair_staging_.data() + depth_hidden_size,
                        depth_hidden_bytes);
            std::memcpy(depth_prefill_staging_.data() + 3 * depth_hidden_size,
                        depth_first_embed_staging_.data(), depth_hidden_bytes);
        }

        auto depth = depth_pair->prefill_embeddings_batched(depth_prefill_staging_, depth_batch, 2);
        if (static_cast<int64_t>(depth.hidden.size()) != depth_batch * config.depth_hidden_size) {
            throw std::runtime_error("BreezeTTS batched depth prefill hidden size mismatch");
        }
        std::memcpy(depth_cond_hidden_now_.data(),
                    depth.hidden.data(),
                    depth_hidden_bytes);
        if (paired_depth) {
            std::memcpy(depth_uncond_hidden_now_.data(),
                        depth.hidden.data() + depth_hidden_size, depth_hidden_bytes);
        }
        depth_pair->start_decode_embeddings_batched(depth.state, config.num_codebooks + 1);

        sampling::HfSamplingOptions options;
        options.do_sample = true;
        options.temperature = request.depth_temperature;
        options.top_k = request.top_k;
        options.top_p = request.top_p;
        options.min_tokens_to_keep = 1;
        for (int64_t codebook = 1; codebook < config.num_codebooks; ++codebook) {
            depth_projection->logits_cfg(
                depth_cond_hidden_now_.data(),
                paired_depth ? depth_uncond_hidden_now_.data() : depth_cond_hidden_now_.data(),
                codebook,
                request.guidance_scale,
                depth_logits_staging_.data());
            suppress_reserved(depth_logits_staging_, kCodecCodebookSize, config.vocab_size);
            const int32_t token = sample_logits(
                depth_logits_staging_,
                {},
                options,
                scratch,
                fallback_rng,
                sampling_policy.cuda_fast_path ? &sampling_policy : nullptr,
                request.seed,
                call_index,
                offset_blocks,
                "BreezeTTS depth sampler");
            frame.push_back(token);
            if (codebook + 1 < config.num_codebooks) {
                project_audio_embedding_row(codebook * config.vocab_size + token, depth_next_embed_staging_.data());
                std::memcpy(depth_next_pair_staging_.data(),
                            depth_next_embed_staging_.data(),
                            depth_hidden_bytes);
                if (paired_depth) {
                    std::memcpy(depth_next_pair_staging_.data() + depth_hidden_size,
                                depth_next_embed_staging_.data(), depth_hidden_bytes);
                }
                const auto step = depth_pair->decode_embeddings_batched(depth_next_pair_staging_, depth_batch);
                if (static_cast<int64_t>(step.hidden.size()) != depth_batch * config.depth_hidden_size) {
                    throw std::runtime_error("BreezeTTS batched depth decode hidden size mismatch");
                }
                std::memcpy(depth_cond_hidden_now_.data(),
                            step.hidden.data(),
                            depth_hidden_bytes);
                if (paired_depth) {
                    std::memcpy(depth_uncond_hidden_now_.data(),
                                step.hidden.data() + depth_hidden_size, depth_hidden_bytes);
                }
            }
        }
        return frame;
    }

    void skip_depth_draws(uint64_t & call_index, uint64_t & offset_blocks) const {
        const auto & config = assets->config;
        for (int64_t codebook = 1; codebook < config.num_codebooks; ++codebook) {
            ++call_index;
            if (sampling_policy.cuda_fast_path) {
                offset_blocks += sampling::torch_cuda_tensor_iterator_offset_blocks(
                    static_cast<uint64_t>(config.vocab_size), sampling_policy);
            }
        }
    }

    // Where the frame after the one drawn from `offset_blocks` draws: past its depth draws and one first token.
    uint64_t next_frame_offset(uint64_t offset_blocks) const {
        if (sampling_policy.cuda_fast_path) {
            uint64_t calls = 0;
            skip_depth_draws(calls, offset_blocks);
            offset_blocks += sampling::torch_cuda_tensor_iterator_offset_blocks(
                static_cast<uint64_t>(assets->config.lm_head_size), sampling_policy);
        }
        return offset_blocks;
    }

    struct StreamState {
        BreezeGenerationRequest request;
        modules::CausalDecoderPrefillIntoDecodeResult cond;
        std::optional<modules::CausalDecoderPrefillIntoDecodeResult> uncond;
        sampling::HfSamplerScratch scratch;
        std::mt19937 fallback_rng;
        sampling::HfSamplingOptions first_options;
        std::vector<int32_t> first_codebook_history;
        std::vector<int32_t> codes;
        std::vector<float> pending_embedding;
        int64_t steps_taken = 0;
        bool done = false;
        bool use_cfg = false;
        double ar_total_ms = 0.0;
        double codec_decode_ms = 0.0;
        double backbone_cond_prefill_ms = 0.0;
        double backbone_uncond_prefill_ms = 0.0;
        double backbone_cond_decode_ms = 0.0;
        double backbone_uncond_decode_ms = 0.0;
        double depth_ms = 0.0;
        uint64_t sample_call_index = 0;
        uint64_t offset_blocks = 0;
    };

    std::unique_ptr<StreamState> stream_;

    struct Prompts {
        // The recording's part of both prompts, when it is computed apart, and what each says after it.
        std::shared_ptr<const modules::CausalDecoderBeginning> beginning;
        std::vector<modules::CausalDecoderRows> after;
        // Without a recording apart, the whole prompts.
        std::vector<float> cond;
        std::vector<float> uncond;  // empty without guidance
        int64_t cond_steps = 0;
        int64_t uncond_steps = 0;
    };

    static void take_lanes(
        std::vector<modules::CausalDecoderStepResult> lanes,
        modules::CausalDecoderPrefillIntoDecodeResult & cond,
        std::optional<modules::CausalDecoderPrefillIntoDecodeResult> & uncond) {
        cond.logits = std::move(lanes[0].logits);
        cond.hidden = std::move(lanes[0].hidden);
        if (lanes.size() > 1) {
            uncond.emplace();
            uncond->logits = std::move(lanes[1].logits);
            uncond->hidden = std::move(lanes[1].hidden);
        }
    }

    // The prompts of a line after its recording's.
    void prefill_after(
        const Prompts & prompts,
        int64_t max_tokens,
        modules::CausalDecoderPrefillIntoDecodeResult & cond,
        std::optional<modules::CausalDecoderPrefillIntoDecodeResult> & uncond) {
        const auto & beginning = *prompts.beginning;
        int64_t steps = 0;
        for (const auto & lane : prompts.after) {
            steps = std::max(steps, beginning.steps + lane.steps + max_tokens);
        }
        backbone_batched_active = prompts.after.size() > 1 && backbone_batched_cfg;
        if (backbone_batched_active || prompts.after.size() == 1) {
            take_lanes(backbone_cond->prefill_rows_after(beginning, prompts.after, steps), cond, uncond);
            return;
        }
        auto lanes = backbone_cond->prefill_rows_after(beginning, {prompts.after[0]}, steps);
        lanes.push_back(backbone_uncond->prefill_rows_after(beginning, {prompts.after[1]}, steps).front());
        take_lanes(std::move(lanes), cond, uncond);
    }

    // The rows of a recording a line begins with, by its words and codes. One that came only once (a recording
    // with the line before joined to it never comes again) makes room for the next one.
    struct Recording {
        std::vector<int32_t> key;
        std::shared_ptr<const modules::CausalDecoderBeginning> beginning;
        bool again = false;
    };
    std::vector<Recording> recordings_;  // the one used last in front

    std::shared_ptr<const modules::CausalDecoderBeginning> known_recording(const std::vector<int32_t> & key) {
        const auto known = std::find_if(recordings_.begin(), recordings_.end(), [&](const Recording & r) { return r.key == key; });
        if (known == recordings_.end()) {
            return nullptr;
        }
        known->again = true;
        std::rotate(recordings_.begin(), known, known + 1);
        return recordings_.front().beginning;
    }

    void keep_recording(std::vector<int32_t> key, std::shared_ptr<const modules::CausalDecoderBeginning> beginning) {
        recordings_.erase(std::remove_if(recordings_.begin(), recordings_.end(), [](const Recording & r) { return !r.again; }), recordings_.end());
        if (recordings_.size() >= kKeptRecordings) {
            recordings_.pop_back();
        }
        recordings_.insert(recordings_.begin(), {std::move(key), std::move(beginning)});
    }

    Prompts prompts_for(const BreezeGenerationRequest & request, bool use_cfg, bool apart) {
        if (request.text.empty()) {
            throw std::runtime_error("BreezeTTS requires text");
        }
        const auto & config = assets->config;
        BreezeSpeechCodes reference;
        if (request.reference_codes.has_value()) {
            reference = *request.reference_codes;
        } else if (request.reference_audio.has_value()) {
            reference = speech_encoder->encode(*request.reference_audio);
            speech_encoder->release_runtime_graphs();
        }
        std::vector<int32_t> reference_codes;
        int64_t reference_frames = 0;
        if (!reference.codes.empty()) {
            if (reference.frames < 0 || reference.code_groups <= 0) {
                throw std::runtime_error("BreezeTTS speech codes have invalid shape");
            }
            if (static_cast<int64_t>(reference.codes.size()) != reference.frames * reference.code_groups) {
                throw std::runtime_error("BreezeTTS speech code count does not match shape");
            }
            reference_codes = reference.codes;
            reference_frames = static_cast<int64_t>(reference_codes.size()) / config.num_codebooks;
        }

        Prompts prompts;
        const double prompt_ms = engine::debug::measure_ms([&] {
            BreezePromptBranch cond_branch;
            BreezePromptBranch uncond_branch;
            if (!reference_codes.empty()) {
                if (request.reference_text.empty()) {
                    throw std::runtime_error("BreezeTTS clone requires reference_text");
                }
                cond_branch = tokenizer.build_clone(request.text, request.instruction, request.reference_text, reference_frames);
                if (use_cfg) {
                    uncond_branch = tokenizer.build_clone_negative(request.text, request.reference_text, reference_frames);
                }
            } else {
                cond_branch = tokenizer.build_tts_instruction(request.text, request.instruction);
                if (use_cfg) {
                    uncond_branch = tokenizer.build_tts_plain(request.text);
                }
            }
            if (apart && !reference_codes.empty()) {
                auto key = cond_branch.text_segments.front();
                const size_t shared = key.size() + static_cast<size_t>(reference_frames) + 1;
                key.insert(key.end(), reference_codes.begin(), reference_codes.end());
                if ((prompts.beginning = known_recording(key)) == nullptr) {
                    text_encoder.prepare({cond_branch.text_segments.front()});
                    prompts.beginning = backbone_cond->prefill_beginning(merge_prompt(cond_branch, reference_codes, 0, shared));
                    keep_recording(std::move(key), prompts.beginning);
                }
                std::vector<std::vector<int32_t>> last{cond_branch.text_segments.back()};
                if (use_cfg && uncond_branch.text_segments.back() != last.front()) {
                    last.push_back(uncond_branch.text_segments.back());
                }
                for (const auto & text : text_encoder.launch(last)) {
                    prompts.after.push_back({nullptr, text.rows, text.first, text.tokens});
                }
                prompts.after.resize(use_cfg ? 2 : 1, prompts.after.front());
                return;
            }
            auto texts = cond_branch.text_segments;
            texts.insert(texts.end(), uncond_branch.text_segments.begin(), uncond_branch.text_segments.end());
            text_encoder.prepare(texts);
            prompts.cond_steps = static_cast<int64_t>(cond_branch.input_ids.size());
            prompts.cond = merge_prompt(cond_branch, reference_codes, 0, cond_branch.input_ids.size());
            if (use_cfg) {
                prompts.uncond_steps = static_cast<int64_t>(uncond_branch.input_ids.size());
                prompts.uncond = merge_prompt(uncond_branch, reference_codes, 0, uncond_branch.input_ids.size());
            }
        });
        engine::debug::timing_log_scalar("breeze_tts.generate.prompt_ms", prompt_ms);
        return prompts;
    }

    void begin_state(StreamState & state, const BreezeGenerationRequest & request, bool use_cfg) {
        state.request = request;
        state.use_cfg = use_cfg;
        state.codes.reserve(static_cast<size_t>(assets->config.num_codebooks));
        state.scratch.reserve_vocab(static_cast<size_t>(assets->config.lm_head_size));
        state.fallback_rng = std::mt19937(static_cast<uint32_t>(request.seed));
        state.first_options.do_sample = true;
        state.first_options.temperature = request.temperature;
        state.first_options.top_k = request.top_k;
        state.first_options.top_p = request.top_p;
        state.first_options.repetition_penalty = kRepetitionPenalty;
        state.first_options.min_tokens_to_keep = 1;
    }

    void begin_stream(const BreezeGenerationRequest & request) {
        if (stream_ != nullptr) {
            throw std::runtime_error("BreezeTTS stream is already active");
        }
        const bool use_cfg = request.guidance_scale != 1.0F;
        const auto prompts = prompts_for(request, use_cfg, true);
        auto state = std::make_unique<StreamState>();
        begin_state(*state, request, use_cfg);
        state->ar_total_ms += engine::debug::measure_ms([&] {
            if (prompts.beginning != nullptr) {
                prefill_after(prompts, request.max_tokens, state->cond, state->uncond);
                return;
            }
            prefill_backbone(
                prompts.cond, prompts.cond_steps, prompts.uncond, prompts.uncond_steps, request.max_tokens, use_cfg, true,
                state->cond, state->uncond, state->backbone_cond_prefill_ms, state->backbone_uncond_prefill_ms);
        });
        stream_ = std::move(state);
    }

    // The first token of the next frame. 0: drawn; 1: a step without a frame; 2: the line has ended.
    int sample_first(StreamState & state, int32_t & first_token) {
        const auto & request = state.request;
        const auto & config = assets->config;
        ++state.steps_taken;
        if (state.use_cfg) {
            if (!state.uncond.has_value() || state.cond.logits.size() != state.uncond->logits.size()) {
                throw std::runtime_error("BreezeTTS CFG logits shape mismatch");
            }
        }
        std::vector<float> logits;
        if (state.use_cfg) {
            logits.resize(state.cond.logits.size());
            for (size_t i = 0; i < logits.size(); ++i) {
                logits[i] =
                    state.uncond->logits[i] + request.guidance_scale * (state.cond.logits[i] - state.uncond->logits[i]);
            }
        } else {
            logits = state.cond.logits;
        }
        suppress_reserved(logits, kCodecCodebookSize, config.vocab_size);
        first_token = sample_logits(
            std::move(logits),
            state.first_codebook_history,
            state.first_options,
            state.scratch,
            state.fallback_rng,
            sampling_policy.cuda_fast_path ? &sampling_policy : nullptr,
            request.seed,
            state.sample_call_index,
            state.offset_blocks,
            "BreezeTTS semantic sampler");
        if (first_token == config.vocab_size) {
            state.done = true;
            return 2;
        }
        if (first_token == config.codebook_pad_token_id) {
            return 1;
        }
        return 0;
    }

    int step_frame_once() {
        if (stream_ == nullptr) {
            throw std::runtime_error("BreezeTTS stream has not been started");
        }
        auto & state = *stream_;
        const auto & request = state.request;
        const auto & config = assets->config;
        if (state.done || state.steps_taken >= request.max_tokens) {
            state.done = true;
            return 2;
        }
        if (!state.pending_embedding.empty()) {
            decode_backbone(state.pending_embedding, state.use_cfg, state.cond, state.uncond,
                            state.backbone_cond_decode_ms, state.backbone_uncond_decode_ms);
            state.pending_embedding.clear();
        }
        int32_t first_token = 0;
        if (const int status = sample_first(state, first_token); status != 0) {
            return status;
        }
        const auto depth_start = Clock::now();
        const auto frame = generate_frame(
            state.cond.hidden,
            state.use_cfg ? state.uncond->hidden : state.cond.hidden,
            first_token,
            request,
            state.scratch,
            state.fallback_rng,
            state.sample_call_index,
            state.offset_blocks,
            state.use_cfg);
        state.depth_ms += engine::debug::elapsed_ms(depth_start);
        state.first_codebook_history.push_back(first_token);
        state.codes = frame;
        state.pending_embedding = frame_embedding(
            weights->audio_embedding,
            config.num_codebooks * config.vocab_size,
            config.hidden_size,
            config.vocab_size,
            frame);
        return 0;
    }

    void begin_audio(runtime::StreamingAudioConfig config, runtime::StreamEventCallback sink) {
        config.frame_width = static_cast<size_t>(assets->config.num_codebooks);
        speech_decoder->forget_line();
        stream_audio_.begin(config,
            [this](const runtime::StreamingAudioWindow<int32_t> & window) {
                BreezeSpeechCodes codes;
                codes.frames = static_cast<int64_t>(window.frames());
                codes.code_groups = static_cast<int64_t>(window.frame_width);
                codes.codes.assign(window.data, window.data + window.frames() * window.frame_width);
                auto audio = speech_decoder->decode_stream_chunk(codes);
                for (float & sample : audio.samples) {
                    sample = std::clamp(sample, -1.0F, 1.0F);
                }
                return audio;
            }, std::move(sink));
    }

    runtime::AudioBuffer generate_stream(
        const BreezeGenerationRequest & request,
        runtime::StreamingAudioConfig config,
        runtime::StreamEventCallback sink,
        BreezeSpeechCodes * generated_codes) {
        BreezeSpeechCodes captured;
        captured.code_groups = assets->config.num_codebooks;
        try {
            begin_stream(request);
            begin_audio(config, std::move(sink));
            while (!stream_->done) {
                int status;
                stream_->ar_total_ms += engine::debug::measure_ms([&] { status = step_frame_once(); });
                if (status == 0) {
                    stream_audio_.push(stream_->codes);
                    if (generated_codes != nullptr) {
                        captured.codes.insert(captured.codes.end(), stream_->codes.begin(), stream_->codes.end());
                        ++captured.frames;
                    }
                }
            }
            auto audio = stream_audio_.finish();
            stream_->codec_decode_ms = stream_audio_.decode_ms();
            end_stream();
            if (generated_codes != nullptr) {
                *generated_codes = std::move(captured);
            }
            return audio;
        } catch (...) {
            end_stream();
            throw;
        }
    }

    // A line said beside others, at its own frame. `codes` holds the first token of its next frame.
    struct Lane : StreamState {
        std::vector<int32_t> said;
        bool cut = false;  // its lane had no room left before it ended
    };

    void open_lanes(int64_t lanes, int64_t steps) {
        lanes_.clear();
        lanes_depth_.reset();
        lanes_backbone_.reset();
        if (lanes <= 0) {
            return;
        }
        if (fused_depth == nullptr) {
            throw std::runtime_error("BreezeTTS lanes need the fused depth graph");
        }
        auto backbone = std::make_unique<modules::CausalDecoderRuntime>(execution, backbone_runtime_config, weights->backbone);
        backbone->open_rows(2 * lanes, steps);
        lanes_depth_ = make_fused_depth();
        lanes_backbone_ = std::move(backbone);
        lane_steps_ = steps;
        lanes_.resize(static_cast<size_t>(lanes));
    }

    void start_lane(int64_t index, const BreezeGenerationRequest & request) {
        auto & place = lanes_.at(static_cast<size_t>(index));
        if (place != nullptr) {
            throw std::runtime_error("BreezeTTS lane already holds a line");
        }
        for (const auto & other : lanes_) {
            if (other != nullptr && (other->request.depth_temperature != request.depth_temperature ||
                                     other->request.top_k != request.top_k || other->request.top_p != request.top_p)) {
                throw std::runtime_error("BreezeTTS lanes share one set of sampling settings");
            }
        }
        const auto prompts = prompts_for(request, true, false);
        auto lane = std::make_unique<Lane>();
        begin_state(*lane, request, true);
        const int64_t room = lane_steps_ - std::max(prompts.cond_steps, prompts.uncond_steps) - 1;
        lane->request.max_tokens = std::min(request.max_tokens, room);
        if (room > 0) {
            const auto prefill = [&](const std::vector<float> & prompt, int64_t row, auto & out) {
                auto first = lanes_backbone_->prefill_embeddings_into_row(row, prompt);
                out.logits = std::move(first.logits);
                out.hidden = std::move(first.hidden);
            };
            prefill(prompts.cond, index, lane->cond);
            prefill(prompts.uncond, static_cast<int64_t>(lanes_.size()) + index, lane->uncond.emplace());
        }
        place = std::move(lane);
    }

    std::optional<int64_t> step_lanes() {
        const auto & config = assets->config;
        const size_t width = static_cast<size_t>(config.hidden_size);
        const size_t lanes = lanes_.size();
        std::vector<size_t> going;
        std::vector<BreezeFusedDepthRuntime::Draw> draws;
        for (size_t i = 0; i < lanes; ++i) {
            auto * lane = lanes_[i].get();
            if (lane == nullptr) {
                continue;
            }
            while (!lane->done && lane->codes.empty()) {
                int32_t token = 0;
                if (lane->steps_taken >= lane->request.max_tokens) {
                    lane->done = lane->cut = true;
                } else if (sample_first(*lane, token) == 0) {
                    lane->codes = {token};
                }
            }
            if (lane->done) {
                return static_cast<int64_t>(i);
            }
            going.push_back(i);
            draws.push_back({lane->cond.hidden.data(), lane->uncond->hidden.data(), lane->codes.front(),
                             lane->request.guidance_scale, lane->request.seed, lane->offset_blocks, &lane->fallback_rng,
                             next_frame_offset(lane->offset_blocks)});
        }
        if (going.empty()) {
            return std::nullopt;
        }
        const auto frames = lanes_depth_->run(draws, lanes_[going.front()]->request, true, sampling_policy);
        std::vector<float> input(2 * lanes * width, 0.0F);
        std::vector<int64_t> moving(2 * lanes, 0);
        for (size_t k = 0; k < going.size(); ++k) {
            const size_t i = going[k];
            auto & lane = *lanes_[i];
            skip_depth_draws(lane.sample_call_index, lane.offset_blocks);
            lane.codes.clear();
            lane.first_codebook_history.push_back(frames[k].front());
            lane.said.insert(lane.said.end(), frames[k].begin(), frames[k].end());
            const auto embedding = frame_embedding(
                weights->audio_embedding, config.num_codebooks * config.vocab_size, config.hidden_size, config.vocab_size, frames[k]);
            for (const size_t row : {i, lanes + i}) {
                std::copy(embedding.begin(), embedding.end(), input.begin() + static_cast<std::ptrdiff_t>(row * width));
                moving[row] = 1;
            }
        }
        const auto step = lanes_backbone_->decode_embeddings_rows(input, moving);
        const auto row_of = [&](const std::vector<float> & all, size_t row) {
            const auto size = static_cast<std::ptrdiff_t>(all.size() / (2 * lanes));
            const auto begin = all.begin() + static_cast<std::ptrdiff_t>(row) * size;
            return std::vector<float>(begin, begin + size);
        };
        for (const size_t i : going) {
            auto & lane = *lanes_[i];
            lane.cond.logits = row_of(step.logits, i);
            lane.cond.hidden = row_of(step.hidden, i);
            lane.uncond->logits = row_of(step.logits, lanes + i);
            lane.uncond->hidden = row_of(step.hidden, lanes + i);
        }
        return std::nullopt;
    }

    std::optional<runtime::AudioBuffer> finish_lane(int64_t index) {
        const auto lane = std::move(lanes_.at(static_cast<size_t>(index)));
        if (lane == nullptr || lane->cut || lane->said.empty()) {
            return std::nullopt;
        }
        const auto width = static_cast<std::ptrdiff_t>(assets->config.num_codebooks);
        runtime::StreamingAudioConfig config;
        config.frames_per_chunk = kLaneFramesPerChunk;
        config.policy = runtime::parse_streaming_audio_chunk_policy("fixed");
        begin_audio(config, [](const auto &) {});
        for (auto frame = lane->said.begin(); frame != lane->said.end(); frame += width) {
            stream_audio_.push(std::vector<int32_t>(frame, frame + width));
        }
        auto audio = stream_audio_.finish();
        stream_audio_.reset();
        speech_decoder->forget_line();
        return audio;
    }

    void end_stream() {
        stream_audio_.reset();
        speech_decoder->forget_line();
        if (stream_ == nullptr) {
            return;
        }
        engine::debug::timing_log_scalar("breeze_tts.ar.total_ms", stream_->ar_total_ms);
        engine::debug::timing_log_scalar("breeze_tts.ar.backbone_cond_prefill_ms", stream_->backbone_cond_prefill_ms);
        engine::debug::timing_log_scalar("breeze_tts.ar.backbone_uncond_prefill_ms", stream_->backbone_uncond_prefill_ms);
        engine::debug::timing_log_scalar("breeze_tts.ar.backbone_cond_decode_ms", stream_->backbone_cond_decode_ms);
        engine::debug::timing_log_scalar("breeze_tts.ar.backbone_uncond_decode_ms", stream_->backbone_uncond_decode_ms);
        engine::debug::timing_log_scalar("breeze_tts.ar.depth_ms", stream_->depth_ms);
        engine::debug::timing_log_scalar("breeze_tts.speech_decoder.streaming_total_ms", stream_->codec_decode_ms);
        stream_.reset();
    }

    runtime::AudioBuffer generate(const BreezeGenerationRequest & request, BreezeSpeechCodes * generated_codes) {
        const auto & config = assets->config;
        // guidance_scale == 1 makes CFG a no-op (logits == cond), so skip the
        // unconditional branch entirely and halve the backbone work.
        const bool use_cfg = request.guidance_scale != 1.0F;
        const auto prompts = prompts_for(request, use_cfg, false);
        text_encoder.release_runtime_graphs();
        double backbone_cond_decode_ms = 0.0;
        double backbone_uncond_decode_ms = 0.0;
        double depth_ms = 0.0;
        std::vector<int32_t> first_codebook_history;
        std::vector<int32_t> codes;
        double backbone_cond_prefill_ms = 0.0;
        double backbone_uncond_prefill_ms = 0.0;
        const double ar_ms = engine::debug::measure_ms([&] {
            modules::CausalDecoderPrefillIntoDecodeResult cond;
            std::optional<modules::CausalDecoderPrefillIntoDecodeResult> uncond;
            prefill_backbone(
                prompts.cond, prompts.cond_steps, prompts.uncond, prompts.uncond_steps, request.max_tokens, use_cfg,
                direct_prefill, cond, uncond, backbone_cond_prefill_ms, backbone_uncond_prefill_ms);

            sampling::HfSamplerScratch scratch;
            scratch.reserve_vocab(static_cast<size_t>(config.lm_head_size));
            std::mt19937 fallback_rng(static_cast<uint32_t>(request.seed));
            uint64_t sample_call_index = 0;
            uint64_t offset_blocks = 0;
            sampling::HfSamplingOptions first_options;
            first_options.do_sample = true;
            first_options.temperature = request.temperature;
            first_options.top_k = request.top_k;
            first_options.top_p = request.top_p;
            first_options.repetition_penalty = kRepetitionPenalty;
            first_options.min_tokens_to_keep = 1;

            codes.reserve(static_cast<size_t>(request.max_tokens * config.num_codebooks));
            for (int64_t step = 0; step < request.max_tokens; ++step) {
                if (use_cfg && cond.logits.size() != uncond->logits.size()) {
                    throw std::runtime_error("BreezeTTS CFG logits shape mismatch");
                }
                std::vector<float> logits;
                if (use_cfg) {
                    logits.resize(cond.logits.size());
                    for (size_t i = 0; i < logits.size(); ++i) {
                        logits[i] = uncond->logits[i] + request.guidance_scale * (cond.logits[i] - uncond->logits[i]);
                    }
                } else {
                    logits = cond.logits;
                }
                suppress_reserved(logits, kCodecCodebookSize, config.vocab_size);
                const int32_t first_token = sample_logits(
                    std::move(logits),
                    first_codebook_history,
                    first_options,
                    scratch,
                    fallback_rng,
                    sampling_policy.cuda_fast_path ? &sampling_policy : nullptr,
                    request.seed,
                    sample_call_index,
                    offset_blocks,
                    "BreezeTTS semantic sampler");
                if (first_token == config.vocab_size) {
                    break;
                }
                if (first_token == config.codebook_pad_token_id) {
                    continue;
                }
                const auto depth_start = Clock::now();
                const auto frame = generate_frame(
                    cond.hidden,
                    use_cfg ? uncond->hidden : cond.hidden,
                    first_token,
                    request,
                    scratch,
                    fallback_rng,
                    sample_call_index,
                    offset_blocks,
                    use_cfg);
                depth_ms += engine::debug::elapsed_ms(depth_start);
                first_codebook_history.push_back(first_token);
                codes.insert(codes.end(), frame.begin(), frame.end());
                const auto embedded = frame_embedding(
                    weights->audio_embedding,
                    config.num_codebooks * config.vocab_size,
                    config.hidden_size,
                    config.vocab_size,
                    frame);
                decode_backbone(embedded, use_cfg, cond, uncond, backbone_cond_decode_ms, backbone_uncond_decode_ms);
            }
        });
        engine::debug::timing_log_scalar("breeze_tts.ar.total_ms", ar_ms);
        engine::debug::timing_log_scalar("breeze_tts.ar.depth_ms", depth_ms);
        engine::debug::timing_log_scalar("breeze_tts.ar.backbone_cond_prefill_ms", backbone_cond_prefill_ms);
        engine::debug::timing_log_scalar("breeze_tts.ar.backbone_uncond_prefill_ms", backbone_uncond_prefill_ms);
        engine::debug::timing_log_scalar("breeze_tts.ar.backbone_cond_decode_ms", backbone_cond_decode_ms);
        engine::debug::timing_log_scalar("breeze_tts.ar.backbone_uncond_decode_ms", backbone_uncond_decode_ms);
        backbone_cond->release_runtime_graphs();
        if (use_cfg) {
            backbone_uncond->release_runtime_graphs();
        }
        if (depth_pair != nullptr) {
            depth_pair->release_runtime_graphs();
        }
        if (codes.empty()) {
            throw std::runtime_error("BreezeTTS generated no audio codes");
        }
        if (config.num_codebooks <= 0 || static_cast<int64_t>(codes.size()) % config.num_codebooks != 0) {
            throw std::runtime_error("BreezeTTS audio code count must be divisible by num_codebooks");
        }
        BreezeSpeechCodes speech_codes;
        speech_codes.codes = codes;
        speech_codes.code_groups = config.num_codebooks;
        speech_codes.frames = static_cast<int64_t>(codes.size()) / config.num_codebooks;
        runtime::AudioBuffer audio = speech_decoder->decode(speech_codes);
        speech_decoder->release_runtime_graphs();
        for (float & sample : audio.samples) {
            sample = std::clamp(sample, -1.0F, 1.0F);
        }
        if (generated_codes != nullptr) {
            *generated_codes = std::move(speech_codes);
        }
        return audio;
    }

    std::shared_ptr<const BreezeTTSAssets> assets;
    core::ExecutionContext & execution;
    BreezeTextTokenizer tokenizer;
    BreezeT5Gemma2TextEncoderRuntime text_encoder;
    sampling::TorchCudaSamplingPolicy sampling_policy;
    modules::CausalDecoderRuntimeConfig backbone_runtime_config;
    modules::CausalDecoderRuntimeConfig depth_runtime_config;
    std::shared_ptr<const BreezeWeights> weights;
    std::unique_ptr<modules::CausalDecoderRuntime> backbone_cond;
    std::unique_ptr<modules::CausalDecoderRuntime> backbone_uncond;
    std::unique_ptr<modules::CausalDecoderRuntime> depth_pair;
    std::unique_ptr<BreezeDepthProjectionRuntime> depth_projection;
    std::unique_ptr<BreezeFusedDepthRuntime> fused_depth;
    std::unique_ptr<BreezeGuessedDepthRuntime> guessed_depth;
    std::unique_ptr<modules::CausalDecoderRuntime> lanes_backbone_;
    std::unique_ptr<BreezeFusedDepthRuntime> lanes_depth_;
    std::vector<std::unique_ptr<Lane>> lanes_;
    int64_t lane_steps_ = 0;
    bool direct_prefill = false;
    std::unique_ptr<BreezeSpeechEncoderRuntime> speech_encoder;
    std::unique_ptr<BreezeSpeechDecoderRuntime> speech_decoder;
    runtime::StreamingAudioController<int32_t> stream_audio_;
    std::vector<float> depth_first_embed_staging_;
    std::vector<float> depth_projected_pair_staging_;
    std::vector<float> depth_prefill_staging_;
    std::vector<float> depth_next_embed_staging_;
    std::vector<float> depth_next_pair_staging_;
    std::vector<float> depth_logits_staging_;
    std::vector<float> depth_cond_hidden_now_;
    std::vector<float> depth_uncond_hidden_now_;
    std::vector<float> backbone_pair_input_;
    bool backbone_batched_cfg = false;
    bool backbone_batched_active = false;
};

BreezeGeneratorRuntime::BreezeGeneratorRuntime(
    std::shared_ptr<const BreezeTTSAssets> assets,
    engine::core::ExecutionContext & execution,
    size_t graph_arena_bytes,
    size_t weight_context_bytes,
    engine::assets::TensorStorageType storage_type,
    engine::core::AttentionPreference attention_preference,
    Bf16ActivationMode bf16_activations,
    BreezePerfOptions perf)
    : impl_(std::make_unique<Impl>(
          std::move(assets),
          execution,
          graph_arena_bytes,
          weight_context_bytes,
          storage_type,
          attention_preference,
          bf16_activations,
          perf)) {}

BreezeGeneratorRuntime::~BreezeGeneratorRuntime() = default;

engine::runtime::AudioBuffer BreezeGeneratorRuntime::generate(
    const BreezeGenerationRequest & request, BreezeSpeechCodes * generated_codes) {
    const auto start = Clock::now();
    auto audio = impl_->generate(request, generated_codes);
    engine::debug::timing_log_scalar("breeze_tts.generate.total_ms", engine::debug::elapsed_ms(start));
    return audio;
}

BreezeSpeechCodes BreezeGeneratorRuntime::encode_reference(const engine::runtime::AudioBuffer & audio) const {
    return impl_->speech_encoder->encode(audio);
}

engine::runtime::AudioBuffer BreezeGeneratorRuntime::generate_stream(
    const BreezeGenerationRequest & request,
    engine::runtime::StreamingAudioConfig config,
    engine::runtime::StreamEventCallback sink,
    BreezeSpeechCodes * generated_codes) {
    return impl_->generate_stream(request, config, std::move(sink), generated_codes);
}

void BreezeGeneratorRuntime::open_lanes(int64_t lanes, int64_t steps) {
    impl_->open_lanes(lanes, steps);
}

void BreezeGeneratorRuntime::start_lane(int64_t lane, const BreezeGenerationRequest & request) {
    impl_->start_lane(lane, request);
}

std::optional<int64_t> BreezeGeneratorRuntime::step_lanes() {
    return impl_->step_lanes();
}

std::optional<runtime::AudioBuffer> BreezeGeneratorRuntime::finish_lane(int64_t lane) {
    return impl_->finish_lane(lane);
}

void BreezeGeneratorRuntime::end_stream() {
    impl_->end_stream();
}

}  // namespace engine::models::breeze_tts
