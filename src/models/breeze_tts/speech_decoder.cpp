#include "engine/models/breeze_tts/speech_decoder.h"

#include "engine/framework/assets/tensor_source.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/io/json.h"
#include "engine/framework/modules/activation_modules.h"
#include "engine/framework/modules/feed_forward_modules.h"
#include "engine/framework/modules/attention/scaled_dot_product_attention.h"
#include "engine/framework/modules/attention/types.h"
#include "engine/framework/modules/conditioning_modules.h"
#include "engine/framework/modules/conv_modules.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/lookup_modules.h"
#include "engine/framework/modules/norm_modules.h"
#include "engine/framework/modules/positional_modules.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/structural_modules.h"
#include "engine/framework/modules/weight_binding.h"

#include "engine/framework/core/constant_tensor_cache.h"

#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace engine::models::breeze_tts {
namespace json = engine::io::json;
namespace {

using Clock = std::chrono::steady_clock;
namespace binding = modules::binding;

constexpr int64_t kChunkCodes = 300;
constexpr int64_t kLargestKeptPiece = 16;
constexpr std::array<int64_t, 2> kStrixHaloCachedChunkFrames{300, 105};
#if defined(ENGINE_HIP_STRIX_HALO_OPTIMIZATIONS)
constexpr bool kStrixHaloGraphCacheEnabled = true;
#else
constexpr bool kStrixHaloGraphCacheEnabled = false;
#endif
constexpr float kCodebookEps = 1.0e-5F;
constexpr float kMaskNegInf = -1.0e9F;

struct GgmlContextDeleter {
    void operator()(ggml_context * ctx) const noexcept {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

struct TransformerLayerWeights {
    modules::AttentionWeights attention;
    modules::GatedFeedForwardWeights mlp;
    modules::NormWeights input_norm;
    modules::NormWeights post_norm;
    modules::LayerScaleWeights attn_scale;
    modules::LayerScaleWeights mlp_scale;
};

struct ConvNeXtWeights {
    modules::Conv1dWeights dwconv;
    modules::NormWeights norm;
    modules::LinearWeights pwconv1;
    modules::LinearWeights pwconv2;
    modules::LayerScaleWeights gamma;
};

struct ResidualUnitWeights {
    std::vector<float> act1_alpha;
    std::vector<float> act1_beta;
    modules::Conv1dWeights conv1;
    std::vector<float> act2_alpha;
    std::vector<float> act2_beta;
    modules::Conv1dWeights conv2;
};

struct UpsampleStageWeights {
    modules::ConvTranspose1dWeights upconv;
    ConvNeXtWeights convnext;
};

struct DecoderBlockWeights {
    std::vector<float> input_alpha;
    std::vector<float> input_beta;
    modules::ConvTranspose1dWeights upconv;
    std::vector<ResidualUnitWeights> residual_units;
};

struct DecoderConfig {
    int64_t codebook_size = 0;
    int64_t codebook_dim = 0;
    int64_t latent_dim = 0;
    int64_t hidden_size = 0;
    int64_t intermediate_size = 0;
    int64_t decoder_dim = 0;
    int64_t num_heads = 0;
    int64_t num_kv_heads = 0;
    int64_t num_layers = 0;
    int64_t num_quantizers = 0;
    int64_t num_semantic_quantizers = 1;
    int64_t sliding_window = 0;
    int64_t head_dim = 0;
    float rope_theta = 10000.0F;
    float rms_norm_eps = 1.0e-5F;
    std::vector<int64_t> upsample_rates;
    std::vector<int64_t> upsampling_ratios;
    int sample_rate = 24000;
    int64_t samples_per_code = 1;
};

}  // namespace

struct BreezeSpeechDecoderWeights {
    std::shared_ptr<core::BackendWeightStore> store;
    DecoderConfig config;
    std::vector<core::TensorValue> semantic_codebooks;
    std::vector<core::TensorValue> acoustic_codebooks;
    modules::LinearWeights semantic_output_proj;
    modules::LinearWeights acoustic_output_proj;
    modules::Conv1dWeights pre_conv;
    modules::LinearWeights transformer_input_proj;
    std::vector<TransformerLayerWeights> transformer_layers;
    modules::NormWeights transformer_norm;
    modules::LinearWeights transformer_output_proj;
    std::vector<UpsampleStageWeights> upsample_stages;
    modules::Conv1dWeights decoder_input_conv;
    std::vector<DecoderBlockWeights> decoder_blocks;
    std::vector<float> output_alpha;
    std::vector<float> output_beta;
    modules::Conv1dWeights output_conv;
};

namespace {

core::TensorValue normalized_codebook(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & prefix,
    int64_t size,
    int64_t dim) {
    const auto cluster_usage = source.require_f32(prefix + "cluster_usage", {size});
    const auto embedding_sum = source.require_f32(prefix + "embedding_sum", {size, dim});
    std::vector<float> embedding(embedding_sum.size(), 0.0F);
    for (int64_t code = 0; code < size; ++code) {
        const float denom = std::max(cluster_usage[static_cast<size_t>(code)], kCodebookEps);
        for (int64_t col = 0; col < dim; ++col) {
            const size_t offset = static_cast<size_t>(code * dim + col);
            embedding[offset] = embedding_sum[offset] / denom;
        }
    }
    return store.make_f32(core::TensorShape::from_dims({size, dim}), embedding);
}

DecoderConfig load_decoder_config(const BreezeTTSAssets & assets) {
    const auto root = assets.resources.parse_json("audio_tokenizer_config_json");
    const auto & decoder = root.require("decoder_config");
    DecoderConfig config;
    config.codebook_size = json::require_i64(decoder, "codebook_size");
    config.codebook_dim = json::require_i64(decoder, "codebook_dim");
    config.latent_dim = json::require_i64(decoder, "latent_dim");
    config.hidden_size = json::require_i64(decoder, "hidden_size");
    config.intermediate_size = json::require_i64(decoder, "intermediate_size");
    config.decoder_dim = json::require_i64(decoder, "decoder_dim");
    config.num_heads = json::require_i64(decoder, "num_attention_heads");
    config.num_kv_heads = json::require_i64(decoder, "num_key_value_heads");
    config.num_layers = json::require_i64(decoder, "num_hidden_layers");
    config.num_quantizers = json::require_i64(decoder, "num_quantizers");
    config.num_semantic_quantizers = json::require_i64(decoder, "num_semantic_quantizers");
    config.sliding_window = json::require_i64(decoder, "sliding_window");
    config.head_dim = json::require_i64(decoder, "head_dim");
    config.rope_theta = json::optional_f32(decoder, "rope_theta", config.rope_theta);
    config.rms_norm_eps = json::optional_f32(decoder, "rms_norm_eps", config.rms_norm_eps);
    config.upsample_rates = json::require_i64_array(decoder, "upsample_rates");
    config.upsampling_ratios = json::require_i64_array(decoder, "upsampling_ratios");
    config.sample_rate = json::optional_i32(root, "output_sample_rate", config.sample_rate);
    for (const auto factor : config.upsampling_ratios) {
        config.samples_per_code *= factor;
    }
    for (const auto factor : config.upsample_rates) {
        config.samples_per_code *= factor;
    }
    return config;
}

modules::LinearWeights load_conv1x1_as_linear(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const std::string & prefix,
    assets::TensorStorageType storage_type,
    int64_t input_dim,
    int64_t output_dim) {
    modules::LinearWeights weights;
    const auto data = source.require_tensor_as_shape(
        prefix + ".weight",
        storage_type,
        {output_dim, input_dim, 1},
        {output_dim, input_dim});
    weights.weight = store.make_tensor(data.shape, data.type, data.bytes.data(), data.bytes.size());
    return weights;
}

std::shared_ptr<const BreezeSpeechDecoderWeights> load_weights(
    const BreezeTTSAssets & assets,
    ggml_backend_t backend,
    core::BackendType backend_type,
    assets::TensorStorageType linear_weight_storage_type,
    assets::TensorStorageType conv_weight_storage_type) {
    const auto & source = *assets.weights;
    auto weights = std::make_shared<BreezeSpeechDecoderWeights>();
    weights->store = std::make_shared<core::BackendWeightStore>(
        backend,
        backend_type,
        "breeze_tts.speech_decoder.weights",
        32ull * 1024ull * 1024ull);
    weights->config = load_decoder_config(assets);
    const auto & config = weights->config;
    const int64_t split_dim = config.codebook_dim / 2;

    for (int64_t layer = 0; layer < config.num_semantic_quantizers; ++layer) {
        const std::string prefix = "codec_model.decoder.quantizer.rvq_first.vq.layers." + std::to_string(layer) + "._codebook.";
        weights->semantic_codebooks.push_back(normalized_codebook(*weights->store, source, prefix, config.codebook_size, split_dim));
    }
    for (int64_t layer = 0; layer < config.num_quantizers - config.num_semantic_quantizers; ++layer) {
        const std::string prefix = "codec_model.decoder.quantizer.rvq_rest.vq.layers." + std::to_string(layer) + "._codebook.";
        weights->acoustic_codebooks.push_back(normalized_codebook(*weights->store, source, prefix, config.codebook_size, split_dim));
    }
    weights->semantic_output_proj = load_conv1x1_as_linear(
        *weights->store,
        source,
        "codec_model.decoder.quantizer.rvq_first.output_proj",
        linear_weight_storage_type,
        split_dim,
        config.hidden_size);
    weights->acoustic_output_proj = load_conv1x1_as_linear(
        *weights->store,
        source,
        "codec_model.decoder.quantizer.rvq_rest.output_proj",
        linear_weight_storage_type,
        split_dim,
        config.hidden_size);
    weights->pre_conv = binding::conv1d_from_source(
        *weights->store,
        source,
        "codec_model.decoder.pre_conv.conv",
        conv_weight_storage_type,
        config.latent_dim,
        config.hidden_size,
        3,
        true);
    weights->transformer_input_proj = binding::linear_from_source(
        *weights->store,
        source,
        "codec_model.decoder.pre_transformer.input_proj",
        linear_weight_storage_type,
        config.hidden_size,
        config.latent_dim,
        true);
    for (int64_t layer = 0; layer < config.num_layers; ++layer) {
        const std::string prefix = "codec_model.decoder.pre_transformer.layers." + std::to_string(layer);
        TransformerLayerWeights block;
        block.input_norm = binding::norm_weight_from_source(*weights->store, source, prefix + ".input_layernorm", config.hidden_size);
        block.post_norm = binding::norm_weight_from_source(*weights->store, source, prefix + ".post_attention_layernorm", config.hidden_size);
        block.attention.q_weight = weights->store->load_tensor(
            source,
            prefix + ".self_attn.q_proj.weight",
            linear_weight_storage_type,
            {config.num_heads * config.head_dim, config.hidden_size});
        block.attention.k_weight = weights->store->load_tensor(
            source,
            prefix + ".self_attn.k_proj.weight",
            linear_weight_storage_type,
            {config.num_kv_heads * config.head_dim, config.hidden_size});
        block.attention.v_weight = weights->store->load_tensor(
            source,
            prefix + ".self_attn.v_proj.weight",
            linear_weight_storage_type,
            {config.num_kv_heads * config.head_dim, config.hidden_size});
        block.attention.out_weight = weights->store->load_tensor(
            source,
            prefix + ".self_attn.o_proj.weight",
            linear_weight_storage_type,
            {config.hidden_size, config.num_heads * config.head_dim});
        block.mlp.gate_proj = binding::linear_from_source(
            *weights->store,
            source,
            prefix + ".mlp.gate_proj",
            linear_weight_storage_type,
            config.intermediate_size,
            config.hidden_size,
            false);
        block.mlp.up_proj = binding::linear_from_source(
            *weights->store,
            source,
            prefix + ".mlp.up_proj",
            linear_weight_storage_type,
            config.intermediate_size,
            config.hidden_size,
            false);
        block.mlp.down_proj = binding::linear_from_source(
            *weights->store,
            source,
            prefix + ".mlp.down_proj",
            linear_weight_storage_type,
            config.hidden_size,
            config.intermediate_size,
            false);
        block.attn_scale = binding::layer_scale_from_named_source(*weights->store, source, prefix + ".self_attn_layer_scale.scale");
        block.mlp_scale = binding::layer_scale_from_named_source(*weights->store, source, prefix + ".mlp_layer_scale.scale");
        weights->transformer_layers.push_back(std::move(block));
    }
    weights->transformer_norm = binding::norm_weight_from_source(
        *weights->store,
        source,
        "codec_model.decoder.pre_transformer.norm",
        config.hidden_size);
    weights->transformer_output_proj = binding::linear_from_source(
        *weights->store,
        source,
        "codec_model.decoder.pre_transformer.output_proj",
        linear_weight_storage_type,
        config.latent_dim,
        config.hidden_size,
        true);

    for (size_t i = 0; i < config.upsampling_ratios.size(); ++i) {
        const std::string prefix = "codec_model.decoder.upsample." + std::to_string(i);
        UpsampleStageWeights stage;
        stage.upconv = binding::conv_transpose1d_from_source(
            *weights->store,
            source,
            prefix + ".0.conv",
            conv_weight_storage_type,
            config.latent_dim,
            config.latent_dim,
            config.upsampling_ratios[i],
            true);
        stage.convnext.dwconv = binding::conv1d_from_source(
            *weights->store,
            source,
            prefix + ".1.dwconv.conv",
            conv_weight_storage_type,
            config.latent_dim,
            1,
            7,
            true);
        stage.convnext.norm = binding::norm_from_source(*weights->store, source, prefix + ".1.norm", config.latent_dim);
        stage.convnext.pwconv1 = binding::linear_from_source(
            *weights->store,
            source,
            prefix + ".1.pwconv1",
            linear_weight_storage_type,
            config.latent_dim * 4,
            config.latent_dim,
            true);
        stage.convnext.pwconv2 = binding::linear_from_source(
            *weights->store,
            source,
            prefix + ".1.pwconv2",
            linear_weight_storage_type,
            config.latent_dim,
            config.latent_dim * 4,
            true);
        stage.convnext.gamma = binding::layer_scale_from_named_source(*weights->store, source, prefix + ".1.gamma");
        weights->upsample_stages.push_back(std::move(stage));
    }

    weights->decoder_input_conv = binding::conv1d_from_source(
        *weights->store,
        source,
        "codec_model.decoder.decoder.0.conv",
        conv_weight_storage_type,
        config.decoder_dim,
        config.latent_dim,
        7,
        true);
    int64_t channels = config.decoder_dim;
    for (size_t i = 0; i < config.upsample_rates.size(); ++i) {
        const std::string prefix = "codec_model.decoder.decoder." + std::to_string(i + 1) + ".block";
        const int64_t out_channels = channels / 2;
        DecoderBlockWeights block;
        block.input_alpha = source.require_f32(prefix + ".0.alpha", {channels});
        block.input_beta = source.require_f32(prefix + ".0.beta", {channels});
        block.upconv = binding::conv_transpose1d_from_source(
            *weights->store,
            source,
            prefix + ".1.conv",
            conv_weight_storage_type,
            channels,
            out_channels,
            config.upsample_rates[i] * 2,
            true);
        for (int unit_index = 0; unit_index < 3; ++unit_index) {
            const std::string unit = prefix + "." + std::to_string(unit_index + 2);
            ResidualUnitWeights residual;
            residual.act1_alpha = source.require_f32(unit + ".act1.alpha", {out_channels});
            residual.act1_beta = source.require_f32(unit + ".act1.beta", {out_channels});
            residual.conv1 = binding::conv1d_from_source(
                *weights->store,
                source,
                unit + ".conv1.conv",
                conv_weight_storage_type,
                out_channels,
                out_channels,
                7,
                true);
            residual.act2_alpha = source.require_f32(unit + ".act2.alpha", {out_channels});
            residual.act2_beta = source.require_f32(unit + ".act2.beta", {out_channels});
            residual.conv2 = binding::conv1d_from_source(
                *weights->store,
                source,
                unit + ".conv2.conv",
                conv_weight_storage_type,
                out_channels,
                out_channels,
                1,
                true);
            block.residual_units.push_back(std::move(residual));
        }
        weights->decoder_blocks.push_back(std::move(block));
        channels = out_channels;
    }
    weights->output_alpha = source.require_f32("codec_model.decoder.decoder.5.alpha", {channels});
    weights->output_beta = source.require_f32("codec_model.decoder.decoder.5.beta", {channels});
    weights->output_conv = binding::conv1d_from_source(
        *weights->store,
        source,
        "codec_model.decoder.decoder.6.conv",
        conv_weight_storage_type,
        1,
        channels,
        7,
        true);
    weights->store->upload();
    return weights;
}

}  // namespace

// What the decoder keeps of a line between its pieces: the last keys and values of each transformer layer and the last
// samples before each convolution, on the backend. The first graph of a line lays the tensors out in the order it asks
// for them, every later one asks for the same; a new memory is all zeros, which is what a line starts from.
class BreezeSpeechDecoderMemory {
public:
    explicit BreezeSpeechDecoderMemory(ggml_backend_t backend) : backend_(backend) {
        ctx_.reset(ggml_init({ggml_tensor_overhead() * kTensors, nullptr, true}));
        if (ctx_ == nullptr) {
            throw std::runtime_error("failed to initialize Breeze speech decoder memory context");
        }
    }

    ~BreezeSpeechDecoderMemory() {
        if (buffer_ != nullptr) {
            ggml_backend_buffer_free(buffer_);
        }
    }

    BreezeSpeechDecoderMemory(const BreezeSpeechDecoderMemory &) = delete;
    BreezeSpeechDecoderMemory & operator=(const BreezeSpeechDecoderMemory &) = delete;

    void begin_graph(ggml_cgraph * graph) {
        graph_ = graph;
        next_ = 0;
    }

    // `input` with what came before it in front, along `dim`: the last `length` steps, which are then kept for the next
    // piece.
    ggml_tensor * continued(ggml_context * ctx, ggml_tensor * input, int dim, int64_t length) {
        std::array<int64_t, 4> shape{input->ne[0], input->ne[1], input->ne[2], input->ne[3]};
        shape[static_cast<size_t>(dim)] = length;
        if (next_ == tensors_.size()) {
            if (buffer_ != nullptr || tensors_.size() == kTensors) {
                throw std::runtime_error("Breeze speech decoder memory does not match its graph");
            }
            tensors_.push_back(ggml_new_tensor(ctx_.get(), GGML_TYPE_F32, 4, shape.data()));
        }
        ggml_tensor * kept = tensors_[next_++];
        if (!std::equal(shape.begin(), shape.end(), kept->ne)) {
            throw std::runtime_error("Breeze speech decoder memory does not match its graph");
        }
        ggml_tensor * all = ggml_concat(ctx, kept, input, dim);
        ggml_tensor * last = ggml_view_4d(
            ctx, all, shape[0], shape[1], shape[2], shape[3], all->nb[1], all->nb[2], all->nb[3],
            static_cast<size_t>(all->ne[dim] - length) * all->nb[dim]);
        ggml_build_forward_expand(graph_, ggml_cpy(ctx, last, kept));  // here, so `all` needs no space after its last use
        return all;
    }

    void finish_graph() {
        if (next_ != tensors_.size()) {
            throw std::runtime_error("Breeze speech decoder memory does not match its graph");
        }
        if (buffer_ == nullptr) {
            buffer_ = ggml_backend_alloc_ctx_tensors(ctx_.get(), backend_);
            if (buffer_ == nullptr) {
                throw std::runtime_error("failed to allocate Breeze speech decoder memory");
            }
            ggml_backend_buffer_clear(buffer_, 0);
        }
    }

    void clear() {
        if (buffer_ != nullptr) {
            ggml_backend_buffer_clear(buffer_, 0);
        }
        frames = 0;
    }

    int64_t frames = 0;  // of the line decoded so far

private:
    static constexpr size_t kTensors = 128;
    ggml_backend_t backend_ = nullptr;
    std::unique_ptr<ggml_context, GgmlContextDeleter> ctx_;
    ggml_backend_buffer_t buffer_ = nullptr;
    ggml_cgraph * graph_ = nullptr;
    std::vector<ggml_tensor *> tensors_;
    size_t next_ = 0;
};

namespace {

core::TensorValue causal_conv1d(
    core::ModuleBuildContext & build_ctx,
    BreezeSpeechDecoderMemory & memory,
    const core::TensorValue & input,
    const modules::Conv1dWeights & weights,
    int64_t out_channels,
    int64_t kernel,
    int64_t dilation,
    int64_t groups,
    bool use_bias) {
    const int64_t in_channels = input.shape.dims[1];
    const int64_t before = (kernel - 1) * dilation;
    auto * padded = before == 0 ? input.tensor : memory.continued(build_ctx.ggml, input.tensor, 0, before);
    auto padded_value = core::wrap_tensor(
        padded,
        core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], input.shape.dims[2] + before}),
        GGML_TYPE_F32);
    if (weights.weight.type != GGML_TYPE_F32 && weights.weight.type != GGML_TYPE_F16) {
        throw std::runtime_error(
            std::string("Breeze speech decoder depthwise conv does not support weight type: ") +
            ggml_type_name(weights.weight.type));
    }
    ggml_tensor * result = nullptr;
    if (groups == in_channels) {
        ggml_tensor * bias = nullptr;
        if (use_bias) {
            if (!weights.bias.has_value()) {
                throw std::runtime_error("Breeze speech decoder depthwise conv requires bias");
            }
            bias = core::reshape_tensor(build_ctx, *weights.bias, core::TensorShape::from_dims({out_channels, 1})).tensor;
        }
        for (int64_t batch = 0; batch < padded_value.shape.dims[0]; ++batch) {
            auto * batch_input = ggml_view_2d(
                build_ctx.ggml,
                padded,
                padded->ne[0],
                padded->ne[1],
                padded->nb[1],
                static_cast<size_t>(batch) * padded->nb[2]);
            auto * batch_output = ggml_conv_1d_dw(
                build_ctx.ggml,
                weights.weight.tensor,
                core::has_backend_addressable_layout(batch_input) ? batch_input : ggml_cont(build_ctx.ggml, batch_input),
                1,
                0,
                static_cast<int>(dilation));
            if (bias != nullptr) {
                batch_output = ggml_add(build_ctx.ggml, batch_output, bias);
            }
            batch_output = ggml_reshape_3d(build_ctx.ggml, batch_output, batch_output->ne[0], batch_output->ne[1], 1);
            result = result == nullptr ? batch_output : ggml_concat(build_ctx.ggml, result, batch_output, 2);
        }
        return core::wrap_tensor(
            result,
            core::TensorShape::from_dims({input.shape.dims[0], out_channels, result->ne[0]}),
            GGML_TYPE_F32);
    }
    return modules::Conv1dModule({
        in_channels,
        out_channels,
        kernel,
        1,
        0,
        static_cast<int>(dilation),
        use_bias,
    }).build(build_ctx, padded_value, weights);
}

core::TensorValue causal_conv_transpose1d(
    core::ModuleBuildContext & build_ctx,
    BreezeSpeechDecoderMemory & memory,
    const core::TensorValue & input,
    const modules::ConvTranspose1dWeights & weights,
    int64_t out_channels,
    int64_t kernel,
    int64_t stride,
    bool use_bias) {
    // An input sample reaches kernel / stride steps of the output: that many less one come from the piece before.
    const int64_t before = kernel / stride - 1;
    const auto padded = before == 0 ? input : core::wrap_tensor(
        memory.continued(build_ctx.ggml, input.tensor, 0, before),
        core::TensorShape::from_dims({input.shape.dims[0], input.shape.dims[1], input.shape.dims[2] + before}),
        GGML_TYPE_F32);
    auto output_bct = modules::ConvTranspose1dModule({
        input.shape.dims[1],
        out_channels,
        kernel,
        static_cast<int>(stride),
        0,
        1,
        use_bias,
    }).build(build_ctx, padded, weights);
    if (before == 0) {
        return output_bct;
    }
    const int64_t frames = input.shape.dims[2] * stride;
    return core::wrap_tensor(
        ggml_cont(
            build_ctx.ggml,
            ggml_view_3d(
                build_ctx.ggml,
                output_bct.tensor,
                frames,
                out_channels,
                input.shape.dims[0],
                output_bct.tensor->nb[1],
                output_bct.tensor->nb[2],
                static_cast<size_t>(before * stride) * output_bct.tensor->nb[0])),
        core::TensorShape::from_dims({input.shape.dims[0], out_channels, frames}),
        GGML_TYPE_F32);
}

core::TensorValue snake_beta(
    core::ModuleBuildContext & build_ctx,
    const core::TensorValue & input,
    core::ConstantTensorCache & constants,
    const std::vector<float> & alpha,
    const std::vector<float> & beta) {
    std::vector<float> alpha_exp_values(alpha.size());
    std::transform(alpha.begin(), alpha.end(), alpha_exp_values.begin(), [](float value) { return std::exp(value); });
    std::vector<float> inv_beta_exp_values(beta.size());
    std::transform(beta.begin(), beta.end(), inv_beta_exp_values.begin(), [](float value) {
        return 1.0F / (std::exp(value) + 1.0e-9F);
    });
    auto alpha_exp = constants.make_f32(
        core::TensorShape::from_dims({1, static_cast<int64_t>(alpha.size()), 1}),
        alpha_exp_values);
    auto inv_beta_exp = constants.make_f32(
        core::TensorShape::from_dims({1, static_cast<int64_t>(beta.size()), 1}),
        inv_beta_exp_values);
    auto * periodic = ggml_sqr(
        build_ctx.ggml,
        ggml_sin(build_ctx.ggml, ggml_mul(build_ctx.ggml, input.tensor, alpha_exp.tensor)));
    return core::wrap_tensor(
        ggml_add(build_ctx.ggml, input.tensor, ggml_mul(build_ctx.ggml, periodic, inv_beta_exp.tensor)),
        input.shape,
        GGML_TYPE_F32);
}

core::TensorValue quantizer_decode(
    ggml_context * ctx,
    core::ModuleBuildContext & build_ctx,
    ggml_tensor * codes_t_q_b,
    const BreezeSpeechDecoderWeights & weights) {
    const auto & config = weights.config;
    const int64_t split_dim = config.codebook_dim / 2;
    core::TensorValue semantic_sum;
    for (int64_t group = 0; group < config.num_semantic_quantizers; ++group) {
        auto * code_slice = ggml_view_2d(
            ctx,
            codes_t_q_b,
            codes_t_q_b->ne[0],
            codes_t_q_b->ne[2],
            codes_t_q_b->nb[2],
            static_cast<size_t>(group) * codes_t_q_b->nb[1]);
        auto indices = core::wrap_tensor(
            code_slice,
            core::TensorShape::from_dims({code_slice->ne[1], code_slice->ne[0]}),
            GGML_TYPE_I32);
        indices = core::ensure_backend_addressable_layout(build_ctx, indices);
        auto decoded = modules::CodebookLookupModule({config.codebook_size, split_dim})
                           .build(build_ctx, indices, weights.semantic_codebooks[static_cast<size_t>(group)]);
        semantic_sum = semantic_sum.valid() ? modules::AddModule{}.build(build_ctx, semantic_sum, decoded) : decoded;
    }
    semantic_sum = modules::LinearModule(binding::linear_config(split_dim, config.hidden_size, false))
                       .build(build_ctx, semantic_sum, weights.semantic_output_proj);

    core::TensorValue acoustic_sum;
    for (int64_t group = 0; group < config.num_quantizers - config.num_semantic_quantizers; ++group) {
        const int64_t source_group = config.num_semantic_quantizers + group;
        auto * code_slice = ggml_view_2d(
            ctx,
            codes_t_q_b,
            codes_t_q_b->ne[0],
            codes_t_q_b->ne[2],
            codes_t_q_b->nb[2],
            static_cast<size_t>(source_group) * codes_t_q_b->nb[1]);
        auto indices = core::wrap_tensor(
            code_slice,
            core::TensorShape::from_dims({code_slice->ne[1], code_slice->ne[0]}),
            GGML_TYPE_I32);
        indices = core::ensure_backend_addressable_layout(build_ctx, indices);
        auto decoded = modules::CodebookLookupModule({config.codebook_size, split_dim})
                           .build(build_ctx, indices, weights.acoustic_codebooks[static_cast<size_t>(group)]);
        acoustic_sum = acoustic_sum.valid() ? modules::AddModule{}.build(build_ctx, acoustic_sum, decoded) : decoded;
    }
    acoustic_sum = modules::LinearModule(binding::linear_config(split_dim, config.hidden_size, false))
                       .build(build_ctx, acoustic_sum, weights.acoustic_output_proj);
    return modules::AddModule{}.build(build_ctx, semantic_sum, acoustic_sum);
}

core::TensorValue attention(
    ggml_context * ctx,
    core::ModuleBuildContext & build_ctx,
    BreezeSpeechDecoderMemory & memory,
    bool first,
    const core::TensorValue & input,
    ggml_tensor * positions,
    const core::TensorValue & attention_mask,
    const modules::AttentionWeights & weights,
    const DecoderConfig & config,
    modules::ScaledDotProductAttentionLowering lowering = modules::ScaledDotProductAttentionLowering::Flash) {
    const int64_t kv_repeat = config.num_heads / config.num_kv_heads;
    auto q_value = modules::LinearModule(binding::linear_config(config.hidden_size, config.num_heads * config.head_dim, false))
                       .build(build_ctx, input, {weights.q_weight, weights.q_bias});
    auto k_value = modules::LinearModule(binding::linear_config(config.hidden_size, config.num_kv_heads * config.head_dim, false))
                       .build(build_ctx, input, {weights.k_weight, weights.k_bias});
    auto v_value = modules::LinearModule(binding::linear_config(config.hidden_size, config.num_kv_heads * config.head_dim, false))
                       .build(build_ctx, input, {weights.v_weight, weights.v_bias});
    auto * q = q_value.tensor;
    auto * k = k_value.tensor;
    auto * v = v_value.tensor;
    const int64_t seq = q->ne[1];
    const int64_t batch = q->ne[2];
    q = ggml_reshape_4d(ctx, q, config.head_dim, config.num_heads, seq, batch);
    k = ggml_reshape_4d(ctx, k, config.head_dim, config.num_kv_heads, seq, batch);
    v = ggml_reshape_4d(ctx, v, config.head_dim, config.num_kv_heads, seq, batch);
    auto position_value = core::wrap_tensor(positions, core::TensorShape::from_dims({seq}), GGML_TYPE_I32);
    q = modules::RoPEModule({
        config.head_dim,
        GGML_ROPE_TYPE_NEOX,
        config.rope_theta,
    }).build(
        build_ctx,
        core::wrap_tensor(q, core::TensorShape::from_dims({batch, seq, config.num_heads, config.head_dim}), GGML_TYPE_F32),
        position_value)
            .tensor;
    k = modules::RoPEModule({
        config.head_dim,
        GGML_ROPE_TYPE_NEOX,
        config.rope_theta,
    }).build(
        build_ctx,
        core::wrap_tensor(k, core::TensorShape::from_dims({batch, seq, config.num_kv_heads, config.head_dim}), GGML_TYPE_F32),
        position_value)
            .tensor;
    // A line's first piece attends over itself alone; what it leaves is kept all the same.
    auto * earlier_k = memory.continued(ctx, ggml_cont(ctx, k), 2, config.sliding_window - 1);
    auto * earlier_v = memory.continued(ctx, ggml_cont(ctx, v), 2, config.sliding_window - 1);
    if (!first) {
        k = earlier_k;
        v = earlier_v;
    }
    const int64_t heard = k->ne[2];
    auto q_heads = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(
        build_ctx,
        core::wrap_tensor(q, core::TensorShape::from_dims({batch, seq, config.num_heads, config.head_dim}), GGML_TYPE_F32));
    auto k_heads = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(
        build_ctx,
        core::wrap_tensor(k, core::TensorShape::from_dims({batch, heard, config.num_kv_heads, config.head_dim}), GGML_TYPE_F32));
    auto v_heads = modules::TransposeModule({{0, 2, 1, 3}, 4}).build(
        build_ctx,
        core::wrap_tensor(v, core::TensorShape::from_dims({batch, heard, config.num_kv_heads, config.head_dim}), GGML_TYPE_F32));
    if (kv_repeat > 1) {
        std::vector<core::TensorValue> repeated_k;
        std::vector<core::TensorValue> repeated_v;
        repeated_k.reserve(static_cast<size_t>(config.num_heads));
        repeated_v.reserve(static_cast<size_t>(config.num_heads));
        for (int64_t head = 0; head < config.num_kv_heads; ++head) {
            auto one_k = modules::SliceModule({1, head, 1}).build(build_ctx, k_heads);
            auto one_v = modules::SliceModule({1, head, 1}).build(build_ctx, v_heads);
            for (int64_t repeat = 0; repeat < kv_repeat; ++repeat) {
                repeated_k.push_back(one_k);
                repeated_v.push_back(one_v);
            }
        }
        k_heads = repeated_k.front();
        v_heads = repeated_v.front();
        for (size_t index = 1; index < repeated_k.size(); ++index) {
            k_heads = modules::ConcatModule({1}).build(build_ctx, k_heads, repeated_k[index]);
            v_heads = modules::ConcatModule({1}).build(build_ctx, v_heads, repeated_v[index]);
        }
    }
    auto context = modules::ScaledDotProductAttentionModule({
        config.head_dim,
        lowering,
        GGML_PREC_F32,
        modules::AttentionCausality::NonCausal,
    }).build(
        build_ctx,
        q_heads,
        k_heads,
        v_heads,
        attention_mask);
    context = core::ensure_backend_addressable_layout(build_ctx, context);
    return modules::LinearModule(binding::linear_config(config.num_heads * config.head_dim, config.hidden_size, false))
        .build(
            build_ctx,
            core::reshape_tensor(build_ctx, context, core::TensorShape::from_dims({batch, seq, config.num_heads * config.head_dim})),
            {weights.out_weight, weights.out_bias});
}

core::TensorValue convnext(
    core::ModuleBuildContext & build_ctx,
    BreezeSpeechDecoderMemory & memory,
    const core::TensorValue & input_bct,
    const ConvNeXtWeights & weights) {
    const int64_t channels = input_bct.shape.dims[1];
    auto hidden = causal_conv1d(build_ctx, memory, input_bct, weights.dwconv, channels, 7, 1, channels, true);
    hidden = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(build_ctx, hidden);
    hidden = modules::LayerNormModule({channels, 1.0e-6F, true, true})
                 .build(build_ctx, hidden, weights.norm);
    hidden = modules::LinearModule(binding::linear_config(channels, channels * 4, true))
                 .build(build_ctx, hidden, weights.pwconv1);
    hidden = modules::GeluModule({modules::GeluApproximation::ExactErf}).build(build_ctx, hidden);
    hidden = modules::LinearModule(binding::linear_config(channels * 4, channels, true))
                 .build(build_ctx, hidden, weights.pwconv2);
    hidden = modules::LayerScaleModule{}.build(
        build_ctx,
        hidden,
        weights.gamma);
    hidden = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(build_ctx, hidden);
    return modules::AddModule{}.build(build_ctx, input_bct, hidden);
}

core::TensorValue residual_unit(
    core::ModuleBuildContext & build_ctx,
    BreezeSpeechDecoderMemory & memory,
    const core::TensorValue & input,
    const ResidualUnitWeights & weights,
    int64_t dilation,
    core::ConstantTensorCache & constants) {
    const int64_t channels = input.shape.dims[1];
    auto hidden = snake_beta(
        build_ctx,
        input,
        constants,
        weights.act1_alpha,
        weights.act1_beta);
    hidden = causal_conv1d(build_ctx, memory, hidden, weights.conv1, channels, 7, dilation, 1, true);
    hidden = snake_beta(
        build_ctx,
        hidden,
        constants,
        weights.act2_alpha,
        weights.act2_beta);
    hidden = causal_conv1d(build_ctx, memory, hidden, weights.conv2, channels, 1, 1, 1, true);
    return modules::AddModule{}.build(build_ctx, input, hidden);
}

// Which of the `before` steps kept and its own `frames` each frame of a piece hears: the `window` up to itself, of
// which the kept ones hold sound only from where the line began, `seen` frames ago.
std::vector<ggml_fp16_t> make_mask(int64_t frames, int64_t before, int64_t seen, int64_t window) {
    const int64_t heard = before + frames;
    std::vector<ggml_fp16_t> mask(static_cast<size_t>(frames * heard), ggml_fp32_to_fp16(kMaskNegInf));
    for (int64_t q = 0; q < frames; ++q) {
        for (int64_t k = std::max({int64_t{0}, before - seen, before + q - window + 1}); k <= before + q; ++k) {
            mask[static_cast<size_t>(k + heard * q)] = ggml_fp32_to_fp16(0.0F);
        }
    }
    return mask;
}

int graph_node_capacity(const DecoderConfig & config) {
    return static_cast<int>(4096 + config.num_layers * config.num_heads * 16 + config.upsample_rates.size() * 512);
}

}  // namespace

class BreezeSpeechDecoderGraph {
public:
    BreezeSpeechDecoderGraph(
        std::shared_ptr<const BreezeSpeechDecoderWeights> weights,
        int64_t code_frames,
        core::ExecutionContext & execution_context,
        core::ConstantTensorCache & constants,
        BreezeSpeechDecoderMemory & memory,
        size_t graph_arena_bytes,
        bool allow_flash_attention = true,
        ggml_gallocr_t shared_space = nullptr)
        : weights_(std::move(weights)),
          code_frames_(code_frames),
          memory_(&memory),
          first_(memory.frames == 0),
          backend_(execution_context.backend()),
          allow_flash_attention_(allow_flash_attention),
          compute_threads_(std::max(1, execution_context.config().threads)) {
        if (weights_ == nullptr) {
            throw std::runtime_error("Breeze speech decoder graph requires weights");
        }
        if (code_frames_ <= 0) {
            throw std::runtime_error("Breeze speech decoder graph requires positive frame count");
        }
        if (backend_ == nullptr) {
            throw std::runtime_error("Breeze speech decoder backend is not initialized");
        }
        const auto & config = weights_->config;
        waveform_frames_ = code_frames_;
        for (const auto factor : config.upsampling_ratios) {
            waveform_frames_ *= factor;
        }
        for (const auto factor : config.upsample_rates) {
            waveform_frames_ *= factor;
        }

        ggml_init_params params{
            /*.mem_size   =*/ graph_arena_bytes,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_.reset(ggml_init(params));
        if (ctx_ == nullptr) {
            throw std::runtime_error("failed to initialize Breeze speech decoder ggml context");
        }

        codes_ = ggml_new_tensor_3d(ctx_.get(), GGML_TYPE_I32, code_frames_, config.num_quantizers, 1);
        ggml_set_input(codes_);
        positions_ = ggml_new_tensor_1d(ctx_.get(), GGML_TYPE_I32, code_frames_);
        ggml_set_input(positions_);
        const int64_t heard = code_frames_ + (first_ ? 0 : config.sliding_window - 1);
        mask_ = ggml_new_tensor_4d(ctx_.get(), GGML_TYPE_F16, heard, code_frames_, 1, 1);
        ggml_set_input(mask_);

        core::ModuleBuildContext build_ctx{
            ctx_.get(),
            "breeze_tts.speech_decoder",
            execution_context.backend_type(),
        };
        graph_ = ggml_new_graph_custom(ctx_.get(), graph_node_capacity(config), false);
        constants.begin_graph();
        memory.begin_graph(graph_);
        auto hidden = quantizer_decode(ctx_.get(), build_ctx, codes_, *weights_);
        hidden = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(build_ctx, hidden);
        hidden = causal_conv1d(build_ctx, memory, hidden, weights_->pre_conv, config.latent_dim, 3, 1, 1, true);
        hidden = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(build_ctx, hidden);
        hidden = modules::LinearModule(binding::linear_config(config.latent_dim, config.hidden_size, true))
                     .build(build_ctx, hidden, weights_->transformer_input_proj);
        for (const auto & layer : weights_->transformer_layers) {
            auto attn_in = modules::RMSNormModule({config.hidden_size, config.rms_norm_eps, true, false})
                               .build(build_ctx, hidden, layer.input_norm);
            auto attention_mask = core::wrap_tensor(
                mask_,
                core::TensorShape::from_dims({1, 1, code_frames_, heard}),
                GGML_TYPE_F16);
            auto attn_out = attention(
                ctx_.get(),
                build_ctx,
                memory,
                first_,
                attn_in,
                positions_,
                attention_mask,
                layer.attention,
                config,
                allow_flash_attention_ ? modules::ScaledDotProductAttentionLowering::Flash
                                       : modules::ScaledDotProductAttentionLowering::Explicit);
            attn_out = modules::LayerScaleModule{}.build(
                build_ctx,
                attn_out,
                layer.attn_scale);
            hidden = modules::AddModule{}.build(build_ctx, hidden, attn_out);
            auto mlp_in = modules::RMSNormModule({config.hidden_size, config.rms_norm_eps, true, false})
                              .build(build_ctx, hidden, layer.post_norm);
            auto mlp_out = modules::GatedFeedForwardModule({
                config.hidden_size,
                config.intermediate_size,
                false,
                modules::GatedFeedForwardActivation::Silu,
            }).build(build_ctx, mlp_in, layer.mlp);
            mlp_out = modules::LayerScaleModule{}.build(
                build_ctx,
                mlp_out,
                layer.mlp_scale);
            hidden = modules::AddModule{}.build(build_ctx, hidden, mlp_out);
        }
        hidden = modules::RMSNormModule({config.hidden_size, config.rms_norm_eps, true, false})
                     .build(build_ctx, hidden, weights_->transformer_norm);
        hidden = modules::LinearModule(binding::linear_config(config.hidden_size, config.latent_dim, true))
                     .build(build_ctx, hidden, weights_->transformer_output_proj);
        hidden = modules::TransposeModule({{0, 2, 1, 3}, 3}).build(build_ctx, hidden);
        for (size_t i = 0; i < weights_->upsample_stages.size(); ++i) {
            const auto & stage = weights_->upsample_stages[i];
            hidden = causal_conv_transpose1d(
                build_ctx,
                memory,
                hidden,
                stage.upconv,
                config.latent_dim,
                config.upsampling_ratios[i],
                config.upsampling_ratios[i],
                true);
            hidden = convnext(build_ctx, memory, hidden, stage.convnext);
        }
        hidden = causal_conv1d(build_ctx, memory, hidden, weights_->decoder_input_conv, config.decoder_dim, 7, 1, 1, true);
        int64_t decoder_channels = config.decoder_dim;
        for (size_t block_index = 0; block_index < weights_->decoder_blocks.size(); ++block_index) {
            const auto & block = weights_->decoder_blocks[block_index];
            const int64_t out_channels = decoder_channels / 2;
            hidden = snake_beta(
                build_ctx,
                hidden,
                constants,
                block.input_alpha,
                block.input_beta);
            hidden = causal_conv_transpose1d(
                build_ctx,
                memory,
                hidden,
                block.upconv,
                out_channels,
                config.upsample_rates[block_index] * 2,
                config.upsample_rates[block_index],
                true);
            for (size_t unit_index = 0; unit_index < block.residual_units.size(); ++unit_index) {
                const int64_t dilation = unit_index == 0 ? 1 : unit_index == 1 ? 3 : 9;
                hidden = residual_unit(
                    build_ctx,
                    memory,
                    hidden,
                    block.residual_units[unit_index],
                    dilation,
                    constants);
            }
            decoder_channels = out_channels;
        }
        hidden = snake_beta(
            build_ctx,
            hidden,
            constants,
            weights_->output_alpha,
            weights_->output_beta);
        output_ = ggml_clamp(ctx_.get(), causal_conv1d(build_ctx, memory, hidden, weights_->output_conv, 1, 7, 1, 1, true).tensor, -1.0F, 1.0F);
        ggml_set_output(output_);
        ggml_build_forward_expand(graph_, output_);
        constants.finish_graph();
        constants.ensure_uploaded();
        memory.finish_graph();

        if (shared_space == nullptr) {
            gallocr_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
        }
        auto * space = shared_space != nullptr ? shared_space : gallocr_;
        if (space == nullptr || !ggml_gallocr_alloc_graph(space, graph_)) {
            throw std::runtime_error("failed to allocate Breeze speech decoder graph");
        }
        if (shared_space != nullptr) {
            ggml_graph_set_fixed(graph_);
        }
    }

    ~BreezeSpeechDecoderGraph() {
        engine::core::release_backend_graph_resources(backend_, graph_, true);
        if (gallocr_ != nullptr) {
            ggml_gallocr_free(gallocr_);
        }
    }

    bool matches(
        const BreezeSpeechDecoderWeights & weights,
        const BreezeSpeechDecoderMemory & memory,
        int64_t code_frames,
        ggml_backend_t backend,
        int threads) const {
        const bool frame_match = code_frames_ == code_frames;
        return weights_.get() == &weights && memory_ == &memory && first_ == (memory.frames == 0) && frame_match && backend_ == backend &&
            compute_threads_ == std::max(1, threads);
    }

    std::vector<float> run(const int32_t * codes, size_t code_count) {
        const int64_t input_frames = static_cast<int64_t>(code_count / weights_->config.num_quantizers);
        const size_t expected = static_cast<size_t>(code_frames_ * weights_->config.num_quantizers);
        if (code_count % static_cast<size_t>(weights_->config.num_quantizers) != 0 || input_frames <= 0 || input_frames > code_frames_) {
            throw std::runtime_error("Breeze speech decoder code count exceeds graph capacity");
        }
        std::vector<int32_t> positions(static_cast<size_t>(code_frames_));
        std::iota(positions.begin(), positions.end(), static_cast<int32_t>(memory_->frames));
        ggml_backend_tensor_set(positions_, positions.data(), 0, positions.size() * sizeof(int32_t));
        const auto mask = make_mask(
            code_frames_, mask_->ne[0] - code_frames_, memory_->frames, weights_->config.sliding_window);
        ggml_backend_tensor_set(mask_, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
        std::vector<int32_t> tensor_codes(expected, 0);
        for (int64_t frame = 0; frame < input_frames; ++frame) {
            for (int64_t group = 0; group < weights_->config.num_quantizers; ++group) {
                tensor_codes[static_cast<size_t>(frame + code_frames_ * group)] =
                    codes[static_cast<size_t>(frame * weights_->config.num_quantizers + group)];
            }
        }
        ggml_backend_tensor_set(codes_, tensor_codes.data(), 0, tensor_codes.size() * sizeof(int32_t));
        core::set_backend_threads(backend_, compute_threads_);
        const ggml_status status = engine::core::compute_backend_graph(backend_, graph_);
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Breeze speech decoder graph compute failed");
        }
        memory_->frames += code_frames_;
        std::vector<float> audio(static_cast<size_t>(waveform_frames_), 0.0F);
        ggml_backend_tensor_get(output_, audio.data(), 0, audio.size() * sizeof(float));
        return audio;
    }

private:
    std::shared_ptr<const BreezeSpeechDecoderWeights> weights_;
    int64_t code_frames_ = 0;
    BreezeSpeechDecoderMemory * memory_ = nullptr;
    bool first_ = true;
    int64_t waveform_frames_ = 0;
    ggml_backend_t backend_ = nullptr;
    bool allow_flash_attention_ = true;
    int compute_threads_ = 1;
    std::unique_ptr<ggml_context, GgmlContextDeleter> ctx_;
    ggml_tensor * codes_ = nullptr;
    ggml_tensor * positions_ = nullptr;
    ggml_tensor * mask_ = nullptr;
    ggml_tensor * output_ = nullptr;
    ggml_cgraph * graph_ = nullptr;
    ggml_gallocr_t gallocr_ = nullptr;
};

// A graph for each size a growing line's pieces come in, first or later, in one buffer: they never run at once.
struct BreezeSpeechDecoderPieces {
    explicit BreezeSpeechDecoderPieces(ggml_backend_t backend)
        : space(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend))) {}

    ~BreezeSpeechDecoderPieces() {
        graphs.clear();
        ggml_gallocr_free(space);
    }

    BreezeSpeechDecoderPieces(const BreezeSpeechDecoderPieces &) = delete;
    BreezeSpeechDecoderPieces & operator=(const BreezeSpeechDecoderPieces &) = delete;

    // A graph that made the buffer grow moved it: the ones placed in the old buffer go, and are built again when due.
    void placed(const std::unique_ptr<BreezeSpeechDecoderGraph> & graph) {
        const size_t now = ggml_gallocr_get_buffer_size(space, 0);
        if (now != bytes) {
            bytes = now;
            debug::timing_log_scalar("breeze_tts.speech_decoder.kept_mb", static_cast<double>(bytes) / 1048576.0);
            for (auto & [size, other] : graphs) {
                if (&other != &graph) {
                    other.reset();
                }
            }
        }
    }

    ggml_gallocr_t space = nullptr;
    size_t bytes = 0;
    std::map<std::pair<int64_t, bool>, std::unique_ptr<BreezeSpeechDecoderGraph>> graphs;
};

BreezeSpeechDecoderRuntime::BreezeSpeechDecoderRuntime(
    std::shared_ptr<const BreezeTTSAssets> assets,
    core::ExecutionContext & execution_context,
    size_t graph_arena_bytes,
    size_t constant_context_bytes,
    assets::TensorStorageType linear_weight_storage_type,
    assets::TensorStorageType conv_weight_storage_type,
    core::AttentionPreference attention_preference)
    : assets_(std::move(assets)),
      execution_context_(&execution_context),
      graph_arena_bytes_(graph_arena_bytes) {
    if (assets_ == nullptr) {
        throw std::runtime_error("BreezeTTS speech decoder requires assets");
    }
    weights_ = load_weights(
        *assets_,
        execution_context_->backend(),
        execution_context_->backend_type(),
        linear_weight_storage_type,
        conv_weight_storage_type);
    allow_flash_attention_ = core::resolve_flash_attention(
        execution_context_->backend(), weights_->config.head_dim, attention_preference);
    engine::debug::trace_log_scalar("breeze_tts.attention.allow_decoder_flash", allow_flash_attention_);
    constants_ = std::make_unique<core::ConstantTensorCache>(
        execution_context_->backend(),
        std::max(1, execution_context_->config().threads),
        "breeze_tts.speech_decoder.constants",
        constant_context_bytes);
}

BreezeSpeechDecoderRuntime::~BreezeSpeechDecoderRuntime() = default;

void BreezeSpeechDecoderRuntime::forget_line() const {
    graph_.reset();
    for (auto & graph : optimized_graphs_) {
        graph.reset();
    }
    if (memory_ != nullptr) {
        memory_->clear();
    }
}

std::vector<float> BreezeSpeechDecoderRuntime::decode_piece(const int32_t * codes, int64_t chunk_frames) const {
    if (memory_ == nullptr) {
        memory_ = std::make_unique<BreezeSpeechDecoderMemory>(execution_context_->backend());
    }
    const int threads = std::max(1, execution_context_->config().threads);
    const bool kept = chunk_frames <= kLargestKeptPiece && (chunk_frames & (chunk_frames - 1)) == 0;
    if (kept && pieces_ == nullptr) {
        pieces_ = std::make_unique<BreezeSpeechDecoderPieces>(execution_context_->backend());
    }
    auto * graph_slot = kept ? &pieces_->graphs[{chunk_frames, memory_->frames == 0}] : &graph_;
#if defined(ENGINE_HIP_STRIX_HALO_OPTIMIZATIONS)
    const bool optimized_cache_enabled =
        kStrixHaloGraphCacheEnabled && execution_context_->backend_type() == core::BackendType::Hip;
    if (optimized_cache_enabled) {
        for (size_t index = 0; index < kStrixHaloCachedChunkFrames.size(); ++index) {
            if (chunk_frames == kStrixHaloCachedChunkFrames[index]) {
                graph_slot = &optimized_graphs_[index];
                break;
            }
        }
    }
#endif
    auto & graph = *graph_slot;
    const bool graph_rebuilt =
        graph == nullptr || !graph->matches(*weights_, *memory_, chunk_frames, execution_context_->backend(), threads);
    if (graph_rebuilt) {
        graph.reset();
        graph = std::make_unique<BreezeSpeechDecoderGraph>(
            weights_,
            chunk_frames,
            *execution_context_,
            *constants_,
            *memory_,
            graph_arena_bytes_,
            allow_flash_attention_,
            kept ? pieces_->space : nullptr);
        if (kept) {
            pieces_->placed(graph);
        }
    }
    return graph->run(codes, static_cast<size_t>(chunk_frames * weights_->config.num_quantizers));
}

runtime::AudioBuffer BreezeSpeechDecoderRuntime::decode(const BreezeSpeechCodes & codec_codes) const {
    const auto total_start = Clock::now();
    if (codec_codes.frames <= 0 || codec_codes.code_groups != weights_->config.num_quantizers) {
        throw std::runtime_error("Breeze speech decoder received invalid codec shape");
    }
    if (static_cast<int64_t>(codec_codes.codes.size()) != codec_codes.frames * codec_codes.code_groups) {
        throw std::runtime_error("Breeze speech decoder codec payload size mismatch");
    }
    std::vector<float> samples;
    samples.reserve(static_cast<size_t>(codec_codes.frames * weights_->config.samples_per_code));
    forget_line();
    for (int64_t start = 0; start < codec_codes.frames; start += kChunkCodes) {
        const auto piece = decode_piece(
            codec_codes.codes.data() + start * codec_codes.code_groups,
            std::min<int64_t>(kChunkCodes, codec_codes.frames - start));
        samples.insert(samples.end(), piece.begin(), piece.end());
    }
    debug::timing_log_scalar("breeze_tts.speech_decoder.total_ms", engine::debug::elapsed_ms(total_start, Clock::now()));
    return runtime::AudioBuffer{weights_->config.sample_rate, 1, std::move(samples)};
}

runtime::AudioBuffer BreezeSpeechDecoderRuntime::decode_stream_chunk(const BreezeSpeechCodes & codec_codes) const {
    const auto total_start = Clock::now();
    if (codec_codes.frames <= 0 || codec_codes.code_groups != weights_->config.num_quantizers ||
        static_cast<int64_t>(codec_codes.codes.size()) != codec_codes.frames * codec_codes.code_groups) {
        throw std::runtime_error("Breeze speech decoder received invalid streaming codec shape");
    }
    // A graph of just this piece's size: building one takes less time than decoding padding.
    auto samples = decode_piece(codec_codes.codes.data(), codec_codes.frames);
    engine::debug::timing_log_scalar("breeze_tts.speech_decoder.streaming_ms", engine::debug::elapsed_ms(total_start, Clock::now()));
    return runtime::AudioBuffer{weights_->config.sample_rate, 1, std::move(samples)};
}

runtime::AudioBuffer BreezeSpeechDecoderRuntime::decode_and_trim_reference(
    const BreezeSpeechCodes & reference_codes,
    const BreezeSpeechCodes & generated_codes) const {
    if (reference_codes.code_groups != generated_codes.code_groups) {
        throw std::runtime_error("Breeze speech decoder reference/generated code group mismatch");
    }
    if (reference_codes.frames < 0 || generated_codes.frames < 0 || reference_codes.code_groups <= 0) {
        throw std::runtime_error("Breeze speech decoder reference/generated code shape is invalid");
    }
    if (reference_codes.frames > std::numeric_limits<int64_t>::max() - generated_codes.frames) {
        throw std::runtime_error("Breeze speech decoder combined frame count is too large");
    }
    BreezeSpeechCodes combined;
    combined.frames = reference_codes.frames + generated_codes.frames;
    combined.code_groups = reference_codes.code_groups;
    if (combined.frames > std::numeric_limits<int64_t>::max() / combined.code_groups) {
        throw std::runtime_error("Breeze speech decoder combined code count is too large");
    }
    const int64_t combined_code_count = combined.frames * combined.code_groups;
    if (static_cast<uint64_t>(combined_code_count) > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("Breeze speech decoder combined code count exceeds host size limits");
    }
    combined.codes.reserve(static_cast<size_t>(combined_code_count));
    combined.codes.insert(combined.codes.end(), reference_codes.codes.begin(), reference_codes.codes.end());
    combined.codes.insert(combined.codes.end(), generated_codes.codes.begin(), generated_codes.codes.end());
    auto audio = decode(combined);
    if (reference_codes.frames > std::numeric_limits<int64_t>::max() / weights_->config.samples_per_code) {
        throw std::runtime_error("Breeze speech decoder reference sample count is too large");
    }
    const int64_t cut = reference_codes.frames * weights_->config.samples_per_code;
    if (static_cast<uint64_t>(cut) > audio.samples.size()) {
        throw std::runtime_error("Breeze speech decoder reference trim is out of range");
    }
    audio.samples.erase(audio.samples.begin(), audio.samples.begin() + static_cast<std::ptrdiff_t>(cut));
    return audio;
}

void BreezeSpeechDecoderRuntime::release_runtime_graphs() const {
    pieces_.reset();
    graph_.reset();
    for (auto & graph : optimized_graphs_) {
        graph.reset();
    }
    memory_.reset();
}

}  // namespace engine::models::breeze_tts
