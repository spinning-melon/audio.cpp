#include "engine/models/breeze_tts/text_encoder.h"

#include "engine/framework/core/backend.h"
#include "engine/framework/core/backend_weight_store.h"
#include "engine/framework/debug/profiler.h"
#include "engine/framework/modules/linear_module.h"
#include "engine/framework/modules/primitive_modules.h"
#include "engine/framework/modules/text_encoders/t5_gemma_encoder.h"
#include "engine/framework/modules/weight_binding.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace engine::models::breeze_tts {
namespace {

namespace binding = engine::modules::binding;
namespace core = engine::core;
namespace modules = engine::modules;
using Clock = std::chrono::steady_clock;

constexpr size_t kKeptGraphs = 8;
constexpr int64_t kPlaces = 32;  // a graph is as wide as the longest text, rounded up to this

struct GgmlContextDeleter {
    void operator()(ggml_context * ctx) const noexcept {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
};

modules::T5GemmaEncoderConfig text_config(const BreezeTTSConfig & config) {
    modules::T5GemmaEncoderConfig out;
    out.hidden_size = config.text_hidden_size;
    out.layers = config.text_layers;
    out.attention_heads = config.text_heads;
    out.kv_heads = config.text_kv_heads;
    out.head_dim = config.text_head_dim;
    out.attention_size = config.text_heads * config.text_head_dim;
    out.intermediate_size = config.text_intermediate_size;
    out.vocab_size = config.text_vocab_size;
    out.rope_theta = config.text_rope_theta;
    out.rope_freq_scale = 1.0F / config.text_rope_linear_factor;
    out.rms_norm_eps = config.text_rms_norm_eps;
    out.query_pre_attn_scalar = config.text_query_pre_attn_scalar;
    out.attn_logit_softcap = 0.0F;
    out.scale_embeddings = true;
    out.use_qk_norm = true;
    out.rms_norm_style = modules::T5GemmaRMSNormStyle::Direct;
    out.layer_rope_theta = config.text_layer_rope_theta;
    out.layer_rope_freq_scale = config.text_layer_rope_freq_scale;
    return out;
}

// The file holds each norm's scale less 1 (Gemma's way).
core::TensorValue norm_scale(core::BackendWeightStore & store, const assets::TensorSource & source, const std::string & name, int64_t size) {
    auto values = source.require_f32(name, {size});
    for (auto & value : values) {
        value += 1.0F;
    }
    return store.make_f32(core::TensorShape::from_dims({size}), std::move(values));
}

modules::T5GemmaEncoderLayerWeights load_text_layer(
    core::BackendWeightStore & store,
    const assets::TensorSource & source,
    const BreezeTTSConfig & config,
    assets::TensorStorageType storage_type,
    int64_t layer) {
    const std::string prefix = "text_encoder.layers." + std::to_string(layer);
    const auto norm = [&](const char * name, int64_t size) {
        return norm_scale(store, source, prefix + name, size);
    };
    modules::T5GemmaEncoderLayerWeights out;
    out.pre_self_attn_norm = norm(".pre_self_attn_layernorm.weight", config.text_hidden_size);
    out.post_self_attn_norm = norm(".post_self_attn_layernorm.weight", config.text_hidden_size);
    out.pre_ff_norm = norm(".pre_feedforward_layernorm.weight", config.text_hidden_size);
    out.post_ff_norm = norm(".post_feedforward_layernorm.weight", config.text_hidden_size);
    out.q_proj = binding::linear_from_source(
        store, source, prefix + ".self_attn.q_proj", storage_type, config.text_heads * config.text_head_dim, config.text_hidden_size, false);
    out.k_proj = binding::linear_from_source(
        store, source, prefix + ".self_attn.k_proj", storage_type, config.text_kv_heads * config.text_head_dim, config.text_hidden_size, false);
    out.v_proj = binding::linear_from_source(
        store, source, prefix + ".self_attn.v_proj", storage_type, config.text_kv_heads * config.text_head_dim, config.text_hidden_size, false);
    out.o_proj = binding::linear_from_source(
        store, source, prefix + ".self_attn.o_proj", storage_type, config.text_hidden_size, config.text_heads * config.text_head_dim, false);
    out.q_norm.weight = norm(".self_attn.q_norm.weight", config.text_head_dim);
    out.k_norm.weight = norm(".self_attn.k_norm.weight", config.text_head_dim);
    out.gate_proj = binding::linear_from_source(
        store, source, prefix + ".mlp.gate_proj", storage_type, config.text_intermediate_size, config.text_hidden_size, false);
    out.up_proj = binding::linear_from_source(
        store, source, prefix + ".mlp.up_proj", storage_type, config.text_intermediate_size, config.text_hidden_size, false);
    out.down_proj = binding::linear_from_source(
        store, source, prefix + ".mlp.down_proj", storage_type, config.text_hidden_size, config.text_intermediate_size, false);
    return out;
}

struct BreezeT5Gemma2TextWeights {
    std::shared_ptr<core::BackendWeightStore> store;
    modules::T5GemmaEncoderWeights encoder;
    modules::LinearWeights projector;
};

std::shared_ptr<const BreezeT5Gemma2TextWeights> load_text_weights(
    const BreezeTTSAssets & assets,
    core::ExecutionContext & execution,
    size_t weight_context_bytes,
    assets::TensorStorageType storage_type) {
    auto out = std::make_shared<BreezeT5Gemma2TextWeights>();
    out->store = std::make_shared<core::BackendWeightStore>(
        execution.backend(),
        execution.backend_type(),
        "breeze_tts.text_encoder.weights",
        weight_context_bytes);
    const auto & source = *assets.weights;
    const auto & config = assets.config;
    out->encoder.layers.reserve(static_cast<size_t>(config.text_layers));
    for (int64_t layer = 0; layer < config.text_layers; ++layer) {
        out->encoder.layers.push_back(load_text_layer(*out->store, source, config, storage_type, layer));
    }
    out->encoder.norm = norm_scale(*out->store, source, "text_encoder.norm.weight", config.text_hidden_size);
    out->projector = binding::linear_from_source(
        *out->store,
        source,
        "text_encoder_proj",
        storage_type,
        config.hidden_size,
        config.text_hidden_size,
        false);
    out->store->upload();
    return out;
}

}  // namespace

struct BreezeT5Gemma2TextEncoderRuntime::Impl {
    struct Graph {
        Graph(
            core::ExecutionContext & execution,
            size_t graph_arena_bytes,
            const BreezeTTSConfig & config,
            std::shared_ptr<const BreezeT5Gemma2TextWeights> weights,
            int64_t texts,
            int64_t tokens)
            : execution(execution),
              config(config),
              weights(std::move(weights)),
              texts(texts),
              tokens(tokens) {
            ctx.reset(ggml_init({graph_arena_bytes, nullptr, true}));
            if (ctx == nullptr) {
                throw std::runtime_error("failed to initialize BreezeTTS text encoder graph context");
            }
            core::ModuleBuildContext build{ctx.get(), "breeze_tts.text_encoder", execution.backend_type()};
            embedded_value = core::make_tensor(build, GGML_TYPE_F32, core::TensorShape::from_dims({texts, tokens, config.text_hidden_size}));
            positions_value = core::make_tensor(build, GGML_TYPE_I32, core::TensorShape::from_dims({tokens}));
            attention_value = core::make_tensor(build, GGML_TYPE_F32, core::TensorShape::from_dims({texts, config.text_heads, tokens, tokens}));
            embedded = embedded_value.tensor;
            positions = positions_value.tensor;
            attention = attention_value.tensor;
            auto encoded = modules::T5GemmaEncoderModule(text_config(config)).build_embedded(
                build,
                embedded_value,
                positions_value,
                attention_value,
                this->weights->encoder);
            auto projected = modules::LinearModule({config.text_hidden_size, config.hidden_size, false, GGML_PREC_DEFAULT}).build(
                build,
                encoded,
                this->weights->projector);
            output = core::ensure_backend_addressable_layout(build, projected).tensor;
            ggml_set_input(embedded);
            ggml_set_input(positions);
            ggml_set_input(attention);
            ggml_set_output(output);
            graph = ggml_new_graph_custom(ctx.get(), 65536, false);
            ggml_build_forward_expand(graph, output);
            if (core::is_host_backend(execution.backend())) {
                params_buffer = ggml_backend_alloc_ctx_tensors(ctx.get(), execution.backend());
            }
            galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(execution.backend()));
            if (galloc == nullptr || !ggml_gallocr_reserve(galloc, graph) || !ggml_gallocr_alloc_graph(galloc, graph)) {
                throw std::runtime_error("failed to allocate BreezeTTS text encoder graph");
            }
            ggml_graph_set_fixed(graph);
        }

        ~Graph() {
            engine::core::release_backend_graph_resources(execution.backend(), graph, true);
            if (galloc != nullptr) {
                ggml_gallocr_free(galloc);
            }
            if (params_buffer != nullptr) {
                ggml_backend_buffer_free(params_buffer);
            }
        }

        // Each text stands at the front of its row; no text attends to the places after its end.
        void launch(const std::vector<std::vector<float>> & rows) {
            const auto width = config.text_hidden_size;
            std::vector<float> input(static_cast<size_t>(texts * tokens * width), 0.0F);
            std::vector<float> mask(static_cast<size_t>(texts * config.text_heads * tokens * tokens), 0.0F);
            for (int64_t text = 0; text < texts; ++text) {
                const auto & from = rows[static_cast<size_t>(text)];
                std::copy(from.begin(), from.end(), input.begin() + text * tokens * width);
                const auto length = static_cast<int64_t>(from.size()) / width;
                for (int64_t row = text * config.text_heads * tokens; row < (text + 1) * config.text_heads * tokens; ++row) {
                    std::fill(mask.begin() + row * tokens + length, mask.begin() + (row + 1) * tokens, -std::numeric_limits<float>::infinity());
                }
            }
            std::vector<int32_t> pos(static_cast<size_t>(tokens));
            std::iota(pos.begin(), pos.end(), 0);
            core::write_tensor_f32(embedded_value, input);
            core::write_tensor_i32(positions_value, pos);
            core::write_tensor_f32(attention_value, mask);
            core::set_backend_threads(execution.backend(), execution.config().threads);
            if (ggml_backend_graph_compute_async(execution.backend(), graph) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("BreezeTTS text encoder graph compute failed");
            }
        }

        core::ExecutionContext & execution;
        BreezeTTSConfig config;
        std::shared_ptr<const BreezeT5Gemma2TextWeights> weights;
        int64_t texts = 0;
        int64_t tokens = 0;
        std::unique_ptr<ggml_context, GgmlContextDeleter> ctx;
        core::TensorValue embedded_value;
        core::TensorValue positions_value;
        core::TensorValue attention_value;
        ggml_tensor * embedded = nullptr;
        ggml_tensor * positions = nullptr;
        ggml_tensor * attention = nullptr;
        ggml_tensor * output = nullptr;
        ggml_cgraph * graph = nullptr;
        ggml_gallocr_t galloc = nullptr;
        ggml_backend_buffer_t params_buffer = nullptr;
    };

    Impl(
        std::shared_ptr<const BreezeTTSAssets> assets,
        core::ExecutionContext & execution,
        size_t graph_arena_bytes,
        size_t weight_context_bytes,
        assets::TensorStorageType storage_type)
        : assets(std::move(assets)),
          execution(execution),
          graph_arena_bytes(graph_arena_bytes),
          weights(load_text_weights(*this->assets, execution, weight_context_bytes, storage_type)) {}

    // In the order of their tokens: a text's place in a batch may show in the last bits of its rows.
    std::vector<BreezeTextRows> launch(const std::vector<std::vector<int32_t>> & texts) {
        size_t longest = 0;
        for (const auto & text : texts) {
            if (text.empty()) {
                throw std::runtime_error("BreezeTTS text encoder requires non-empty input");
            }
            longest = std::max(longest, text.size());
        }
        std::vector<size_t> order(texts.size());
        std::iota(order.begin(), order.end(), size_t{0});
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return texts[a] < texts[b]; });
        // 262,144 rows, of which a line needs some tens: read from the file, never put on the GPU.
        std::vector<std::vector<float>> rows;
        for (const size_t text : order) {
            rows.push_back(assets->weights->require_rows_f32("text_encoder.embed_tokens.weight", texts[text]));
        }
        const auto tokens = (static_cast<int64_t>(longest) + kPlaces - 1) / kPlaces * kPlaces;
        auto & graph = graph_for(static_cast<int64_t>(texts.size()), tokens);
        graph.launch(rows);
        std::vector<BreezeTextRows> out(texts.size());
        for (size_t row = 0; row < order.size(); ++row) {
            out[order[row]] = {graph.output, static_cast<int64_t>(row) * tokens, static_cast<int64_t>(texts[order[row]].size())};
        }
        return out;
    }

    void prepare(const std::vector<std::vector<int32_t>> & texts) {
        const auto start = Clock::now();
        std::map<std::vector<int32_t>, BreezeProjectedText> now;
        for (const auto & text : texts) {
            now[text];
        }
        // A batch's shape shows in the last bits of its results: a text known from another batch is encoded anew,
        // so that a line sounds the same whatever was said before it.
        if (std::equal(now.begin(), now.end(), read.begin(), read.end(), [](const auto & a, const auto & b) { return a.first == b.first; })) {
            return;
        }
        std::vector<std::vector<int32_t>> apart;
        for (const auto & text : now) {
            apart.push_back(text.first);
        }
        const auto encoded = launch(apart);
        ggml_backend_synchronize(execution.backend());
        const auto width = static_cast<size_t>(assets->config.hidden_size);
        for (size_t text = 0; text < apart.size(); ++text) {
            const auto & from = encoded[text];
            auto & to = now[apart[text]];
            to.tokens = from.tokens;
            to.values.resize(static_cast<size_t>(from.tokens) * width);
            ggml_backend_tensor_get(
                from.rows, to.values.data(), static_cast<size_t>(from.first) * width * sizeof(float), to.values.size() * sizeof(float));
        }
        read = std::move(now);
        engine::debug::timing_log_scalar("breeze_tts.text_encoder.total_ms", engine::debug::elapsed_ms(start));
    }

    // The one used last stands in front.
    Graph & graph_for(int64_t texts, int64_t tokens) {
        const auto known = std::find_if(graphs.begin(), graphs.end(), [&](const auto & graph) {
            return graph->texts == texts && graph->tokens == tokens;
        });
        if (known != graphs.end()) {
            std::rotate(graphs.begin(), known, known + 1);
            return *graphs.front();
        }
        if (graphs.size() == kKeptGraphs) {
            graphs.pop_back();
        }
        const auto start = Clock::now();
        graphs.insert(graphs.begin(), std::make_unique<Graph>(execution, graph_arena_bytes, assets->config, weights, texts, tokens));
        engine::debug::timing_log_scalar("breeze_tts.text_encoder.graph_ms", engine::debug::elapsed_ms(start));
        return *graphs.front();
    }

    void ready(int64_t texts, int64_t tokens) {
        auto & graph = graph_for(texts, (tokens + kPlaces - 1) / kPlaces * kPlaces);
        const std::vector<std::vector<float>> nothing(static_cast<size_t>(texts),
            std::vector<float>(static_cast<size_t>(tokens * assets->config.text_hidden_size), 0.0F));
        for (int run = 0; run < 2; ++run) {  // ggml records a graph when it runs the second time
            graph.launch(nothing);
        }
        ggml_backend_synchronize(execution.backend());
    }

    BreezeProjectedText encode(const std::vector<int32_t> & input_ids) {
        if (read.find(input_ids) == read.end()) {
            prepare({input_ids});
        }
        return read.at(input_ids);
    }

    void release_runtime_graphs() {
        graphs.clear();
    }

    std::shared_ptr<const BreezeTTSAssets> assets;
    core::ExecutionContext & execution;
    size_t graph_arena_bytes = 0;
    std::shared_ptr<const BreezeT5Gemma2TextWeights> weights;
    std::vector<std::unique_ptr<Graph>> graphs;
    std::map<std::vector<int32_t>, BreezeProjectedText> read;  // the texts prepared last
};

BreezeT5Gemma2TextEncoderRuntime::BreezeT5Gemma2TextEncoderRuntime(
    std::shared_ptr<const BreezeTTSAssets> assets,
    engine::core::ExecutionContext & execution,
    size_t graph_arena_bytes,
    size_t weight_context_bytes,
    engine::assets::TensorStorageType storage_type)
    : impl_(std::make_unique<Impl>(std::move(assets), execution, graph_arena_bytes, weight_context_bytes, storage_type)) {}

BreezeT5Gemma2TextEncoderRuntime::~BreezeT5Gemma2TextEncoderRuntime() = default;

std::vector<BreezeTextRows> BreezeT5Gemma2TextEncoderRuntime::launch(const std::vector<std::vector<int32_t>> & texts) {
    return impl_->launch(texts);
}

void BreezeT5Gemma2TextEncoderRuntime::prepare(const std::vector<std::vector<int32_t>> & texts) {
    impl_->prepare(texts);
}

void BreezeT5Gemma2TextEncoderRuntime::ready(int64_t texts, int64_t tokens) {
    impl_->ready(texts, tokens);
}

BreezeProjectedText BreezeT5Gemma2TextEncoderRuntime::encode(const std::vector<int32_t> & input_ids) {
    return impl_->encode(input_ids);
}

void BreezeT5Gemma2TextEncoderRuntime::release_runtime_graphs() {
    impl_->release_runtime_graphs();
}

}  // namespace engine::models::breeze_tts
