#pragma once

#include "engine/framework/core/execution_context.h"
#include "engine/framework/modules/transformers/causal_decoder.h"
#include "engine/framework/runtime/kv_cache.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace engine::modules {

enum class CausalDecoderOutputMode {
    Logits,
    Hidden,
};

struct CausalDecoderRuntimeConfig {
    std::string trace_name = "qwen_causal_decode";
    CausalDecoderConfig decoder;
    size_t prefill_graph_arena_bytes = 0;
    size_t decode_graph_arena_bytes = 0;
    CausalDecoderOutputMode output_mode = CausalDecoderOutputMode::Logits;
    bool return_hidden = false;
    std::optional<ggml_type> readback_round_type;
    std::vector<int32_t> logits_readback_token_ids;
    int64_t sliding_window = 0;
    bool evict_cuda_graph_cache_on_release = false;
    // Zero keeps full-capacity attention; positive values cache bounded decode graphs.
    int64_t batched_attention_alignment = 0;
    bool reuse_batched_decode_scratch = false;
    // Flash attention over a cache is told how many rows are filled and reads no others, and a cache's length is a multiple
    // of 256, for which CUDA reads a row once for all query heads that share it. A result then doesn't depend on the length.
    bool read_filled_rows_only = false;
    // How many sizes of a prompt's block keep their graph.
    size_t kept_block_graphs = 1;
};

struct CausalDecoderRuntimeWeights {
    core::TensorValue token_embedding;
    DecoderStackWeights stack;
    NormWeights final_norm;
    std::optional<LinearWeights> lm_head;
};

struct CausalDecoderPrefillResult {
    std::vector<float> logits;
    std::vector<float> hidden;
    runtime::TransformerKVState state;
};

struct CausalDecoderPrefillIntoDecodeResult {
    std::vector<float> logits;
    std::vector<float> hidden;
    int64_t current_end = 0;
    int64_t valid_steps = 0;
};

struct CausalDecoderBatchedPrefillResult {
    std::vector<float> logits;
    std::vector<float> hidden;
    runtime::TransformerBatchedKVState state;
};

struct CausalDecoderStepResult {
    std::vector<float> logits;
    std::vector<float> hidden;
};

// The cache rows of a prompt's beginning, kept on the backend beside the decode caches.
struct CausalDecoderBeginning {
    CausalDecoderBeginning() = default;
    CausalDecoderBeginning(const CausalDecoderBeginning &) = delete;
    CausalDecoderBeginning & operator=(const CausalDecoderBeginning &) = delete;
    ~CausalDecoderBeginning();

    uint64_t id = 0;
    int64_t steps = 0;
    std::vector<core::TensorValue> keys;
    std::vector<core::TensorValue> values;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
};

// What a lane says after a beginning: rows in memory, or rows of a tensor on the backend, which may still be computed. That one
// holds a block's places from `first` on: `steps` rounded up to 32, finite numbers after the prompt's end.
struct CausalDecoderRows {
    const float * values = nullptr;
    ggml_tensor * on_backend = nullptr;
    int64_t first = 0;
    int64_t steps = 0;
};

class CausalDecoderRuntime {
public:
    CausalDecoderRuntime(
        core::ExecutionContext & execution,
        CausalDecoderRuntimeConfig config,
        CausalDecoderRuntimeWeights weights);
    ~CausalDecoderRuntime();

    CausalDecoderRuntime(const CausalDecoderRuntime &) = delete;
    CausalDecoderRuntime & operator=(const CausalDecoderRuntime &) = delete;

    CausalDecoderPrefillResult prefill_tokens(const std::vector<int32_t> & token_ids);
    CausalDecoderPrefillResult prefill_embeddings(const std::vector<float> & embeddings, int64_t steps);
    CausalDecoderPrefillIntoDecodeResult prefill_tokens_into_decode_cache(
        const std::vector<int32_t> & token_ids,
        int64_t required_cache_steps);
    CausalDecoderPrefillIntoDecodeResult prefill_embeddings_into_decode_cache(
        const std::vector<float> & embeddings,
        int64_t steps,
        int64_t required_cache_steps);

    // Prefill bounded blocks directly into the token-decode cache on the backend.
    // No host KV export/import; subsequent decode_token calls continue this state.
    // keep_prefix_steps: the caller guarantees the first rows of `embeddings`
    // equal those of the previous prefill on this runtime; their cached K/V
    // rows are retained and only the remainder is computed. Falls back to a
    // full prefill when the cache no longer holds that prefix.
    CausalDecoderStepResult prefill_embeddings_into_cache(
        const std::vector<float> & embeddings, int64_t steps, int64_t cache_steps, int64_t chunk_steps,
        int64_t keep_prefix_steps = 0);
    // How many of keep_prefix_steps the next prefill_embeddings_into_cache call
    // with these arguments would actually retain (0 when the cache would be
    // cleared or rebuilt), so the caller can skip preparing kept rows.
    int64_t retainable_prefix_steps(
        int64_t steps, int64_t cache_steps, int64_t chunk_steps, int64_t keep_prefix_steps) const;

    CausalDecoderBatchedPrefillResult prefill_tokens_batched(
        const std::vector<int32_t> & token_ids,
        int64_t batch_size,
        int64_t steps);
    CausalDecoderBatchedPrefillResult prefill_embeddings_batched(
        const std::vector<float> & embeddings,
        int64_t batch_size,
        int64_t steps);

    // Unequal-length prefixes write directly into their persistent cache lanes.
    std::vector<CausalDecoderStepResult> prefill_tokens_into_batched_decode_cache(
        const std::vector<std::vector<int32_t>> & prefixes,
        int64_t required_cache_steps);
    // Same for embedding inputs: each prefix holds steps x hidden_size floats. Follow
    // with decode_embeddings_batched().
    std::vector<CausalDecoderStepResult> prefill_embeddings_into_batched_decode_cache(
        const std::vector<std::vector<float>> & prefixes,
        int64_t required_cache_steps);

    // For prompts that begin alike: their beginning is computed once, and what follows it in each prompt
    // goes through the model together, in one graph whose shape depends on neither length (rounded up to
    // 32 steps). One prompt is followed by decode_embedding(), several by decode_embeddings_batched().
    std::shared_ptr<const CausalDecoderBeginning> prefill_beginning(const std::vector<float> & embeddings);
    // Builds, runs and records what prefill_rows_after needs for prompts of up to each of `steps` places and a cache
    // of `cache_steps`, so that the first prompt finds it.
    void ready(int64_t lanes, const std::vector<int64_t> & steps, int64_t cache_steps);
    std::vector<CausalDecoderStepResult> prefill_rows_after(
        const CausalDecoderBeginning & beginning,
        const std::vector<CausalDecoderRows> & prompts,
        int64_t required_cache_steps);

    void start_decode_tokens(const runtime::TransformerKVState & state, int64_t required_cache_steps);
    void start_decode_embeddings(const runtime::TransformerKVState & state, int64_t required_cache_steps);
    CausalDecoderStepResult decode_token(int32_t token);
    void decode_token_into(int32_t token, CausalDecoderStepResult & out);
    CausalDecoderStepResult decode_embedding(const std::vector<float> & embedding);

    void start_decode_tokens_batched(
        const runtime::TransformerBatchedKVState & state,
        int64_t required_cache_steps);
    void start_decode_embeddings_batched(
        const runtime::TransformerBatchedKVState & state,
        int64_t required_cache_steps);
    CausalDecoderStepResult decode_tokens_batched(const std::vector<int32_t> & tokens);
    CausalDecoderStepResult decode_embeddings_batched(
        const std::vector<float> & embeddings,
        int64_t batch_size);
    // Rows that come and go: each is prefilled on its own while the others keep their
    // place, and a step moves on only the rows marked 1 in `moving`.
    void open_rows(int64_t rows, int64_t cache_steps);
    CausalDecoderStepResult prefill_embeddings_into_row(int64_t row, const std::vector<float> & prefix);
    CausalDecoderStepResult decode_embeddings_rows(const std::vector<float> & embeddings, const std::vector<int64_t> & moving);

    // Snapshot of the batched decode KV cache (host vectors), suitable for
    // replication and re-import via start_decode_*_batched with a different
    // batch size — the runtime rebuilds its decode graphs for the new batch.
    runtime::TransformerBatchedKVState export_batched_decode_state() const;

    int64_t decode_cache_steps() const noexcept;
    int64_t decode_current_end() const noexcept;
    int64_t decode_valid_steps() const noexcept;
    void release_prefill_graph();
    void release_runtime_graphs();

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::modules
