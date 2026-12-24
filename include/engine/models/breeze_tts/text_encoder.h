#pragma once

#include "engine/framework/core/execution_context.h"
#include "engine/framework/assets/tensor_source.h"
#include "engine/models/breeze_tts/assets.h"
#include "engine/models/breeze_tts/tokenizer_text.h"

#include <memory>
#include <vector>

namespace engine::models::breeze_tts {

// Where a text's rows stand on the backend; valid until the next text is encoded.
struct BreezeTextRows {
    ggml_tensor * rows = nullptr;
    int64_t first = 0;
    int64_t tokens = 0;
};

struct BreezeProjectedText {
    int64_t tokens = 0;
    std::vector<float> values;
};

class BreezeT5Gemma2TextEncoderRuntime {
public:
    BreezeT5Gemma2TextEncoderRuntime(
        std::shared_ptr<const BreezeTTSAssets> assets,
        engine::core::ExecutionContext & execution,
        size_t graph_arena_bytes,
        size_t weight_context_bytes,
        engine::assets::TensorStorageType storage_type);
    ~BreezeT5Gemma2TextEncoderRuntime();

    // Starts to encode a line's texts, all in one batch, and doesn't wait for it.
    std::vector<BreezeTextRows> launch(const std::vector<std::vector<int32_t>> & texts);
    // Encodes the texts of a line that are not known from the line before, all in one batch.
    void prepare(const std::vector<std::vector<int32_t>> & texts);
    // Builds, runs and records the graph for `texts` texts of up to `tokens` tokens.
    void ready(int64_t texts, int64_t tokens);
    BreezeProjectedText encode(const std::vector<int32_t> & input_ids);
    void release_runtime_graphs();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::models::breeze_tts
