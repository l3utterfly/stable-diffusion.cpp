#ifndef __SD_MODEL_DIFFUSION_MOSS_IMAGE_HPP__
#define __SD_MODEL_DIFFUSION_MOSS_IMAGE_HPP__

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdlib>

#include "core/pe_cache.h"

#include "model/common/ggml_block.hpp"
#include "model/common/rope.hpp"
#include "model/diffusion/dit.hpp"
#include "model/diffusion/model.hpp"
#include "model_loader.h"

namespace MOSSImage {
    struct MOSSImageConfig {
        int64_t dim      = 3072;
        int64_t ffn_dim  = 8192;
        int64_t text_dim = 4096;
        int64_t channels = 128;
        int64_t head_dim = 128;
        int64_t depth    = 42;
        int64_t freq_dim = 256;

        static MOSSImageConfig detect_from_weights(const String2TensorStorage& weights, const std::string& prefix) {
            MOSSImageConfig config;
            int64_t depth = 0;
            for (const auto& [name, tensor] : weights) {
                if (!starts_with(name, prefix + ".")) {
                    continue;
                }
                auto key = name.substr(prefix.size() + 1);
                if (key == "video_embedder.weight") {
                    config.channels = tensor.ne[0];
                    config.dim      = tensor.ne[1];
                } else if (key == "text_embedder.proj.weight") {
                    config.text_dim = tensor.ne[0];
                } else if (key == "layers.0.proj.ffn_down.weight") {
                    config.ffn_dim = tensor.ne[0];
                } else if (key == "layers.0.q_norm.weight") {
                    config.head_dim = tensor.ne[0];
                } else if (key == "time_embedding.0.weight") {
                    config.freq_dim = tensor.ne[0];
                }
                if (starts_with(key, "layers.")) {
                    depth = std::max<int64_t>(depth, std::stoi(key.substr(7)) + 1);
                }
            }
            if (depth) {
                config.depth = depth;
                LOG_VERBOSE("moss_image: dim = %" PRId64 ", ffn_dim = %" PRId64 ", depth = %" PRId64 ", head_dim = %" PRId64,
                            config.dim, config.ffn_dim, config.depth, config.head_dim);
            }
            return config;
        }
    };

    inline ggml_tensor* attention(GGMLRunnerContext* ctx, RMSNorm& q_norm, RMSNorm& k_norm,
                                  ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, ggml_tensor* pe) {
        static const bool composed_rope = std::getenv("NM_MOSS_COMPOSED_ROPE") != nullptr;
        if (!composed_rope && sd_backend_is(ctx->backend, "HTP")) {
            auto q_rope = q_norm.try_forward_rope(ctx, q, pe, false);
            auto k_rope = q_rope ? k_norm.try_forward_rope(ctx, k, pe, false, htp_f16_keys(ctx)) : nullptr;
            if (q_rope && k_rope) {
                return ggml_ext_attention_ext(ctx, q_rope, k_rope, v, q->ne[1], nullptr, true, ctx->flash_attn_enabled, 1.f);
            }
        }
        q = q_norm.forward(ctx, q);
        k = k_norm.forward(ctx, k);
        return Rope::attention(ctx, q, k, v, pe, nullptr, 1.f, false);
    }

    struct TextBlock : public GGMLBlock {
        MOSSImageConfig config;

        TextBlock(const MOSSImageConfig& config)
            : config(config) {
            blocks["norm1"]    = std::make_shared<RMSNorm>(config.dim, 1e-6f);
            blocks["norm2"]    = std::make_shared<RMSNorm>(config.dim, 1e-6f);
            blocks["q_norm"]   = std::make_shared<RMSNorm>(config.head_dim, 1e-6f);
            blocks["k_norm"]   = std::make_shared<RMSNorm>(config.head_dim, 1e-6f);
            blocks["qkv"]      = std::make_shared<Linear>(config.dim, config.dim * 3, true);
            blocks["proj"]     = std::make_shared<Linear>(config.dim, config.dim, true);
            blocks["ffn_up"]   = std::make_shared<Linear>(config.dim, config.ffn_dim, true);
            blocks["ffn_gate"] = std::make_shared<Linear>(config.dim, config.ffn_dim, true);
            blocks["ffn_down"] = std::make_shared<Linear>(config.ffn_dim, config.dim, true);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* pe) {
            auto c      = ctx->ggml_ctx;
            auto linear = [&](const char* name, ggml_tensor* h) { return std::dynamic_pointer_cast<Linear>(blocks[name])->forward(ctx, h); };
            auto norm   = [&](const char* name, ggml_tensor* h) { return std::dynamic_pointer_cast<RMSNorm>(blocks[name])->forward(ctx, h); };
            auto y      = norm("norm1", x);
            auto qkv    = linear("qkv", y);
            auto split  = [&](int i) {
                // q/k feed rms_norm and v a permuted copy, which read these strided views in place.
                return ggml_view_4d(c, qkv, config.head_dim, config.dim / config.head_dim, x->ne[1], x->ne[2], config.head_dim * qkv->nb[0], qkv->nb[1], qkv->nb[2], i * config.dim * qkv->nb[0]);
            };
            auto q = split(0);
            auto k = split(1);
            auto v = split(2);
            y = attention(ctx, *std::static_pointer_cast<RMSNorm>(blocks["q_norm"]),
                          *std::static_pointer_cast<RMSNorm>(blocks["k_norm"]), q, k, v, pe);
            y      = linear("proj", y);
            x      = ggml_add(c, x, y);
            y      = norm("norm2", x);
            y      = ggml_ext_situ(ctx, linear("ffn_up", y), linear("ffn_gate", y));
            y      = linear("ffn_down", y);
            return ggml_add(c, x, y);
        }
    };

    struct Block : public GGMLBlock {
        MOSSImageConfig config;

        Block(const MOSSImageConfig& config)
            : config(config) {
            blocks["norm1"]            = std::make_shared<RMSNorm>(config.dim, 1e-6f);
            blocks["norm2"]            = std::make_shared<RMSNorm>(config.dim, 1e-6f);
            blocks["q_norm"]           = std::make_shared<RMSNorm>(config.head_dim, 1e-6f);
            blocks["k_norm"]           = std::make_shared<RMSNorm>(config.head_dim, 1e-6f);
            blocks["proj.qkv"]         = std::make_shared<Linear>(config.dim, config.dim * 3, false);
            blocks["proj.o"]           = std::make_shared<Linear>(config.dim, config.dim, false);
            blocks["proj.ffn_up_gate"] = std::make_shared<Linear>(config.dim, config.ffn_dim * 2, false);
            blocks["proj.ffn_down"]    = std::make_shared<Linear>(config.ffn_dim, config.dim, false);
        }

        // Nightmare Mobile dit/119,121,122,176. Layla joins the Q/K/V weights
        // at load time, so use complete output-tile ranges of the same matrix.
        ggml_tensor* attend(GGMLRunnerContext* ctx, ggml_tensor* y, ggml_tensor* pe, bool import_fused) {
            auto c = ctx->ggml_ctx;
            auto proj = std::static_pointer_cast<Linear>(blocks["proj.qkv"]);
            auto qn = std::static_pointer_cast<RMSNorm>(blocks["q_norm"]);
            auto kn = std::static_pointer_cast<RMSNorm>(blocks["k_norm"]);
            const auto d = config.dim;
            const auto hd = config.head_dim;
            const bool htp = import_fused && sd_backend_is(ctx->backend, "HTP");
            static const char* fused = std::getenv("NM_MOSS_QKV_FUSED");
            if (htp && ctx->flash_attn_enabled && !ctx->sage_attn_enabled && ctx->attn_scale <= 0.f && pe && !std::getenv("NM_MOSS_COMPOSED_ROPE") &&
                (!fused || std::atoi(fused) != 0)) {
                auto heads = [&](int i, ggml_tensor* norm, ggml_type type) {
                    return proj->forward_heads_rows(ctx, y, i * d, d, hd, norm, norm ? pe : nullptr,
                                                    qn->epsilon(), type, 1.f, true, true);
                };
                auto q = heads(0, qn->rope_weight(ctx), GGML_TYPE_F32);
                auto k = q ? heads(1, kn->rope_weight(ctx), GGML_TYPE_F16) : nullptr;
                auto v = k ? heads(2, nullptr, GGML_TYPE_F16) : nullptr;
                if (v) {
                    if (auto out = attend_heads(ctx, q, k, v, hd, d)) return out;
                }
            }
            ggml_tensor* apart[3] = {};
            bool separate = htp && proj->has_joined_lora(ctx);
            for (int i = 0; i < 3 && separate; ++i) {
                apart[i] = proj->forward_plain_rows(ctx, y, i * d, d, true);
                separate = apart[i] != nullptr;
            }
            auto qkv = separate ? nullptr : proj->forward(ctx, y);
            auto split = [&](int i) {
                if (separate) return ggml_reshape_4d(c, apart[i], hd, d / hd, y->ne[1], y->ne[2]);
                return ggml_view_4d(c, qkv, hd, d / hd, y->ne[1], y->ne[2],
                                    hd * qkv->nb[0], qkv->nb[1], qkv->nb[2], i * d * qkv->nb[0]);
            };
            auto q = split(0);
            auto k = split(1);
            auto v = split(2);
            return attention(ctx, *qn, *kn, q, k, v, pe);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* pe, const std::array<ggml_tensor*, 6>& mod) {
            auto c      = ctx->ggml_ctx;
            auto linear = [&](const char* name, ggml_tensor* h) { return std::dynamic_pointer_cast<Linear>(blocks[name])->forward(ctx, h); };
            auto norm   = [&](const char* name, ggml_tensor* h) { return std::dynamic_pointer_cast<RMSNorm>(blocks[name])->forward(ctx, h); };
            auto gated = [&](ggml_tensor* base, ggml_tensor* branch, ggml_tensor* gate) {
                if (sd_backend_is(ctx->backend, "HTP") && base->type == GGML_TYPE_F32 &&
                    branch->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(base, branch) && gate->ne[0] == base->ne[0] && gate->ne[1] == 1 &&
                    ggml_can_repeat(gate, base)) {
                    auto out = ggml_gated_residual(c, base, branch, gate, base->ne[1], nullptr);
                    if (ggml_backend_supports_op(ctx->backend, out)) return out;
                }
                return ggml_add(c, base, ggml_mul(c, branch, gate));
            };
            static const char* imports = std::getenv("NM_MOSS_IMPORT_FUSED");
            static const char* ffn = std::getenv("NM_MOSS_FFN_FUSED");
            const bool import_fused = !imports || std::atoi(imports) != 0;
            auto y = ggml_ext_modulate(ctx, norm("norm1", x), mod[0], mod[1]);
            y = attend(ctx, y, pe, import_fused);
            x = gated(x, linear("proj.o", y), mod[2]);
            y = ggml_ext_modulate(ctx, norm("norm2", x), mod[3], mod[4]);
            auto up_gate = std::static_pointer_cast<Linear>(blocks["proj.ffn_up_gate"]);
            auto hidden = (!ffn || std::atoi(ffn)) && (import_fused || !up_gate->weight_scale())
                              ? up_gate->forward_situ(ctx, y) : nullptr;
            y = hidden ? hidden : ggml_ext_situ(ctx, up_gate->forward(ctx, y));
            return gated(x, linear("proj.ffn_down", y), mod[5]);
        }
    };

    struct Model : public GGMLBlock {
        MOSSImageConfig config;

        Model(const MOSSImageConfig& config)
            : config(config) {
            blocks["video_embedder"]     = std::make_shared<Linear>(config.channels, config.dim, true);
            blocks["text_embedder.proj"] = std::make_shared<Linear>(config.text_dim, config.dim, true);
            for (int i = 0; i < 2; ++i) {
                blocks["text_embedder.blocks." + std::to_string(i)] = std::make_shared<TextBlock>(config);
            }
            blocks["time_embedding.0"]        = std::make_shared<Linear>(config.freq_dim, config.dim, true);
            blocks["time_embedding.2"]        = std::make_shared<Linear>(config.dim, config.dim, true);
            blocks["shared_block_modulation"] = std::make_shared<Linear>(config.dim, 6 * config.dim, true);
            blocks["video_head_modulation"]   = std::make_shared<Linear>(config.dim, 2 * config.dim, true);
            for (int64_t i = 0; i < config.depth; ++i) {
                blocks["layers." + std::to_string(i)] = std::make_shared<Block>(config);
            }
            blocks["final_norm_video"]   = std::make_shared<RMSNorm>(config.dim, 1e-6f);
            blocks["final_linear_video"] = std::make_shared<Linear>(config.dim, config.channels, false);
        }

        ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* image, ggml_tensor* time, ggml_tensor* text, ggml_tensor* pe, const std::vector<int>& skip) {
            auto c            = ctx->ggml_ctx;
            auto linear       = [&](const char* name, ggml_tensor* h) { return std::dynamic_pointer_cast<Linear>(blocks[name])->forward(ctx, h); };
            int64_t image_len = image->ne[0] * image->ne[1];
            auto x            = linear("video_embedder", DiT::patchify(c, image, 1, 1));
            text              = linear("text_embedder.proj", text);
            auto text_pe      = ggml_ext_slice(c, pe, 3, image_len, image_len + text->ne[1]);
            for (int i = 0; i < 2; ++i) {
                text = std::dynamic_pointer_cast<TextBlock>(blocks["text_embedder.blocks." + std::to_string(i)])->forward(ctx, text, text_pe);
            }
            time      = linear("time_embedding.2", ggml_silu(c, linear("time_embedding.0", time)));
            auto mod  = linear("shared_block_modulation", time);
            auto head = linear("video_head_modulation", time);
            std::array<ggml_tensor*, 6> parts;
            for (int i = 0; i < 6; ++i) {
                parts[i] = ggml_ext_slice(c, mod, 0, i * config.dim, (i + 1) * config.dim);
                if (ctx->graph != nullptr) {
                    ggml_build_forward_expand(ctx->graph, parts[i]);
                }
            }
            x = ggml_concat(c, x, text, 1);
            for (int64_t i = 0; i < config.depth; ++i) {
                if (std::find(skip.begin(), skip.end(), i) == skip.end()) {
                    x = std::dynamic_pointer_cast<Block>(blocks["layers." + std::to_string(i)])->forward(ctx, x, pe, parts);
                    sd::ggml_graph_cut::mark_graph_cut(x, "moss_image.layers." + std::to_string(i), "x");
                }
            }
            x          = ggml_ext_slice(c, x, 1, 0, image_len);
            x          = std::dynamic_pointer_cast<RMSNorm>(blocks["final_norm_video"])->forward(ctx, x);
            auto shift = ggml_ext_slice(c, head, 0, 0, config.dim);
            auto scale = ggml_ext_slice(c, head, 0, config.dim, 2 * config.dim);
            x          = ggml_ext_modulate(ctx, x, shift, scale);
            x          = linear("final_linear_video", x);
            return DiT::unpatchify(c, x, image->ne[1], image->ne[0], 1, 1);
        }
    };

    struct MOSSImageRunner : public DiffusionModelRunner {
        sd::PECache pe_cache_;
        MOSSImageConfig config;
        Model model;
        std::vector<float> time_data;

        MOSSImageRunner(ggml_backend_t backend, const String2TensorStorage& weights, const std::string& prefix, std::shared_ptr<RunnerWeightManager> weight_manager = nullptr)
            : DiffusionModelRunner(backend, prefix, weight_manager), config(MOSSImageConfig::detect_from_weights(weights, prefix)), model(config) {
            model.init(params_ctx, weights, prefix);
        }

        std::string get_desc() override { return "MOSS-Image"; }
        void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, const std::string& prefix) override {
            model.get_param_tensors(tensors, prefix);
        }

        sd::Tensor<float> compute(int n_threads, const DiffusionParams& inputs) override {
            if (!inputs.x || !inputs.context || !inputs.timesteps || inputs.context->empty()) {
                LOG_ERROR("MOSS-Image requires latents, timesteps and text features");
                return {};
            }
            std::vector<int> skip;
            if (auto extra = std::get_if<SkipLayerDiffusionExtra>(&inputs.extra)) {
                if (extra->skip_layers) {
                    skip = *extra->skip_layers;
                }
            }
            auto graph = [&]() {
                auto gf   = new_graph_custom(65536);
                auto x    = make_input(*inputs.x);
                auto text = make_input(*inputs.context);
                GGML_ASSERT(x->ne[3] == 1 && x->ne[2] == config.channels && text->ne[0] == config.text_dim);
                int64_t h = x->ne[1], w = x->ne[0], nt = text->ne[1];
                sd::PECacheKey pe_key("moss_image.pe");
                pe_key.add(h).add(w).add(nt).add(config.head_dim).add(circular_x_enabled).add(circular_y_enabled);
                auto pe = make_input(pe_cache_.get_or_create(pe_key, [&]() {
                    Rope::Embedding embedding;
                    embedding.positions.append_image(static_cast<int>(h), static_cast<int>(w));
                    embedding.positions.images.back().height_axis = 2;
                    embedding.positions.images.back().width_axis  = 3;
                    embedding.positions.append_tokens(nt);
                    for (int64_t token = 0; token < h * w + nt; ++token) {
                        float pos[4] = {0.f, float(token - h * w), 0.f, 0.f};
                        if (token < h * w) {
                            pos[1] = float(nt);
                            pos[2] = float(token / w) - float(h - 1) / 2.f;
                            pos[3] = float(token % w) - float(w - 1) / 2.f;
                        }
                        embedding.ids.push_back({pos[0], pos[1], pos[2], pos[3]});
                    }
                    embedding.values = Rope::embed_nd(embedding.ids, 1, 10000.f, std::vector<int>(4, static_cast<int>(config.head_dim / 4)), embedding.layout, &embedding.frequencies);
                    auto values      = finish_rope_pe(std::move(embedding));
                    return sd::Tensor<float>({2, 2, config.head_dim / 2, h * w + nt}, std::move(values));
                }));
                time_data.resize(config.freq_dim);
                for (int64_t i = 0; i < config.freq_dim / 2; ++i) {
                    double angle                       = inputs.timesteps->values()[0] * std::pow(10000.0, -double(i) / double(config.freq_dim / 2));
                    time_data[i]                       = float(std::cos(angle));
                    time_data[i + config.freq_dim / 2] = float(std::sin(angle));
                }
                auto time = ggml_new_tensor_3d(compute_ctx, GGML_TYPE_F32, config.freq_dim, 1, 1);
                set_backend_tensor_data(time, time_data.data());
                auto ctx = get_context(gf);
                ggml_build_forward_expand(gf, model.forward(&ctx, x, time, text, pe, skip));
                return gf;
            };
            return restore_trailing_singleton_dims(GGMLRunner::compute(graph, n_threads, false), inputs.x->dim());
        }
    };
}  // namespace MOSSImage

#endif  // __SD_MODEL_DIFFUSION_MOSS_IMAGE_HPP__
