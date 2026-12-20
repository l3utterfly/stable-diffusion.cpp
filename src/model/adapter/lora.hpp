#ifndef __SD_MODEL_ADAPTER_LORA_HPP__
#define __SD_MODEL_ADAPTER_LORA_HPP__

#include <cmath>
#include <cstdlib>
#include <mutex>
#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_runner.h"
#include "core/ggml_tensor_utils.h"
#include "core/util.h"
#include "model.h"
#include "model/adapter/lora_ops.h"
#include "model_loader.h"
#include "model_manager.h"
#include "name_conversion.h"

#define LORA_GRAPH_BASE_SIZE 10240

struct LoraModel : public GGMLRunner {
    std::string lora_id;
    float multiplier     = 1.0f;
    float metadata_alpha = -1.f;
    std::unordered_map<std::string, ggml_tensor*> lora_tensors;
    std::map<ggml_tensor*, ggml_tensor*> original_tensor_to_final_tensor;
    std::set<std::string> applied_lora_tensors;
    std::set<std::string> swapped_lora_up_tensors;
    std::set<std::string> skipped_incompatible_lora_tensors;
    std::set<std::string> warned_incompatible_model_tensors;
    std::string file_path;
    ggml_backend_t params_backend              = nullptr;
    bool load_failed                           = false;
    bool applied                               = false;
    bool tensor_preprocessed                   = false;
    ModelLoader::FileId source_file            = 0;
    SDVersion source_version                   = VERSION_COUNT;
    ModelManager::ResidencyMode residency_mode = ModelManager::ResidencyMode::ParamBackend;
    bool params_follow_compute                 = false;
    std::vector<ggml_tensor*> registered_params;
    std::map<ggml_tensor*, float> scalar_values;

    typedef std::function<bool(const std::string&)> filter_t;

    LoraModel(const std::string& id, ggml_backend_t backend, ggml_backend_t params, std::shared_ptr<ModelManager> manager, ModelLoader::FileId file, SDVersion version, ModelManager::ResidencyMode mode = ModelManager::ResidencyMode::ParamBackend, bool follow_compute = false)
        : GGMLRunner(backend, manager), lora_id(id), params_backend(params), source_file(file), source_version(version), residency_mode(mode), params_follow_compute(follow_compute) {
        load_failed = source_file == 0 || manager == nullptr || manager->loader().file_revision(source_file) == 0;
        if (!load_failed) {
            file_path = manager->loader().file_path(source_file);
        }
    }

    ~LoraModel() override {
        runner_end();
        if (auto manager = std::dynamic_pointer_cast<ModelManager>(residency_manager.lock())) {
            GGML_ASSERT(manager->unregister_param_tensors(registered_params));
        }
    }

    std::string get_desc() override {
        return "lora";
    }

    bool init_params(int n_threads, filter_t filter = nullptr) {
        auto model_manager = std::dynamic_pointer_cast<ModelManager>(residency_manager.lock());
        if (model_manager == nullptr)
            return false;
        if (load_failed || !registered_params.empty())
            return false;
        model_manager->set_n_threads(n_threads);
        metadata_alpha      = -1.f;
        const auto metadata = model_manager->loader().file_metadata(source_file);
        const auto alpha    = metadata.find("alpha");
        // Converters that write "baked_scale" have already folded alpha / rank into lora_up.
        if (alpha != metadata.end() && metadata.find("baked_scale") == metadata.end()) {
            try {
                size_t parsed  = 0;
                metadata_alpha = std::stof(alpha->second, &parsed);
                if (parsed != alpha->second.size() || !std::isfinite(metadata_alpha) || metadata_alpha < 0.f) {
                    throw std::invalid_argument("invalid alpha");
                }
            } catch (const std::exception&) {
                LOG_ERROR("invalid LoRA alpha metadata '%s' in '%s'", alpha->second.c_str(), file_path.c_str());
                return false;
            }
            LOG_VERBOSE("LoRA '%s' uses metadata alpha %.6g when tensor alpha/scale is absent", file_path.c_str(), metadata_alpha);
        }
        if (sd_version_is_minimax_h3(source_version)) {
            for (const auto& entry : model_manager->loader().file_tensors(source_file)) {
                const auto name = convert_tensor_name(entry.first, VERSION_COUNT);
                if (ends_with(name, ".ff.net.0.proj.weight.lora_up")) {
                    // Diffusers SwiGLU stores [value, gate]; MiniMax-H3 uses [gate, value].
                    swapped_lora_up_tensors.insert(convert_tensor_name(entry.first, source_version));
                }
            }
        }
        const auto sources = model_manager->loader().file_tensors(source_file, source_version);
        std::map<std::string, ggml_tensor*> tensors;
        std::map<std::string, ggml_tensor*> scalars;
        std::set<std::string> scalar_names;
        // nightmare (dit/132, from 117c): on the NPU an f32 LoRA's matrices are held as f16, which is what its HMX tiles are
        // anyway: half the memory and half the reads (MOSS-Image's speed LoRA is 1.2 GB of f32). NM_LORA_F16=0 keeps f32.
        const char* f16_env = getenv("NM_LORA_F16");
        const bool as_f16   = (f16_env == nullptr || atoi(f16_env) != 0) && runtime_backend != nullptr &&
                              std::string(ggml_backend_name(runtime_backend)).rfind("HTP", 0) == 0;
        // nightmare (dit/174): with GGML_HEXAGON_HMX_I8ONLY=1 (8s Gen 3 / 4: fp16 HMX is wrong) an f16 matrix runs on HVX, and the
        // INT8 HMX takes no f16: MOSS-Image's rank 128 speed LoRA was 70 % of a 512x512 step. Held as Q8_0 the plain pairs run on
        // the INT8 HMX like the model's own weights (64 in, 32 out: its tile limits). NM_LORA_Q8=0 keeps f16.
        const char* i8_env  = getenv("GGML_HEXAGON_HMX_I8ONLY");
        const char* q8_env  = getenv("NM_LORA_Q8");
        auto reg = as_f16 ? ggml_backend_dev_backend_reg(ggml_backend_get_device(runtime_backend)) : nullptr;
        auto i8_only = reg ? reinterpret_cast<bool (*)(ggml_backend_t)>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_is_i8only")) : nullptr;
        const bool as_q8 = as_f16 && (i8_only ? i8_only(runtime_backend) : i8_env && atoi(i8_env)) &&
                           (!q8_env || atoi(q8_env) != 0);
        size_t n_q8         = 0;
        for (const auto& [name, source] : sources) {
            if (filter && !filter(name))
                continue;
            const bool scalar  = source.nelements() == 1 && (ends_with(name, ".alpha") || ends_with(name, ".scale"));
            const ggml_type type = scalar ? GGML_TYPE_F32 : as_f16 && source.type == GGML_TYPE_F32 && source.n_dims == 2 ? GGML_TYPE_F16 : source.type;
            const bool q8 = as_q8 && !scalar && source.n_dims == 2 && source.ne[0] % 64 == 0 && source.ne[1] % 32 == 0 &&
                            (source.type == GGML_TYPE_F32 || source.type == GGML_TYPE_F16 || source.type == GGML_TYPE_BF16) &&
                            (contains(name, ".lora_down") || contains(name, ".lora_up"));
            n_q8 += q8 ? 1 : 0;
            auto* tensor         = ggml_new_tensor(params_ctx, q8 ? GGML_TYPE_Q8_0 : type, source.n_dims, source.ne);
            lora_tensors[name] = tensor;
            if (scalar) {
                tensor->data  = &scalar_values[tensor];
                scalars[name] = tensor;
                scalar_names.insert(name);
            } else {
                tensors[name] = tensor;
            }
        }
        if (as_q8) {
            LOG_INFO("LoRA for the INT8 HMX: %zu of %zu tensors held as Q8_0", n_q8, sources.size());
        }
        // These values are consumed while constructing the graph, before weight preparation.
        if (!scalars.empty()) {
            auto callback = [&](const TensorStorage& source, ggml_tensor** dst) {
                auto found = scalars.find(source.name);
                *dst       = found == scalars.end() ? nullptr : found->second;
                return true;
            };
            if (!model_manager->loader().load_file_tensors(source_file, source_version, callback, scalar_names))
                return false;
        }
        if (!model_manager->register_param_tensors(ModelComponent::LoRA, tensors, residency_mode,
                                                   runtime_backend, params_backend, nullptr, false, params_follow_compute,
                                                   nullptr, source_file, source_version))
            return false;
        for (const auto& entry : tensors)
            registered_params.push_back(entry.second);
        return model_manager->validate_registered_tensors();
    }

    float scalar_value(ggml_tensor* tensor) const {
        auto found = scalar_values.find(tensor);
        return found != scalar_values.end() ? found->second : ggml_ext_backend_tensor_get_f32(tensor);
    }

    void release_loaded_tensors() {
        runner_end();
        if (auto manager = std::dynamic_pointer_cast<ModelManager>(residency_manager.lock())) {
            GGML_ASSERT(manager->unregister_param_tensors(registered_params));
        }
        registered_params.clear();
        free_params_ctx();
        alloc_params_ctx();
        lora_tensors.clear();
        scalar_values.clear();
        original_tensor_to_final_tensor.clear();
        applied_lora_tensors.clear();
        swapped_lora_up_tensors.clear();
        metadata_alpha = -1.f;
        skipped_incompatible_lora_tensors.clear();
        warned_incompatible_model_tensors.clear();
        applied             = false;
        tensor_preprocessed = false;
    }

    static std::set<std::string> tensor_names(const std::map<std::string, ggml_tensor*>& model_tensors) {
        std::set<std::string> names;
        for (const auto& item : model_tensors) {
            names.insert(item.first);
        }
        return names;
    }

    void preprocess_lora_tensors(const std::set<std::string>& model_tensor_names) {
        if (tensor_preprocessed) {
            return;
        }
        tensor_preprocessed = true;
        // I really hate these hardcoded processes.
        if (model_tensor_names.find("cond_stage_model.1.transformer.text_model.encoder.layers.0.self_attn.in_proj.weight") != model_tensor_names.end()) {
            std::unordered_map<std::string, ggml_tensor*> new_lora_tensors;
            for (auto& [old_name, tensor] : lora_tensors) {
                std::string new_name = old_name;

                if (contains(new_name, "cond_stage_model.1.transformer.text_model.encoder.layers")) {
                    std::vector<std::pair<std::string, std::string>> qkv_name_map = {
                        {"self_attn.q_proj.weight", "self_attn.in_proj.weight"},
                        {"self_attn.q_proj.bias", "self_attn.in_proj.bias"},
                        {"self_attn.k_proj.weight", "self_attn.in_proj.weight.1"},
                        {"self_attn.k_proj.bias", "self_attn.in_proj.bias.1"},
                        {"self_attn.v_proj.weight", "self_attn.in_proj.weight.2"},
                        {"self_attn.v_proj.bias", "self_attn.in_proj.bias.2"},
                    };
                    for (auto kv : qkv_name_map) {
                        size_t pos = new_name.find(kv.first);
                        if (pos != std::string::npos) {
                            new_name.replace(pos, kv.first.size(), kv.second);
                        }
                    }
                }

                new_lora_tensors[new_name] = tensor;
            }

            lora_tensors = std::move(new_lora_tensors);
        }

        std::unordered_map<std::string, ggml_tensor*> new_lora_tensors;
        for (const auto& [old_name, tensor] : lora_tensors) {
            std::string new_name = old_name;
            if (starts_with(old_name, "lora.model.diffusion_model.transformer_blocks.")) {
                // Qwen Image 2.1 stores the gate before the projection in fused MLP weights.
                for (const auto& suffix : {std::string(".img_mlp.gate_layer.weight."), std::string(".img_mlp.proj.weight.")}) {
                    size_t pos = old_name.find(suffix);
                    if (pos == std::string::npos) {
                        continue;
                    }
                    std::string fused_name = old_name.substr(5, pos - 5) + ".img_mlp.gate_up.weight";
                    if (model_tensor_names.find(fused_name) != model_tensor_names.end()) {
                        new_name = "lora." + fused_name + (suffix == ".img_mlp.proj.weight." ? ".1." : ".") + old_name.substr(pos + suffix.size());
                    }
                    break;
                }
            }
            if (source_version == VERSION_MOSS_IMAGE &&
                starts_with(old_name, "lora.model.diffusion_model.layers.")) {
                // Underscore-format adapters lose MOSS's compound FFN names during conversion.
                for (const auto& mapping : {std::make_pair(".proj.ffn.down.weight.", ".proj.ffn_down.weight"),
                                            std::make_pair(".proj.ffn.up.gate.weight.", ".proj.ffn_up_gate.weight")}) {
                    size_t pos = old_name.find(mapping.first);
                    if (pos != std::string::npos) {
                        std::string target = old_name.substr(5, pos - 5) + mapping.second;
                        if (model_tensor_names.find(target) != model_tensor_names.end()) {
                            new_name = "lora." + target + "." + old_name.substr(pos + strlen(mapping.first));
                        }
                        break;
                    }
                }
                // MOSS checkpoints may fuse Q/K/V; numbered adapters concatenate in that order.
                const char* projections[] = {".proj.q.weight.", ".proj.k.weight.", ".proj.v.weight."};
                for (int i = 0; i < 3; ++i) {
                    size_t pos = old_name.find(projections[i]);
                    if (pos == std::string::npos) {
                        continue;
                    }
                    std::string separate = old_name.substr(5, pos - 5) + std::string(projections[i]).substr(0, strlen(projections[i]) - 1);
                    std::string fused = old_name.substr(5, pos - 5) + ".proj.qkv.weight";
                    if (model_tensor_names.find(separate) == model_tensor_names.end() &&
                        model_tensor_names.find(fused) != model_tensor_names.end()) {
                        new_name = "lora." + fused + (i == 0 ? "." : "." + std::to_string(i) + ".") +
                                   old_name.substr(pos + strlen(projections[i]));
                    }
                    break;
                }
            }
            new_lora_tensors[new_name] = tensor;
        }
        lora_tensors = std::move(new_lora_tensors);
    }

    ggml_tensor* get_lora_weight_diff(const std::string& model_tensor_name, ggml_context* ctx, ggml_backend_t backend) {
        ggml_tensor* updown = nullptr;
        int index           = 0;
        while (true) {
            std::string key;
            if (index == 0) {
                key = model_tensor_name;
            } else {
                key = model_tensor_name + "." + std::to_string(index);
            }

            std::string lora_down_name = "lora." + key + ".lora_down";
            std::string lora_up_name   = "lora." + key + ".lora_up";
            std::string lora_mid_name  = "lora." + key + ".lora_mid";
            std::string scale_name     = "lora." + key + ".scale";
            std::string alpha_name     = "lora." + key + ".alpha";

            ggml_tensor* lora_up   = nullptr;
            ggml_tensor* lora_mid  = nullptr;
            ggml_tensor* lora_down = nullptr;

            auto iter = lora_tensors.find(lora_up_name);
            if (iter != lora_tensors.end()) {
                lora_up = ggml_ext_cast_f32(ctx, backend, iter->second);
                if (swapped_lora_up_tensors.count(lora_up_name)) {
                    auto halves = ggml_ext_chunk(ctx, lora_up, 2, 1);
                    lora_up     = ggml_concat(ctx, halves[1], halves[0], 1);
                }
            }

            iter = lora_tensors.find(lora_mid_name);
            if (iter != lora_tensors.end()) {
                lora_mid = ggml_ext_cast_f32(ctx, backend, iter->second);
            }

            iter = lora_tensors.find(lora_down_name);
            if (iter != lora_tensors.end()) {
                lora_down = ggml_ext_cast_f32(ctx, backend, iter->second);
            }

            if (lora_up == nullptr || lora_down == nullptr) {
                break;
            }

            applied_lora_tensors.insert(lora_up_name);
            applied_lora_tensors.insert(lora_down_name);

            if (lora_mid) {
                applied_lora_tensors.insert(lora_mid_name);
            }

            float scale_value = 1.0f;

            int64_t rank = lora_down->ne[ggml_n_dims(lora_down) - 1];
            scale_value  = metadata_alpha >= 0.f ? metadata_alpha / rank : 1.f;
            iter         = lora_tensors.find(scale_name);
            if (iter != lora_tensors.end()) {
                scale_value = scalar_value(iter->second);
                applied_lora_tensors.insert(scale_name);
            } else {
                iter = lora_tensors.find(alpha_name);
                if (iter != lora_tensors.end()) {
                    float alpha = scalar_value(iter->second);
                    scale_value = alpha / rank;
                    // LOG_VERBOSE("rank %s %ld %.2f %.2f", alpha_name.c_str(), rank, alpha, scale_value);
                    applied_lora_tensors.insert(alpha_name);
                }
            }
            scale_value *= multiplier;

            auto curr_updown = ggml_ext_merge_lora(ctx, lora_down, lora_up, lora_mid);
            curr_updown      = ggml_ext_scale(ctx, curr_updown, scale_value, true);

            if (updown == nullptr) {
                updown = curr_updown;
            } else {
                updown = ggml_concat(ctx, updown, curr_updown, ggml_n_dims(updown) - 1);
            }

            index++;
        }
        return updown;
    }

    ggml_tensor* get_raw_weight_diff(const std::string& model_tensor_name, ggml_context* ctx, ggml_backend_t backend) {
        ggml_tensor* updown = nullptr;
        int index           = 0;
        while (true) {
            std::string key;
            if (index == 0) {
                key = model_tensor_name;
            } else {
                key = model_tensor_name + "." + std::to_string(index);
            }

            std::string diff_name = "lora." + key + ".diff";

            ggml_tensor* curr_updown = nullptr;

            auto iter = lora_tensors.find(diff_name);
            if (iter != lora_tensors.end()) {
                curr_updown = ggml_ext_cast_f32(ctx, backend, iter->second);
            } else {
                break;
            }

            applied_lora_tensors.insert(diff_name);

            float scale_value = 1.0f;
            scale_value *= multiplier;

            curr_updown = ggml_ext_scale(ctx, curr_updown, scale_value, true);

            if (updown == nullptr) {
                updown = curr_updown;
            } else {
                updown = ggml_concat(ctx, updown, curr_updown, ggml_n_dims(updown) - 1);
            }

            index++;
        }
        return updown;
    }

    ggml_tensor* get_loha_weight_diff(const std::string& model_tensor_name, ggml_context* ctx, ggml_backend_t backend) {
        ggml_tensor* updown = nullptr;
        int index           = 0;
        while (true) {
            std::string key;
            if (index == 0) {
                key = model_tensor_name;
            } else {
                key = model_tensor_name + "." + std::to_string(index);
            }
            std::string hada_1_down_name = "lora." + key + ".hada_w1_b";
            std::string hada_1_mid_name  = "lora." + key + ".hada_t1";
            std::string hada_1_up_name   = "lora." + key + ".hada_w1_a";
            std::string hada_2_down_name = "lora." + key + ".hada_w2_b";
            std::string hada_2_mid_name  = "lora." + key + ".hada_t2";
            std::string hada_2_up_name   = "lora." + key + ".hada_w2_a";
            std::string alpha_name       = "lora." + key + ".alpha";

            ggml_tensor* hada_1_mid  = nullptr;  // tau for tucker decomposition
            ggml_tensor* hada_1_up   = nullptr;
            ggml_tensor* hada_1_down = nullptr;

            ggml_tensor* hada_2_mid  = nullptr;  // tau for tucker decomposition
            ggml_tensor* hada_2_up   = nullptr;
            ggml_tensor* hada_2_down = nullptr;

            auto iter = lora_tensors.find(hada_1_down_name);
            if (iter != lora_tensors.end()) {
                hada_1_down = ggml_ext_cast_f32(ctx, backend, iter->second);
            }

            iter = lora_tensors.find(hada_1_up_name);
            if (iter != lora_tensors.end()) {
                hada_1_up = ggml_ext_cast_f32(ctx, backend, iter->second);
            }

            iter = lora_tensors.find(hada_1_mid_name);
            if (iter != lora_tensors.end()) {
                hada_1_mid = ggml_ext_cast_f32(ctx, backend, iter->second);
                if (hada_1_up != nullptr) {
                    hada_1_up = ggml_cont(ctx, ggml_transpose(ctx, hada_1_up));
                }
            }

            iter = lora_tensors.find(hada_2_down_name);
            if (iter != lora_tensors.end()) {
                hada_2_down = ggml_ext_cast_f32(ctx, backend, iter->second);
            }

            iter = lora_tensors.find(hada_2_up_name);
            if (iter != lora_tensors.end()) {
                hada_2_up = ggml_ext_cast_f32(ctx, backend, iter->second);
            }

            iter = lora_tensors.find(hada_2_mid_name);
            if (iter != lora_tensors.end()) {
                hada_2_mid = ggml_ext_cast_f32(ctx, backend, iter->second);
                if (hada_2_up != nullptr) {
                    hada_2_up = ggml_cont(ctx, ggml_transpose(ctx, hada_2_up));
                }
            }

            if (hada_1_up == nullptr || hada_1_down == nullptr || hada_2_up == nullptr || hada_2_down == nullptr) {
                break;
            }

            applied_lora_tensors.insert(hada_1_down_name);
            applied_lora_tensors.insert(hada_1_up_name);
            applied_lora_tensors.insert(hada_2_down_name);
            applied_lora_tensors.insert(hada_2_up_name);
            applied_lora_tensors.insert(alpha_name);

            if (hada_1_mid) {
                applied_lora_tensors.insert(hada_1_mid_name);
            }

            if (hada_2_mid) {
                applied_lora_tensors.insert(hada_2_mid_name);
            }

            float scale_value = 1.0f;

            // calc_scale
            // TODO: .dora_scale?
            int64_t rank = hada_1_down->ne[ggml_n_dims(hada_1_down) - 1];
            iter         = lora_tensors.find(alpha_name);
            if (iter != lora_tensors.end()) {
                float alpha = scalar_value(iter->second);
                scale_value = alpha / rank;
                applied_lora_tensors.insert(alpha_name);
            }
            scale_value *= multiplier;

            ggml_tensor* updown_1 = ggml_ext_merge_lora(ctx, hada_1_down, hada_1_up, hada_1_mid);
            ggml_tensor* updown_2 = ggml_ext_merge_lora(ctx, hada_2_down, hada_2_up, hada_2_mid);
            auto curr_updown      = ggml_mul_inplace(ctx, updown_1, updown_2);
            curr_updown           = ggml_ext_scale(ctx, curr_updown, scale_value, true);
            if (updown == nullptr) {
                updown = curr_updown;
            } else {
                updown = ggml_concat(ctx, updown, curr_updown, ggml_n_dims(updown) - 1);
            }
            index++;
        }
        return updown;
    }

    ggml_tensor* get_lokr_weight_diff(const std::string& model_tensor_name, ggml_context* ctx, ggml_backend_t backend) {
        ggml_tensor* updown = nullptr;
        int index           = 0;
        while (true) {
            std::string key;
            if (index == 0) {
                key = model_tensor_name;
            } else {
                key = model_tensor_name + "." + std::to_string(index);
            }
            std::string lokr_w1_name   = "lora." + key + ".lokr_w1";
            std::string lokr_w1_a_name = "lora." + key + ".lokr_w1_a";
            std::string lokr_w1_b_name = "lora." + key + ".lokr_w1_b";
            std::string lokr_w2_name   = "lora." + key + ".lokr_w2";
            std::string lokr_w2_a_name = "lora." + key + ".lokr_w2_a";
            std::string lokr_w2_b_name = "lora." + key + ".lokr_w2_b";
            std::string alpha_name     = "lora." + key + ".alpha";

            ggml_tensor* lokr_w1   = nullptr;
            ggml_tensor* lokr_w1_a = nullptr;
            ggml_tensor* lokr_w1_b = nullptr;
            ggml_tensor* lokr_w2   = nullptr;
            ggml_tensor* lokr_w2_a = nullptr;
            ggml_tensor* lokr_w2_b = nullptr;

            auto iter = lora_tensors.find(lokr_w1_name);
            if (iter != lora_tensors.end()) {
                lokr_w1 = ggml_ext_cast_f32(ctx, backend, iter->second);
            }

            iter = lora_tensors.find(lokr_w2_name);
            if (iter != lora_tensors.end()) {
                lokr_w2 = ggml_ext_cast_f32(ctx, backend, iter->second);
            }

            int64_t rank = 1;
            if (lokr_w1 == nullptr) {
                iter = lora_tensors.find(lokr_w1_a_name);
                if (iter != lora_tensors.end()) {
                    lokr_w1_a = ggml_ext_cast_f32(ctx, backend, iter->second);
                }

                iter = lora_tensors.find(lokr_w1_b_name);
                if (iter != lora_tensors.end()) {
                    lokr_w1_b = ggml_ext_cast_f32(ctx, backend, iter->second);
                }

                if (lokr_w1_a == nullptr || lokr_w1_b == nullptr) {
                    break;
                }

                rank = lokr_w1_b->ne[ggml_n_dims(lokr_w1_b) - 1];

                lokr_w1 = ggml_ext_merge_lora(ctx, lokr_w1_b, lokr_w1_a);
            }

            if (lokr_w2 == nullptr) {
                iter = lora_tensors.find(lokr_w2_a_name);
                if (iter != lora_tensors.end()) {
                    lokr_w2_a = ggml_ext_cast_f32(ctx, backend, iter->second);
                }

                iter = lora_tensors.find(lokr_w2_b_name);
                if (iter != lora_tensors.end()) {
                    lokr_w2_b = ggml_ext_cast_f32(ctx, backend, iter->second);
                }

                if (lokr_w2_a == nullptr || lokr_w2_b == nullptr) {
                    break;
                }

                rank = lokr_w2_b->ne[ggml_n_dims(lokr_w2_b) - 1];

                lokr_w2 = ggml_ext_merge_lora(ctx, lokr_w2_b, lokr_w2_a);
            }

            if (!lokr_w1_a) {
                applied_lora_tensors.insert(lokr_w1_name);
            } else {
                applied_lora_tensors.insert(lokr_w1_a_name);
                applied_lora_tensors.insert(lokr_w1_b_name);
            }

            if (!lokr_w2_a) {
                applied_lora_tensors.insert(lokr_w2_name);
            } else {
                applied_lora_tensors.insert(lokr_w2_a_name);
                applied_lora_tensors.insert(lokr_w2_b_name);
            }

            float scale_value = 1.0f;
            iter              = lora_tensors.find(alpha_name);
            if (iter != lora_tensors.end()) {
                float alpha = scalar_value(iter->second);
                scale_value = alpha / rank;
                applied_lora_tensors.insert(alpha_name);
            }

            if (rank == 1) {
                scale_value = 1.0f;
            }

            scale_value *= multiplier;

            auto curr_updown = ggml_ext_kronecker(ctx, lokr_w1, lokr_w2);
            curr_updown      = ggml_ext_scale(ctx, curr_updown, scale_value, true);

            if (updown == nullptr) {
                updown = curr_updown;
            } else {
                updown = ggml_concat(ctx, updown, curr_updown, ggml_n_dims(updown) - 1);
            }
            index++;
        }
        return updown;
    }

    ggml_tensor* get_weight_diff(const std::string& model_tensor_name, ggml_backend_t backend, ggml_context* ctx, ggml_tensor* model_tensor, bool with_lora_and_lokr = true) {
        // lora
        ggml_tensor* diff = nullptr;
        if (with_lora_and_lokr) {
            diff = get_lora_weight_diff(model_tensor_name, ctx, backend);
        }
        // diff
        if (diff == nullptr) {
            diff = get_raw_weight_diff(model_tensor_name, ctx, backend);
        }
        // loha
        if (diff == nullptr) {
            diff = get_loha_weight_diff(model_tensor_name, ctx, backend);
        }
        // lokr
        if (diff == nullptr && with_lora_and_lokr) {
            diff = get_lokr_weight_diff(model_tensor_name, ctx, backend);
        }
        if (diff != nullptr) {
            if (ggml_nelements(diff) < ggml_nelements(model_tensor)) {
                if (ggml_n_dims(diff) == 2 && ggml_n_dims(model_tensor) == 2 && diff->ne[0] == model_tensor->ne[0]) {
                    LOG_WARN("pad for %s", model_tensor_name.c_str());
                    auto pad_tensor = ggml_ext_zeros(ctx, diff->ne[0], model_tensor->ne[1] - diff->ne[1], 1, 1);
                    diff            = ggml_concat(ctx, diff, pad_tensor, 1);
                }
            }

            if (ggml_nelements(diff) != ggml_nelements(model_tensor)) {
                const std::string lora_tensor_prefix = "lora." + model_tensor_name + ".";
                for (const auto& tensor_name : applied_lora_tensors) {
                    if (starts_with(tensor_name, lora_tensor_prefix)) {
                        skipped_incompatible_lora_tensors.insert(tensor_name);
                    }
                }
                if (warned_incompatible_model_tensors.insert(model_tensor_name).second) {
                    LOG_WARN("skip incompatible LoRA tensor |%s|: model shape = [%lld, %lld, %lld, %lld], LoRA shape = [%lld, %lld, %lld, %lld]",
                             model_tensor_name.c_str(),
                             static_cast<long long>(model_tensor->ne[0]),
                             static_cast<long long>(model_tensor->ne[1]),
                             static_cast<long long>(model_tensor->ne[2]),
                             static_cast<long long>(model_tensor->ne[3]),
                             static_cast<long long>(diff->ne[0]),
                             static_cast<long long>(diff->ne[1]),
                             static_cast<long long>(diff->ne[2]),
                             static_cast<long long>(diff->ne[3]));
                }
                return nullptr;
            }
            diff = ggml_reshape(ctx, diff, model_tensor);
        }
        return diff;
    }

    ggml_tensor* get_out_diff(ggml_context* ctx,
                              ggml_backend_t backend,
                              ggml_tensor* x,
                              ggml_tensor* model_weight,
                              WeightAdapter::ForwardParams forward_params,
                              const std::string& model_tensor_name) {
        ggml_tensor* out_diff = nullptr;
        int index             = 0;

        std::vector<std::string> used_tensors;
        bool is_conv2d = forward_params.op_type == WeightAdapter::ForwardParams::op_type_t::OP_CONV2D;

        while (true) {
            std::string key;
            if (index == 0) {
                key = model_tensor_name;
            } else {
                key = model_tensor_name + "." + std::to_string(index);
            }

            std::string lokr_w1_name   = "lora." + key + ".lokr_w1";
            std::string lokr_w1_a_name = "lora." + key + ".lokr_w1_a";
            // if either of these is found, then we have a lokr lora
            auto iter   = lora_tensors.find(lokr_w1_name);
            auto iter_a = lora_tensors.find(lokr_w1_a_name);
            if (iter != lora_tensors.end() || iter_a != lora_tensors.end()) {
                std::string lokr_w1_b_name = "lora." + key + ".lokr_w1_b";
                std::string lokr_w2_name   = "lora." + key + ".lokr_w2";
                std::string lokr_w2_a_name = "lora." + key + ".lokr_w2_a";
                std::string lokr_w2_b_name = "lora." + key + ".lokr_w2_b";
                std::string alpha_name     = "lora." + key + ".alpha";

                ggml_tensor* lokr_w1   = nullptr;
                ggml_tensor* lokr_w1_a = nullptr;
                ggml_tensor* lokr_w1_b = nullptr;
                ggml_tensor* lokr_w2   = nullptr;
                ggml_tensor* lokr_w2_a = nullptr;
                ggml_tensor* lokr_w2_b = nullptr;

                if (iter != lora_tensors.end()) {
                    lokr_w1 = iter->second;
                }
                iter = iter_a;
                if (iter != lora_tensors.end()) {
                    lokr_w1_a = iter->second;
                }
                iter = lora_tensors.find(lokr_w1_b_name);
                if (iter != lora_tensors.end()) {
                    lokr_w1_b = iter->second;
                }

                iter = lora_tensors.find(lokr_w2_name);
                if (iter != lora_tensors.end()) {
                    lokr_w2 = iter->second;
                    if (is_conv2d && lokr_w2->type != GGML_TYPE_F16) {
                        lokr_w2 = ggml_cast(ctx, lokr_w2, GGML_TYPE_F16);
                    }
                }
                iter = lora_tensors.find(lokr_w2_a_name);
                if (iter != lora_tensors.end()) {
                    lokr_w2_a = iter->second;
                    if (is_conv2d && lokr_w2_a->type != GGML_TYPE_F16) {
                        lokr_w2_a = ggml_cast(ctx, lokr_w2_a, GGML_TYPE_F16);
                    }
                }
                iter = lora_tensors.find(lokr_w2_b_name);
                if (iter != lora_tensors.end()) {
                    lokr_w2_b = iter->second;
                    if (is_conv2d && lokr_w2_b->type != GGML_TYPE_F16) {
                        lokr_w2_b = ggml_cast(ctx, lokr_w2_b, GGML_TYPE_F16);
                    }
                }

                int rank = 1;
                if (lokr_w1_b) {
                    rank = (int)lokr_w1_b->ne[ggml_n_dims(lokr_w1_b) - 1];
                }
                if (lokr_w2_b) {
                    rank = (int)lokr_w2_b->ne[ggml_n_dims(lokr_w2_b) - 1];
                }

                float scale_value = 1.0f;
                iter              = lora_tensors.find(alpha_name);
                if (iter != lora_tensors.end()) {
                    float alpha = scalar_value(iter->second);
                    scale_value = alpha / rank;
                }

                if (rank == 1) {
                    scale_value = 1.0f;
                }
                scale_value *= multiplier;

                auto curr_out_diff = ggml_ext_lokr_forward(ctx, backend, x, lokr_w1, lokr_w1_a, lokr_w1_b, lokr_w2, lokr_w2_a, lokr_w2_b, is_conv2d, forward_params.conv2d, scale_value);
                if (out_diff == nullptr) {
                    out_diff = curr_out_diff;
                } else {
                    out_diff = ggml_concat(ctx, out_diff, curr_out_diff, 0);
                }

                if (lokr_w1) {
                    used_tensors.push_back(lokr_w1_name);
                }
                if (lokr_w1_a) {
                    used_tensors.push_back(lokr_w1_a_name);
                }
                if (lokr_w1_b) {
                    used_tensors.push_back(lokr_w1_b_name);
                }
                if (lokr_w2) {
                    used_tensors.push_back(lokr_w2_name);
                }
                if (lokr_w2_a) {
                    used_tensors.push_back(lokr_w2_a_name);
                }
                if (lokr_w2_b) {
                    used_tensors.push_back(lokr_w2_b_name);
                }
                if (iter != lora_tensors.end()) {
                    used_tensors.push_back(alpha_name);
                }

                index++;
                continue;
            }

            // not a lokr, normal lora path

            std::string lora_down_name = "lora." + key + ".lora_down";
            std::string lora_up_name   = "lora." + key + ".lora_up";
            std::string lora_mid_name  = "lora." + key + ".lora_mid";
            std::string scale_name     = "lora." + key + ".scale";
            std::string alpha_name     = "lora." + key + ".alpha";

            ggml_tensor* lora_up   = nullptr;
            ggml_tensor* lora_mid  = nullptr;
            ggml_tensor* lora_down = nullptr;

            iter = lora_tensors.find(lora_up_name);
            if (iter != lora_tensors.end()) {
                lora_up = iter->second;
                if (swapped_lora_up_tensors.count(lora_up_name)) {
                    auto halves = ggml_ext_chunk(ctx, lora_up, 2, 1);
                    lora_up     = ggml_concat(ctx, halves[1], halves[0], 1);
                }
                if (is_conv2d && lora_up->type != GGML_TYPE_F16) {
                    lora_up = ggml_cast(ctx, lora_up, GGML_TYPE_F16);
                }
            }

            iter = lora_tensors.find(lora_mid_name);
            if (iter != lora_tensors.end()) {
                lora_mid = iter->second;
                if (is_conv2d && lora_mid->type != GGML_TYPE_F16) {
                    lora_mid = ggml_cast(ctx, lora_mid, GGML_TYPE_F16);
                }
            }

            iter = lora_tensors.find(lora_down_name);
            if (iter != lora_tensors.end()) {
                lora_down = iter->second;
                if (is_conv2d && lora_down->type != GGML_TYPE_F16) {
                    lora_down = ggml_cast(ctx, lora_down, GGML_TYPE_F16);
                }
            }

            if (lora_up == nullptr || lora_down == nullptr) {
                break;
            }

            if (!is_conv2d) {
                const int64_t down_in  = lora_down->ne[0];
                const int64_t down_out = lora_down->ne[1];
                const int64_t up_in    = lora_up->ne[0];

                bool compatible = down_in == model_weight->ne[0];
                if (lora_mid != nullptr) {
                    compatible = compatible &&
                                 lora_mid->ne[0] == down_out &&
                                 up_in == lora_mid->ne[1];
                } else {
                    compatible = compatible && up_in == down_out;
                }

                if (!compatible) {
                    skipped_incompatible_lora_tensors.insert(lora_down_name);
                    skipped_incompatible_lora_tensors.insert(lora_up_name);
                    if (lora_mid != nullptr) {
                        skipped_incompatible_lora_tensors.insert(lora_mid_name);
                    }
                    if (lora_tensors.find(scale_name) != lora_tensors.end()) {
                        skipped_incompatible_lora_tensors.insert(scale_name);
                    } else if (lora_tensors.find(alpha_name) != lora_tensors.end()) {
                        skipped_incompatible_lora_tensors.insert(alpha_name);
                    }
                    if (warned_incompatible_model_tensors.insert(model_tensor_name).second) {
                        LOG_WARN("skip incompatible LoRA tensor |%s|: model input dim = %lld, down shape = [%lld, %lld], up shape = [%lld, %lld]",
                                 model_tensor_name.c_str(),
                                 static_cast<long long>(model_weight->ne[0]),
                                 static_cast<long long>(down_in),
                                 static_cast<long long>(down_out),
                                 static_cast<long long>(up_in),
                                 static_cast<long long>(lora_up->ne[1]));
                    }
                    index++;
                    continue;
                }
            }

            float scale_value = 1.0f;
            std::string scale_tensor_name;

            int64_t rank = lora_down->ne[ggml_n_dims(lora_down) - 1];
            scale_value  = metadata_alpha >= 0.f ? metadata_alpha / rank : 1.f;
            iter         = lora_tensors.find(scale_name);
            if (iter != lora_tensors.end()) {
                scale_value       = scalar_value(iter->second);
                scale_tensor_name = scale_name;
            } else {
                iter = lora_tensors.find(alpha_name);
                if (iter != lora_tensors.end()) {
                    float alpha       = scalar_value(iter->second);
                    scale_value       = alpha / rank;
                    scale_tensor_name = alpha_name;
                    // LOG_VERBOSE("rank %s %ld %.2f %.2f", alpha_name.c_str(), rank, alpha, scale_value);
                }
            }
            scale_value *= multiplier;

            // nightmare dit/117: on a linear the LoRA's scale goes on the rank-wide intermediate, not on the output, and is
            // dropped at exactly 1 (alpha == rank at strength 1: MOSS's speed LoRAs). The output-side SCALE streamed an f32
            // [out x tokens] tensor through DDR per adapted linear (MOSS 4-step 1024^2 on the S25: 0.85 s of a 15.1 s step),
            // and the pictures do not change (MOSS 4-step, Anima Turbo: md5 as before). dit/117b keeps the up matmul
            // and its ADD apart, which is faster there. NM_LORA_SCALE_OUT=1 restores the old placement, for an A/B.
            static const bool nm_scale_out = [] {
                const char* e = getenv("NM_LORA_SCALE_OUT");
                return e != nullptr && atoi(e) != 0;
            }();
            bool scaled = false;

            ggml_tensor* lx;
            if (!is_conv2d) {
                lx = ggml_ext_linear(ctx, x, lora_down, nullptr, forward_params.linear.force_prec_f32, forward_params.linear.scale);
                if (lora_mid) {
                    lx = ggml_ext_linear(ctx, lx, lora_mid, nullptr, forward_params.linear.force_prec_f32, forward_params.linear.scale);
                }
                if (!nm_scale_out) {
                    if (scale_value != 1.0f) {
                        lx = ggml_ext_scale(ctx, lx, scale_value, true);
                    }
                    scaled = true;
                }
                lx = ggml_ext_linear(ctx, lx, lora_up, nullptr, forward_params.linear.force_prec_f32, forward_params.linear.scale);
            } else {  // OP_CONV2D
                lx = ggml_ext_conv_2d(ctx,
                                      x,
                                      lora_down,
                                      nullptr,
                                      forward_params.conv2d.s0,
                                      forward_params.conv2d.s1,
                                      forward_params.conv2d.p0,
                                      forward_params.conv2d.p1,
                                      forward_params.conv2d.d0,
                                      forward_params.conv2d.d1,
                                      forward_params.conv2d.direct,
                                      forward_params.conv2d.circular_x,
                                      forward_params.conv2d.circular_y,
                                      forward_params.conv2d.scale);
                if (lora_mid) {
                    lx = ggml_ext_conv_2d(ctx,
                                          lx,
                                          lora_mid,
                                          nullptr,
                                          1,
                                          1,
                                          0,
                                          0,
                                          1,
                                          1,
                                          forward_params.conv2d.direct,
                                          forward_params.conv2d.circular_x,
                                          forward_params.conv2d.circular_y,
                                          forward_params.conv2d.scale);
                }
                lx = ggml_ext_conv_2d(ctx,
                                      lx,
                                      lora_up,
                                      nullptr,
                                      1,
                                      1,
                                      0,
                                      0,
                                      1,
                                      1,
                                      forward_params.conv2d.direct,
                                      forward_params.conv2d.circular_x,
                                      forward_params.conv2d.circular_y,
                                      forward_params.conv2d.scale);
            }

            auto curr_out_diff = scaled ? lx : ggml_ext_scale(ctx, lx, scale_value, true);
            if (out_diff == nullptr) {
                out_diff = curr_out_diff;
            } else {
                out_diff = ggml_concat(ctx, out_diff, curr_out_diff, is_conv2d ? 2 : 0);
            }

            used_tensors.push_back(lora_up_name);
            used_tensors.push_back(lora_down_name);
            if (lora_mid) {
                used_tensors.push_back(lora_mid_name);
            }
            if (!scale_tensor_name.empty()) {
                used_tensors.push_back(scale_tensor_name);
            }

            index++;
        }

        if (out_diff == nullptr)
            return nullptr;

        int64_t expected_out_dim = is_conv2d ? model_weight->ne[3] : model_weight->ne[1];
        int64_t actual_out_dim   = out_diff->ne[is_conv2d ? 2 : 0];

        if (actual_out_dim != expected_out_dim) {
            for (const auto& name : used_tensors) {
                skipped_incompatible_lora_tensors.insert(name);
            }
            if (warned_incompatible_model_tensors.insert(model_tensor_name).second) {
                LOG_WARN("skip incompatible LoRA tensors for |%s|: output dim %lld != model dim %lld",
                         model_tensor_name.c_str(), actual_out_dim, expected_out_dim);
            }
            return nullptr;
        }

        for (const auto& name : used_tensors) {
            applied_lora_tensors.insert(name);
        }

        return out_diff;
    }

    // nightmare (dit/120): this LoRA's plain down / up pair on a linear, for ggml_mul_mat_ex. false: it touches the tensor
    // in a way that op does not hold (LoKr, a mid matrix, parts joined along the output, a shape to warn about), and the
    // caller takes get_out_diff. true with nothing appended: it does not touch the tensor.
    struct LinearPair {
        ggml_tensor* down;
        ggml_tensor* up;
        float scale;
    };
    // nightmare (dit/176): with rows, for the weight's outputs [row0, row0 + rows) alone. A LoRA joined from parts (dit/093: q, k and
    // v on one proj.qkv) is then the plain pair of the part that is those rows; up has rows outputs there, all of w's otherwise.
    bool has_joined_lora(const std::string& name) const {
        return lora_tensors.find("lora." + name + ".1.lora_down") != lora_tensors.end();
    }
    bool get_linear_pair(const std::string& name, ggml_tensor* w, std::vector<LinearPair>& pairs, std::vector<std::string>& used,
                         int64_t row0 = 0, int64_t rows = 0) {
        std::string pre = "lora." + name;
        auto has        = [&](const std::string& n) { return lora_tensors.find(n) != lora_tensors.end(); };
        if (has(pre + ".lokr_w1") || has(pre + ".lokr_w1_a") || has(pre + ".1.lokr_w1") || has(pre + ".1.lokr_w1_a")) {
            return false;
        }
        int64_t n_out = w->ne[1];
        if (has(pre + ".1.lora_down") || has(pre + ".1.lora_up")) {
            std::string mine;
            int64_t at = 0;
            for (int i = 0; rows > 0; i++) {  // the parts as get_out_diff walks them
                const std::string part = i == 0 ? pre : pre + "." + std::to_string(i);
                if (!has(part + ".lora_down") || !has(part + ".lora_up")) {
                    break;
                }
                const int64_t n = lora_tensors[part + ".lora_up"]->ne[1];
                if (at == row0 && n == rows) {
                    mine = part;
                }
                at += n;
            }
            if (mine.empty() || at != w->ne[1]) {
                return false;
            }
            pre   = mine;
            n_out = rows;
        }
        if (!has(pre + ".lora_down") || !has(pre + ".lora_up")) {
            return true;
        }
        ggml_tensor* down = lora_tensors[pre + ".lora_down"];
        ggml_tensor* up   = lora_tensors[pre + ".lora_up"];
        if (swapped_lora_up_tensors.count(pre + ".lora_up") || has(pre + ".lora_mid") || ggml_n_dims(down) > 2 || ggml_n_dims(up) > 2 || down->ne[0] != w->ne[0] ||
            up->ne[1] != n_out || up->ne[0] != down->ne[1]) {
            return false;
        }
        // Match get_out_diff, including Layla's file-level alpha and baked scales.
        const int64_t rank = down->ne[ggml_n_dims(down) - 1];
        float scale_value = metadata_alpha >= 0.f ? metadata_alpha / rank : 1.f;
        if (has(pre + ".scale")) {
            scale_value = scalar_value(lora_tensors[pre + ".scale"]);
            used.push_back(pre + ".scale");
        } else if (has(pre + ".alpha")) {
            scale_value = scalar_value(lora_tensors[pre + ".alpha"]) / down->ne[ggml_n_dims(down) - 1];
            used.push_back(pre + ".alpha");
        }
        used.push_back(pre + ".lora_down");
        used.push_back(pre + ".lora_up");
        pairs.push_back({down, up, scale_value * multiplier});
        return true;
    }

    ggml_cgraph* build_lora_graph(const std::map<std::string, ggml_tensor*>& model_tensors,
                                  const std::set<std::string>& model_tensor_names,
                                  SDVersion version) {
        size_t lora_graph_size = LORA_GRAPH_BASE_SIZE + lora_tensors.size() * 10;
        ggml_cgraph* gf        = ggml_new_graph_custom(compute_ctx, lora_graph_size, false);

        preprocess_lora_tensors(model_tensor_names);

        original_tensor_to_final_tensor.clear();
        applied_lora_tensors.clear();

        for (auto it : model_tensors) {
            std::string model_tensor_name = it.first;
            ggml_tensor* model_tensor     = it.second;

            // lora
            ggml_tensor* diff = get_weight_diff(model_tensor_name, runtime_backend, compute_ctx, model_tensor);
            if (diff == nullptr) {
                continue;
            }

            ggml_tensor* original_tensor = model_tensor;
            if (!sd_backend_is_cpu(runtime_backend) && ggml_backend_buffer_is_host(original_tensor->buffer)) {
                model_tensor = ggml_dup_tensor(compute_ctx, model_tensor);
                set_backend_tensor_data(model_tensor, original_tensor->data);
            }

            ggml_tensor* final_tensor;
            if (model_tensor->type != GGML_TYPE_F32 && model_tensor->type != GGML_TYPE_F16) {
                final_tensor = ggml_ext_cast_f32(compute_ctx, runtime_backend, model_tensor);
                final_tensor = ggml_add_inplace(compute_ctx, final_tensor, diff);
                final_tensor = ggml_cpy(compute_ctx, final_tensor, model_tensor);
            } else {
                final_tensor = ggml_add_inplace(compute_ctx, model_tensor, diff);
            }
            ggml_build_forward_expand(gf, final_tensor);
            if (!sd_backend_is_cpu(runtime_backend) && ggml_backend_buffer_is_host(original_tensor->buffer)) {
                original_tensor_to_final_tensor[original_tensor] = final_tensor;
            }
        }
        return gf;
    }

    bool apply(std::map<std::string, ggml_tensor*> model_tensors,
               const std::set<std::string>& model_tensor_names,
               SDVersion version,
               int n_threads,
               bool warn_unused = true) {
        auto get_graph = [&]() -> ggml_cgraph* {
            return build_lora_graph(model_tensors, model_tensor_names, version);
        };
        auto read_outputs = [&]() {
            for (const auto& item : original_tensor_to_final_tensor) {
                ggml_backend_tensor_copy(item.second, item.first);
            }
            return true;
        };
        auto result = GGMLRunner::compute(get_graph, n_threads, false, true, read_outputs);
        if (!result.has_value()) {
            LOG_ERROR("LoRA graph execution failed");
        }
        stat(!warn_unused);
        original_tensor_to_final_tensor.clear();
        runner_end();
        return result.has_value();
    }

    bool apply(std::map<std::string, ggml_tensor*> model_tensors, SDVersion version, int n_threads, bool warn_unused = true) {
        return apply(model_tensors, tensor_names(model_tensors), version, n_threads, warn_unused);
    }

    void stat(bool at_runntime = false) {
        size_t total_lora_tensors_count   = 0;
        size_t applied_lora_tensors_count = 0;
        size_t skipped_lora_tensors_count = 0;

        for (auto& kv : lora_tensors) {
            total_lora_tensors_count++;
            if (skipped_incompatible_lora_tensors.find(kv.first) != skipped_incompatible_lora_tensors.end()) {
                skipped_lora_tensors_count++;
            } else if (applied_lora_tensors.find(kv.first) == applied_lora_tensors.end()) {
                if (!at_runntime) {
                    LOG_WARN("unused lora tensor |%s|", kv.first.c_str());
                    print_ggml_tensor(kv.second, true);
                }
            } else {
                applied_lora_tensors_count++;
            }
        }
        /* Don't worry if this message shows up twice in the logs per LoRA,
         * this function is called once to calculate the required buffer size
         * and then again to actually generate a graph to be used */
        size_t compatible_lora_tensors_count = total_lora_tensors_count - skipped_lora_tensors_count;
        if (!at_runntime && applied_lora_tensors_count != compatible_lora_tensors_count) {
            LOG_WARN("Only (%lu / %lu) LoRA tensors have been applied, lora_file_path = %s",
                     applied_lora_tensors_count, compatible_lora_tensors_count, file_path.c_str());
        } else {
            LOG_INFO("(%lu / %lu) LoRA tensors have been applied, lora_file_path = %s",
                     applied_lora_tensors_count, compatible_lora_tensors_count, file_path.c_str());
        }
        if (skipped_lora_tensors_count > 0) {
            LOG_WARN("(%lu / %lu) incompatible LoRA tensors have been skipped, lora_file_path = %s",
                     skipped_lora_tensors_count, total_lora_tensors_count, file_path.c_str());
        }
    }
};

struct MultiLoraAdapter : public WeightAdapter {
protected:
    std::vector<std::shared_ptr<LoraModel>> lora_models;
    std::set<std::string> tensor_names;

public:
    explicit MultiLoraAdapter(const std::vector<std::shared_ptr<LoraModel>>& lora_models)
        : lora_models(lora_models) {
        for (const auto& model : lora_models) {
            for (const auto& entry : model->lora_tensors) {
                tensor_names.insert(entry.first);
            }
        }
    }

    bool affects_tensor(const std::string& name) const override {
        // All adapter kinds and numbered slices share the full weight or bias prefix.
        const auto prefix = "lora." + name + ".";
        const auto it     = tensor_names.lower_bound(prefix);
        return it != tensor_names.end() && starts_with(*it, prefix);
    }

    ggml_tensor* patch_weight(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* weight, const std::string& weight_name, bool with_lora_and_lokr) {
        for (auto& lora_model : lora_models) {
            ggml_tensor* diff = lora_model->get_weight_diff(weight_name, backend, ctx, weight, with_lora_and_lokr);
            if (diff == nullptr) {
                continue;
            }

            if (weight->type != GGML_TYPE_F32 && weight->type != GGML_TYPE_F16) {
                weight = ggml_ext_cast_f32(ctx, backend, weight);
            }
            weight = ggml_add(ctx, weight, diff);
        }
        return weight;
    }

    ggml_tensor* patch_weight(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* weight, const std::string& weight_name) override {
        return patch_weight(ctx, backend, weight, weight_name, true);
    }

    // A matmul whose weight type the backend cannot run (e.g. MXFP4 on HTP) is
    // scheduled on CPU. Adding inplace onto it would keep that CPU allocation
    // as the destination of an ADD the scheduler places on the accelerator.
    static ggml_tensor* add_to_output(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* out, ggml_tensor* addend) {
        const ggml_tensor* producer = out;
        while (producer->view_src != nullptr) {
            producer = producer->view_src;
        }
        if (backend == nullptr || ggml_backend_supports_op(backend, producer)) {
            return ggml_add_inplace(ctx, out, addend);
        }
        return ggml_add(ctx, out, addend);
    }

    // nightmare (dit/120): the linear and its LoRAs as one op where the backend has it (ggml-hexagon, v75-v81), so the
    // low-rank product is added inside the HMX accumulator instead of through two f32 [out x tokens] tensors in DDR.
    // nullptr: the separate matmuls, as before. NM_LORA_FUSED=0 forces them, for an A/B.
    ggml_tensor* linear_with_lora(ggml_context* ctx,
                                  ggml_backend_t backend,
                                  ggml_tensor* x,
                                  ggml_tensor* w,
                                  ggml_tensor* b,
                                  const std::string& prefix,
                                  const WeightAdapter::ForwardParams& forward_params,
                                  const FusedLinear* build  = nullptr,
                                  ggml_tensor* weight_scale = nullptr,
                                  int64_t row0              = 0,
                                  int64_t rows              = 0) {
        static const bool off = [] {
            const char* e = getenv("NM_LORA_FUSED");
            return e != nullptr && atoi(e) == 0;
        }();
        // nightmare (dit/128): the input scale and a weight scale go into the op. The f32 precision hint does not: the one
        // backend that takes the op (the HTP) does not read it on the separate matmuls either.
        const bool scaled = forward_params.linear.scale != 1.f || weight_scale != nullptr;
        if (off || backend == nullptr || !sd_backend_is(backend, "HTP") || (scaled && build != nullptr) ||
            !std::isfinite(forward_params.linear.scale) || forward_params.linear.scale <= 0.f ||
            x->type != GGML_TYPE_F32 || x->ne[2] != 1 || x->ne[3] != 1 || ggml_n_dims(w) > 2 || x->ne[0] != w->ne[0] ||
            (b != nullptr && (b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b) || ggml_nelements(b) != w->ne[1]))) {
            return nullptr;
        }
        std::vector<LoraModel::LinearPair> pairs;
        std::vector<std::vector<std::string>> used(lora_models.size());
        for (size_t i = 0; i < lora_models.size(); i++) {
            if (!lora_models[i]->get_linear_pair(prefix + "weight", w, pairs, used[i], row0, rows)) {
                return nullptr;
            }
        }
        if ((pairs.empty() && build == nullptr) || pairs.size() > GGML_MUL_MAT_EX_MAX_LORA) {
            return nullptr;
        }
        ggml_tensor* down[GGML_MUL_MAT_EX_MAX_LORA];
        ggml_tensor* up[GGML_MUL_MAT_EX_MAX_LORA];
        float scale[GGML_MUL_MAT_EX_MAX_LORA];
        for (size_t i = 0; i < pairs.size(); i++) {
            down[i]  = pairs[i].down;
            up[i]    = pairs[i].up;
            scale[i] = pairs[i].scale;
            auto fp = [](ggml_tensor* t) { return t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16; };
            if (!fp(down[i]) || !fp(up[i])) {
                return nullptr;
            }
        }
        const int n_lora = (int)pairs.size();
        ggml_tensor* out = build != nullptr ? (*build)(w, n_lora, down, up, scale) : scaled ? ggml_mul_mat_ex_scaled(ctx, w, x, b, n_lora, down, up, scale, weight_scale, forward_params.linear.scale)
                                                                                             : ggml_mul_mat_ex(ctx, w, x, b, n_lora, down, up, scale, GGML_MUL_MAT_EX_NONE);
        if (out == nullptr || !ggml_backend_supports_op(backend, out)) {
            return nullptr;
        }
        for (size_t i = 0; i < lora_models.size(); i++) {
            for (const auto& name : used[i]) {
                lora_models[i]->applied_lora_tensors.insert(name);
            }
        }
        return out;
    }

    ggml_tensor* scaled_linear_with_lora(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* x, ggml_tensor* w, ggml_tensor* weight_scale, ggml_tensor* b, const std::string& prefix, ForwardParams forward_params) override {
        for (auto& lora_model : lora_models) {  // a change of the weight itself is add_lora_to_output's
            if (lora_model->get_weight_diff(prefix + "weight", backend, ctx, w, false) != nullptr) {
                return nullptr;
            }
        }
        return linear_with_lora(ctx, backend, x, w, b, prefix, forward_params, nullptr, weight_scale);
    }

    ggml_tensor* linear_fused(ggml_context* ctx, ggml_backend_t backend, ggml_tensor* x, ggml_tensor* w, const std::string& prefix, const FusedLinear& build,
                              int64_t row0 = 0, int64_t rows = 0) override {
        WeightAdapter::ForwardParams forward_params;
        forward_params.op_type = ForwardParams::op_type_t::OP_LINEAR;
        w                      = patch_weight(ctx, backend, w, prefix + "weight", false);
        return linear_with_lora(ctx, backend, x, w, nullptr, prefix, forward_params, &build, nullptr, row0, rows);
    }

    bool has_joined_lora(const std::string& weight_name) const override {  // nightmare (dit/176)
        return std::any_of(lora_models.begin(), lora_models.end(), [&](const auto& m) { return m->has_joined_lora(weight_name); });
    }

    ggml_tensor* forward_with_lora(ggml_context* ctx,
                                   ggml_backend_t backend,
                                   ggml_tensor* x,
                                   ggml_tensor* w,
                                   ggml_tensor* b,
                                   const std::string& prefix,
                                   WeightAdapter::ForwardParams forward_params) override {
        w = patch_weight(ctx, backend, w, prefix + "weight", false);
        if (b) {
            b = patch_weight(ctx, backend, b, prefix + "bias", false);
        }
        ggml_tensor* out;
        if (forward_params.op_type == ForwardParams::op_type_t::OP_LINEAR) {
            if (ggml_tensor* fused = linear_with_lora(ctx, backend, x, w, b, prefix, forward_params)) {
                return fused;
            }
            out = ggml_ext_linear(ctx, x, w, nullptr, forward_params.linear.force_prec_f32, forward_params.linear.scale);
            if (b) {
                out = add_to_output(ctx, backend, out, b);
            }
        } else {  // OP_CONV2D
            out = ggml_ext_conv_2d(ctx,
                                   x,
                                   w,
                                   b,
                                   forward_params.conv2d.s0,
                                   forward_params.conv2d.s1,
                                   forward_params.conv2d.p0,
                                   forward_params.conv2d.p1,
                                   forward_params.conv2d.d0,
                                   forward_params.conv2d.d1,
                                   forward_params.conv2d.direct,
                                   forward_params.conv2d.circular_x,
                                   forward_params.conv2d.circular_y,
                                   forward_params.conv2d.scale);
        }
        for (auto& lora_model : lora_models) {
            ggml_tensor* out_diff = lora_model->get_out_diff(ctx, backend, x, w, forward_params, prefix + "weight");
            if (out_diff == nullptr) {
                continue;
            }
            out = add_to_output(ctx, backend, out, out_diff);
        }
        return out;
    }

    ggml_tensor* add_lora_to_output(ggml_context* ctx,
                                    ggml_backend_t backend,
                                    ggml_tensor* x,
                                    ggml_tensor* w,
                                    ggml_tensor* output,
                                    const std::string& prefix,
                                    WeightAdapter::ForwardParams forward_params) override {
        for (auto& lora_model : lora_models) {
            ggml_tensor* weight_diff = lora_model->get_weight_diff(prefix + "weight", backend, ctx, w, false);
            if (weight_diff != nullptr) {
                GGML_ASSERT(forward_params.op_type == ForwardParams::op_type_t::OP_LINEAR);
                ggml_tensor* out_diff = ggml_ext_linear(ctx,
                                                        x,
                                                        weight_diff,
                                                        nullptr,
                                                        forward_params.linear.force_prec_f32,
                                                        forward_params.linear.scale);
                output                = add_to_output(ctx, backend, output, out_diff);
            }

            ggml_tensor* out_diff = lora_model->get_out_diff(ctx, backend, x, w, forward_params, prefix + "weight");
            if (out_diff != nullptr) {
                output = add_to_output(ctx, backend, output, out_diff);
            }
        }
        return output;
    }

    size_t get_extra_graph_size() override {
        size_t lora_tensor_num = 0;
        for (auto& lora_model : lora_models) {
            lora_tensor_num += lora_model->lora_tensors.size();
        }
        return LORA_GRAPH_BASE_SIZE + lora_tensor_num * 10;
    }
};

#endif  // __SD_MODEL_ADAPTER_LORA_HPP__
