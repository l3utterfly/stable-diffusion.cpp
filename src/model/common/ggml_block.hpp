#ifndef __SD_MODEL_COMMON_GGML_BLOCK_HPP__
#define __SD_MODEL_COMMON_GGML_BLOCK_HPP__

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_runner.h"
#include "model.h"

// ggml_qknorm_rope asserts on these, so callers check before building the node.
__STATIC_INLINE__ bool qknorm_rope_inputs_ok(ggml_tensor* x, ggml_tensor* weight, ggml_tensor* theta) {
    return x != nullptr && weight != nullptr && theta != nullptr &&
           x->type == GGML_TYPE_F32 && weight->type == GGML_TYPE_F32 && theta->type == GGML_TYPE_F32 &&
           ggml_nelements(weight) == x->ne[0] && ggml_nelements(theta) >= x->ne[2] * 2 * x->ne[0];
}

// Flash attention on HTP reads its keys as F16. True when the fused norm + RoPE may write them that way, with nothing
// left to scale or cast afterwards (FancyAI c05d8ee, 24d440f). SD_HTP_F16_KEYS=0 keeps the F32 output and the cast.
__STATIC_INLINE__ bool htp_f16_keys(GGMLRunnerContext* ctx) {
    static const bool enabled = [] {
        const char* value = std::getenv("SD_HTP_F16_KEYS");
        return value == nullptr || value[0] != '0';
    }();
    return enabled && ctx->flash_attn_enabled && !ctx->sage_attn_enabled && ctx->attn_scale <= 0.f &&
           ctx->backend != nullptr && sd_backend_is(ctx->backend, "HTP");
}

// The fused op in the wanted type, in F32 when only that is supported, or nullptr.
__STATIC_INLINE__ ggml_tensor* try_qknorm_rope(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* weight, ggml_tensor* theta,
                                               float eps, bool split_half = false, bool f16_out = false) {
    if (f16_out) {
        ggml_tensor* out = ggml_qknorm_rope_typed(ctx->ggml_ctx, x, weight, theta, eps, split_half, GGML_TYPE_F16);
        if (ggml_backend_supports_op(ctx->backend, out)) {
            return out;
        }
    }
    ggml_tensor* out = ggml_qknorm_rope_typed(ctx->ggml_ctx, x, weight, theta, eps, split_half, GGML_TYPE_F32);
    return ggml_backend_supports_op(ctx->backend, out) ? out : nullptr;
}

// dit/071,074: only a prefix rotates in the H3 DiT and video VAE. Reorder
// those channels and their RMS weights identically for Q and K, so
// their dot product is unchanged. Identity rotations preserve the tail.
inline ggml_tensor* try_partial_norm_rope(GGMLRunnerContext* ctx, ggml_tensor* w, float eps,
                                           ggml_tensor* x, ggml_tensor* theta, int64_t rot_dim) {
    const int64_t d = x->ne[0];
    if (!ctx->backend || rot_dim <= 0 || rot_dim > d || rot_dim % 2 != 0 ||
        !qknorm_rope_inputs_ok(x, w, theta) || theta->ne[2] * 2 != d) return nullptr;
    auto* c = ctx->ggml_ctx;
    auto reorder = [&](ggml_tensor* t, int64_t rows) {
        if (!ggml_is_contiguous(t)) t = ggml_cont(c, t);
        auto t2  = ggml_reshape_2d(c, t, d, rows);
        auto rot = ggml_cont(c, ggml_view_2d(c, t2, rot_dim, rows, t2->nb[1], 0));
        rot      = ggml_reshape_3d(c, rot, rot_dim / 2, 2, rows);
        rot      = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, rot, 1, 0, 2, 3)), rot_dim, rows);
        if (rot_dim == d) {
            return rot;
        }
        auto tail = ggml_cont(c, ggml_view_2d(c, t2, d - rot_dim, rows, t2->nb[1], rot_dim * ggml_element_size(t2)));
        return ggml_concat(c, rot, tail, 0);
    };
    auto xi          = ggml_reshape_4d(c, reorder(x, x->ne[1] * x->ne[2] * x->ne[3]), d, x->ne[1], x->ne[2], x->ne[3]);
    auto wi          = ggml_reshape_1d(c, reorder(w, 1), d);
    ggml_tensor* out = ggml_qknorm_rope(c, xi, wi, theta, eps);
    return ggml_backend_supports_op(ctx->backend, out) ? out : nullptr;
}

class GGMLBlock {
protected:
    typedef std::unordered_map<std::string, ggml_tensor*> ParameterMap;
    typedef std::unordered_map<std::string, std::shared_ptr<GGMLBlock>> GGMLBlockMap;
    GGMLBlockMap blocks;
    ParameterMap params;

    ggml_type get_type(const std::string& name, const String2TensorStorage& tensor_storage_map, ggml_type default_type) {
        ggml_type wtype = default_type;
        auto iter       = tensor_storage_map.find(name);
        if (iter != tensor_storage_map.end()) {
            const TensorStorage& tensor_storage = iter->second;
            if (tensor_storage.expected_type != GGML_TYPE_COUNT) {
                wtype = tensor_storage.expected_type;
            } else {
                wtype = tensor_storage.type;
            }
        }
        return wtype;
    }

    void init_blocks(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") {
        for (auto& pair : blocks) {
            auto& block = pair.second;
            block->init(ctx, tensor_storage_map, prefix + pair.first);
        }
    }

    virtual void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") {}

    virtual enum ggml_op param_usage_op(const std::string& name) const {
        (void)name;
        return GGML_OP_NONE;
    }

public:
    void init(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, std::string prefix = "") {
        if (prefix.size() > 0) {
            prefix = prefix + ".";
        }
        init_params(ctx, tensor_storage_map, prefix);
        init_blocks(ctx, tensor_storage_map, prefix);
    }

    size_t get_params_num() {
        size_t num_tensors = params.size();
        for (auto& pair : blocks) {
            auto& block = pair.second;

            num_tensors += block->get_params_num();
        }
        return num_tensors;
    };

    size_t get_params_mem_size() {
        size_t mem_size = 0;
        for (auto& pair : blocks) {
            auto& block = pair.second;

            mem_size += block->get_params_mem_size();
        }

        for (auto& pair : params) {
            mem_size += ggml_nbytes(pair.second);
        }

        return mem_size;
    }

    void get_param_tensors(std::map<std::string, ggml_tensor*>& tensors, std::string prefix = "") {
        if (prefix.size() > 0) {
            prefix = prefix + ".";
        }
        for (auto& pair : blocks) {
            auto& block = pair.second;
            block->get_param_tensors(tensors, prefix + pair.first);
        }

        for (auto& pair : params) {
            ggml_tensor* param           = pair.second;
            tensors[prefix + pair.first] = pair.second;
            ggml_set_name(param, (prefix + pair.first).c_str());
        }
    }

    void get_param_tensor_ops(std::map<ggml_tensor*, enum ggml_op>& tensor_ops) {
        for (auto& pair : blocks) {
            pair.second->get_param_tensor_ops(tensor_ops);
        }
        for (auto& pair : params) {
            enum ggml_op op = param_usage_op(pair.first);
            if (op != GGML_OP_NONE) {
                tensor_ops[pair.second] = op;
            }
        }
    }

    virtual std::string get_desc() {
        return "GGMLBlock";
    }

    void get_all_blocks(std::vector<GGMLBlock*>& result) {
        result.push_back(this);
        for (auto& block_iter : blocks) {
            if (block_iter.second) {
                block_iter.second->get_all_blocks(result);
            }
        }
    }
};

class UnaryBlock : public GGMLBlock {
public:
    virtual ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) = 0;
};

class Identity : public UnaryBlock {
public:
    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        return x;
    }
};

class Linear : public UnaryBlock {
protected:
    int64_t in_features;
    int64_t out_features;
    bool bias;
    bool force_f32;
    bool force_prec_f32;
    bool has_weight_scale       = false;
    bool int8_convrot           = false;
    int int8_convrot_group_size = 0;
    float scale;
    std::string prefix;

    void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
        this->prefix            = prefix;
        has_weight_scale        = false;
        int8_convrot            = false;
        int8_convrot_group_size = 0;
        enum ggml_type wtype    = get_type(prefix + "weight", tensor_storage_map, GGML_TYPE_F32);
        if (in_features % ggml_blck_size(wtype) != 0 || force_f32) {
            wtype = GGML_TYPE_F32;
        }
        params["weight"] = ggml_new_tensor_2d(ctx, wtype, in_features, out_features);
        if (bias) {
            enum ggml_type wtype = GGML_TYPE_F32;
            params["bias"]       = ggml_new_tensor_1d(ctx, wtype, out_features);
        }
        auto weight_storage           = tensor_storage_map.find(prefix + "weight");
        const bool is_int8_tensorwise = weight_storage != tensor_storage_map.end() && weight_storage->second.is_int8_tensorwise;
        auto weight_scale_storage     = tensor_storage_map.find(prefix + "weight_scale");
        if (weight_scale_storage != tensor_storage_map.end()) {
            const int64_t scale_nelements = weight_scale_storage->second.nelements();
            GGML_ASSERT(scale_nelements == 1 || scale_nelements == out_features);
            params["weight_scale"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, scale_nelements);
            has_weight_scale       = true;
        }
        if (is_int8_tensorwise) {
            GGML_ASSERT(wtype == GGML_TYPE_I8);
            GGML_ASSERT(has_weight_scale);
            int8_convrot            = weight_storage->second.int8_convrot;
            int8_convrot_group_size = weight_storage->second.int8_convrot_group_size;
        }
    }

public:
    Linear(int64_t in_features,
           int64_t out_features,
           bool bias           = true,
           bool force_f32      = false,
           bool force_prec_f32 = false,
           float scale         = 1.f)
        : in_features(in_features),
          out_features(out_features),
          bias(bias),
          force_f32(force_f32),
          force_prec_f32(force_prec_f32),
          scale(scale) {}

    void set_scale(float scale_) {
        scale = scale_;
    }

    void set_force_prec_f32(bool force_prec_f32_) {
        force_prec_f32 = force_prec_f32_;
    }

    ggml_type weight_type() const {
        auto it = params.find("weight");
        return it != params.end() && it->second ? it->second->type : GGML_TYPE_F32;
    }

    bool has_quantized_weight() const {
        return ggml_is_quantized(weight_type());
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        ggml_tensor* w            = params["weight"];
        const float scale         = ctx->linear_scale > 0.f ? ctx->linear_scale : this->scale;
        ggml_tensor* weight_scale = has_weight_scale ? params["weight_scale"] : nullptr;
#ifndef SD_USE_UPSTREAM_GGML
        if (w->type == GGML_TYPE_F8_E4M3 || w->type == GGML_TYPE_F8_E5M2) {
            bool supports_fp8_matmul = false;
            if (ctx->backend != nullptr) {
                ggml_tensor* fp8_matmul = ggml_mul_mat(ctx->ggml_ctx, w, x);
                if (force_prec_f32) {
                    ggml_prec_set_acc(fp8_matmul, GGML_PREC_F32);
                }
                supports_fp8_matmul = ggml_backend_supports_op(ctx->backend, fp8_matmul) && !sd_backend_is_cpu(ctx->backend);
            }
            if (!supports_fp8_matmul) {
                w = ggml_cast(ctx->ggml_ctx, w, GGML_TYPE_BF16);
            }
        }
#endif
        ggml_tensor* b = nullptr;
        if (bias) {
            b = params["bias"];
        }
        ggml_tensor* linear_bias = has_weight_scale ? nullptr : b;
        ggml_tensor* out         = nullptr;
        if (w->type == GGML_TYPE_I8) {
            if (x->type != GGML_TYPE_F32) {
                x = ggml_ext_cast_f32(ctx->ggml_ctx, ctx->backend, x);
            }
            if (!ggml_is_contiguous(x)) {
                x = ggml_cont(ctx->ggml_ctx, x);
            }
            ggml_tensor* lora_input = x;
            if (ctx->weight_adapter && b != nullptr) {
                b = ctx->weight_adapter->patch_weight(ctx->ggml_ctx, ctx->backend, b, prefix + "bias");
            }
#ifndef SD_USE_UPSTREAM_GGML
            if (int8_convrot && scale == 1.f) {
                const auto cache_key = std::make_pair(x, int8_convrot_group_size);
                auto cached          = ctx->int8_convrot_cache.find(cache_key);
                if (cached == ctx->int8_convrot_cache.end()) {
                    x = ggml_quantize_i8_convrot(ctx->ggml_ctx, x, int8_convrot_group_size);
                    ctx->int8_convrot_cache.emplace(cache_key, x);
                } else {
                    x = cached->second;
                }
            }
#endif
            out = ggml_ext_linear_i8_tensorwise(ctx->ggml_ctx,
                                                x,
                                                w,
                                                weight_scale,
                                                b,
                                                int8_convrot ? int8_convrot_group_size : 0,
                                                scale);
            if (ctx->weight_adapter) {
                WeightAdapter::ForwardParams forward_params;
                forward_params.op_type               = WeightAdapter::ForwardParams::op_type_t::OP_LINEAR;
                forward_params.linear.force_prec_f32 = force_prec_f32;
                forward_params.linear.scale          = scale;
                out                                  = ctx->weight_adapter->add_lora_to_output(ctx->ggml_ctx,
                                                                                               ctx->backend,
                                                                                               lora_input,
                                                                                               w,
                                                                                               out,
                                                                                               prefix,
                                                                                               forward_params);
            }
            return out;
        }
        if (has_weight_scale && ctx->weight_adapter) {  // nightmare (dit/128)
            WeightAdapter::ForwardParams forward_params;
            forward_params.op_type               = WeightAdapter::ForwardParams::op_type_t::OP_LINEAR;
            forward_params.linear.force_prec_f32 = force_prec_f32;
            forward_params.linear.scale          = scale;
            ggml_tensor* patched_bias            = b != nullptr ? ctx->weight_adapter->patch_weight(ctx->ggml_ctx, ctx->backend, b, prefix + "bias") : nullptr;
            out                                  = ctx->weight_adapter->scaled_linear_with_lora(ctx->ggml_ctx, ctx->backend, x, w, weight_scale, patched_bias, prefix, forward_params);
            if (out != nullptr) {
                return out;
            }
        }
        if (has_weight_scale) {
            out = ggml_ext_linear(ctx->ggml_ctx, x, w, nullptr, force_prec_f32, scale);
            out = ggml_mul(ctx->ggml_ctx, out, weight_scale);
            if (ctx->weight_adapter) {
                WeightAdapter::ForwardParams forward_params;
                forward_params.op_type               = WeightAdapter::ForwardParams::op_type_t::OP_LINEAR;
                forward_params.linear.force_prec_f32 = force_prec_f32;
                forward_params.linear.scale          = scale;
                out                                  = ctx->weight_adapter->add_lora_to_output(ctx->ggml_ctx,
                                                                                               ctx->backend,
                                                                                               x,
                                                                                               w,
                                                                                               out,
                                                                                               prefix,
                                                                                               forward_params);
                if (b != nullptr) {
                    b = ctx->weight_adapter->patch_weight(ctx->ggml_ctx, ctx->backend, b, prefix + "bias");
                }
            }
            if (b != nullptr) {
                out = ggml_add_inplace(ctx->ggml_ctx, out, b);
            }
            return out;
        }
        if (ctx->weight_adapter) {
            WeightAdapter::ForwardParams forward_params;
            forward_params.op_type               = WeightAdapter::ForwardParams::op_type_t::OP_LINEAR;
            forward_params.linear.force_prec_f32 = force_prec_f32;
            forward_params.linear.scale          = scale;
            out                                  = ctx->weight_adapter->forward_with_lora(ctx->ggml_ctx, ctx->backend, x, w, linear_bias, prefix, forward_params);
        } else {
            if (linear_bias != nullptr && sd_backend_is(ctx->backend, "HTP")) {
                out = ggml_ext_linear(ctx->ggml_ctx, x, w, nullptr, force_prec_f32, scale);
                // Unsupported weight types (e.g. NVFP4) execute their matmul on
                // CPU. An inplace bias would keep that CPU allocation even if
                // the scheduler copies its input and places the ADD on HTP.
                // Follow aliases to the storage-producing operation; a supported
                // producer retains the existing inplace graph.
                const ggml_tensor* producer = out;
                while (producer->view_src != nullptr) {
                    producer = producer->view_src;
                }
                out = ggml_backend_supports_op(ctx->backend, producer)
                          ? ggml_add_inplace(ctx->ggml_ctx, out, linear_bias)
                          : ggml_add(ctx->ggml_ctx, out, linear_bias);
            } else {
                out = ggml_ext_linear(ctx->ggml_ctx, x, w, linear_bias, force_prec_f32, scale);
            }
        }
        return out;
    }

    // nightmare (dit/121): this linear and what follows its output as one op that build makes, or nullptr (build them apart).
    // takes_scale (dit/163): build gives the op weight_scale() itself. rows (dit/176): the outputs build makes, for joined LoRAs.
    ggml_tensor* forward_fused(GGMLRunnerContext* ctx, ggml_tensor* x, const WeightAdapter::FusedLinear& build, bool takes_scale = false,
                               int64_t row0 = 0, int64_t rows = 0) {
        ggml_tensor* w = params["weight"];
        if (!ctx->backend || !sd_backend_is(ctx->backend, "HTP") || bias || (has_weight_scale && !takes_scale) || force_prec_f32 ||
            (ctx->linear_scale > 0.f ? ctx->linear_scale : scale) != 1.f || x->type != GGML_TYPE_F32 ||
            x->ne[2] != 1 || x->ne[3] != 1 || ggml_n_dims(w) > 2 || x->ne[0] != w->ne[0]) {
            return nullptr;
        }
        if (ctx->weight_adapter && has_weight_scale) {  // dit/165: a LoRA that changes the weight itself is not under its scale
            ggml_tensor* own = w;
            return ctx->weight_adapter->linear_fused(ctx->ggml_ctx, ctx->backend, x, w, prefix, [&](ggml_tensor* pw, int n_lora, ggml_tensor** down, ggml_tensor** up, const float* sc) -> ggml_tensor* {
                return pw == own ? build(pw, n_lora, down, up, sc) : nullptr;
            }, row0, rows);
        }
        if (ctx->weight_adapter) {
            return ctx->weight_adapter->linear_fused(ctx->ggml_ctx, ctx->backend, x, w, prefix, build, row0, rows);
        }
        ggml_tensor* out = build(w, 0, nullptr, nullptr, nullptr);
        return out != nullptr && ggml_backend_supports_op(ctx->backend, out) ? out : nullptr;
    }

    int64_t in_dim() const { return in_features; }

    ggml_tensor* weight_scale() {
        return has_weight_scale ? params["weight_scale"] : nullptr;
    }

    // nightmare (dit/163): forward_fused on this linear's outputs [row0, row0 + rows) alone: q, k, v and an MLP often share one
    // weight (FLUX, Z-Image), and whole tile rows of it are a weight to ggml_mul_mat_ex (dit/162).
    // joined (dit/176): a LoRA joined from parts too, where one part is these rows (MOSS-Image; the others keep the whole linear).
    ggml_tensor* forward_fused_rows(GGMLRunnerContext* ctx, ggml_tensor* x, int64_t row0, int64_t rows, const WeightAdapter::FusedLinear& build,
                                    bool joined = false) {
        if (row0 < 0 || rows <= 0 || row0 > out_features || rows > out_features - row0 ||
            (weight_scale() != nullptr && ggml_nelements(weight_scale()) != 1)) {
            return nullptr;  // dit/176: the ops below take one scale a weight, and assert it
        }
        auto slice = [&](ggml_tensor* t) {
            return t->ne[1] == rows ? t : ggml_view_2d(ctx->ggml_ctx, t, t->ne[0], rows, t->nb[1], row0 * t->nb[1]);
        };
        return forward_fused(ctx, x, [&](ggml_tensor* w, int n_lora, ggml_tensor** down, ggml_tensor** up, const float* scale) -> ggml_tensor* {
            if (n_lora > GGML_MUL_MAT_EX_MAX_LORA || row0 % 32 != 0 || rows % 32 != 0) {
                return nullptr;
            }
            ggml_tensor* ups[GGML_MUL_MAT_EX_MAX_LORA] = {};
            for (int i = 0; i < n_lora; i++) {
                ups[i] = slice(up[i]);
            }
            return build(slice(w), n_lora, down, ups, scale);
        }, true, joined ? row0 : 0, joined ? rows : 0);
    }

    // nightmare (dit/163): q, k or v of one such linear as flash attention takes them, q and k normed and roped on neighbours
    // (split_half, dit/176: on the split halves, MOSS-Image's)
    ggml_tensor* forward_heads_rows(GGMLRunnerContext* ctx, ggml_tensor* x, int64_t row0, int64_t rows, int64_t head_dim, ggml_tensor* norm,
                                    ggml_tensor* pe, float eps, ggml_type type, float out_scale = 1.f, bool split_half = false, bool joined = false) {
        return forward_fused_rows(ctx, x, row0, rows, [&](ggml_tensor* w, int n_lora, ggml_tensor** down, ggml_tensor** up, const float* scale) -> ggml_tensor* {
            if (head_dim <= 0 || rows % head_dim != 0 || (norm == nullptr) != (pe == nullptr) ||
                (norm && (norm->type != GGML_TYPE_F32 || ggml_nelements(norm) != head_dim ||
                          pe->type != GGML_TYPE_F32 || ggml_nelements(pe) < x->ne[1] * 2 * head_dim)) ||
                (weight_scale() != nullptr && n_lora > 2)) {
                return nullptr;
            }
            ggml_tensor* out = ggml_mul_mat_ex_heads(ctx->ggml_ctx, w, x, n_lora, down, up, scale, head_dim, norm, pe, eps, type);
            if (norm != nullptr && !split_half) {
                out = ggml_mul_mat_ex_set_rope_pairs(out);
            } else if (out_scale != 1.f) {
                out = ggml_mul_mat_ex_set_out_scale(out, out_scale);
            }
            return weight_scale() != nullptr ? ggml_mul_mat_ex_set_weight_scale(out, weight_scale(), nullptr) : out;
        }, joined);
    }

    // nightmare (dit/176): all outputs through MOSS-Image's activation, under an fp8 weight's scale as well
    ggml_tensor* forward_situ(GGMLRunnerContext* ctx, ggml_tensor* x) {
        ggml_tensor* ws = weight_scale();
        if (ws != nullptr && ggml_nelements(ws) != 1) {
            return nullptr;
        }
        return forward_fused(ctx, x, [&](ggml_tensor* w, int n_lora, ggml_tensor** down, ggml_tensor** up, const float* scale) -> ggml_tensor* {
            ggml_tensor* out = ggml_mul_mat_ex(ctx->ggml_ctx, w, x, nullptr, n_lora, down, up, scale, GGML_MUL_MAT_EX_SITU);
            return ws ? ggml_mul_mat_ex_set_weight_scale(out, ws, nullptr) : out;
        }, true);
    }

    // nightmare (dit/163): outputs [row0, row0 + 2 rows) as a SwiGLU's two halves. No LoRA, as ggml_mul_mat_ex_swiglu has none.
    ggml_tensor* forward_swiglu_rows(GGMLRunnerContext* ctx, ggml_tensor* x, int64_t row0, int64_t rows, bool gate_first) {
        return forward_fused_rows(ctx, x, row0, 2 * rows, [&](ggml_tensor* w, int n_lora, ggml_tensor**, ggml_tensor**, const float*) -> ggml_tensor* {
            if (n_lora != 0 || rows % 32 != 0) {
                return nullptr;
            }
            ggml_tensor* base  = w->view_src != nullptr ? w->view_src : w;  // a view of a view would not be a slice of the weight
            auto half          = [&](int64_t at) { return ggml_view_2d(ctx->ggml_ctx, base, base->ne[0], rows, base->nb[1], (row0 + at) * base->nb[1]); };
            ggml_tensor* first = half(0);
            ggml_tensor* last  = half(rows);
            ggml_tensor* out   = ggml_mul_mat_ex_swiglu(ctx->ggml_ctx, gate_first ? first : last, gate_first ? last : first, x);
            return weight_scale() != nullptr ? ggml_mul_mat_ex_set_weight_scale(out, weight_scale(), weight_scale()) : out;
        });
    }

    // nightmare (dit/165): outputs [row0, row0 + rows) with their LoRAs, nothing after them
    ggml_tensor* forward_plain_rows(GGMLRunnerContext* ctx, ggml_tensor* x, int64_t row0, int64_t rows, bool joined = false) {
        return forward_fused_rows(ctx, x, row0, rows, [&](ggml_tensor* w, int n_lora, ggml_tensor** down, ggml_tensor** up, const float* scale) -> ggml_tensor* {
            return weight_scale() != nullptr
                       ? ggml_mul_mat_ex_scaled(ctx->ggml_ctx, w, x, nullptr, n_lora, down, up, scale, weight_scale(), 1.f)
                       : ggml_mul_mat_ex(ctx->ggml_ctx, w, x, nullptr, n_lora, down, up, scale, GGML_MUL_MAT_EX_NONE);
        }, joined);
    }

    bool has_joined_lora(GGMLRunnerContext* ctx) const {  // nightmare (dit/176)
        return ctx->weight_adapter != nullptr && ctx->weight_adapter->has_joined_lora(prefix + "weight");
    }

    ggml_tensor* forward_segmented(GGMLRunnerContext* ctx,
                                   ggml_tensor* x0,
                                   ggml_tensor* x1) {
        ggml_tensor* w = params["weight"];
        const bool segmented_weight = w->type == GGML_TYPE_F8_E4M3 ||
                                      w->type == GGML_TYPE_Q4_0 ||
                                      w->type == GGML_TYPE_Q8_0 ||
                                      w->type == GGML_TYPE_MXFP4;
        if (ctx->weight_adapter == nullptr && scale == 1.f &&
            segmented_weight) {
            ggml_tensor* out = ggml_mul_mat_segmented(ctx->ggml_ctx, w, x0, x1);
            if (force_prec_f32) {
                ggml_mul_mat_set_prec(out, GGML_PREC_F32);
            }
            if (ctx->backend != nullptr && ggml_backend_supports_op(ctx->backend, out)) {
                if (has_weight_scale) {
                    out = ggml_mul(ctx->ggml_ctx, out, params["weight_scale"]);
                }
                if (bias) {
                    out = ggml_add_inplace(ctx->ggml_ctx, out, params["bias"]);
                }
                return out;
            }
        }

        return forward(ctx, ggml_concat(ctx->ggml_ctx, x0, x1, 0));
    }
};

// Nightmare Mobile dit/154,164. Fetch both projections through the adapter
// interface. A runtime LoRA on either side needs the separate products.
inline ggml_tensor* try_fused_swiglu(GGMLRunnerContext* ctx, Linear& gate, Linear& up, ggml_tensor* x) {
    if (!ctx->backend || !sd_backend_is(ctx->backend, "HTP")) return nullptr;
    auto weight = [&](Linear& linear) {
        ggml_tensor* result = nullptr;
        linear.forward_fused(ctx, x, [&](ggml_tensor* w, int n, ggml_tensor**, ggml_tensor**, const float*) -> ggml_tensor* {
            if (n == 0) result = w;
            return nullptr;
        }, true);
        return result;
    };
    auto gate_w = weight(gate);
    auto up_w = weight(up);
    auto gs = gate.weight_scale();
    auto us = up.weight_scale();
    if (!gate_w || !up_w || gate_w->type != up_w->type || !ggml_are_same_shape(gate_w, up_w) ||
        (gs != nullptr) != (us != nullptr) || (gs && (ggml_nelements(gs) != 1 || ggml_nelements(us) != 1))) {
        return nullptr;
    }
    auto out = ggml_mul_mat_ex_swiglu(ctx->ggml_ctx, gate_w, up_w, x);
    if (gs) ggml_mul_mat_ex_set_weight_scale(out, us, gs);
    return ggml_backend_supports_op(ctx->backend, out) ? out : nullptr;
}

// nightmare (dit/176, out of dit/129): flash attention on q, k and v as the fused projections give them, or nullptr
inline ggml_tensor* attend_heads(GGMLRunnerContext* ctx, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v, int64_t head_dim, int64_t dim) {
    ggml_tensor* out = ggml_flash_attn_ext(ctx->ggml_ctx, q, k, v, nullptr, 1.f / sqrtf((float)head_dim), 0, 0);
    if (!ggml_backend_supports_op(ctx->backend, out)) {
        return nullptr;
    }
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return ggml_reshape_3d(ctx->ggml_ctx, out, dim, q->ne[1], 1);
}

// nightmare (dit/129, from dit/122): an attention whose q, k and v come straight from their projections in flash attention's
// layout, q and k normed (RMS) and roped in split halves in the output stage, k and v in f16: no f32 [dim x tokens] tensor
// between the projections and the attention. MOSS-Image and Anima. nullptr where the backend or a layer does not allow it.
inline ggml_tensor* split_half_attention_fused(GGMLRunnerContext* ctx, Linear& q_proj, Linear& k_proj, Linear& v_proj,
                                               ggml_tensor* x_q, ggml_tensor* x_kv, ggml_tensor* q_norm, ggml_tensor* k_norm, float eps,
                                               ggml_tensor* pe_q, ggml_tensor* pe_k, int64_t head_dim, int64_t dim) {
    if (!ctx->flash_attn_enabled || ctx->sage_attn_enabled || ctx->attn_scale > 0.f || ctx->backend == nullptr ||
        pe_q == nullptr || pe_k == nullptr ||
        pe_q->type != GGML_TYPE_F32 || pe_k->type != GGML_TYPE_F32 ||
        !q_norm || !k_norm || q_norm->type != GGML_TYPE_F32 || k_norm->type != GGML_TYPE_F32 ||
        head_dim <= 0 || dim % head_dim || ggml_nelements(q_norm) != head_dim || ggml_nelements(k_norm) != head_dim ||
        ggml_nelements(pe_q) < x_q->ne[1] * 2 * head_dim || ggml_nelements(pe_k) < x_kv->ne[1] * 2 * head_dim) {
        return nullptr;
    }
    auto c       = ctx->ggml_ctx;
    auto project = [&](Linear& proj, ggml_tensor* x, ggml_tensor* norm, ggml_tensor* pe, ggml_type type) {
        return proj.forward_fused(ctx, x, [&](ggml_tensor* w, int n_lora, ggml_tensor** down, ggml_tensor** up, const float* scale) {
            return w->ne[1] == dim ? ggml_mul_mat_ex_heads(c, w, x, n_lora, down, up, scale, head_dim, norm, pe, eps, type) : nullptr;
        });
    };
    ggml_tensor* q = project(q_proj, x_q, q_norm, pe_q, GGML_TYPE_F32);
    ggml_tensor* k = q ? project(k_proj, x_kv, k_norm, pe_k, GGML_TYPE_F16) : nullptr;
    ggml_tensor* v = k ? project(v_proj, x_kv, nullptr, nullptr, GGML_TYPE_F16) : nullptr;
    return v != nullptr ? attend_heads(ctx, q, k, v, head_dim, dim) : nullptr;
}

__STATIC_INLINE__ bool support_get_rows(ggml_type wtype) {
    switch (wtype) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        default:
            return false;
    }
}

class Embedding : public UnaryBlock {
protected:
    int64_t embedding_dim;
    int64_t num_embeddings;
    bool is_int8_tensorwise     = false;
    int int8_convrot_group_size = 0;

    static void get_rows_i8(ggml_tensor* dst, int ith, int nth, void* userdata) {
        const auto* embedding     = static_cast<const Embedding*>(userdata);
        const int group_size      = embedding->int8_convrot_group_size;
        const auto* weight        = dst->src[0];
        const auto* input_ids     = static_cast<const int32_t*>(dst->src[1]->data);
        const auto* scales        = static_cast<const float*>(dst->src[2]->data);
        const bool scalar_scale   = ggml_nelements(dst->src[2]) == 1;
        const float normalization = group_size > 0 ? 1.f / std::sqrt(static_cast<float>(group_size)) : 1.f;
        for (int64_t row = ith; row < dst->ne[1]; row += nth) {
            const int32_t token = input_ids[row];
            GGML_ASSERT(token >= 0 && token < weight->ne[1]);
            const auto* src   = reinterpret_cast<const int8_t*>(static_cast<const char*>(weight->data) + token * weight->nb[1]);
            auto* out         = reinterpret_cast<float*>(static_cast<char*>(dst->data) + row * dst->nb[1]);
            const float scale = scales[scalar_scale ? 0 : token] * normalization;
            for (int64_t i = 0; i < weight->ne[0]; ++i) {
                out[i] = static_cast<float>(src[i]) * scale;
            }
            // The regular Hadamard rotation is symmetric and its own inverse.
            for (int stride = 1; stride < group_size; stride *= 4) {
                for (int64_t base = 0; base < weight->ne[0]; base += 4 * stride) {
                    for (int j = 0; j < stride; ++j) {
                        float* values      = out + base + j;
                        const float a      = values[0];
                        const float b      = values[stride];
                        const float c      = values[2 * stride];
                        const float d      = values[3 * stride];
                        values[0]          = a + b + c - d;
                        values[stride]     = a + b - c + d;
                        values[2 * stride] = a - b + c + d;
                        values[3 * stride] = -a + b + c + d;
                    }
                }
            }
        }
    }

    void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map, const std::string prefix = "") override {
        auto weight_storage     = tensor_storage_map.find(prefix + "weight");
        is_int8_tensorwise      = weight_storage != tensor_storage_map.end() && weight_storage->second.is_int8_tensorwise;
        int8_convrot_group_size = 0;
        enum ggml_type wtype    = get_type(prefix + "weight", tensor_storage_map, GGML_TYPE_F32);
        if (is_int8_tensorwise) {
            GGML_ASSERT(wtype == GGML_TYPE_I8);
            auto scale_storage = tensor_storage_map.find(prefix + "weight_scale");
            GGML_ASSERT(scale_storage != tensor_storage_map.end());
            const int64_t scale_nelements = scale_storage->second.nelements();
            GGML_ASSERT(scale_nelements == 1 || scale_nelements == num_embeddings);
            params["weight_scale"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, scale_nelements);
            if (weight_storage->second.int8_convrot) {
                int8_convrot_group_size = weight_storage->second.int8_convrot_group_size;
                int remainder           = int8_convrot_group_size;
                while (remainder > 1 && remainder % 4 == 0) {
                    remainder /= 4;
                }
                GGML_ASSERT(remainder == 1 && embedding_dim % int8_convrot_group_size == 0);
            }
        } else if (!support_get_rows(wtype)) {
            wtype = GGML_TYPE_F32;
        }
        params["weight"] = ggml_new_tensor_2d(ctx, wtype, embedding_dim, num_embeddings);
    }

    enum ggml_op param_usage_op(const std::string& name) const override {
        if (is_int8_tensorwise) {
            return GGML_OP_CUSTOM;
        }
        return name == "weight" ? GGML_OP_GET_ROWS : GGML_OP_NONE;
    }

public:
    Embedding(int64_t num_embeddings, int64_t embedding_dim)
        : embedding_dim(embedding_dim),
          num_embeddings(num_embeddings) {
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx,
                         ggml_tensor* input_ids) override {
        // input_ids: [N, n_token]
        auto weight = params["weight"];

        // There are issues with ggml batch inference, so we are expanding it here first.
        // TODO: fix ggml batch inference
        int64_t n = input_ids->ne[1];
        input_ids = ggml_reshape_1d(ctx->ggml_ctx, input_ids, input_ids->ne[0] * input_ids->ne[1]);

        ggml_tensor* embedding;
        if (is_int8_tensorwise) {
            GGML_ASSERT(input_ids->type == GGML_TYPE_I32);
            ggml_tensor* args[] = {weight, input_ids, params["weight_scale"]};
            embedding           = ggml_custom_4d(ctx->ggml_ctx, GGML_TYPE_F32, embedding_dim, input_ids->ne[0], 1, 1,
                                                 args, 3, get_rows_i8, GGML_N_TASKS_MAX, this);
        } else {
            input_ids = ggml_reshape_3d(ctx->ggml_ctx, input_ids, input_ids->ne[0], 1, input_ids->ne[1]);
            embedding = ggml_get_rows(ctx->ggml_ctx, weight, input_ids);
        }
        embedding = ggml_reshape_3d(ctx->ggml_ctx, embedding, embedding->ne[0], embedding->ne[1] / n, n);

        // [N, n_token, embedding_dim]
        return embedding;
    }
};

class Conv1d : public UnaryBlock {
protected:
    int64_t in_channels;
    int64_t out_channels;
    int64_t groups;
    int kernel_size;
    int stride;
    int padding;
    int dilation;
    bool bias;
    bool force_prec_f32;

    void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
        ggml_type wtype  = get_type(prefix + "weight", tensor_storage_map, GGML_TYPE_F16);
        params["weight"] = ggml_new_tensor_3d(ctx, wtype, kernel_size, in_channels / groups, out_channels);
        if (bias) {
            params["bias"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out_channels);
        }
    }

public:
    Conv1d(int64_t in_channels,
           int64_t out_channels,
           int kernel_size,
           int stride          = 1,
           int padding         = 0,
           int dilation        = 1,
           int64_t groups      = 1,
           bool bias           = true,
           bool force_prec_f32 = false)
        : in_channels(in_channels),
          out_channels(out_channels),
          groups(groups),
          kernel_size(kernel_size),
          stride(stride),
          padding(padding),
          dilation(dilation),
          bias(bias),
          force_prec_f32(force_prec_f32) {
        GGML_ASSERT(in_channels > 0 && out_channels > 0 && groups > 0);
        GGML_ASSERT(in_channels % groups == 0 && out_channels % groups == 0);
        GGML_ASSERT(kernel_size > 0 && stride > 0 && padding >= 0 && dilation > 0);
    }

    std::string get_desc() override {
        return "Conv1d";
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        GGML_ASSERT(x->ne[1] == in_channels);
        return ggml_ext_conv_1d(ctx->ggml_ctx, x, params["weight"], bias ? params["bias"] : nullptr,
                                stride, padding, dilation, groups, force_prec_f32);
    }
};

class Conv2d : public UnaryBlock {
protected:
    int64_t in_channels;
    int64_t out_channels;
    std::pair<int, int> kernel_size;
    std::pair<int, int> stride;
    std::pair<int, int> padding;
    std::pair<int, int> dilation;
    bool bias;
    float scale = 1.f;
    std::string prefix;

    void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map, const std::string prefix = "") override {
        this->prefix         = prefix;
        enum ggml_type wtype = GGML_TYPE_F16;
        params["weight"]     = ggml_new_tensor_4d(ctx, wtype, kernel_size.second, kernel_size.first, in_channels, out_channels);
        if (bias) {
            enum ggml_type wtype = GGML_TYPE_F32;
            params["bias"]       = ggml_new_tensor_1d(ctx, wtype, out_channels);
        }
    }

public:
    Conv2d(int64_t in_channels,
           int64_t out_channels,
           std::pair<int, int> kernel_size,
           std::pair<int, int> stride   = {1, 1},
           std::pair<int, int> padding  = {0, 0},
           std::pair<int, int> dilation = {1, 1},
           bool bias                    = true)
        : in_channels(in_channels),
          out_channels(out_channels),
          kernel_size(kernel_size),
          stride(stride),
          padding(padding),
          dilation(dilation),
          bias(bias) {}

    void set_scale(float scale_value) {
        scale = scale_value;
    }

    float get_scale() const {
        return scale;
    }

    std::string get_desc() override {
        return "Conv2d";
    }

    // The direct HMX kernel reads tiled weights and supports stride 1. Keep every
    // second sample of its pad-1 result. UNet samples even coordinates, while
    // VAE downsamples an input with one pixel of zero padding at the right/bottom.
    ggml_tensor* try_forward_downsample2(GGMLRunnerContext* ctx, ggml_tensor* x, bool vae) {
        const int pad = vae ? 0 : 1;
        if (has_weight_adapter(ctx) || ctx->circular_x_enabled || ctx->circular_y_enabled ||
            (!std::isfinite(scale) || scale == 0.f) || kernel_size != std::make_pair(3, 3) || stride != std::make_pair(2, 2) ||
            padding != std::make_pair(pad, pad) || dilation != std::make_pair(1, 1) ||
            (vae && (!ctx->conv2d_direct_enabled || x->ne[0] < 2 || x->ne[1] < 2)) ||
            !sd_backend_is(ctx->backend, "HTP")) {
            return nullptr;
        }
        auto c = ctx->ggml_ctx;
        auto full = bias && scale == 1.f
                        ? ggml_conv_2d_direct_bias(c, params["weight"], x, params["bias"], 1, 1, 1, 1, 1, 1)
                        : ggml_conv_2d_direct(c, params["weight"], ggml_ext_scale(c, x, scale), 1, 1, 1, 1, 1, 1);
        if (!ggml_backend_supports_op(ctx->backend, full)) {
            return nullptr;
        }
        const int64_t ow = (full->ne[0] + pad) / 2;
        const int64_t oh = (full->ne[1] + pad) / 2;
        // A singleton first axis permits striding in x without changing the plane stride.
        auto view = ggml_view_4d(c, full, 1, ow, oh, full->ne[2] * full->ne[3],
                                 2 * full->nb[0], 2 * full->nb[1], full->nb[2],
                                 vae ? full->nb[0] + full->nb[1] : 0);
        auto out = ggml_reshape_4d(c, ggml_cont(c, view), ow, oh, full->ne[2], full->ne[3]);
        if (scale != 1.f) {
            out = ggml_ext_scale(c, out, 1.f / scale);
            if (bias) out = add_scaled_bias(ctx, out, params["bias"]);
        }
        return out;
    }

    ggml_tensor* forward_vae_downsample2(GGMLRunnerContext* ctx, ggml_tensor* x) {
        if (auto out = try_forward_downsample2(ctx, x, true)) {
            return out;
        }
        x = ggml_ext_pad(ctx->ggml_ctx, x, 1, 1, 0, 0, ctx->circular_x_enabled, ctx->circular_y_enabled);
        return forward(ctx, x);
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        if (auto out = try_forward_downsample2(ctx, x, false)) {
            return out;
        }
        ggml_tensor* w = params["weight"];
        ggml_tensor* b = nullptr;
        if (bias) {
            b = params["bias"];
        }
        if (has_weight_adapter(ctx)) {
            WeightAdapter::ForwardParams forward_params;
            forward_params.op_type           = WeightAdapter::ForwardParams::op_type_t::OP_CONV2D;
            forward_params.conv2d.s0         = stride.second;
            forward_params.conv2d.s1         = stride.first;
            forward_params.conv2d.p0         = padding.second;
            forward_params.conv2d.p1         = padding.first;
            forward_params.conv2d.d0         = dilation.second;
            forward_params.conv2d.d1         = dilation.first;
            forward_params.conv2d.direct     = ctx->conv2d_direct_enabled;
            forward_params.conv2d.circular_x = ctx->circular_x_enabled;
            forward_params.conv2d.circular_y = ctx->circular_y_enabled;
            forward_params.conv2d.scale      = scale;
            return ctx->weight_adapter->forward_with_lora(ctx->ggml_ctx, ctx->backend, x, w, b, prefix, forward_params);
        }
        if (b != nullptr && ctx->backend != nullptr && b->type == GGML_TYPE_F32 && ggml_nelements(b) == w->ne[3] &&
            !ctx->circular_x_enabled && !ctx->circular_y_enabled && scale == 1.f) {
            ggml_tensor* out = ggml_conv_2d_direct_bias(
                ctx->ggml_ctx, w, x, b,
                stride.second, stride.first, padding.second, padding.first,
                dilation.second, dilation.first);
            if (ggml_backend_supports_op(ctx->backend, out)) {
                return out;
            }
        }
        if (sd_backend_is(ctx->backend, "HTP")) {
            // sd.cpp also uses bias-free direct convolution for scaled VAE layers.
            // Restore the input scale before adding the bias.
            if (ctx->conv2d_direct_enabled && !ctx->circular_x_enabled && !ctx->circular_y_enabled && scale != 0.f) {
                auto c      = ctx->ggml_ctx;
                auto scaled = scale == 1.f ? x : ggml_ext_scale(c, x, scale);
                auto out    = ggml_conv_2d_direct(c, w, scaled, stride.second, stride.first, padding.second,
                                                 padding.first, dilation.second, dilation.first);
                if (ggml_backend_supports_op(ctx->backend, out)) {
                    if (scale != 1.f) {
                        out = ggml_ext_scale(c, out, 1.f / scale);
                    }
                    return b ? add_scaled_bias(ctx, out, b) : out;
                }
            }
            if ((kernel_size == std::make_pair(1, 1) || kernel_size == std::make_pair(3, 3)) && in_channels % 32 == 0) {
                static std::once_flag warned;
                std::call_once(warned, [&] {
                    LOG_ERROR("%s: conv (k=%dx%d s=%dx%d p=%dx%d) falls back from the HMX direct kernel "
                              "but its weight is HMX-repacked; the result will be wrong",
                              prefix.c_str(), kernel_size.first, kernel_size.second,
                              stride.first, stride.second, padding.first, padding.second);
                });
            }
        }
        // Supported HTP direct convolutions returned above. A rejected shape
        // (e.g. the VAE's 16-channel input) must use im2col: CPU direct fallback
        // would leave the following in-place bias add aliasing a CPU buffer.
        const bool fallback_direct = ctx->conv2d_direct_enabled && !sd_backend_is(ctx->backend, "HTP");
        return ggml_ext_conv_2d(ctx->ggml_ctx,
                                x,
                                w,
                                b,
                                stride.second,
                                stride.first,
                                padding.second,
                                padding.first,
                                dilation.second,
                                dilation.first,
                                fallback_direct,
                                ctx->circular_x_enabled,
                                ctx->circular_y_enabled,
                                scale);
    }

    ggml_tensor* forward_upscale(GGMLRunnerContext* ctx,
                                 ggml_tensor* x,
                                 int upscale_factor) {
        ggml_tensor* out = try_forward_upscale(ctx, x, upscale_factor);
        if (out == nullptr) {
            return forward(ctx, ggml_upscale(ctx->ggml_ctx, x, upscale_factor,
                                             GGML_SCALE_MODE_NEAREST));
        }

        return out;
    }

    bool supports_upscale(GGMLRunnerContext* ctx,
                          ggml_tensor* x,
                          int upscale_factor) {
        return try_forward_upscale(ctx, x, upscale_factor) != nullptr;
    }

    ggml_tensor* try_forward_upscale_add(GGMLRunnerContext* ctx,
                                         ggml_tensor* x,
                                         ggml_tensor* residual,
                                         int residual_factor_t,
                                         int upscale_factor) {
        return try_forward_upscale(ctx, x, upscale_factor,
                                   residual, residual_factor_t);
    }

private:
    bool has_weight_adapter(const GGMLRunnerContext* ctx) const {
        return ctx->weight_adapter &&
               (ctx->weight_adapter->affects_tensor(prefix + "weight") ||
                (bias && ctx->weight_adapter->affects_tensor(prefix + "bias")));
    }

    ggml_tensor* try_forward_upscale(GGMLRunnerContext* ctx,
                                     ggml_tensor* x,
                                     int upscale_factor,
                                     ggml_tensor* residual = nullptr,
                                     int residual_factor_t = 0) {
        ggml_tensor* w = params["weight"];
        ggml_tensor* b = bias ? params["bias"] : nullptr;
        if (ctx->backend == nullptr ||
            has_weight_adapter(ctx) || ctx->circular_x_enabled ||
            ctx->circular_y_enabled || (scale != 1.f && (!std::isfinite(scale) || scale == 0.f || !sd_backend_is(ctx->backend, "HTP"))) ||
            upscale_factor <= 1 || w->ne[2] != x->ne[2] ||
            (b != nullptr && (b->type != GGML_TYPE_F32 || ggml_nelements(b) != w->ne[3])) ||
            (residual != nullptr && residual_factor_t != 1 && residual_factor_t != 2)) {
            return nullptr;
        }

        // The F16 fused kernel rounds its bias before adding. Scaled F16 VAE
        // layers need the existing mixed F16+F32 add after restoring the scale.
        auto deferred_bias = scale != 1.f && x->type == GGML_TYPE_F16 && residual == nullptr ? b : nullptr;
        if (deferred_bias != nullptr) {
            b = nullptr;
        }
        if (scale != 1.f) {
            x = ggml_ext_scale(ctx->ggml_ctx, x, scale);
            // Bias and the compact residual join the fused sum before its scale is restored.
            if (b != nullptr) {
                b = ggml_ext_scale(ctx->ggml_ctx, b, scale);
            }
            if (residual != nullptr) {
                residual = ggml_ext_scale(ctx->ggml_ctx, residual, scale);
            }
        }
        ggml_tensor* out = residual == nullptr
                               ? ggml_conv_2d_direct_upscale(
                                     ctx->ggml_ctx, w, x, b, upscale_factor,
                                     stride.second, stride.first, padding.second, padding.first,
                                     dilation.second, dilation.first)
                               : ggml_conv_2d_direct_upscale_add(
                                     ctx->ggml_ctx, w, x, b,
                                     residual, residual_factor_t, upscale_factor,
                                     stride.second, stride.first, padding.second, padding.first,
                                     dilation.second, dilation.first);
        if (!ggml_backend_supports_op(ctx->backend, out)) {
            return nullptr;
        }
        if (scale != 1.f) {
            out = ggml_ext_scale(ctx->ggml_ctx, out, 1.f / scale);
        }
        return deferred_bias ? add_scaled_bias(ctx, out, deferred_bias) : out;
    }

    ggml_tensor* add_scaled_bias(GGMLRunnerContext* ctx, ggml_tensor* out, ggml_tensor* b) {
        auto c = ctx->ggml_ctx;
        const bool widen = scale != 1.f && sd_backend_is(ctx->backend, "HTP") &&
                           out->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F32;
        // HTP binary ops require matching types. Preserve CPU mixed-add semantics:
        // promote the exact half value, add the original float bias, then round
        // once to half. Casting the bias first changes half-way rounding cases.
        if (widen) {
            out = ggml_cast(c, out, GGML_TYPE_F32);
        }
        out = ggml_add_inplace(c, out, ggml_reshape_4d(c, b, 1, 1, b->ne[0], 1));
        return widen ? ggml_cast(c, out, GGML_TYPE_F16) : out;
    }
};

class Conv2d_grouped : public UnaryBlock {
protected:
    int64_t in_channels;
    int64_t out_channels;
    int groups;
    std::pair<int, int> kernel_size;
    std::pair<int, int> stride;
    std::pair<int, int> padding;
    std::pair<int, int> dilation;
    bool bias;
    float scale = 1.f;
    std::string prefix;

    void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map, const std::string prefix = "") override {
        this->prefix         = prefix;
        enum ggml_type wtype = GGML_TYPE_F16;
        params["weight"]     = ggml_new_tensor_4d(ctx, wtype, kernel_size.second, kernel_size.first, in_channels / groups, out_channels);
        if (bias) {
            enum ggml_type wtype = GGML_TYPE_F32;
            params["bias"]       = ggml_new_tensor_1d(ctx, wtype, out_channels);
        }
    }

public:
    Conv2d_grouped(int64_t in_channels,
                   int64_t out_channels,
                   int groups,
                   std::pair<int, int> kernel_size,
                   std::pair<int, int> stride   = {1, 1},
                   std::pair<int, int> padding  = {0, 0},
                   std::pair<int, int> dilation = {1, 1},
                   bool bias                    = true)
        : in_channels(in_channels),
          out_channels(out_channels),
          groups(groups),
          kernel_size(kernel_size),
          stride(stride),
          padding(padding),
          dilation(dilation),
          bias(bias) {}

    void set_scale(float scale_value) {
        scale = scale_value;
    }

    std::string get_desc() override {
        return "Conv2d_grouped";
    }

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        ggml_tensor* w = params["weight"];
        ggml_tensor* b = nullptr;
        if (bias) {
            b = params["bias"];
        }

        if (groups == 1) {
            if (ctx->weight_adapter) {
                WeightAdapter::ForwardParams forward_params;
                forward_params.op_type           = WeightAdapter::ForwardParams::op_type_t::OP_CONV2D;
                forward_params.conv2d.s0         = stride.second;
                forward_params.conv2d.s1         = stride.first;
                forward_params.conv2d.p0         = padding.second;
                forward_params.conv2d.p1         = padding.first;
                forward_params.conv2d.d0         = dilation.second;
                forward_params.conv2d.d1         = dilation.first;
                forward_params.conv2d.direct     = ctx->conv2d_direct_enabled;
                forward_params.conv2d.circular_x = ctx->circular_x_enabled;
                forward_params.conv2d.circular_y = ctx->circular_y_enabled;
                forward_params.conv2d.scale      = scale;
                return ctx->weight_adapter->forward_with_lora(ctx->ggml_ctx, ctx->backend, x, w, b, prefix, forward_params);
            }
            return ggml_ext_conv_2d(ctx->ggml_ctx, x, w, b,
                                    stride.second, stride.first,
                                    padding.second, padding.first,
                                    dilation.second, dilation.first,
                                    ctx->conv2d_direct_enabled,
                                    ctx->circular_x_enabled,
                                    ctx->circular_y_enabled,
                                    scale);
        }

        if (groups == in_channels && groups == out_channels) {
            ggml_tensor* res;
            if (ctx->conv2d_direct_enabled) {
                res = ggml_conv_2d_dw_direct(ctx->ggml_ctx, w, x,
                                             stride.second, stride.first,
                                             padding.second, padding.first,
                                             dilation.second, dilation.first);
            } else {
                res = ggml_conv_2d_dw(ctx->ggml_ctx, w, x,
                                      stride.second, stride.first,
                                      padding.second, padding.first,
                                      dilation.second, dilation.first);
            }
            if (b) {
                b   = ggml_reshape_4d(ctx->ggml_ctx, b, 1, 1, b->ne[0], 1);
                res = ggml_add_inplace(ctx->ggml_ctx, res, b);
            }
            return res;
        }

        int64_t ic_g = in_channels / groups;
        int64_t oc_g = out_channels / groups;

        std::vector<ggml_tensor*> out_slices(groups);

        for (int i = 0; i < groups; ++i) {
            size_t x_offset  = i * ic_g * x->nb[2];
            ggml_tensor* x_i = ggml_view_4d(ctx->ggml_ctx, x,
                                            x->ne[0], x->ne[1], ic_g, x->ne[3],
                                            x->nb[1], x->nb[2], x->nb[3],
                                            x_offset);

            size_t w_offset  = i * oc_g * w->nb[3];
            ggml_tensor* w_i = ggml_view_4d(ctx->ggml_ctx, w,
                                            w->ne[0], w->ne[1], w->ne[2], oc_g,
                                            w->nb[1], w->nb[2], w->nb[3],
                                            w_offset);

            ggml_tensor* b_i = nullptr;
            if (b) {
                size_t b_offset = i * oc_g * b->nb[0];
                b_i             = ggml_view_1d(ctx->ggml_ctx, b, oc_g, b_offset);
            }

            if (ctx->weight_adapter) {
                WeightAdapter::ForwardParams forward_params;
                forward_params.op_type           = WeightAdapter::ForwardParams::op_type_t::OP_CONV2D;
                forward_params.conv2d.s0         = stride.second;
                forward_params.conv2d.s1         = stride.first;
                forward_params.conv2d.p0         = padding.second;
                forward_params.conv2d.p1         = padding.first;
                forward_params.conv2d.d0         = dilation.second;
                forward_params.conv2d.d1         = dilation.first;
                forward_params.conv2d.direct     = ctx->conv2d_direct_enabled;
                forward_params.conv2d.circular_x = ctx->circular_x_enabled;
                forward_params.conv2d.circular_y = ctx->circular_y_enabled;
                forward_params.conv2d.scale      = scale;
                out_slices[i]                    = ctx->weight_adapter->forward_with_lora(ctx->ggml_ctx, ctx->backend, x_i, w_i, b_i, prefix, forward_params);
            } else {
                out_slices[i] = ggml_ext_conv_2d(ctx->ggml_ctx, x_i, w_i, b_i,
                                                 stride.second, stride.first,
                                                 padding.second, padding.first,
                                                 dilation.second, dilation.first,
                                                 ctx->conv2d_direct_enabled,
                                                 ctx->circular_x_enabled,
                                                 ctx->circular_y_enabled,
                                                 scale);
            }
        }

        ggml_tensor* out = ggml_ext_vec_concat(ctx->ggml_ctx, out_slices, 2);

        return out;
    }
};

class Conv3d : public UnaryBlock {
protected:
    int64_t in_channels;
    int64_t out_channels;
    std::tuple<int, int, int> kernel_size;
    std::tuple<int, int, int> stride;
    std::tuple<int, int, int> padding;
    std::tuple<int, int, int> dilation;
    bool bias;
    bool force_prec_f32;
    std::string prefix;

    void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map, const std::string prefix = "") override {
        this->prefix         = prefix;
        enum ggml_type wtype = GGML_TYPE_F16;
        params["weight"]     = ggml_new_tensor_4d(ctx,
                                                  wtype,
                                                  std::get<2>(kernel_size),
                                                  std::get<1>(kernel_size),
                                                  std::get<0>(kernel_size),
                                                  in_channels * out_channels);
        if (bias) {
            params["bias"] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out_channels);
        }
    }

public:
    Conv3d(int64_t in_channels,
           int64_t out_channels,
           std::tuple<int, int, int> kernel_size,
           std::tuple<int, int, int> stride   = {1, 1, 1},
           std::tuple<int, int, int> padding  = {0, 0, 0},
           std::tuple<int, int, int> dilation = {1, 1, 1},
           bool bias                          = true,
           bool force_prec_f32                = false)
        : in_channels(in_channels),
          out_channels(out_channels),
          kernel_size(kernel_size),
          stride(stride),
          padding(padding),
          dilation(dilation),
          bias(bias),
          force_prec_f32(force_prec_f32) {}

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        ggml_tensor* w = params["weight"];
        ggml_tensor* b = nullptr;
        if (ctx->weight_adapter) {
            w = ctx->weight_adapter->patch_weight(ctx->ggml_ctx, ctx->backend, w, prefix + "weight");
            if (w->type != GGML_TYPE_F16) {
                w = ggml_cast(ctx->ggml_ctx, w, GGML_TYPE_F16);
            }
        }
        if (bias) {
            b = params["bias"];
            if (ctx->weight_adapter) {
                b = ctx->weight_adapter->patch_weight(ctx->ggml_ctx, ctx->backend, b, prefix + "bias");
            }
        }
        return ggml_ext_conv_3d(ctx->ggml_ctx, ctx->backend, x, w, b, in_channels,
                                std::get<2>(stride), std::get<1>(stride), std::get<0>(stride),
                                std::get<2>(padding), std::get<1>(padding), std::get<0>(padding),
                                std::get<2>(dilation), std::get<1>(dilation), std::get<0>(dilation),
                                force_prec_f32, ctx->conv3d_direct_enabled);
    }

    // dit/038: a PATCH embedding (kernel == stride, no padding, depth 1, N == 1) as one matmul whose output is
    // already [out_channels, tokens], tokens w fastest, then h, then t: what the conv's [w, h, t, out] output became
    // only after a transpose. On Wan that transpose was 3072 x 5070 f32 a step with a strided inner dim, 0.7 s on the
    // NPU's element-wise copy. Here only the input (48 channels) is rearranged into patches; the weight is read as
    // the conv's own f32 path reads it, [kw*kh*kd*IC, OC]. Null when it does not apply: call forward() then.
    ggml_tensor* forward_patch_tokens(GGMLRunnerContext* ctx, ggml_tensor* x) {
        const int kt = std::get<0>(kernel_size), kh = std::get<1>(kernel_size), kw = std::get<2>(kernel_size);
        if (kt != 1 || stride != kernel_size || padding != std::make_tuple(0, 0, 0) ||
            dilation != std::make_tuple(1, 1, 1) || x->ne[3] != in_channels ||
            x->ne[0] % kw != 0 || x->ne[1] % kh != 0) {
            return nullptr;
        }
        ggml_context* c = ctx->ggml_ctx;
        ggml_tensor* w  = params["weight"];
        ggml_tensor* b  = nullptr;
        if (ctx->weight_adapter) {
            w = ctx->weight_adapter->patch_weight(c, ctx->backend, w, prefix + "weight");
            if (w->type != GGML_TYPE_F16) {
                w = ggml_cast(c, w, GGML_TYPE_F16);
            }
        }
        if (bias) {
            b = params["bias"];
            if (ctx->weight_adapter) {
                b = ctx->weight_adapter->patch_weight(c, ctx->backend, b, prefix + "bias");
            }
        }
        const int64_t wl = x->ne[0] / kw, hl = x->ne[1] / kh, tl = x->ne[2], ic = in_channels;
        if (!ggml_is_contiguous(x)) {
            x = ggml_cont(c, x);
        }
        // [kw, w, kh, h*t*IC] -> [kw, kh, w, h*t*IC]
        ggml_tensor* p = ggml_reshape_4d(c, x, kw, wl, kh, hl * tl * ic);
        p              = ggml_cont(c, ggml_permute(c, p, 0, 2, 1, 3));
        // [kw*kh, w*h*t, IC] -> [kw*kh, IC, w*h*t]: one patch per column, in the weight's K order
        p = ggml_reshape_3d(c, p, kw * kh, wl * hl * tl, ic);
        p = ggml_cont(c, ggml_permute(c, p, 0, 2, 1, 3));
        p = ggml_reshape_2d(c, p, kw * kh * ic, wl * hl * tl);
        if (!ggml_is_contiguous(w)) {
            w = ggml_cont(c, w);
        }
        w              = ggml_reshape_2d(c, w, kw * kh * ic, out_channels);
        ggml_tensor* y = ggml_mul_mat(c, w, p);  // [out_channels, w*h*t]
        if (b != nullptr) {
            y = ggml_add(c, y, b);
        }
        return y;
    }
};

class LayerNorm : public UnaryBlock {
protected:
    int64_t normalized_shape;
    float eps;
    bool elementwise_affine;
    bool bias;
    std::string prefix;

    void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
        this->prefix = prefix;
        if (elementwise_affine) {
            enum ggml_type wtype = GGML_TYPE_F32;
            params["weight"]     = ggml_new_tensor_1d(ctx, wtype, normalized_shape);
            if (bias) {
                enum ggml_type wtype = GGML_TYPE_F32;
                params["bias"]       = ggml_new_tensor_1d(ctx, wtype, normalized_shape);
            }
        }
    }

public:
    LayerNorm(int64_t normalized_shape,
              float eps               = 1e-05f,
              bool elementwise_affine = true,
              bool bias               = true)
        : normalized_shape(normalized_shape),
          eps(eps),
          elementwise_affine(elementwise_affine),
          bias(bias) {}

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        ggml_tensor* w = nullptr;
        ggml_tensor* b = nullptr;

        if (elementwise_affine) {
            w = params["weight"];
            if (ctx->weight_adapter) {
                w = ctx->weight_adapter->patch_weight(ctx->ggml_ctx, ctx->backend, w, prefix + "weight");
            }
            if (bias) {
                b = params["bias"];
                if (ctx->weight_adapter) {
                    b = ctx->weight_adapter->patch_weight(ctx->ggml_ctx, ctx->backend, b, prefix + "bias");
                }
            }
        }
        return ggml_ext_layer_norm(ctx->ggml_ctx, x, w, b, eps);
    }
};

class GroupNorm : public GGMLBlock {
protected:
    int num_groups;
    int64_t num_channels;
    float eps;
    bool affine;
    std::string prefix;

    void get_affine_params(GGMLRunnerContext* ctx,
                           ggml_tensor** weight,
                           ggml_tensor** bias) {
        *weight = nullptr;
        *bias   = nullptr;
        if (!affine) {
            return;
        }

        *weight = params["weight"];
        *bias   = params["bias"];
        if (ctx->weight_adapter) {
            *weight = ctx->weight_adapter->patch_weight(ctx->ggml_ctx, ctx->backend, *weight, prefix + "weight");
            *bias   = ctx->weight_adapter->patch_weight(ctx->ggml_ctx, ctx->backend, *bias, prefix + "bias");
        }
    }

    void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, const std::string prefix = "") override {
        this->prefix = prefix;
        if (affine) {
            enum ggml_type wtype      = GGML_TYPE_F32;
            enum ggml_type bias_wtype = GGML_TYPE_F32;
            params["weight"]          = ggml_new_tensor_1d(ctx, wtype, num_channels);
            params["bias"]            = ggml_new_tensor_1d(ctx, bias_wtype, num_channels);
        }
    }

public:
    GroupNorm(int num_groups,
              int64_t num_channels,
              float eps   = 1e-05f,
              bool affine = true)
        : num_groups(num_groups),
          num_channels(num_channels),
          eps(eps),
          affine(affine) {}

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x,
                         bool inplace = false) {
        ggml_tensor* w = nullptr;
        ggml_tensor* b = nullptr;
        get_affine_params(ctx, &w, &b);
        return ggml_ext_group_norm(ctx->ggml_ctx, x, w, b, num_groups, eps, inplace, ctx->backend);
    }

    ggml_tensor* forward_silu(GGMLRunnerContext* ctx, ggml_tensor* x,
                              bool inplace = false) {
        ggml_tensor* w = nullptr;
        ggml_tensor* b = nullptr;
        get_affine_params(ctx, &w, &b);
        if (ctx->backend != nullptr && w != nullptr && b != nullptr &&
            w->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 &&
            ggml_nelements(w) == x->ne[2] && ggml_nelements(b) == x->ne[2]) {
            ggml_tensor* out = inplace
                                   ? ggml_group_norm_affine_silu_inplace(ctx->ggml_ctx, x, w, b, num_groups, eps)
                                   : ggml_group_norm_affine_silu(ctx->ggml_ctx, x, w, b, num_groups, eps);
            if (ggml_backend_supports_op(ctx->backend, out)) {
                return out;
            }
        }

        x = ggml_ext_group_norm(ctx->ggml_ctx, x, w, b, num_groups, eps, inplace, ctx->backend);
        return ggml_ext_silu_inplace(ctx->ggml_ctx, x, ctx->backend);
    }
};

class GroupNorm32 : public GroupNorm {
public:
    GroupNorm32(int64_t num_channels)
        : GroupNorm(32, num_channels, 1e-06f) {}
};

class RMSNorm : public UnaryBlock {
protected:
    int64_t hidden_size;
    float eps;
    bool elementwise_affine;
    std::string prefix;

    void init_params(ggml_context* ctx, const String2TensorStorage& tensor_storage_map = {}, std::string prefix = "") override {
        this->prefix = prefix;
        if (!elementwise_affine) {
            return;
        }
        enum ggml_type wtype = GGML_TYPE_F32;
        params["weight"]     = ggml_new_tensor_1d(ctx, wtype, hidden_size);
    }

public:
    RMSNorm(int64_t hidden_size,
            float eps               = 1e-06f,
            bool elementwise_affine = true)
        : hidden_size(hidden_size),
          eps(eps),
          elementwise_affine(elementwise_affine) {}

    ggml_tensor* forward(GGMLRunnerContext* ctx, ggml_tensor* x) override {
        if (!elementwise_affine) {
            return ggml_rms_norm(ctx->ggml_ctx, x, eps);
        }
        ggml_tensor* w = params["weight"];
        if (ctx->weight_adapter) {
            w = ctx->weight_adapter->patch_weight(ctx->ggml_ctx, ctx->backend, w, prefix + "weight");
        }
        x = ggml_rms_norm(ctx->ggml_ctx, x, eps);
        x = ggml_mul_inplace(ctx->ggml_ctx, x, w);
        return x;
    }

    // nightmare (dit/164): the weight as try_forward_rope uses it, for a projection that norms its own output
    ggml_tensor* rope_weight(GGMLRunnerContext* ctx) {
        ggml_tensor* w = params["weight"];
        return ctx->weight_adapter ? ctx->weight_adapter->patch_weight(ctx->ggml_ctx, ctx->backend, w, prefix + "weight") : w;
    }
    float epsilon() const { return eps; }

    ggml_tensor* try_forward_rope(GGMLRunnerContext* ctx, ggml_tensor* x, ggml_tensor* theta, bool interleaved = true, bool f16_out = false) {
        if (ctx->backend == nullptr) {
            return nullptr;
        }
        ggml_tensor* w = params["weight"];
        if (ctx->weight_adapter) {
            w = ctx->weight_adapter->patch_weight(ctx->ggml_ctx, ctx->backend, w, prefix + "weight");
        }
        if (!qknorm_rope_inputs_ok(x, w, theta)) {
            return nullptr;
        }
        if (!interleaved) {
            // Native split-half rotation (dit/119) skips the permutation on HTP.
            if (sd_backend_is(ctx->backend, "HTP")) {
                if (auto* out = try_qknorm_rope(ctx, x, w, theta, eps, true, f16_out)) {
                    return out;
                }
            }
            // Backends limited to adjacent pairs can instead apply
            // the same channel permutation to Q, K and their affine weights;
            // attention scores are invariant under this shared permutation.
            if (x->ne[0] % 2 != 0 || x->ne[3] != 1 || x->nb[0] != ggml_element_size(x)) {
                return nullptr;
            }
            auto c           = ctx->ggml_ctx;
            const auto d     = x->ne[0];
            const auto heads = x->ne[1];
            const auto len   = x->ne[2];
            x = ggml_view_4d(c, x, d / 2, 2, heads, len, d / 2 * x->nb[0], x->nb[1], x->nb[2], 0);
            x = ggml_reshape_4d(c, ggml_cont(c, ggml_permute(c, x, 1, 0, 2, 3)), d, heads, len, 1);
            w = ggml_reshape_1d(c, ggml_cont(c, ggml_transpose(c, ggml_reshape_2d(c, w, d / 2, 2))), d);
        }
        return try_qknorm_rope(ctx, x, w, theta, eps, false, f16_out);
    }
};

class MultiheadAttention : public GGMLBlock {
protected:
    int64_t embed_dim;
    int64_t n_head;
    bool proj_in;
    std::string q_proj_name;
    std::string k_proj_name;
    std::string v_proj_name;
    std::string in_proj_name;
    std::string out_proj_name;

public:
    MultiheadAttention(int64_t embed_dim,
                       int64_t n_head,
                       bool qkv_proj_bias        = true,
                       bool out_proj_bias        = true,
                       bool proj_in              = false,
                       std::string q_proj_name   = "q_proj",
                       std::string k_proj_name   = "k_proj",
                       std::string v_proj_name   = "v_proj",
                       std::string in_proj_name  = "in_proj",
                       std::string out_proj_name = "out_proj")
        : embed_dim(embed_dim),
          n_head(n_head),
          proj_in(proj_in),
          q_proj_name(q_proj_name),
          k_proj_name(k_proj_name),
          v_proj_name(v_proj_name),
          in_proj_name(in_proj_name),
          out_proj_name(out_proj_name) {
        if (proj_in) {
            blocks[in_proj_name] = std::shared_ptr<GGMLBlock>(new Linear(embed_dim, embed_dim * 3, qkv_proj_bias));
        } else {
            blocks[q_proj_name] = std::shared_ptr<GGMLBlock>(new Linear(embed_dim, embed_dim, qkv_proj_bias));
            blocks[k_proj_name] = std::shared_ptr<GGMLBlock>(new Linear(embed_dim, embed_dim, qkv_proj_bias));
            blocks[v_proj_name] = std::shared_ptr<GGMLBlock>(new Linear(embed_dim, embed_dim, qkv_proj_bias));
        }
        blocks[out_proj_name] = std::shared_ptr<GGMLBlock>(new Linear(embed_dim, embed_dim, out_proj_bias));
    }

    // x: [N, n_token, embed_dim]
    ggml_tensor* forward(GGMLRunnerContext* ctx,
                         ggml_tensor* x,
                         ggml_tensor* mask = nullptr) {
        auto out_proj = std::dynamic_pointer_cast<Linear>(blocks[out_proj_name]);

        ggml_tensor* q;
        ggml_tensor* k;
        ggml_tensor* v;
        if (proj_in) {
            auto in_proj = std::dynamic_pointer_cast<Linear>(blocks[in_proj_name]);
            auto qkv     = in_proj->forward(ctx, x);
            auto qkv_vec = split_qkv(ctx->ggml_ctx, qkv);
            q            = qkv_vec[0];
            k            = qkv_vec[1];
            v            = qkv_vec[2];
        } else {
            auto q_proj = std::dynamic_pointer_cast<Linear>(blocks[q_proj_name]);
            auto k_proj = std::dynamic_pointer_cast<Linear>(blocks[k_proj_name]);
            auto v_proj = std::dynamic_pointer_cast<Linear>(blocks[v_proj_name]);

            q = q_proj->forward(ctx, x);
            k = k_proj->forward(ctx, x);
            v = v_proj->forward(ctx, x);
        }

        x = ggml_ext_attention_ext(ctx, q, k, v, n_head, mask, false);  // [N, n_token, embed_dim]

        x = out_proj->forward(ctx, x);  // [N, n_token, embed_dim]
        return x;
    }
};

#endif  // __SD_MODEL_COMMON_GGML_BLOCK_HPP__
