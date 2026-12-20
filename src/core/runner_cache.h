#ifndef __SD_CORE_RUNNER_CACHE_H__
#define __SD_CORE_RUNNER_CACHE_H__

#include <map>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "ggml-backend.h"

namespace sd::ggml_graph_cut {
    struct Segment;
}

namespace sd {
    struct CachedTensor {
        ggml_context* context        = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
        ggml_tensor* tensor          = nullptr;
        ~CachedTensor();
        static std::unique_ptr<CachedTensor> allocate(ggml_backend_t backend, const std::string& name, ggml_tensor* source);
        static std::unique_ptr<CachedTensor> copy(ggml_backend_t backend,
                                                  const std::string& name,
                                                  ggml_tensor* source,
                                                  ggml_status& status,
                                                  std::vector<std::unique_ptr<CachedTensor>>& spares);
        // nightmare (dit/064): true when this entry can take `source` in place (same type, shape, strides).
        bool fits(const ggml_tensor* source) const;
        void fill(ggml_tensor* source);
    };
    using CachedTensors = std::map<std::string, std::unique_ptr<CachedTensor>>;

    class RunnerCache {
        ggml_backend_t backend_;
        CachedTensors committed_;
        CachedTensors pending_;
        std::map<std::string, ggml_tensor*> outputs_;
        // nightmare (dit/064): entries replaced at the last graph_end, for this graph's captures of the same shape
        // (a streaming runner rewrites the same slots every call: FlashVSR's K/V slices, 60 a chunk). Unused ones are
        // freed at the next graph_end, so the peak stays what it was.
        std::vector<std::unique_ptr<CachedTensor>> spare_;

    public:
        explicit RunnerCache(ggml_backend_t backend)
            : backend_(backend) {}
        RunnerCache(const RunnerCache&)            = delete;
        RunnerCache& operator=(const RunnerCache&) = delete;

        ggml_tensor* get(const std::string& name) const;
        void stage(const std::string& name, ggml_tensor* tensor);
        const std::map<std::string, ggml_tensor*>& outputs() const { return outputs_; }
        size_t pending_bytes(ggml_cgraph* graph) const;
        size_t resident_bytes(ggml_backend_dev_t device) const;
        bool empty() const { return committed_.empty(); }
        ggml_status capture(ggml_cgraph* graph);
        void graph_end(bool success);
        void clear();
    };

    class GraphCutTensorCache {
        ggml_backend_t backend_;
        CachedTensors tensors_;
        // nightmare (dit/064): pruned entries kept for the next capture of the same shape. A streamed DiT captures
        // every segment's output, the same shape each time; a fresh entry was a new backend buffer (on Hexagon an
        // rpcmem allocation and a DSP mapping) and the pruned one was freed.
        std::vector<std::unique_ptr<CachedTensor>> spare_;

    public:
        explicit GraphCutTensorCache(ggml_backend_t backend)
            : backend_(backend) {}
        ggml_tensor* get(const std::string& name) const;
        size_t resident_bytes(ggml_backend_dev_t device) const;
        size_t estimate_output_bytes(ggml_cgraph* graph,
                                     const ggml_graph_cut::Segment& segment) const;
        static bool can_bind_output(ggml_backend_t backend, const ggml_tensor* tensor);
        bool bind_outputs(const std::unordered_set<const ggml_tensor*>& outputs);
        ggml_status capture(ggml_cgraph* graph, const ggml_graph_cut::Segment& segment, const char* log_desc);
        void prune(const std::unordered_set<std::string>& keep_names);
        void clear() {
            tensors_.clear();
            spare_.clear();
        }
    };
}

#endif  // __SD_CORE_RUNNER_CACHE_H__
