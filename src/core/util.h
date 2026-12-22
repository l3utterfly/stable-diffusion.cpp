#ifndef __SD_CORE_UTIL_H__
#define __SD_CORE_UTIL_H__

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/tensor.hpp"
#include "ggml-backend.h"
#include "stable-diffusion.h"

#ifndef __STATIC_INLINE__
#define __STATIC_INLINE__ static inline
#endif

#ifndef SD_UNUSED
#define SD_UNUSED(x) (void)(x)
#endif

#define SAFE_STR(s) ((s) ? (s) : "")
#define BOOL_STR(b) ((b) ? "true" : "false")

bool ends_with(const std::string& str, const std::string& ending);
bool starts_with(const std::string& str, const std::string& start);
bool contains(const std::string& str, const std::string& substr);

std::string sd_format(const char* fmt, ...);

void replace_all_chars(std::string& str, char target, char replacement);
std::string escape_newlines(const std::string& text);

int round_up_to(int value, int base);

bool file_exists(const std::string& filename);
bool is_directory(const std::string& path);

std::u32string utf8_to_utf32(const std::string& utf8_str);
std::string utf32_to_utf8(const std::u32string& utf32_str);
std::u32string unicode_value_to_utf32(int unicode_value);
// std::string sd_basename(const std::string& path);

sd_image_t tensor_to_sd_image(const sd::Tensor<float>& tensor, int frame_index = 0);

sd::Tensor<float> sd_image_to_tensor(sd_image_t image,
                                     int target_width  = -1,
                                     int target_height = -1,
                                     bool scale        = true);

sd::Tensor<float> clip_preprocess(const sd::Tensor<float>& image, int target_width, int target_height);

class MmapWrapper {
public:
    static std::unique_ptr<MmapWrapper> create(const std::string& filename, bool writable = false);

    virtual ~MmapWrapper() = default;

    MmapWrapper(const MmapWrapper&)            = delete;
    MmapWrapper& operator=(const MmapWrapper&) = delete;
    MmapWrapper(MmapWrapper&&)                 = delete;
    MmapWrapper& operator=(MmapWrapper&&)      = delete;

    const uint8_t* data() const { return static_cast<uint8_t*>(data_); }
    uint8_t* writable_data() { return static_cast<uint8_t*>(data_); }
    size_t size() const { return size_; }
    bool copy_data(void* buf, size_t n, size_t offset) const;

protected:
    MmapWrapper(void* data, size_t size)
        : data_(data), size_(size) {}
    void* data_  = nullptr;
    size_t size_ = 0;
};

std::string path_join(const std::string& p1, const std::string& p2);
std::vector<std::string> split_string(const std::string& str, char delimiter);

using KeyValueArgs = std::vector<std::pair<std::string, std::string>>;

KeyValueArgs parse_key_value_args(const char* args, const char* context = "key=value arg");
KeyValueArgs parse_key_value_args(const std::string& args, const char* context = "key=value arg");
bool parse_strict_float(const std::string& text, float& value);
bool parse_strict_int(const std::string& text, int& value);
bool parse_strict_bool(const std::string& text, bool& value);

void pretty_progress(int step, int steps, float time);
void pretty_bytes_progress(int step, int steps, uint64_t bytes_processed, float elapsed_seconds);

void log_printf(sd_log_level_t level, const char* file, int line, const char* format, ...);
void sd_ggml_log_callback(ggml_log_level level, const char* text, void*);
#ifdef SD_QUIET_LOGS
#define sd_trace_stage(...) ((void)0)
#else
void sd_trace_stage(const char* model, const char* stage);
#endif
void sd_set_sampling_callback(void (*callback)(bool, void*), void* data);
void sd_notify_sampling(bool active);

// Cancelling inside a step (FancyAI b0d2539). The generation on this thread installs its context's flag, so cancelling
// one context leaves the others alone. Graph segments and VAE tiles ask before they start, CPU graphs before each node and
// Hexagon graphs between op batches.
// SDCancelScope(nullptr) makes a stretch of work uncancellable: a LoRA merged halfway would leave broken weights.
using SDCancelFlag = std::atomic<sd_cancel_mode_t>;
class SDCancelScope {
    const SDCancelFlag* previous_;
    bool previous_may_poll_;

public:
    // may_poll: false on a helper thread, where the poll callback would run beside the generating thread's
    explicit SDCancelScope(const SDCancelFlag* flag, bool may_poll = true);
    ~SDCancelScope();
    SDCancelScope(const SDCancelScope&)            = delete;
    SDCancelScope& operator=(const SDCancelScope&) = delete;
};
const SDCancelFlag* sd_cancel_flag();
bool sd_cancelled();              // the flag alone
bool sd_poll_cancelled();         // asks the poll callback first, a few times a second at most
// For a host that only learns of a cancellation by asking: the callback calls sd_cancel_generation() itself.
void sd_set_cancel_poll_callback(void (*callback)(void*), void* data);
// True inside a progress callback that counts loaded tensors, which happens during sampling when weights are streamed.
bool sd_progress_counts_tensors();

ggml_type sd_type_to_ggml_type(sd_type_t sdtype);
bool validate_tensor_types(sd_type_t type, const char* tensor_type_rules);

std::string trim(const std::string& s);

std::vector<std::pair<std::string, float>> parse_prompt_attention(const std::string& text);
std::vector<std::pair<std::string, float>> split_quotation_attention(
    const std::vector<std::pair<std::string, float>>& parsed_attention);

sd_progress_cb_t sd_get_progress_callback();
void* sd_get_progress_callback_data();

void sd_begin_preview_pass(int total_steps);
sd_preview_cb_t sd_get_preview_callback();
void* sd_get_preview_callback_data();
preview_t sd_get_preview_mode();
int sd_get_preview_interval();
bool sd_should_preview_denoised();
bool sd_should_preview_noisy();

sd_graph_eval_callback_t sd_get_backend_eval_callback();
void* sd_get_backend_eval_callback_data();

// test if the backend is a specific one, e.g. "CUDA", "ROCm", "Vulkan" etc.
bool sd_backend_is(ggml_backend_t backend, const std::string& name);

#ifdef SD_QUIET_LOGS
#define LOG_DEBUG(...) ((void)0)
#define LOG_VERBOSE(...) ((void)0)
#define LOG_INFO(...) ((void)0)
#else
#define LOG_DEBUG(format, ...) log_printf(SD_LOG_DEBUG, __FILE__, __LINE__, format, ##__VA_ARGS__)
#define LOG_VERBOSE(format, ...) log_printf(SD_LOG_VERBOSE, __FILE__, __LINE__, format, ##__VA_ARGS__)
#define LOG_INFO(format, ...) log_printf(SD_LOG_INFO, __FILE__, __LINE__, format, ##__VA_ARGS__)
#endif
#define LOG_WARN(format, ...) log_printf(SD_LOG_WARN, __FILE__, __LINE__, format, ##__VA_ARGS__)
#define LOG_ERROR(format, ...) log_printf(SD_LOG_ERROR, __FILE__, __LINE__, format, ##__VA_ARGS__)
#endif  // __SD_CORE_UTIL_H__
