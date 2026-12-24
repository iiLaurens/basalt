// include/basalt/freeweight/projection.hpp - runtime orthogonal subspace projection and layer-output capture hook.
#pragma once

#include "basalt/freeweight/options.hpp"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::freeweight {

/// Canonical IEEE-754 bit pattern for a control-vector scale (`-0.0f` normalized to `+0.0f`).
inline uint32_t scale_key(float s) {
    if (s == 0.0f) s = 0.0f;
    uint32_t bits = 0;
    std::memcpy(&bits, &s, sizeof(bits));
    return bits;
}

/// Fast-path state flags checked inline by models before calling into projection.cu.
/// Both stay false when FreeWeights is inactive, making the model hook a single predicted-not-taken branch.
namespace detail {
inline std::atomic<bool> g_loaded{false};
inline std::atomic<bool> g_capturing{false};
}  // namespace detail

inline bool loaded() { return detail::g_loaded.load(std::memory_order_relaxed); }
inline bool capturing() { return detail::g_capturing.load(std::memory_order_relaxed); }

/// True if layer `layer` needs either capture or projection right now.
/// Models with deferred residual writes (e.g. folded stream_step) check this before flushing their pending write.
bool needs_layer(int64_t layer);

/// True if a loaded projection map has an active non-zero basis on `layer`.
bool covers(int64_t layer);

/// Upload a per-layer orthonormalized direction table `dirs` ([n_layers][n_dir][n_embd]) and `active` ([n_layers])
/// to every device in `device_ids` (or the current device if `device_ids` is empty). Starts enabled.
bool upload(
    const std::vector<float>& dirs,
    const std::vector<uint8_t>& active,
    int32_t n_layers,
    int32_t n_embd,
    int32_t n_dir,
    Mode mode,
    float scale,
    int32_t first,
    int32_t last,
    const std::vector<int>& device_ids,
    std::string& err);

/// Free all device tables and disable runtime projection.
void unload();

/// Per-request toggle (between requests). Synchronizes devices that hold tables when the state changes.
void set_enabled(bool on);
bool enabled();

/// Per-request scale update (between requests). Writes 4 bytes to each device's persistent scale slot without
/// invalidating captured CUDA graphs. Returns false if `s` is non-finite.
bool set_scale(float s);
bool set_default_scale(float s);
float current_scale();
float default_scale();
float startup_scale();
/// True if KV state computed with scale `s` may be read from or written to the binary disk cache.
bool scale_allows_disk(float s);

/// Summary counts of the currently loaded map (0 if unloaded).
struct StatusInfo {
    bool is_loaded = false;
    bool is_enabled = false;
    int32_t active_layers = 0;
    int32_t n_dir = 0;
    int32_t n_embd = 0;
    int32_t first = 0;
    int32_t last = -1;
    float scale = 1.0f;
    float default_scale = 1.0f;
    Mode mode = Mode::Project;
};
StatusInfo status();

/// Embedding width of the active projection or capture state (0 if neither is active).
int32_t active_n_embd();

/// Model layer hook: invoke right after layer `layer`'s FFN residual write completes.
/// `R` holds `T` token rows on the current CUDA device, each row having `n_streams` contiguous vectors of `n_embd`
/// floats separated by `row_stride_floats` floats between consecutive tokens (i.e. token `t`, stream `s` starts at
/// `R + t * row_stride_floats + s * n_embd`).
void on_layer_end_slow(int64_t layer, float* R, int64_t T, int64_t n_streams, int64_t row_stride_floats, void* stream);

inline void on_layer_end(int64_t layer, float* R, int64_t T, int64_t n_streams, int64_t row_stride_floats, void* stream) {
    if (!loaded() && !capturing()) return;
    on_layer_end_slow(layer, R, T, n_streams, row_stride_floats, stream);
}

/// Fused single-pass PDL kernel for single-stream models whose layer end is followed by RMSNorm + BF16 pack
/// (and/or FP32 normed output `xn`): projects `R` ([T][n_embd]) in-place when `layer` is covered and enabled,
/// and computes `rms(R) * next_w` into `act_bf16` (if non-null) and `xn_f32` (if non-null) in one register pass.
void on_layer_end_norm_pack(
    int64_t layer,
    float* R,
    int64_t T,
    const float* next_w,
    float eps,
    void* act_bf16,
    float* xn_f32,
    void* stream);

// ---- Extraction-time activation capture (zero extra VRAM; uses mapped pinned host buffer) ----

bool capture_prepare(int32_t n_layers, int32_t n_embd, int32_t max_samples, std::string& err);

/// Arm capture for one prompt: records the stream-averaged residual at each absolute token index in `token_positions`.
void capture_arm(const std::vector<int32_t>& token_positions, bool record_order);

/// Synchronize participating device(s) and copy captured [n_layers, n_samples, n_embd] activations to `out_acts`.
bool capture_collect(std::vector<float>& out_acts, std::vector<int32_t>& out_order, std::string& err);

/// Release capture buffers and clear the capturing flag.
void capture_finish();

}  // namespace basalt::freeweight
