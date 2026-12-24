// src/freeweight/projection.cu - fused multi-direction orthogonal subspace projection and layer-output capture kernels.
#include "basalt/freeweight/projection.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace basalt::freeweight {
namespace {

constexpr int kThreads = 512;
constexpr int kMaxRegK = 16;   // fast single-pass register path up to n_embd = 8192
constexpr int kFastDir = 8;    // fast multi-direction unrolled path up to n_dir = 8
constexpr int kDevices = 64;

struct DevTables {
    float* dir = nullptr;     // [n_layers, n_dir, n_embd]
    float* scale = nullptr;   // persistent device float: 0.0f = stock passthrough, else projection scale
};

struct State {
    DevTables dev[kDevices];
    std::vector<uint8_t> active;
    int32_t n_layers = 0;
    int32_t n_embd = 0;
    int32_t n_dir = 0;
    int32_t first = 0;
    int32_t last = -1;
    int32_t active_count = 0;
    float scale = 1.0f;
    float default_scale = 1.0f;
    float startup_scale = 1.0f;
    Mode mode = Mode::Project;
    bool on_host = false;
};

struct CaptureState {
    float* host_buf = nullptr;   // mapped pinned [n_layers, max_samples, n_embd]
    int32_t n_layers = 0;
    int32_t n_embd = 0;
    int32_t max_samples = 0;
    bool record_order = false;
    std::vector<int32_t> target_pos;
    std::vector<int64_t> layer_cursor;   // cumulative tokens seen per layer for current prompt
    std::vector<uint8_t> order_seen;
    std::vector<int32_t> visit_order;
    std::vector<uint8_t> used_dev;       // CUDA devices touched during current prompt
};

State g_st;
CaptureState g_cap;

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(0xffffffffu, val, off);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = val;
    __syncthreads();
    if (threadIdx.x < 32) {
        float p = threadIdx.x < (kThreads / 32) ? smem[threadIdx.x] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffffu, p, off);
        if (threadIdx.x == 0) smem[0] = p;
    }
    __syncthreads();
    return smem[0];
}

// Fast register-resident multi-direction kernel for n_embd <= 8192 and n_dir <= 8:
// one read of x, all n_dir dot products in registers, one write of x. PDL-pipelined on Blackwell.
__global__ void __launch_bounds__(kThreads) project_fast_kernel(
    float* __restrict__ R,
    const float* __restrict__ layer_dir,
    const float* __restrict__ scale_ptr,
    int mode,
    int n_embd,
    int n_dir,
    int64_t row_stride) {
    basalt::kernels::pdl_wait();
    basalt::kernels::pdl_launch_dependents();
    const float scale = (scale_ptr != nullptr) ? *scale_ptr : 0.0f;
    if (scale == 0.0f) return;
    const int64_t t = blockIdx.x;
    const int c = blockIdx.y;
    float* r = R + t * row_stride + (int64_t) c * n_embd;

    if (mode == (int) Mode::Add) {
        for (int d = threadIdx.x; d < n_embd; d += kThreads) {
            r[d] = fmaf(scale, layer_dir[d], r[d]);
        }
        return;
    }

    float x[kMaxRegK];
    float dots[kFastDir];
#pragma unroll
    for (int j = 0; j < kFastDir; ++j) dots[j] = 0.0f;

#pragma unroll
    for (int k = 0; k < kMaxRegK; ++k) {
        const int d = threadIdx.x + k * kThreads;
        if (d < n_embd) {
            const float xv = r[d];
            x[k] = xv;
            for (int j = 0; j < n_dir; ++j) {
                dots[j] = fmaf(xv, layer_dir[(int64_t) j * n_embd + d], dots[j]);
            }
        }
    }

    __shared__ float smem[kThreads / 32];
    __shared__ float coeffs[kFastDir];
    for (int j = 0; j < n_dir; ++j) {
        float tot = block_reduce_sum(dots[j], smem);
        if (threadIdx.x == 0) {
            if (mode == (int) Mode::ProjectPos && tot < 0.0f) tot = 0.0f;
            coeffs[j] = tot * scale;
        }
        __syncthreads();
    }

#pragma unroll
    for (int k = 0; k < kMaxRegK; ++k) {
        const int d = threadIdx.x + k * kThreads;
        if (d < n_embd) {
            float xv = x[k];
            for (int j = 0; j < n_dir; ++j) {
                xv = fmaf(-coeffs[j], layer_dir[(int64_t) j * n_embd + d], xv);
            }
            r[d] = xv;
        }
    }
}

// Fused single-pass PDL kernel: optional projection on R ([T][n_embd]) + RMSNorm(R, next_w, eps) -> act_bf16 / xn.
// Preloads next_w into registers before pdl_wait() so weight loads overlap with the previous kernel's tail.
__global__ void __launch_bounds__(kThreads) project_norm_pack_fast_kernel(
    float* __restrict__ R,
    const float* __restrict__ layer_dir,
    const float* __restrict__ scale_ptr,
    int mode,
    int n_embd,
    int n_dir,
    const float* __restrict__ next_w,
    float eps,
    uint16_t* __restrict__ act_bf16,
    float* __restrict__ xn_f32) {
    basalt::kernels::pdl_wait();
    basalt::kernels::pdl_launch_dependents();
    const float scale = (scale_ptr != nullptr) ? *scale_ptr : 0.0f;
    const bool steer = (layer_dir != nullptr && scale != 0.0f);
    float nw[kMaxRegK];
#pragma unroll
    for (int k = 0; k < kMaxRegK; ++k) {
        const int d = threadIdx.x + k * kThreads;
        nw[k] = (d < n_embd && next_w != nullptr) ? next_w[d] : 0.0f;
    }

    const int64_t t = blockIdx.x;
    float* r = R + t * (int64_t) n_embd;
    float x[kMaxRegK];
    float dots[kFastDir];
#pragma unroll
    for (int j = 0; j < kFastDir; ++j) dots[j] = 0.0f;

    __shared__ float smem[kThreads / 32];
    float ss = 0.0f;

    if (steer && mode != (int) Mode::Add) {
#pragma unroll
        for (int k = 0; k < kMaxRegK; ++k) {
            const int d = threadIdx.x + k * kThreads;
            if (d < n_embd) {
                const float xv = r[d];
                x[k] = xv;
                for (int j = 0; j < n_dir; ++j) {
                    dots[j] = fmaf(xv, layer_dir[(int64_t) j * n_embd + d], dots[j]);
                }
            }
        }
        __shared__ float coeffs[kFastDir];
        for (int j = 0; j < n_dir; ++j) {
            float tot = block_reduce_sum(dots[j], smem);
            if (threadIdx.x == 0) {
                if (mode == (int) Mode::ProjectPos && tot < 0.0f) tot = 0.0f;
                coeffs[j] = tot * scale;
            }
            __syncthreads();
        }
#pragma unroll
        for (int k = 0; k < kMaxRegK; ++k) {
            const int d = threadIdx.x + k * kThreads;
            if (d < n_embd) {
                float xv = x[k];
                for (int j = 0; j < n_dir; ++j) {
                    xv = fmaf(-coeffs[j], layer_dir[(int64_t) j * n_embd + d], xv);
                }
                x[k] = xv;
                r[d] = xv;
                ss = fmaf(xv, xv, ss);
            }
        }
    } else if (steer) {
#pragma unroll
        for (int k = 0; k < kMaxRegK; ++k) {
            const int d = threadIdx.x + k * kThreads;
            if (d < n_embd) {
                const float xv = fmaf(scale, layer_dir[d], r[d]);
                x[k] = xv;
                r[d] = xv;
                ss = fmaf(xv, xv, ss);
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < kMaxRegK; ++k) {
            const int d = threadIdx.x + k * kThreads;
            if (d < n_embd) {
                const float xv = r[d];
                x[k] = xv;
                ss = fmaf(xv, xv, ss);
            }
        }
    }

    if (next_w == nullptr) return;
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem) / (float) n_embd + eps);
#pragma unroll
    for (int k = 0; k < kMaxRegK; ++k) {
        const int d = threadIdx.x + k * kThreads;
        if (d < n_embd) {
            const float v = x[k] * inv_rms * nw[k];
            if (act_bf16 != nullptr) act_bf16[t * (int64_t) n_embd + d] = basalt::kernels::bf16_from_f32(v);
            if (xn_f32 != nullptr) xn_f32[t * (int64_t) n_embd + d] = v;
        }
    }
}

// General fallback kernel for arbitrary n_embd (> 8192) or n_dir (> 8).
__global__ void __launch_bounds__(kThreads) project_general_kernel(
    float* __restrict__ R,
    const float* __restrict__ layer_dir,
    const float* __restrict__ scale_ptr,
    int mode,
    int n_embd,
    int n_dir,
    int64_t row_stride) {
    basalt::kernels::pdl_wait();
    basalt::kernels::pdl_launch_dependents();
    const float scale = (scale_ptr != nullptr) ? *scale_ptr : 0.0f;
    if (scale == 0.0f) return;
    const int64_t t = blockIdx.x;
    const int c = blockIdx.y;
    float* r = R + t * row_stride + (int64_t) c * n_embd;

    if (mode == (int) Mode::Add) {
        for (int d = threadIdx.x; d < n_embd; d += kThreads) {
            r[d] = fmaf(scale, layer_dir[d], r[d]);
        }
        return;
    }

    __shared__ float smem[kThreads / 32];
    // Directions are orthonormal (D^T D = I), so sequential updates x <- x - s*(x.d_j)*d_j are algebraically identical
    // to simultaneous x <- x - s*sum_j (x.d_j)*d_j (and also exact for ProjectPos because d_j are orthogonal).
    for (int j = 0; j < n_dir; ++j) {
        const float* dj = layer_dir + (int64_t) j * n_embd;
        float dot = 0.0f;
        for (int d = threadIdx.x; d < n_embd; d += kThreads) {
            dot = fmaf(r[d], dj[d], dot);
        }
        float tot = block_reduce_sum(dot, smem);
        if (mode == (int) Mode::ProjectPos && tot < 0.0f) tot = 0.0f;
        const float c_j = tot * scale;
        if (c_j != 0.0f) {
            for (int d = threadIdx.x; d < n_embd; d += kThreads) {
                r[d] = fmaf(-c_j, dj[d], r[d]);
            }
        }
        __syncthreads();
    }
}

// Capture kernel: averages `n_streams` residual streams for a single local token row `local_tok` into mapped pinned `dst`.
__global__ void capture_row_mean_kernel(
    const float* __restrict__ R,
    int64_t local_tok,
    int64_t row_stride,
    int n_streams,
    int n_embd,
    float* __restrict__ dst) {
    const float inv_s = 1.0f / (float) n_streams;
    const float* base = R + local_tok * row_stride;
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < n_embd; d += gridDim.x * blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < n_streams; ++s) {
            acc += base[(int64_t) s * n_embd + d];
        }
        dst[d] = acc * inv_s;
    }
}

void free_all_devices() {
    int prev = 0;
    const bool have_prev = (cudaGetDevice(&prev) == cudaSuccess);
    const float zero = 0.0f;
    for (int d = 0; d < kDevices; ++d) {
        if (g_st.dev[d].dir == nullptr && g_st.dev[d].scale == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        if (g_st.dev[d].scale != nullptr) {
            // Keep the 4-byte device slot allocated so any previously captured CUDA graph sees 0.0f safely.
            (void) core::device_copy(g_st.dev[d].scale, &zero, sizeof(float), cudaMemcpyHostToDevice);
        }
        if (g_st.dev[d].dir != nullptr) {
            cudaFree(g_st.dev[d].dir);
            g_st.dev[d].dir = nullptr;
        }
    }
    if (have_prev) cudaSetDevice(prev);
}

bool upload_to_device(int dev, const std::vector<float>& dirs, float scale, std::string& err) {
    if (dev < 0 || dev >= kDevices) {
        err = "freeweight: invalid CUDA device index";
        return false;
    }
    if (g_st.dev[dev].dir != nullptr) return true;
    int prev = 0;
    cudaGetDevice(&prev);
    if (cudaSetDevice(dev) != cudaSuccess) {
        err = "freeweight: cannot select CUDA device " + std::to_string(dev);
        return false;
    }
    DevTables& t = g_st.dev[dev];
    const size_t bytes = dirs.size() * sizeof(float);
    const bool need_scale = (t.scale == nullptr);
    if (need_scale && cudaMalloc(&t.scale, sizeof(float)) != cudaSuccess) {
        t.scale = nullptr;
        cudaSetDevice(prev);
        err = "freeweight: device allocation failed on GPU " + std::to_string(dev);
        return false;
    }
    if (cudaMalloc(&t.dir, bytes) != cudaSuccess ||
        core::device_copy(t.dir, dirs.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        core::device_copy(t.scale, &scale, sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        if (t.dir != nullptr) {
            cudaFree(t.dir);
            t.dir = nullptr;
        }
        if (need_scale && t.scale != nullptr) {
            cudaFree(t.scale);
            t.scale = nullptr;
        }
        cudaSetDevice(prev);
        err = "freeweight: device allocation failed on GPU " + std::to_string(dev);
        return false;
    }
    cudaSetDevice(prev);
    return true;
}

}  // namespace

bool covers(int64_t layer) {
    return detail::g_loaded.load(std::memory_order_relaxed) &&
           layer >= g_st.first && layer <= g_st.last &&
           layer >= 0 && (size_t) layer < g_st.active.size() &&
           g_st.active[(size_t) layer] != 0;
}

bool needs_layer(int64_t layer) {
    if (detail::g_capturing.load(std::memory_order_relaxed)) {
        return layer >= 0 && layer < g_cap.n_layers;
    }
    return covers(layer);
}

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
    std::string& err) {
    if (n_layers <= 0 || n_embd <= 0 || n_dir <= 0) {
        err = "freeweight: invalid projection dimensions";
        return false;
    }
    const size_t expected = (size_t) n_layers * (size_t) n_dir * (size_t) n_embd;
    if (dirs.size() != expected || active.size() != (size_t) n_layers) {
        err = "freeweight: direction table size mismatch";
        return false;
    }

    unload();

    std::vector<int> devs = device_ids;
    if (devs.empty()) devs.push_back(cur_device());
    std::sort(devs.begin(), devs.end());
    devs.erase(std::unique(devs.begin(), devs.end()), devs.end());

    const float canon_scale = (scale == 0.0f) ? 0.0f : scale;
    if (!std::isfinite(canon_scale)) {
        err = "freeweight: non-finite scale";
        return false;
    }
    for (int d : devs) {
        if (!upload_to_device(d, dirs, canon_scale, err)) {
            free_all_devices();
            return false;
        }
    }

    g_st.active = active;
    g_st.n_layers = n_layers;
    g_st.n_embd = n_embd;
    g_st.n_dir = n_dir;
    g_st.first = std::max<int32_t>(1, first);
    g_st.last = (last > 0 && last < n_layers) ? last : (n_layers - 1);
    g_st.scale = canon_scale;
    g_st.default_scale = canon_scale;
    g_st.startup_scale = canon_scale;
    g_st.mode = mode;
    g_st.on_host = (canon_scale != 0.0f);
    g_st.active_count = 0;
    for (int32_t l = g_st.first; l <= g_st.last; ++l) {
        if (g_st.active[(size_t) l]) ++g_st.active_count;
    }
    detail::g_loaded.store(g_st.active_count > 0, std::memory_order_release);
    return true;
}

void unload() {
    detail::g_loaded.store(false, std::memory_order_release);
    free_all_devices();
    DevTables saved[kDevices];
    for (int d = 0; d < kDevices; ++d) saved[d].scale = g_st.dev[d].scale;
    g_st = State{};
    for (int d = 0; d < kDevices; ++d) g_st.dev[d].scale = saved[d].scale;
}

bool set_scale(float s) {
    if (!std::isfinite(s)) return false;
    if (s == 0.0f) s = 0.0f;
    if (!detail::g_loaded.load(std::memory_order_acquire)) return true;
    if (scale_key(s) == scale_key(g_st.scale)) return true;
    int prev = 0;
    const bool have_prev = (cudaGetDevice(&prev) == cudaSuccess);
    for (int d = 0; d < kDevices; ++d) {
        if (g_st.dev[d].scale == nullptr || g_st.dev[d].dir == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        core::device_copy(g_st.dev[d].scale, &s, sizeof(float), cudaMemcpyHostToDevice);
    }
    if (have_prev) cudaSetDevice(prev);
    g_st.scale = s;
    g_st.on_host = (s != 0.0f);
    return true;
}

bool set_default_scale(float s) {
    if (!std::isfinite(s)) return false;
    if (s == 0.0f) s = 0.0f;
    g_st.default_scale = s;
    return true;
}

float current_scale() {
    return detail::g_loaded.load(std::memory_order_relaxed) ? g_st.scale : 0.0f;
}

float default_scale() {
    return detail::g_loaded.load(std::memory_order_relaxed) ? g_st.default_scale : 0.0f;
}

float startup_scale() {
    return detail::g_loaded.load(std::memory_order_relaxed) ? g_st.startup_scale : 0.0f;
}

bool scale_allows_disk(float s) {
    if (!detail::g_loaded.load(std::memory_order_relaxed)) return true;
    if (s == 0.0f) return true;
    return scale_key(s) == scale_key(g_st.startup_scale);
}

void set_enabled(bool on) {
    if (!detail::g_loaded.load(std::memory_order_acquire)) return;
    (void) set_scale(on ? g_st.default_scale : 0.0f);
}

bool enabled() {
    return detail::g_loaded.load(std::memory_order_relaxed) && g_st.on_host;
}

StatusInfo status() {
    StatusInfo s;
    s.is_loaded = detail::g_loaded.load(std::memory_order_relaxed);
    s.is_enabled = s.is_loaded && g_st.on_host;
    s.active_layers = g_st.active_count;
    s.n_dir = g_st.n_dir;
    s.n_embd = g_st.n_embd;
    s.first = g_st.first;
    s.last = g_st.last;
    s.scale = g_st.scale;
    s.default_scale = g_st.default_scale;
    s.mode = g_st.mode;
    return s;
}

int32_t active_n_embd() {
    if (detail::g_capturing.load(std::memory_order_relaxed)) return g_cap.n_embd;
    if (detail::g_loaded.load(std::memory_order_relaxed)) return g_st.n_embd;
    return 0;
}

void on_layer_end_slow(int64_t layer, float* R, int64_t T, int64_t n_streams, int64_t row_stride_floats, void* stream) {
    if (R == nullptr || T < 1 || n_streams < 1) return;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);

    if (detail::g_capturing.load(std::memory_order_relaxed)) {
        if (layer >= 0 && layer < g_cap.n_layers && g_cap.host_buf != nullptr) {
            if (g_cap.record_order && !g_cap.order_seen[(size_t) layer]) {
                g_cap.order_seen[(size_t) layer] = 1;
                g_cap.visit_order.push_back((int32_t) layer);
            }
            const int64_t start = g_cap.layer_cursor[(size_t) layer];
            const int64_t end = start + T;
            g_cap.layer_cursor[(size_t) layer] = end;

            const int dev = cur_device();
            float* dev_base = nullptr;
            bool need_sync = false;
            const int blocks = (int) std::min<int64_t>(32, (g_cap.n_embd + kThreads - 1) / kThreads);
            for (size_t si = 0; si < g_cap.target_pos.size(); ++si) {
                const int64_t want = (int64_t) g_cap.target_pos[si];
                if (want < start || want >= end) continue;
                if (dev_base == nullptr) {
                    if (cudaHostGetDevicePointer(&dev_base, g_cap.host_buf, 0) != cudaSuccess) {
                        throw std::runtime_error("freeweight capture: cudaHostGetDevicePointer failed");
                    }
                }
                const size_t dst_off = ((size_t) layer * (size_t) g_cap.max_samples + si) * (size_t) g_cap.n_embd;
                capture_row_mean_kernel<<<blocks, kThreads, 0, cs>>>(
                    R, want - start, row_stride_floats, (int) n_streams, g_cap.n_embd, dev_base + dst_off);
                need_sync = true;
            }
            if (need_sync && dev >= 0 && (size_t) dev < g_cap.used_dev.size()) {
                g_cap.used_dev[(size_t) dev] = 1;
            }
        }
        // During calibration capture, do not project (we want stock activations).
        return;
    }

    if (!covers(layer)) return;
    const DevTables& t = g_st.dev[cur_device()];
    if (t.dir == nullptr) {
        throw std::runtime_error("freeweight: projection table is not uploaded on current CUDA device");
    }
    const float* layer_dir = t.dir + (size_t) layer * (size_t) g_st.n_dir * (size_t) g_st.n_embd;
    const dim3 grid((unsigned) T, (unsigned) n_streams);
    if (g_st.n_embd <= kThreads * kMaxRegK && g_st.n_dir <= kFastDir) {
        basalt::kernels::launch_pdl(project_fast_kernel, grid, dim3(kThreads), 0, cs,
                                    R, layer_dir, t.scale, (int) g_st.mode, g_st.n_embd, g_st.n_dir, row_stride_floats);
    } else {
        basalt::kernels::launch_pdl(project_general_kernel, grid, dim3(kThreads), 0, cs,
                                    R, layer_dir, t.scale, (int) g_st.mode, g_st.n_embd, g_st.n_dir, row_stride_floats);
    }
    if (cudaPeekAtLastError() != cudaSuccess) {
        throw std::runtime_error("freeweight: projection kernel launch failed");
    }
}

void on_layer_end_norm_pack(
    int64_t layer,
    float* R,
    int64_t T,
    const float* next_w,
    float eps,
    void* act_bf16,
    float* xn_f32,
    void* stream) {
    if (R == nullptr || T < 1) return;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int32_t embd = active_n_embd();

    // Capture path: record stock activations first, then run pure norm_pack via the fused kernel with layer_dir = nullptr.
    if (detail::g_capturing.load(std::memory_order_relaxed)) {
        on_layer_end_slow(layer, R, T, 1, embd, stream);
        if (next_w != nullptr && embd > 0 && embd <= kThreads * kMaxRegK) {
            basalt::kernels::launch_pdl(project_norm_pack_fast_kernel, dim3((unsigned) T), dim3(kThreads), 0, cs,
                                        R, (const float*) nullptr, (const float*) nullptr, 0, embd, 0,
                                        next_w, eps, static_cast<uint16_t*>(act_bf16), xn_f32);
            if (cudaPeekAtLastError() != cudaSuccess) {
                throw std::runtime_error("freeweight: norm_pack kernel launch failed");
            }
        }
        return;
    }

    const bool do_proj = covers(layer);
    const float* layer_dir = nullptr;
    const float* scale_ptr = nullptr;
    if (do_proj) {
        const DevTables& t = g_st.dev[cur_device()];
        if (t.dir == nullptr) {
            throw std::runtime_error("freeweight: projection table is not uploaded on current CUDA device");
        }
        layer_dir = t.dir + (size_t) layer * (size_t) g_st.n_dir * (size_t) g_st.n_embd;
        scale_ptr = t.scale;
    }

    if (embd > 0 && embd <= kThreads * kMaxRegK && (!do_proj || g_st.n_dir <= kFastDir)) {
        basalt::kernels::launch_pdl(project_norm_pack_fast_kernel, dim3((unsigned) T), dim3(kThreads), 0, cs,
                                    R, layer_dir, scale_ptr, (int) g_st.mode, embd, g_st.n_dir,
                                    next_w, eps, static_cast<uint16_t*>(act_bf16), xn_f32);
        if (cudaPeekAtLastError() != cudaSuccess) {
            throw std::runtime_error("freeweight: fused project_norm_pack launch failed");
        }
        return;
    }

    // Fallback for n_embd > 8192 or n_dir > 8.
    if (do_proj) on_layer_end_slow(layer, R, T, 1, embd, stream);
    throw std::runtime_error("freeweight: on_layer_end_norm_pack supports n_embd <= 8192 and n_dir <= 8");
}

bool capture_prepare(int32_t n_layers, int32_t n_embd, int32_t max_samples, std::string& err) {
    capture_finish();
    if (n_layers <= 0 || n_embd <= 0 || max_samples <= 0) {
        err = "freeweight capture: invalid dimensions";
        return false;
    }
    const size_t floats = (size_t) n_layers * (size_t) max_samples * (size_t) n_embd;
    void* ptr = nullptr;
    if (cudaHostAlloc(&ptr, floats * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        err = "freeweight capture: cudaHostAlloc failed (" + std::to_string((floats * 4) >> 20) + " MiB)";
        return false;
    }
    std::memset(ptr, 0, floats * sizeof(float));
    g_cap.host_buf = static_cast<float*>(ptr);
    g_cap.n_layers = n_layers;
    g_cap.n_embd = n_embd;
    g_cap.max_samples = max_samples;
    g_cap.layer_cursor.assign((size_t) n_layers, 0);
    g_cap.order_seen.assign((size_t) n_layers, 0);
    g_cap.used_dev.assign(kDevices, 0);
    g_cap.visit_order.clear();
    detail::g_capturing.store(true, std::memory_order_release);
    return true;
}

void capture_arm(const std::vector<int32_t>& token_positions, bool record_order) {
    g_cap.target_pos = token_positions;
    g_cap.record_order = record_order;
    std::fill(g_cap.layer_cursor.begin(), g_cap.layer_cursor.end(), 0);
    std::fill(g_cap.used_dev.begin(), g_cap.used_dev.end(), 0);
    if (record_order) {
        std::fill(g_cap.order_seen.begin(), g_cap.order_seen.end(), 0);
        g_cap.visit_order.clear();
    }
}

bool capture_collect(std::vector<float>& out_acts, std::vector<int32_t>& out_order, std::string& err) {
    if (!detail::g_capturing.load(std::memory_order_acquire) || g_cap.host_buf == nullptr) {
        err = "freeweight capture: not active";
        return false;
    }
    int prev = 0;
    const bool have_prev = (cudaGetDevice(&prev) == cudaSuccess);
    for (int d = 0; d < kDevices; ++d) {
        if (!g_cap.used_dev[(size_t) d]) continue;
        cudaSetDevice(d);
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            if (have_prev) cudaSetDevice(prev);
            err = std::string("freeweight capture: device sync failed: ") + cudaGetErrorString(e);
            return false;
        }
    }
    if (have_prev) cudaSetDevice(prev);

    const size_t n_samp = g_cap.target_pos.size();
    out_acts.resize((size_t) g_cap.n_layers * n_samp * (size_t) g_cap.n_embd);
    for (int32_t l = 0; l < g_cap.n_layers; ++l) {
        const float* src = g_cap.host_buf + (size_t) l * (size_t) g_cap.max_samples * (size_t) g_cap.n_embd;
        float* dst = out_acts.data() + (size_t) l * n_samp * (size_t) g_cap.n_embd;
        std::memcpy(dst, src, n_samp * (size_t) g_cap.n_embd * sizeof(float));
    }
    out_order = g_cap.visit_order;
    return true;
}

void capture_finish() {
    detail::g_capturing.store(false, std::memory_order_release);
    if (g_cap.host_buf != nullptr) {
        cudaFreeHost(g_cap.host_buf);
        g_cap.host_buf = nullptr;
    }
    g_cap = CaptureState{};
}

}  // namespace basalt::freeweight
