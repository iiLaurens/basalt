// tests/freeweight/freeweight_gpu_test.cpp - GPU parity tests for fused projection & multi-chunk capture kernels.
#include "basalt/freeweight/basis.hpp"
#include "basalt/freeweight/projection.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++g_fail;
    }
}

void run_project_case(int32_t E, int32_t K, int32_t T, int32_t S, basalt::freeweight::Mode mode, float scale) {
    constexpr int32_t L = 4;
    constexpr int32_t active_l = 2;

    std::vector<float> dirs((size_t) L * K * E, 0.0f);
    std::vector<uint8_t> active(L, 0);
    active[active_l] = 1;

    std::vector<float> raw(K * E);
    for (int32_t j = 0; j < K; ++j)
        for (int32_t i = 0; i < E; ++i)
            raw[j * E + i] = std::sin(0.13f * (float) ((j + 1) * (i + 3))) + 0.25f * std::cos(0.07f * (float) (i + j));
    basalt::freeweight::orthonormalize_layer(raw.data(), E, K, dirs.data() + (size_t) active_l * K * E);

    std::vector<float> h_in((size_t) T * S * E);
    for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = std::sin(0.037f * (float) (i + 1)) * 2.0f - 0.3f;

    // CPU reference
    std::vector<float> ref = h_in;
    const float* D = dirs.data() + (size_t) active_l * K * E;
    for (int32_t t = 0; t < T; ++t) {
        for (int32_t s = 0; s < S; ++s) {
            float* x = ref.data() + ((size_t) t * S + s) * E;
            if (mode == basalt::freeweight::Mode::Add) {
                for (int32_t i = 0; i < E; ++i) x[i] += scale * D[i];
            } else {
                std::vector<double> dots(K, 0.0);
                for (int32_t j = 0; j < K; ++j) {
                    for (int32_t i = 0; i < E; ++i) dots[j] += (double) x[i] * (double) D[j * E + i];
                    if (mode == basalt::freeweight::Mode::ProjectPos && dots[j] < 0.0) dots[j] = 0.0;
                }
                for (int32_t i = 0; i < E; ++i) {
                    double sub = 0.0;
                    for (int32_t j = 0; j < K; ++j) sub += dots[j] * (double) D[j * E + i];
                    x[i] = (float) ((double) x[i] - (double) scale * sub);
                }
            }
        }
    }

    std::string err;
    check(basalt::freeweight::upload(dirs, active, L, E, K, mode, scale, 1, L - 1, {}, err), "upload succeeds");

    float* d_buf = nullptr;
    check(cudaMalloc(&d_buf, h_in.size() * sizeof(float)) == cudaSuccess, "cudaMalloc");
    check(cudaMemcpy(d_buf, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D");

    basalt::freeweight::on_layer_end(active_l, d_buf, T, S, (int64_t) S * E, nullptr);
    check(cudaDeviceSynchronize() == cudaSuccess, "sync");

    std::vector<float> h_out(h_in.size());
    check(cudaMemcpy(h_out.data(), d_buf, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H");

    double max_err = 0.0;
    for (size_t i = 0; i < h_out.size(); ++i) max_err = std::max(max_err, std::fabs((double) h_out[i] - (double) ref[i]));
    check(max_err < 1e-4, "GPU projection matches CPU reference");

    // Disabled toggle leaves buffer untouched
    basalt::freeweight::set_enabled(false);
    check(cudaMemcpy(d_buf, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "H2D2");
    basalt::freeweight::on_layer_end(active_l, d_buf, T, S, (int64_t) S * E, nullptr);
    check(cudaDeviceSynchronize() == cudaSuccess, "sync2");
    check(cudaMemcpy(h_out.data(), d_buf, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H2");
    double toggle_err = 0.0;
    for (size_t i = 0; i < h_out.size(); ++i) toggle_err = std::max(toggle_err, std::fabs((double) h_out[i] - (double) h_in[i]));
    check(toggle_err == 0.0, "set_enabled(false) is bit-exact passthrough");

    cudaFree(d_buf);
    basalt::freeweight::unload();
}

void test_multichunk_capture() {
    constexpr int32_t L = 3;
    constexpr int32_t E = 128;
    constexpr int32_t S = 3;
    constexpr int32_t T_total = 20;
    std::string err;
    check(basalt::freeweight::capture_prepare(L, E, 4, err), "capture_prepare");
    basalt::freeweight::capture_arm({19, 10}, true);

    std::vector<float> all_h((size_t) T_total * S * E);
    for (int32_t t = 0; t < T_total; ++t)
        for (int32_t s = 0; s < S; ++s)
            for (int32_t d = 0; d < E; ++d)
                all_h[((size_t) t * S + s) * E + d] = (float) t * 10.0f + (float) s + (float) d * 0.01f;

    float* d_chunk = nullptr;
    check(cudaMalloc(&d_chunk, (size_t) 8 * S * E * sizeof(float)) == cudaSuccess, "malloc chunk");

    // Feed 20 tokens across 3 chunks: [0..8), [8..16), [16..20)
    const int chunks[3][2] = {{0, 8}, {8, 8}, {16, 4}};
    for (int c = 0; c < 3; ++c) {
        const int off = chunks[c][0], len = chunks[c][1];
        check(cudaMemcpy(d_chunk, all_h.data() + (size_t) off * S * E, (size_t) len * S * E * sizeof(float),
                         cudaMemcpyHostToDevice) == cudaSuccess, "H2D chunk");
        for (int32_t l = 0; l < L; ++l) {
            basalt::freeweight::on_layer_end(l, d_chunk, len, S, (int64_t) S * E, nullptr);
        }
    }

    std::vector<float> acts;
    std::vector<int32_t> order;
    check(basalt::freeweight::capture_collect(acts, order, err), "capture_collect");
    check(order.size() == 3 && order[0] == 0 && order[1] == 1 && order[2] == 2, "visit_order recorded");
    // Sample 0 is token 19, mean over S=3 streams (0,1,2 -> mean 1.0): 190 + 1 + 0.01*d
    // Sample 1 is token 10, mean over S=3 streams: 100 + 1 + 0.01*d
    for (int32_t l = 0; l < L; ++l) {
        const float* s0 = acts.data() + ((size_t) l * 2 + 0) * E;
        const float* s1 = acts.data() + ((size_t) l * 2 + 1) * E;
        for (int32_t d = 0; d < E; ++d) {
            check(std::fabs(s0[d] - (191.0f + 0.01f * (float) d)) < 1e-3f, "captured last token across chunks");
            check(std::fabs(s1[d] - (101.0f + 0.01f * (float) d)) < 1e-3f, "captured mid token across chunks");
        }
    }
    cudaFree(d_chunk);
    basalt::freeweight::capture_finish();
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::cout << "freeweight_gpu_test: no CUDA device, skipping\n";
        return 0;
    }
    run_project_case(3072, 3, 5, 3, basalt::freeweight::Mode::Project, 0.85f);
    run_project_case(3072, 3, 4, 3, basalt::freeweight::Mode::ProjectPos, 1.0f);
    run_project_case(5120, 3, 3, 1, basalt::freeweight::Mode::Project, 1.0f);   // general path (> 4096)
    run_project_case(1024, 1, 2, 4, basalt::freeweight::Mode::Add, 0.5f);
    test_multichunk_capture();
    if (g_fail == 0) {
        std::cout << "freeweight_gpu_test: PASS\n";
        return 0;
    }
    std::cerr << "freeweight_gpu_test: " << g_fail << " failure(s)\n";
    return 1;
}
