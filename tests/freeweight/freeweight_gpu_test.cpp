// tests/freeweight/freeweight_gpu_test.cpp - GPU parity tests for fused projection & multi-chunk capture kernels.
#include "basalt/freeweight/basis.hpp"
#include "basalt/freeweight/projection.hpp"
#include "basalt/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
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

void test_fused_norm_pack() {
    constexpr int32_t L = 4, active_l = 2, E = 6656, K = 3, T = 3;
    constexpr float eps = 1e-5f, scale = 0.85f;
    std::vector<float> dirs((size_t) L * K * E, 0.0f);
    std::vector<uint8_t> active(L, 0);
    active[active_l] = 1;

    std::vector<float> raw((size_t) K * E);
    for (int32_t j = 0; j < K; ++j)
        for (int32_t i = 0; i < E; ++i)
            raw[(size_t) j * E + i] = std::sin(0.09f * (float) ((j + 1) * (i + 2)));
    basalt::freeweight::orthonormalize_layer(raw.data(), E, K, dirs.data() + (size_t) active_l * K * E);

    std::vector<float> h_x((size_t) T * E), h_w(E);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(0.031f * (float) (i + 1)) * 1.5f;
    for (int32_t i = 0; i < E; ++i) h_w[i] = 0.7f + 0.3f * std::cos(0.05f * (float) i);

    std::vector<float> ref_x = h_x, ref_xn((size_t) T * E);
    std::vector<uint16_t> ref_act((size_t) T * E);
    const float* D = dirs.data() + (size_t) active_l * K * E;
    for (int32_t t = 0; t < T; ++t) {
        float* x = ref_x.data() + (size_t) t * E;
        double dots[K] = {};
        for (int32_t j = 0; j < K; ++j)
            for (int32_t i = 0; i < E; ++i) dots[j] += (double) x[i] * (double) D[(size_t) j * E + i];
        double ss = 0.0;
        for (int32_t i = 0; i < E; ++i) {
            double sub = 0.0;
            for (int32_t j = 0; j < K; ++j) sub += dots[j] * (double) D[(size_t) j * E + i];
            x[i] = (float) ((double) x[i] - (double) scale * sub);
            ss += (double) x[i] * (double) x[i];
        }
        const float inv = 1.0f / std::sqrt((float) (ss / (double) E) + eps);
        for (int32_t i = 0; i < E; ++i) {
            const float v = x[i] * inv * h_w[i];
            ref_xn[(size_t) t * E + i] = v;
            ref_act[(size_t) t * E + i] = basalt::kernels::bf16_from_f32(v);
        }
    }

    std::string err;
    check(basalt::freeweight::upload(dirs, active, L, E, K, basalt::freeweight::Mode::Project, scale, 1, L - 1, {}, err),
          "fused norm_pack upload");
    float *d_x = nullptr, *d_w = nullptr, *d_xn = nullptr;
    uint16_t* d_act = nullptr;
    check(cudaMalloc(&d_x, h_x.size() * 4) == cudaSuccess, "malloc x");
    check(cudaMalloc(&d_w, h_w.size() * 4) == cudaSuccess, "malloc w");
    check(cudaMalloc(&d_xn, h_x.size() * 4) == cudaSuccess, "malloc xn");
    check(cudaMalloc(&d_act, h_x.size() * 2) == cudaSuccess, "malloc act");
    check(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "H2D x");
    check(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess, "H2D w");

    basalt::freeweight::on_layer_end_norm_pack(active_l, d_x, T, d_w, eps, d_act, d_xn, nullptr);
    check(cudaDeviceSynchronize() == cudaSuccess, "sync fused");

    std::vector<float> got_x(h_x.size()), got_xn(h_x.size());
    std::vector<uint16_t> got_act(h_x.size());
    check(cudaMemcpy(got_x.data(), d_x, h_x.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H x");
    check(cudaMemcpy(got_xn.data(), d_xn, h_x.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H xn");
    check(cudaMemcpy(got_act.data(), d_act, h_x.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H act");

    double err_x = 0.0, err_xn = 0.0;
    for (size_t i = 0; i < h_x.size(); ++i) {
        err_x = std::max(err_x, std::fabs((double) got_x[i] - (double) ref_x[i]));
        err_xn = std::max(err_xn, std::fabs((double) got_xn[i] - (double) ref_xn[i]));
    }
    check(err_x < 1e-4, "fused norm_pack projected x matches CPU reference");
    check(err_xn < 1e-4, "fused norm_pack xn matches CPU reference");
    // Verify BF16 act matches within 1 ULP of bf16
    int bad_bf16 = 0;
    for (size_t i = 0; i < h_x.size(); ++i) {
        if (std::abs((int) got_act[i] - (int) ref_act[i]) > 1) ++bad_bf16;
    }
    check(bad_bf16 == 0, "fused norm_pack bf16 act matches CPU reference");

    cudaFree(d_x); cudaFree(d_w); cudaFree(d_xn); cudaFree(d_act);
    basalt::freeweight::unload();
}

void test_graph_scale_switch() {
    const int L = 3, E = 3072, K = 3, T = 4, active_l = 1;

    std::vector<float> dirs((size_t) L * K * E, 0.0f);
    std::vector<uint8_t> active((size_t) L, 0);
    active[(size_t) active_l] = 1;
    std::vector<float> raw((size_t) K * E);
    for (int j = 0; j < K; ++j)
        for (int i = 0; i < E; ++i)
            raw[(size_t) j * E + i] = std::sin(0.11f * (float) ((j + 1) * (i + 5))) + 0.3f * std::cos(0.05f * (float) (i + j));
    float* D = dirs.data() + (size_t) active_l * K * E;
    basalt::freeweight::orthonormalize_layer(raw.data(), E, K, D);

    std::vector<float> h_x((size_t) T * E);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = std::sin(0.029f * (float) (i + 3)) * 1.7f + 0.1f;

    std::string err;
    check(basalt::freeweight::upload(dirs, active, L, E, K, basalt::freeweight::Mode::Project, 1.0f, 1, L - 1, {}, err),
          "graph scale upload");
    check(basalt::freeweight::scale_allows_disk(0.0f), "disk allows 0.0");
    check(basalt::freeweight::scale_allows_disk(1.0f), "disk allows startup scale");
    check(!basalt::freeweight::scale_allows_disk(0.5f), "disk skips custom scale");
    check(!basalt::freeweight::set_scale(std::numeric_limits<float>::quiet_NaN()), "rejects NaN scale");
    check(!basalt::freeweight::set_scale(std::numeric_limits<float>::infinity()), "rejects Inf scale");

    float* d_x = nullptr;
    cudaStream_t st = nullptr;
    check(cudaMalloc(&d_x, h_x.size() * sizeof(float)) == cudaSuccess, "graph malloc x");
    check(cudaStreamCreate(&st) == cudaSuccess, "graph stream");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal) == cudaSuccess, "graph begin capture");
    basalt::freeweight::on_layer_end(active_l, d_x, T, 1, E, st);
    check(cudaStreamEndCapture(st, &graph) == cudaSuccess, "graph end capture");
    check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess, "graph instantiate");

    for (float sc : {0.0f, 0.5f, 1.0f, 1.5f, -0.0f}) {
        check(basalt::freeweight::set_scale(sc), "set_scale");
        check(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, st) == cudaSuccess,
              "graph H2D");
        check(cudaGraphLaunch(exec, st) == cudaSuccess, "graph launch");
        check(cudaStreamSynchronize(st) == cudaSuccess, "graph sync");

        std::vector<float> got(h_x.size());
        check(cudaMemcpy(got.data(), d_x, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
              "graph D2H");

        if (sc == 0.0f) {
            check(std::memcmp(got.data(), h_x.data(), got.size() * sizeof(float)) == 0,
                  "graph replay at scale 0.0 is bitwise stock");
            continue;
        }
        double max_abs = 0.0;
        for (int t = 0; t < T; ++t) {
            std::vector<double> dots((size_t) K, 0.0);
            for (int j = 0; j < K; ++j) {
                for (int d = 0; d < E; ++d) {
                    dots[(size_t) j] += (double) h_x[(size_t) t * E + d] * (double) D[(size_t) j * E + d];
                }
            }
            for (int d = 0; d < E; ++d) {
                double ref = (double) h_x[(size_t) t * E + d];
                for (int j = 0; j < K; ++j) ref -= (double) sc * dots[(size_t) j] * (double) D[(size_t) j * E + d];
                max_abs = std::max(max_abs, std::fabs((double) got[(size_t) t * E + d] - ref));
            }
        }
        check(max_abs < 1e-4, "graph replay matches CPU reference across scales");
    }

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(st);
    cudaFree(d_x);
    basalt::freeweight::unload();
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
    run_project_case(6656, 3, 3, 1, basalt::freeweight::Mode::Project, 1.0f);   // wide fast path (<= 8192)
    run_project_case(9216, 3, 2, 1, basalt::freeweight::Mode::Project, 1.0f);   // general path (> 8192)
    run_project_case(1024, 1, 2, 4, basalt::freeweight::Mode::Add, 0.5f);
    test_multichunk_capture();
    test_fused_norm_pack();
    test_graph_scale_switch();
    if (g_fail == 0) {
        std::cout << "freeweight_gpu_test: PASS\n";
        return 0;
    }
    std::cerr << "freeweight_gpu_test: " << g_fail << " failure(s)\n";
    return 1;
}
