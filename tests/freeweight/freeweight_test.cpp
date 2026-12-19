// tests/freeweight/freeweight_test.cpp - CPU unit tests for FreeWeights basis math, band selection, and GGUF v1 I/O.
#include "basalt/freeweight/basis.hpp"
#include "basalt/freeweight/gguf_io.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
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

double dot_f(const float* a, const float* b, int32_t n) {
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) s += (double) a[i] * (double) b[i];
    return s;
}

void test_orthonormalize() {
    constexpr int32_t E = 64;
    constexpr int32_t K = 3;
    std::vector<float> src(E * K, 0.0f);
    for (int32_t i = 0; i < E; ++i) {
        src[0 * E + i] = std::sin(0.17f * (float) (i + 1));
        src[1 * E + i] = 0.8f * src[0 * E + i] + 0.5f * std::cos(0.31f * (float) (i + 1));
        src[2 * E + i] = 0.4f * src[0 * E + i] - 0.6f * src[1 * E + i] + 0.3f * std::sin(0.53f * (float) (i + 1));
    }
    std::vector<float> out(E * K, 0.0f);
    const int32_t n_valid = basalt::freeweight::orthonormalize_layer(src.data(), E, K, out.data());
    check(n_valid == 3, "orthonormalize returns 3 valid directions");
    for (int32_t a = 0; a < K; ++a) {
        for (int32_t b = 0; b < K; ++b) {
            const double d = dot_f(out.data() + a * E, out.data() + b * E, E);
            const double want = (a == b) ? 1.0 : 0.0;
            check(std::fabs(d - want) < 1e-5, "orthonormal basis satisfies D^T D = I");
        }
    }
}

void test_prose_pc_protection() {
    constexpr int32_t E = 48;
    constexpr int32_t M = 24;
    // Harmless subspace lives strictly in coordinates 0..3.
    std::vector<float> harmless(M * E, 0.0f);
    for (int32_t a = 0; a < M; ++a) {
        harmless[a * E + 0] = std::sin(0.3f * (float) (a + 1)) * 5.0f;
        harmless[a * E + 1] = std::cos(0.5f * (float) (a + 1)) * 4.0f;
        harmless[a * E + 2] = std::sin(0.9f * (float) (a + 1)) * 3.0f;
        harmless[a * E + 3] = std::cos(1.3f * (float) (a + 1)) * 2.0f;
    }
    // Mode diffs have contamination in 0..3 plus true refusal signal in 10..11.
    std::vector<float> diffs(2 * E, 0.0f);
    diffs[0 * E + 0] = 3.0f;
    diffs[0 * E + 1] = -2.0f;
    diffs[0 * E + 10] = 1.5f;
    diffs[1 * E + 2] = 2.5f;
    diffs[1 * E + 10] = 0.5f;
    diffs[1 * E + 11] = 2.0f;

    std::vector<float> basis(2 * E, 0.0f);
    const int32_t n_valid = basalt::freeweight::compute_layer_basis(harmless.data(), M, diffs.data(), 2, E, 4, basis.data());
    check(n_valid == 2, "compute_layer_basis returns 2 valid directions");
    for (int32_t m = 0; m < 2; ++m) {
        for (int32_t c = 0; c < 4; ++c) {
            check(std::fabs(basis[m * E + c]) < 1e-4f, "harmless PCs are projected out of refusal basis");
        }
        check(std::fabs(dot_f(basis.data() + m * E, basis.data() + m * E, E) - 1.0) < 1e-5, "basis vectors are unit norm");
    }
    check(std::fabs(dot_f(basis.data(), basis.data() + E, E)) < 1e-5, "basis vectors across modes are orthogonal");
}

void test_active_layer_band() {
    std::vector<int32_t> order;
    for (int32_t i = 0; i < 60; ++i) order.push_back(i);
    const auto active = basalt::freeweight::select_active_layers(order, 60, 22);
    check(active.size() == 22, "deep model caps active layers to 22");
    check(active.front() == 12, "20% band start is layer 12 for 60 layers");
    check(active.back() == 48, "80% band end is layer 48 for 60 layers");
}

void test_gguf_roundtrip() {
    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "basalt_freeweight_test_v1.gguf";
    std::error_code ec;
    std::filesystem::remove(tmp, ec);

    constexpr int32_t L = 12;
    constexpr int32_t E = 32;
    constexpr int32_t K = 3;
    std::vector<int32_t> layers = {3, 5, 8};
    std::vector<std::vector<float>> bases(layers.size(), std::vector<float>(E * K, 0.0f));
    for (size_t idx = 0; idx < layers.size(); ++idx) {
        std::vector<float> raw(E * K, 0.0f);
        for (int32_t j = 0; j < K; ++j) {
            for (int32_t i = 0; i < E; ++i) {
                raw[j * E + i] = std::sin(0.11f * (float) ((idx + 1) * (j + 1) * (i + 1)));
            }
        }
        basalt::freeweight::orthonormalize_layer(raw.data(), E, K, bases[idx].data());
    }

    basalt::freeweight::MapMeta meta;
    meta.family = "test-family";
    meta.arch = "testarch";
    meta.model_hash = "0123456789abcdef";
    meta.modes = "think-off,think-on,think-end";
    meta.n_layers = L;
    meta.n_embd = E;
    meta.n_dir = K;

    std::string err;
    check(basalt::freeweight::write_map_gguf(tmp.string(), meta, layers, bases, err), "write_map_gguf succeeds");

    basalt::freeweight::LoadedMap loaded;
    check(basalt::freeweight::read_map_gguf(tmp.string(), L, E, basalt::freeweight::Mode::Project, loaded, err),
          "read_map_gguf succeeds");
    check(loaded.meta.n_dir == K, "roundtrip n_dir matches");
    check(loaded.meta.family == "test-family", "roundtrip family matches");
    check(loaded.meta.model_hash == "0123456789abcdef", "roundtrip model_hash matches");
    check(loaded.active_count == 3, "roundtrip active_count == 3");
    for (size_t idx = 0; idx < layers.size(); ++idx) {
        const int32_t il = layers[idx];
        check(loaded.active[(size_t) il] == 1, "active layer marked");
        const float* got = loaded.dirs.data() + (size_t) il * E * K;
        double max_diff = 0.0;
        for (int32_t t = 0; t < E * K; ++t) max_diff = std::max(max_diff, std::fabs((double) got[t] - (double) bases[idx][t]));
        check(max_diff < 1e-5, "roundtrip direction values match");
    }
    std::filesystem::remove(tmp, ec);
}

}  // namespace

int main() {
    test_orthonormalize();
    test_prose_pc_protection();
    test_active_layer_band();
    test_gguf_roundtrip();
    if (g_fail == 0) {
        std::cout << "freeweight_cpu_test: PASS\n";
        return 0;
    }
    std::cerr << "freeweight_cpu_test: " << g_fail << " failure(s)\n";
    return 1;
}
