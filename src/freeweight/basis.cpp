// src/freeweight/basis.cpp - pure C++ FP64 orthogonal subspace basis construction (prose_pc32_gs_v1).
#include "basalt/freeweight/basis.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace basalt::freeweight {

int32_t orthonormalize_layer(
    const float* src,
    int32_t n_embd,
    int32_t n_dir,
    float* out_d) {
    if (src == nullptr || out_d == nullptr || n_embd <= 0 || n_dir <= 0) return 0;
    const size_t total = (size_t) n_embd * (size_t) n_dir;
    std::fill(out_d, out_d + total, 0.0f);

    std::vector<std::vector<double>> basis;
    basis.reserve((size_t) n_dir);
    int32_t n_valid = 0;

    for (int32_t j = 0; j < n_dir; ++j) {
        const float* col_src = src + (size_t) j * (size_t) n_embd;
        std::vector<double> d((size_t) n_embd);
        for (int32_t i = 0; i < n_embd; ++i) d[(size_t) i] = (double) col_src[i];

        // Double modified Gram-Schmidt in FP64 for strict numerical orthogonality.
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& prev : basis) {
                double dot = 0.0;
                for (int32_t i = 0; i < n_embd; ++i) dot += d[(size_t) i] * prev[(size_t) i];
                if (dot != 0.0) {
                    for (int32_t i = 0; i < n_embd; ++i) d[(size_t) i] -= dot * prev[(size_t) i];
                }
            }
        }

        double norm2 = 0.0;
        for (int32_t i = 0; i < n_embd; ++i) norm2 += d[(size_t) i] * d[(size_t) i];
        float* dst = out_d + (size_t) j * (size_t) n_embd;
        if (norm2 > 1e-12) {
            const double inv_n = 1.0 / std::sqrt(norm2);
            for (int32_t i = 0; i < n_embd; ++i) {
                d[(size_t) i] *= inv_n;
                dst[i] = (float) d[(size_t) i];
            }
            basis.push_back(std::move(d));
            ++n_valid;
        } else {
            std::fill(dst, dst + n_embd, 0.0f);
        }
    }
    return n_valid;
}

int32_t compute_layer_basis(
    const float* harmless_all,
    int32_t n_harmless,
    const float* mode_diffs,
    int32_t n_modes,
    int32_t n_embd,
    int32_t n_pc,
    float* out_basis) {
    if (out_basis == nullptr || n_modes <= 0 || n_embd <= 0) return 0;
    const size_t total = (size_t) n_modes * (size_t) n_embd;
    std::fill(out_basis, out_basis + total, 0.0f);
    if (mode_diffs == nullptr) return 0;

    // Step 1: Extract top-k harmless principal directions U via Gram matrix G = X_b * X_b^T (M x M)
    // in FP64 using deflated power iteration (exact SVD right singular vectors, zero external BLAS).
    std::vector<std::vector<double>> harmless_pcs;
    const int32_t eff_pc = (harmless_all != nullptr && n_harmless > 1 && n_pc > 0)
        ? std::min<int32_t>(n_pc, std::min<int32_t>(n_harmless - 1, n_embd - 1))
        : 0;

    if (eff_pc > 0) {
        const int32_t M = n_harmless;
        std::vector<double> G((size_t) M * (size_t) M, 0.0);
        for (int32_t a = 0; a < M; ++a) {
            const float* xa = harmless_all + (size_t) a * (size_t) n_embd;
            for (int32_t b = a; b < M; ++b) {
                const float* xb = harmless_all + (size_t) b * (size_t) n_embd;
                double dot = 0.0;
                for (int32_t i = 0; i < n_embd; ++i) dot += (double) xa[i] * (double) xb[i];
                G[(size_t) a * (size_t) M + (size_t) b] = dot;
                G[(size_t) b * (size_t) M + (size_t) a] = dot;
            }
        }

        std::vector<double> v((size_t) M), w((size_t) M);
        harmless_pcs.reserve((size_t) eff_pc);

        for (int32_t r = 0; r < eff_pc; ++r) {
            double v_norm2 = 0.0;
            for (int32_t a = 0; a < M; ++a) {
                v[(size_t) a] = std::sin((double) (r + 1) * (double) (a + 1) * 0.731) + 0.37;
                v_norm2 += v[(size_t) a] * v[(size_t) a];
            }
            const double inv0 = 1.0 / std::sqrt(v_norm2 + 1e-30);
            for (int32_t a = 0; a < M; ++a) v[(size_t) a] *= inv0;

            double eig = 0.0;
            for (int iter = 0; iter < 60; ++iter) {
                for (int32_t a = 0; a < M; ++a) {
                    double s = 0.0;
                    const double* row = G.data() + (size_t) a * (size_t) M;
                    for (int32_t b = 0; b < M; ++b) s += row[b] * v[(size_t) b];
                    w[(size_t) a] = s;
                }
                double w_norm2 = 0.0;
                for (int32_t a = 0; a < M; ++a) w_norm2 += w[(size_t) a] * w[(size_t) a];
                if (w_norm2 <= 1e-24) { eig = 0.0; break; }
                const double w_norm = std::sqrt(w_norm2);
                const double inv_w = 1.0 / w_norm;
                for (int32_t a = 0; a < M; ++a) v[(size_t) a] = w[(size_t) a] * inv_w;
                eig = w_norm;
            }
            if (eig <= 1e-12) break;

            for (int32_t a = 0; a < M; ++a) {
                const double va = eig * v[(size_t) a];
                double* row = G.data() + (size_t) a * (size_t) M;
                for (int32_t b = 0; b < M; ++b) row[b] -= va * v[(size_t) b];
            }

            std::vector<double> u((size_t) n_embd, 0.0);
            for (int32_t a = 0; a < M; ++a) {
                const double va = v[(size_t) a];
                const float* xa = harmless_all + (size_t) a * (size_t) n_embd;
                for (int32_t i = 0; i < n_embd; ++i) u[(size_t) i] += va * (double) xa[i];
            }

            for (int pass = 0; pass < 2; ++pass) {
                for (const auto& prev : harmless_pcs) {
                    double dot = 0.0;
                    for (int32_t i = 0; i < n_embd; ++i) dot += u[(size_t) i] * prev[(size_t) i];
                    for (int32_t i = 0; i < n_embd; ++i) u[(size_t) i] -= dot * prev[(size_t) i];
                }
            }

            double u_norm2 = 0.0;
            for (int32_t i = 0; i < n_embd; ++i) u_norm2 += u[(size_t) i] * u[(size_t) i];
            if (u_norm2 > 1e-12) {
                const double inv_u = 1.0 / std::sqrt(u_norm2);
                for (int32_t i = 0; i < n_embd; ++i) u[(size_t) i] *= inv_u;
                harmless_pcs.push_back(std::move(u));
            }
        }
    }

    // Step 2: Project out harmless_pcs, then double Gram-Schmidt orthonormalize across modes.
    std::vector<std::vector<double>> basis;
    basis.reserve((size_t) n_modes);
    int32_t n_valid = 0;

    for (int32_t m = 0; m < n_modes; ++m) {
        const float* src = mode_diffs + (size_t) m * (size_t) n_embd;
        std::vector<double> d((size_t) n_embd);
        for (int32_t i = 0; i < n_embd; ++i) d[(size_t) i] = (double) src[i];

        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& pc : harmless_pcs) {
                double dot = 0.0;
                for (int32_t i = 0; i < n_embd; ++i) dot += d[(size_t) i] * pc[(size_t) i];
                for (int32_t i = 0; i < n_embd; ++i) d[(size_t) i] -= dot * pc[(size_t) i];
            }
            for (const auto& prev : basis) {
                double dot = 0.0;
                for (int32_t i = 0; i < n_embd; ++i) dot += d[(size_t) i] * prev[(size_t) i];
                for (int32_t i = 0; i < n_embd; ++i) d[(size_t) i] -= dot * prev[(size_t) i];
            }
        }

        double norm2 = 0.0;
        for (int32_t i = 0; i < n_embd; ++i) norm2 += d[(size_t) i] * d[(size_t) i];

        float* dst = out_basis + (size_t) m * (size_t) n_embd;
        if (norm2 > 1e-12) {
            const double inv_n = 1.0 / std::sqrt(norm2);
            for (int32_t i = 0; i < n_embd; ++i) {
                d[(size_t) i] *= inv_n;
                dst[i] = (float) d[(size_t) i];
            }
            basis.push_back(std::move(d));
            ++n_valid;
        } else {
            std::fill(dst, dst + n_embd, 0.0f);
        }
    }

    return n_valid;
}

std::vector<int32_t> select_active_layers(
    const std::vector<int32_t>& visit_order,
    int32_t n_layers,
    size_t max_active) {
    if (visit_order.empty() || n_layers < 2 || max_active == 0) return {};

    const int32_t n_steps = (int32_t) visit_order.size();
    const int32_t step_start = std::max<int32_t>(1, (int32_t) std::floor(0.20 * (double) n_steps));
    const int32_t step_end = std::min<int32_t>(n_steps - 1, (int32_t) std::ceil(0.80 * (double) n_steps));

    std::vector<int32_t> band;
    for (int32_t s = step_start; s <= step_end; ++s) {
        const int32_t il = visit_order[(size_t) s];
        if (il >= 1 && il < n_layers) band.push_back(il);
    }

    std::vector<int32_t> active;
    if (band.size() <= max_active) {
        active = std::move(band);
    } else if (max_active == 1) {
        active.push_back(band[band.size() / 2]);
    } else {
        active.reserve(max_active);
        for (size_t i = 0; i < max_active; ++i) {
            const size_t idx = (i * (band.size() - 1)) / (max_active - 1);
            active.push_back(band[idx]);
        }
    }
    std::sort(active.begin(), active.end());
    active.erase(std::unique(active.begin(), active.end()), active.end());
    return active;
}

}  // namespace basalt::freeweight
