// include/basalt/freeweight/basis.hpp - pure C++ FP64 orthogonal subspace basis construction (prose_pc32_gs_v1).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::freeweight {

/// Modified Gram-Schmidt orthonormalization in FP64 of `n_dir` direction columns of length `n_embd` (row-major
/// [n_dir, n_embd]). Zeroes degenerate columns (norm^2 <= 1e-12) and returns the number of valid unit directions.
int32_t orthonormalize_layer(
    const float* src,
    int32_t n_embd,
    int32_t n_dir,
    float* out_d);

/// Prose-protected orthogonalized refusal basis for a single layer (`prose_pc32_gs_v1`):
///   - `harmless_all`: [n_harmless, n_embd] harmless + interior-prose activations
///   - `mode_diffs`:   [n_modes, n_embd] mean-difference vectors (harmful - harmless)
///   - `n_pc`:         top harmless principal components to project out (e.g. 8..32)
///   - `out_basis`:    [n_modes, n_embd] orthonormal unit refusal directions
/// Returns the number of valid non-zero orthonormal directions written.
int32_t compute_layer_basis(
    const float* harmless_all,
    int32_t n_harmless,
    const float* mode_diffs,
    int32_t n_modes,
    int32_t n_embd,
    int32_t n_pc,
    float* out_basis);

/// Selects the active middle execution band (20%..80% of `visit_order`, 1 <= il < n_layers), capped to at most
/// `max_active` evenly spaced layers (default 22) in ascending layer-index order.
std::vector<int32_t> select_active_layers(
    const std::vector<int32_t>& visit_order,
    int32_t n_layers,
    size_t max_active = 22);

}  // namespace basalt::freeweight
