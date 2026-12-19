// include/basalt/freeweight/gguf_io.hpp - portable FreeWeights v1 / control-vector GGUF reader/writer.
#pragma once

#include "basalt/freeweight/options.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {
class ModelFile;
}
namespace basalt::model {
struct ModelDesc;
}

namespace basalt::freeweight {

struct MapMeta {
    std::string family;
    std::string arch;
    std::string model_hash;
    std::string modes;
    std::string method = "prose_pc32_gs_v1";
    std::string mode_hint = "project";
    int32_t n_layers = 0;
    int32_t n_embd = 0;
    int32_t n_dir = 0;
};

struct LoadedMap {
    MapMeta meta;
    Mode effective_mode = Mode::Add;
    float effective_scale = 1.0f;
    /// Per-layer basis laid out as [n_layers][n_dir][n_embd]; layer 0 and inactive layers are zero.
    std::vector<float> dirs;
    /// 1 for layers that hold a non-zero direction tensor, 0 otherwise.
    std::vector<uint8_t> active;
    int32_t active_count = 0;
};

/// Deterministic 16-hex-char FNV-1a fingerprint for a `.basalt` pack.
std::string model_hash(const core::ModelFile& file, const std::string& model_path, const model::ModelDesc& desc);

/// Normalized lowercase family slug (quant/provider suffixes stripped, matching FreeWeights VECTOR_FORMAT.md).
std::string model_family(const core::ModelFile& file, const std::string& model_path, const model::ModelDesc& desc);

/// Load one or more FreeWeights v1 / llama.cpp control-vector GGUF files into a per-layer buffer.
/// When `mode_given` is false, inspects `controlvector.mode_hint` in the first file (falling back to `mode`).
/// In Project / ProjectPos mode, multiple files are concatenated as basis columns and orthonormalized per layer in FP64.
/// In Add mode, scaled vectors are summed per layer.
bool load_control_vectors(
    const std::vector<std::pair<std::string, float>>& files,
    int32_t expected_n_layers,
    int32_t expected_n_embd,
    Mode mode,
    bool mode_given,
    int32_t single_layer,
    int32_t layer_start,
    int32_t layer_end,
    LoadedMap& out,
    std::string& err);

/// Convenience single-file reader (used by tests and direct loaders).
bool read_map_gguf(
    const std::string& path,
    int32_t expected_n_layers,
    int32_t expected_n_embd,
    Mode mode,
    LoadedMap& out,
    std::string& err);

/// Write a portable FreeWeights v1 GGUF file atomically (via temp file + rename).
/// `active_layers` are 1-based layer indices (1 <= il < meta.n_layers); `layer_bases[i]` holds n_dir * n_embd floats.
bool write_map_gguf(
    const std::string& path,
    const MapMeta& meta,
    const std::vector<int32_t>& active_layers,
    const std::vector<std::vector<float>>& layer_bases,
    std::string& err);

}  // namespace basalt::freeweight
