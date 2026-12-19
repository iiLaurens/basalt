// include/basalt/freeweight/options.hpp - general multi-direction control-vector / orthogonal-projection options.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::freeweight {

/// How the loaded direction basis is applied to each residual stream h at active layers:
///   Project:    h <- h - scale * sum_j (h . d_j) d_j
///   ProjectPos: h <- h - scale * sum_j max(0, h . d_j) d_j
///   Add:        h <- h + scale * d_0
enum class Mode : int {
    Project = 0,
    ProjectPos = 1,
    Add = 2,
};

inline const char* mode_name(Mode m) {
    switch (m) {
    case Mode::Project: return "project";
    case Mode::ProjectPos: return "project-pos";
    case Mode::Add: return "add";
    }
    return "add";
}

inline bool parse_mode(const std::string& s, Mode& out) {
    if (s == "project") { out = Mode::Project; return true; }
    if (s == "project-pos") { out = Mode::ProjectPos; return true; }
    if (s == "add") { out = Mode::Add; return true; }
    return false;
}

struct Options {
    /// Control-vector GGUF files and their scales (--control-vector FILE / --control-vector-scaled FILE:SCALE[,...]).
    std::vector<std::pair<std::string, float>> files;
    int32_t layer_start = -1;       ///< --control-vector-layer-range start (1-based inclusive; <= 0 = 1)
    int32_t layer_end = -1;         ///< --control-vector-layer-range end (1-based inclusive; <= 0 = n_layers - 1)
    Mode mode = Mode::Add;          ///< --cvec-mode (default: GGUF controlvector.mode_hint if unset, else add)
    bool mode_given = false;        ///< true when --cvec-mode was explicitly passed on the CLI
    int32_t single_layer = -1;      ///< --cvec-dir single:L (>= 0 broadcasts layer L's basis to every active layer)

    bool active() const { return !files.empty(); }
};

}  // namespace basalt::freeweight
