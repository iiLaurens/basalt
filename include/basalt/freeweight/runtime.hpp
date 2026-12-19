// include/basalt/freeweight/runtime.hpp - startup loader and --serve protocol handler for FreeWeights decensoring.
#pragma once

#include "basalt/freeweight/options.hpp"

#include <functional>
#include <string>
#include <vector>

namespace basalt::core {
class ModelFile;
}
namespace basalt::model {
struct ModelDesc;
class ModelSession;
}

namespace basalt::freeweight {

/// Resolve effective options (applying BASALT_DECENSOR / LLAMA_ARG_DECENSOR env defaults when CLI flag is omitted)
/// and load+upload immediately if an explicit file or exact-hash cache hit exists.
/// Returns false only on a fatal error (e.g. explicit file missing/corrupt). Cache misses return true so the server
/// or offline extractor can trigger `FREEWEIGHT EXTRACT`.
bool apply_startup(
    const Options& opt,
    const core::ModelFile& file,
    const std::string& model_path,
    const model::ModelDesc& desc,
    const std::vector<int>& device_ids,
    std::string& err);

/// Dispatch a `FREEWEIGHT ...` control line from the --serve stdin/stdout protocol (between requests).
/// Always writes one reply line (`FREEWEIGHT OK ...` or `ERR ...`) to stdout and flushes.
void handle_serve_command(
    const std::string& line,
    model::ModelSession& session,
    const core::ModelFile& file,
    const std::string& model_path,
    const model::ModelDesc& desc,
    const std::vector<int>& device_ids,
    const Options& opt,
    const std::function<bool(std::string&)>& read_next_line);

}  // namespace basalt::freeweight
