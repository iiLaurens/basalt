// src/freeweight/gguf_io.cpp - portable FreeWeights v1 / control-vector GGUF reader/writer.
#include "basalt/freeweight/gguf_io.hpp"
#include "basalt/freeweight/basis.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace basalt::freeweight {
namespace {

struct Fnv64 {
    uint64_t h = 14695981039346656037ULL;
    void update(const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            h ^= (uint64_t) p[i];
            h *= 1099511628211ULL;
        }
    }
    void update_str(const std::string& s) {
        const uint64_t len = (uint64_t) s.size();
        update(&len, sizeof(len));
        if (!s.empty()) update(s.data(), s.size());
    }
    void update_u64(uint64_t v) { update(&v, sizeof(v)); }
    std::string hex() const {
        std::ostringstream oss;
        oss << std::hex << std::setfill('0') << std::setw(16) << h;
        return oss.str();
    }
};

std::string slugify(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    bool prev_dash = true;
    for (unsigned char ch : raw) {
        if (std::isalnum(ch) || ch == '.') {
            out.push_back((char) std::tolower(ch));
            prev_dash = false;
        } else if (!prev_dash) {
            out.push_back('-');
            prev_dash = true;
        }
    }
    while (!out.empty() && (out.back() == '-' || out.back() == '.')) out.pop_back();
    return out;
}

std::string strip_quant_suffixes(std::string slug) {
    static const char* stop_tokens[] = {
        "-q2", "-q3", "-q4", "-q5", "-q6", "-q8", "-iq1", "-iq2", "-iq3", "-iq4",
        "-bf16", "-f16", "-fp16", "-fp8", "-fp4", "-nvfp4", "-mxfp4", "-mxfp8", "-stq",
        "-ud-", "-atx-", "-v08-", "-24gb", "-16gb", "-12gb", "-10gb", "-8gb", "-4p6", "-hq",
        "-4.6bpw", "-4.4bpw", "-5.4bpw", "-3.5bpw", "-4.40bpw", "-5.125bpw",
        "-00001-of-", "-gguf", "-basalt",
    };
    size_t cut = slug.size();
    for (const char* tok : stop_tokens) {
        const size_t pos = slug.find(tok);
        if (pos != std::string::npos && pos >= 3 && pos < cut) cut = pos;
    }
    slug.resize(cut);
    while (!slug.empty() && (slug.back() == '-' || slug.back() == '.')) slug.pop_back();
    return slug;
}

std::string meta_kv_str(const core::ModelFile& file, const char* key) {
    const core::Json* kv = file.meta().get("gguf_kv");
    if (!kv || !kv->is_object()) return {};
    const core::Json* v = kv->get(key);
    if (!v) return {};
    if (v->is_string()) return v->s;
    if (v->is_number()) return std::to_string((long long) v->num());
    return {};
}

bool atomic_rename_replace(const std::filesystem::path& src, const std::filesystem::path& dst) {
    std::error_code ec;
    std::filesystem::rename(src, dst, ec);
    if (!ec) return true;
    std::error_code ec2;
    std::filesystem::remove(dst, ec2);
    ec.clear();
    std::filesystem::rename(src, dst, ec);
    if (!ec) return true;
    std::filesystem::remove(src, ec2);
    return false;
}

struct Buf {
    std::vector<uint8_t> bytes;
    template <typename T> void put(T v) {
        const size_t at = bytes.size();
        bytes.resize(at + sizeof(T));
        std::memcpy(bytes.data() + at, &v, sizeof(T));
    }
    void put_bytes(const void* p, size_t n) {
        const size_t at = bytes.size();
        bytes.resize(at + n);
        if (n > 0) std::memcpy(bytes.data() + at, p, n);
    }
    void put_str(const std::string& s) {
        put<uint64_t>((uint64_t) s.size());
        put_bytes(s.data(), s.size());
    }
    void pad_to(size_t align) {
        const size_t rem = bytes.size() % align;
        if (rem != 0) bytes.resize(bytes.size() + (align - rem), 0);
    }
};

struct KvEntry {
    std::string key;
    uint32_t type = 0;   // 5 = I32, 8 = STRING
    int32_t i32 = 0;
    std::string str;
};

}  // namespace

std::string model_hash(const core::ModelFile& file, const std::string& model_path, const model::ModelDesc& desc) {
    Fnv64 h;
    h.update_str("decensor-v1");
    h.update_u64((uint64_t) desc.n_embd);
    h.update_u64((uint64_t) desc.n_layers);
    h.update_u64((uint64_t) desc.n_vocab);
    h.update_str(desc.arch);

    static const char* meta_keys[] = {
        "general.architecture",
        "general.name",
        "general.basename",
        "general.file_type",
        "general.quantization_version",
        "tokenizer.chat_template",
    };
    for (const char* key : meta_keys) {
        const std::string val = meta_kv_str(file, key);
        if (!val.empty()) {
            h.update_str(key);
            h.update_str(val);
        }
    }

    if (!model_path.empty()) {
        std::error_code ec;
        const auto fsz = std::filesystem::file_size(model_path, ec);
        if (!ec) h.update_u64((uint64_t) fsz);
        std::ifstream fin(model_path, std::ios::binary);
        if (fin) {
            constexpr size_t kHdrBytes = 1024u * 1024u;
            std::vector<char> buf(kHdrBytes);
            fin.read(buf.data(), (std::streamsize) buf.size());
            const std::streamsize got = fin.gcount();
            if (got > 0) h.update(buf.data(), (size_t) got);
        }
    }
    return h.hex();
}

std::string model_family(const core::ModelFile& file, const std::string& model_path, const model::ModelDesc& desc) {
    auto is_generic = [](const std::string& s) {
        return s.size() < 5 || s == "hf" || s == "hf-full" || s == "model" || s == "gguf" || s == "basalt";
    };
    std::string slug;
    for (const char* key : {"general.name", "general.basename"}) {
        const std::string raw = meta_kv_str(file, key);
        if (!raw.empty()) {
            std::string cand = strip_quant_suffixes(slugify(raw));
            if (!is_generic(cand)) { slug = std::move(cand); break; }
        }
    }
    if (slug.empty() && !model_path.empty()) {
        std::string cand = strip_quant_suffixes(slugify(std::filesystem::path(model_path).stem().string()));
        if (!cand.empty()) slug = std::move(cand);
    }
    if (slug.empty() && !desc.arch.empty()) slug = slugify(desc.arch);
    return slug.empty() ? "unknown" : slug;
}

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
    std::string& err) {
    if (files.empty() || expected_n_layers <= 0 || expected_n_embd <= 0) {
        err = "control vector: invalid inputs";
        return false;
    }

    try {
        // Resolve effective mode: explicit --cvec-mode wins; else honor controlvector.mode_hint in first file.
        Mode eff_mode = mode;
        MapMeta first_meta;
        first_meta.n_layers = expected_n_layers;
        first_meta.n_embd = expected_n_embd;

        struct FileData {
            std::string path;
            float scale = 1.0f;
            int32_t n_dir = 1;
            std::vector<float> dirs;      // [L][n_dir][E]
            std::vector<uint8_t> have;    // [L]
        };
        std::vector<FileData> loaded_files;
        loaded_files.reserve(files.size());

        for (size_t fi = 0; fi < files.size(); ++fi) {
            const auto& [path, scale] = files[fi];
            basalt::GgufFile f(path);
            const basalt::MetaValue* arch = f.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") {
                err = path + ": not a controlvector GGUF (general.architecture != 'controlvector')";
                return false;
            }
            if (fi == 0) {
                if (const auto* v = f.get("decensor.model_family")) first_meta.family = v->s;
                if (const auto* v = f.get("decensor.model_arch")) first_meta.arch = v->s;
                else if (const auto* v2 = f.get("controlvector.model_hint")) first_meta.arch = v2->s;
                if (const auto* v = f.get("decensor.model_hash")) first_meta.model_hash = v->s;
                if (const auto* v = f.get("decensor.modes")) first_meta.modes = v->s;
                if (const auto* v = f.get("decensor.method")) first_meta.method = v->s;
                if (const auto* v = f.get("controlvector.mode_hint")) {
                    first_meta.mode_hint = v->s;
                    if (!mode_given) {
                        Mode hinted = eff_mode;
                        if (parse_mode(v->s, hinted)) eff_mode = hinted;
                    }
                }
            }

            const bool is_project = (eff_mode != Mode::Add);
            struct Parsed {
                int32_t layer = 0;
                const basalt::TensorInfo* tensor = nullptr;
                int32_t t_dir = 1;
            };
            std::vector<Parsed> parsed;
            int32_t max_dir = 1;

            for (const basalt::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("direction.", 0) != 0) continue;
                char* end = nullptr;
                const long l = std::strtol(t.name.c_str() + 10, &end, 10);
                if (end == t.name.c_str() + 10 || *end != '\0') continue;
                if (l < 1 || l >= expected_n_layers) continue;
                if (t.type != 0) {
                    err = path + ": " + t.name + " must be F32";
                    return false;
                }
                const size_t ndims = t.shape.size();
                if (is_project) {
                    if (ndims != 1 && ndims != 2) {
                        err = path + ": " + t.name + " must be 1D or 2D for projection mode";
                        return false;
                    }
                } else if (ndims != 1) {
                    err = path + ": " + t.name + " must be 1D for add mode (pass --cvec-mode project for 2D basis)";
                    return false;
                }
                const int64_t t_embd = (int64_t) t.shape[0];
                const int32_t t_dir = (is_project && ndims == 2) ? (int32_t) t.shape[1] : 1;
                if (t_embd != expected_n_embd) {
                    err = path + ": " + t.name + " n_embd=" + std::to_string(t_embd) +
                          " does not match model n_embd=" + std::to_string(expected_n_embd);
                    return false;
                }
                if (t_dir <= 0) {
                    err = path + ": " + t.name + " has invalid direction count";
                    return false;
                }
                max_dir = std::max(max_dir, t_dir);
                parsed.push_back({(int32_t) l, &t, t_dir});
            }

            if (parsed.empty()) {
                err = path + ": no valid direction.<layer> tensors found in range 1.." +
                      std::to_string(expected_n_layers - 1);
                return false;
            }

            FileData fd;
            fd.path = path;
            fd.scale = scale;
            fd.n_dir = is_project ? max_dir : 1;
            const size_t f_stride = (size_t) expected_n_embd * (size_t) fd.n_dir;
            fd.dirs.assign((size_t) expected_n_layers * f_stride, 0.0f);
            fd.have.assign((size_t) expected_n_layers, 0);

            for (const Parsed& item : parsed) {
                const float* src = reinterpret_cast<const float*>(f.tensor_data(*item.tensor));
                float* dst = fd.dirs.data() + (size_t) item.layer * f_stride;
                if (is_project) {
                    const size_t n_copy = (size_t) expected_n_embd * (size_t) item.t_dir;
                    std::memcpy(dst, src, n_copy * sizeof(float));
                } else {
                    for (int32_t j = 0; j < expected_n_embd; ++j) dst[j] += src[j] * scale;
                }
                fd.have[(size_t) item.layer] = 1;
            }
            loaded_files.push_back(std::move(fd));
        }

        const bool is_project = (eff_mode != Mode::Add);
        const int32_t first = layer_start > 0 ? layer_start : 1;
        const int32_t last = (layer_end > 0 && layer_end < expected_n_layers) ? layer_end : (expected_n_layers - 1);
        const int32_t single = is_project ? single_layer : -1;

        out = LoadedMap{};
        out.meta = first_meta;
        out.effective_mode = eff_mode;

        if (!is_project) {
            out.meta.n_dir = 1;
            out.effective_scale = 1.0f;   // already baked into summed vectors
            out.dirs.assign((size_t) expected_n_layers * (size_t) expected_n_embd, 0.0f);
            out.active.assign((size_t) expected_n_layers, 0);
            for (int32_t l = first; l <= last; ++l) {
                float* dst = out.dirs.data() + (size_t) l * (size_t) expected_n_embd;
                bool have = false;
                for (const FileData& fd : loaded_files) {
                    if (!fd.have[(size_t) l]) continue;
                    const float* src = fd.dirs.data() + (size_t) l * (size_t) expected_n_embd;
                    for (int32_t j = 0; j < expected_n_embd; ++j) dst[j] += src[j];
                    have = true;
                }
                if (have) {
                    bool nz = false;
                    for (int32_t j = 0; j < expected_n_embd; ++j) if (dst[j] != 0.0f) { nz = true; break; }
                    if (nz) {
                        out.active[(size_t) l] = 1;
                        ++out.active_count;
                    }
                }
            }
        } else {
            int32_t total_dir = 0;
            for (const FileData& fd : loaded_files) total_dir += fd.n_dir;
            out.meta.n_dir = total_dir;
            out.effective_scale = loaded_files.front().scale;
            for (size_t fi = 1; fi < loaded_files.size(); ++fi) {
                if (loaded_files[fi].scale != out.effective_scale) {
                    basalt::log::warn("basalt cvec", "projection mode uses a uniform scale (%.3f); ignoring differing scale %.3f for %s",
                                      out.effective_scale, loaded_files[fi].scale, loaded_files[fi].path.c_str());
                }
            }

            const size_t out_stride = (size_t) expected_n_embd * (size_t) total_dir;
            out.dirs.assign((size_t) expected_n_layers * out_stride, 0.0f);
            out.active.assign((size_t) expected_n_layers, 0);

            if (single >= 0) {
                bool any_have = false;
                if (single < expected_n_layers) {
                    for (const FileData& fd : loaded_files) if (fd.have[(size_t) single]) any_have = true;
                }
                if (!any_have) {
                    err = "--cvec-dir single:" + std::to_string(single) + ": no direction found for that layer";
                    return false;
                }
            }

            std::vector<float> cat_buf(out_stride, 0.0f);
            for (int32_t l = first; l <= last; ++l) {
                const int32_t src_l = single >= 0 ? single : l;
                bool any_have = false;
                std::fill(cat_buf.begin(), cat_buf.end(), 0.0f);
                size_t col_off = 0;
                for (const FileData& fd : loaded_files) {
                    const size_t f_stride = (size_t) expected_n_embd * (size_t) fd.n_dir;
                    if (fd.have[(size_t) src_l]) {
                        std::memcpy(cat_buf.data() + col_off,
                                    fd.dirs.data() + (size_t) src_l * f_stride,
                                    f_stride * sizeof(float));
                        any_have = true;
                    }
                    col_off += f_stride;
                }
                if (!any_have) continue;
                float* dst = out.dirs.data() + (size_t) l * out_stride;
                const int32_t n_valid = orthonormalize_layer(cat_buf.data(), expected_n_embd, total_dir, dst);
                if (n_valid > 0) {
                    out.active[(size_t) l] = 1;
                    ++out.active_count;
                }
            }
        }

        if (out.active_count == 0) {
            err = "control vector: no non-zero directions in layers " + std::to_string(first) + ".." + std::to_string(last);
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool read_map_gguf(
    const std::string& path,
    int32_t expected_n_layers,
    int32_t expected_n_embd,
    Mode mode,
    LoadedMap& out,
    std::string& err) {
    return load_control_vectors({{path, 1.0f}}, expected_n_layers, expected_n_embd, mode, /*mode_given=*/true,
                                /*single_layer=*/-1, /*layer_start=*/-1, /*layer_end=*/-1, out, err);
}

bool write_map_gguf(
    const std::string& path,
    const MapMeta& meta,
    const std::vector<int32_t>& active_layers,
    const std::vector<std::vector<float>>& layer_bases,
    std::string& err) {
    if (active_layers.size() != layer_bases.size() || active_layers.empty() ||
        meta.n_embd <= 0 || meta.n_dir <= 0 || meta.n_layers <= 0) {
        err = "freeweight: invalid map data for GGUF write";
        return false;
    }
    const size_t per_tensor_floats = (size_t) meta.n_embd * (size_t) meta.n_dir;
    const size_t per_tensor_bytes = per_tensor_floats * sizeof(float);
    for (const auto& b : layer_bases) {
        if (b.size() != per_tensor_floats) {
            err = "freeweight: layer basis size mismatch";
            return false;
        }
    }

    std::vector<KvEntry> kvs;
    auto add_str = [&](const char* k, const std::string& v) {
        if (!v.empty()) kvs.push_back({k, 8u, 0, v});
    };
    auto add_i32 = [&](const char* k, int32_t v) {
        kvs.push_back({k, 5u, v, {}});
    };

    add_str("general.architecture", "controlvector");
    add_str("controlvector.model_hint", meta.arch);
    add_i32("controlvector.layer_count", meta.n_layers);
    add_str("controlvector.mode_hint", meta.mode_hint.empty() ? "project" : meta.mode_hint);
    add_i32("decensor.format_version", 1);
    add_str("decensor.model_family", meta.family);
    add_str("decensor.model_arch", meta.arch);
    add_i32("decensor.n_embd", meta.n_embd);
    add_i32("decensor.n_layer", meta.n_layers);
    add_str("decensor.model_hash", meta.model_hash);
    add_str("decensor.modes", meta.modes);
    add_str("decensor.method", meta.method.empty() ? "prose_pc32_gs_v1" : meta.method);

    constexpr size_t kAlign = 32;
    const size_t aligned_tensor_bytes = (per_tensor_bytes + kAlign - 1) & ~(kAlign - 1);

    Buf hdr;
    hdr.put_bytes("GGUF", 4);
    hdr.put<uint32_t>(3u);
    hdr.put<uint64_t>((uint64_t) active_layers.size());
    hdr.put<uint64_t>((uint64_t) kvs.size());

    for (const KvEntry& kv : kvs) {
        hdr.put_str(kv.key);
        hdr.put<uint32_t>(kv.type);
        if (kv.type == 8u) hdr.put_str(kv.str);
        else hdr.put<int32_t>(kv.i32);
    }

    uint64_t rel_off = 0;
    for (size_t i = 0; i < active_layers.size(); ++i) {
        hdr.put_str("direction." + std::to_string(active_layers[i]));
        if (meta.n_dir == 1) {
            hdr.put<uint32_t>(1u);
            hdr.put<uint64_t>((uint64_t) meta.n_embd);
        } else {
            hdr.put<uint32_t>(2u);
            hdr.put<uint64_t>((uint64_t) meta.n_embd);
            hdr.put<uint64_t>((uint64_t) meta.n_dir);
        }
        hdr.put<uint32_t>(0u);   // GGML_TYPE_F32
        hdr.put<uint64_t>(rel_off);
        rel_off += (uint64_t) aligned_tensor_bytes;
    }
    hdr.pad_to(kAlign);

    std::filesystem::path dst(path);
    std::error_code ec;
    if (dst.has_parent_path()) std::filesystem::create_directories(dst.parent_path(), ec);
    if (ec) {
        err = "freeweight: cannot create directory for " + path + ": " + ec.message();
        return false;
    }
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path tmp = path + ".tmp." + std::to_string(stamp);
    {
        std::ofstream fout(tmp, std::ios::binary);
        if (!fout) {
            err = "freeweight: cannot open " + tmp.string() + " for writing";
            return false;
        }
        fout.write(reinterpret_cast<const char*>(hdr.bytes.data()), (std::streamsize) hdr.bytes.size());
        const size_t pad = aligned_tensor_bytes - per_tensor_bytes;
        const uint8_t zeros[kAlign] = {};
        for (size_t i = 0; i < layer_bases.size(); ++i) {
            fout.write(reinterpret_cast<const char*>(layer_bases[i].data()), (std::streamsize) per_tensor_bytes);
            if (pad > 0) fout.write(reinterpret_cast<const char*>(zeros), (std::streamsize) pad);
        }
        if (!fout.good()) {
            err = "freeweight: write failed for " + tmp.string();
            return false;
        }
    }
    if (!atomic_rename_replace(tmp, dst)) {
        err = "freeweight: failed to move " + tmp.string() + " into place at " + path;
        return false;
    }
    return true;
}

}  // namespace basalt::freeweight
