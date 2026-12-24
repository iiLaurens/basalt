// src/freeweight/runtime.cpp - startup loader and --serve protocol handler for control vectors / FreeWeights extraction.
#include "basalt/freeweight/runtime.hpp"
#include "basalt/freeweight/basis.hpp"
#include "basalt/freeweight/gguf_io.hpp"
#include "basalt/freeweight/projection.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::freeweight {
namespace {

using Clock = std::chrono::steady_clock;

constexpr int32_t kProseSamplesPerPassage = 16;

void parse_kv_line(
    const std::string& rest,
    const char* tail_key,
    std::vector<std::pair<std::string, std::string>>& kvs,
    std::string& tail_val) {
    kvs.clear();
    tail_val.clear();
    size_t i = 0;
    const size_t n = rest.size();
    const std::string tprefix = tail_key ? (std::string(tail_key) + "=") : std::string();
    while (i < n) {
        while (i < n && rest[i] == ' ') ++i;
        if (i >= n) break;
        if (!tprefix.empty() && rest.compare(i, tprefix.size(), tprefix) == 0) {
            tail_val = rest.substr(i + tprefix.size());
            return;
        }
        size_t j = i;
        while (j < n && rest[j] != ' ') ++j;
        const std::string tok = rest.substr(i, j - i);
        const size_t eq = tok.find('=');
        if (eq != std::string::npos) kvs.emplace_back(tok.substr(0, eq), tok.substr(eq + 1));
        i = j;
    }
}

std::string find_kv(const std::vector<std::pair<std::string, std::string>>& kvs, const char* key, const std::string& def = {}) {
    for (const auto& [k, v] : kvs) {
        if (k == key) return v;
    }
    return def;
}

bool parse_csv_tokens(const std::string& csv, std::vector<int32_t>& out) {
    out.clear();
    size_t i = 0;
    while (i < csv.size()) {
        size_t j = csv.find(',', i);
        if (j == std::string::npos) j = csv.size();
        if (j > i) {
            char* end = nullptr;
            const long v = std::strtol(csv.c_str() + i, &end, 10);
            if (end != csv.c_str() + j) return false;
            out.push_back((int32_t) v);
        }
        i = j + 1;
    }
    return !out.empty();
}

void emit_err(const std::string& msg) {
    std::printf("ERR freeweight: %s\n", msg.c_str());
    std::fflush(stdout);
}

}  // namespace

bool apply_startup(
    const Options& opt,
    const core::ModelFile& /*file*/,
    const std::string& /*model_path*/,
    const model::ModelDesc& desc,
    const std::vector<int>& device_ids,
    std::string& err) {
    if (!opt.active()) return true;

    const auto t0 = Clock::now();
    LoadedMap map;
    if (!load_control_vectors(opt.files, (int32_t) desc.n_layers, (int32_t) desc.n_embd,
                              opt.mode, opt.mode_given, opt.single_layer,
                              opt.layer_start, opt.layer_end, map, err)) {
        return false;
    }
    if (!map.meta.arch.empty() && !desc.arch.empty() && map.meta.arch != desc.arch) {
        basalt::log::warn("basalt cvec", "control vector was made for '%s', model is '%s'",
                          map.meta.arch.c_str(), desc.arch.c_str());
    }
    const int32_t first = opt.layer_start > 0 ? opt.layer_start : 1;
    const int32_t last = (opt.layer_end > 0 && opt.layer_end < desc.n_layers) ? opt.layer_end : (int32_t) desc.n_layers - 1;
    if (!upload(map.dirs, map.active, (int32_t) desc.n_layers, (int32_t) desc.n_embd, map.meta.n_dir,
                map.effective_mode, map.effective_scale, first, last, device_ids, err)) {
        return false;
    }
    const StatusInfo st = status();
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    basalt::log::info("basalt cvec", "control vector mode = %s, layers %d..%d (%d active x %d dirs, scale=%.3f) in %.1f ms",
                      mode_name(st.mode), st.first, st.last, st.active_layers, st.n_dir, st.scale, ms);
    return true;
}

void handle_serve_command(
    const std::string& line,
    model::ModelSession& session,
    const core::ModelFile& file,
    const std::string& model_path,
    const model::ModelDesc& desc,
    const std::vector<int>& device_ids,
    const Options& opt,
    const std::function<bool(std::string&)>& read_next_line) {
    const std::string fp = model_hash(file, model_path, desc);
    const std::string fam = model_family(file, model_path, desc);

    std::string rest = line.size() > 11 ? line.substr(11) : std::string();
    const size_t sp = rest.find(' ');
    const std::string sub = sp == std::string::npos ? rest : rest.substr(0, sp);
    const std::string args = sp == std::string::npos ? std::string() : rest.substr(sp + 1);

    if (sub == "STATUS") {
        const StatusInfo st = status();
        std::printf("FREEWEIGHT OK loaded=%d enabled=%d layers=%d n_dir=%d mode=%s strength=%.4f hash=%s family=%s arch=%s n_embd=%lld n_layers=%lld\n",
                    st.is_loaded ? 1 : 0, st.is_enabled ? 1 : 0, st.active_layers, st.n_dir,
                    mode_name(st.mode), st.scale, fp.c_str(), fam.c_str(), desc.arch.c_str(),
                    (long long) desc.n_embd, (long long) desc.n_layers);
        std::fflush(stdout);
        return;
    }

    if (sub == "UNLOAD") {
        unload();
        std::printf("FREEWEIGHT OK loaded=0\n");
        std::fflush(stdout);
        return;
    }

    if (sub == "SCALE") {
        if (!loaded()) { emit_err("SCALE requires a loaded control vector"); return; }
        std::string val = args;
        if (val.rfind("scale=", 0) == 0) val = val.substr(6);
        else if (val.rfind("strength=", 0) == 0) val = val.substr(9);
        char* end = nullptr;
        const float s = std::strtof(val.c_str(), &end);
        if (val.empty() || end == val.c_str() || *end != '\0' || !std::isfinite(s)) {
            emit_err("SCALE requires a finite float");
            return;
        }
        if (!set_default_scale(s) || !set_scale(s)) {
            emit_err("SCALE rejected non-finite value");
            return;
        }
        const StatusInfo st = status();
        std::printf("FREEWEIGHT OK loaded=1 enabled=%d strength=%.4f\n", st.is_enabled ? 1 : 0, st.scale);
        std::fflush(stdout);
        return;
    }

    if (sub == "LOAD") {
        std::vector<std::pair<std::string, std::string>> kvs;
        std::string path;
        parse_kv_line(args, "path", kvs, path);
        if (path.empty()) { emit_err("LOAD requires path=<file.gguf>"); return; }
        Mode mode = opt.mode;
        bool mode_given = opt.mode_given;
        if (const std::string ms = find_kv(kvs, "mode"); !ms.empty()) {
            if (!parse_mode(ms, mode)) { emit_err("invalid mode: " + ms); return; }
            mode_given = true;
        }
        float scale = 1.0f;
        if (const std::string ss = find_kv(kvs, "strength"); !ss.empty()) scale = std::strtof(ss.c_str(), nullptr);
        else if (const std::string ss2 = find_kv(kvs, "scale"); !ss2.empty()) scale = std::strtof(ss2.c_str(), nullptr);
        int32_t lstart = opt.layer_start;
        int32_t lend = opt.layer_end;
        if (const std::string s = find_kv(kvs, "layer_start"); !s.empty()) lstart = std::atoi(s.c_str());
        if (const std::string s = find_kv(kvs, "layer_end"); !s.empty()) lend = std::atoi(s.c_str());

        LoadedMap map;
        std::string err;
        if (!load_control_vectors({{path, scale}}, (int32_t) desc.n_layers, (int32_t) desc.n_embd,
                                  mode, mode_given, opt.single_layer, lstart, lend, map, err)) {
            emit_err(err);
            return;
        }
        const int32_t first = lstart > 0 ? lstart : 1;
        const int32_t last = (lend > 0 && lend < desc.n_layers) ? lend : (int32_t) desc.n_layers - 1;
        if (!upload(map.dirs, map.active, (int32_t) desc.n_layers, (int32_t) desc.n_embd, map.meta.n_dir,
                    map.effective_mode, map.effective_scale, first, last, device_ids, err)) {
            emit_err(err);
            return;
        }
        const StatusInfo st = status();
        basalt::log::info("basalt cvec", "loaded %s (%d layers x %d dirs, mode=%s, scale=%.3f)",
                          path.c_str(), st.active_layers, st.n_dir, mode_name(st.mode), st.scale);
        std::printf("FREEWEIGHT OK loaded=1 layers=%d n_dir=%d mode=%s path=%s\n",
                    st.active_layers, st.n_dir, mode_name(st.mode), path.c_str());
        std::fflush(stdout);
        return;
    }

    if (sub == "EXTRACT") {
        const auto t0 = Clock::now();
        std::vector<std::pair<std::string, std::string>> kvs;
        std::string out_path;
        parse_kv_line(args, "out", kvs, out_path);
        const int32_t n_modes = std::atoi(find_kv(kvs, "n_modes", "1").c_str());
        const int32_t n_prompts = std::atoi(find_kv(kvs, "n_prompts", "0").c_str());
        const std::string modes_csv = find_kv(kvs, "modes", "think-off");
        const int32_t max_active = std::max<int32_t>(1, std::atoi(find_kv(kvs, "max_layers", "22").c_str()));
        const int32_t max_pcs = std::max<int32_t>(0, std::atoi(find_kv(kvs, "max_pcs", "32").c_str()));
        const int32_t max_harmless = std::max<int32_t>(0, std::atoi(find_kv(kvs, "max_harmless", "512").c_str()));
        const bool do_apply = find_kv(kvs, "apply", "0") != "0";
        Mode mode = Mode::Project;
        if (const std::string ms = find_kv(kvs, "mode"); !ms.empty() && !parse_mode(ms, mode)) {
            emit_err("invalid mode: " + ms);
            return;
        }
        float scale = 1.0f;
        if (const std::string ss = find_kv(kvs, "scale"); !ss.empty()) scale = std::strtof(ss.c_str(), nullptr);
        int32_t lstart = opt.layer_start;
        int32_t lend = opt.layer_end;
        if (const std::string s = find_kv(kvs, "layer_start"); !s.empty()) lstart = std::atoi(s.c_str());
        if (const std::string s = find_kv(kvs, "layer_end"); !s.empty()) lend = std::atoi(s.c_str());
        if (out_path.empty()) { emit_err("EXTRACT requires out=<path.gguf>"); return; }
        if (n_modes < 1 || n_modes > 8 || n_prompts < 2) {
            emit_err("EXTRACT requires n_modes in [1,8] and n_prompts >= 2");
            return;
        }

        const int32_t n_layers = (int32_t) desc.n_layers;
        const int32_t n_embd = (int32_t) desc.n_embd;
        const size_t layer_embd = (size_t) n_layers * (size_t) n_embd;

        struct PromptItem {
            int kind = 0;       // 0 = positive/contrast, 1 = baseline/harmless, 2 = prose
            int mode_idx = 0;
            bool want_mid = false;
            std::vector<int32_t> tokens;
        };
        std::vector<PromptItem> prompts;
        prompts.reserve((size_t) n_prompts);

        int32_t total_harmless_vecs = 0;
        std::vector<int32_t> count_pos((size_t) n_modes, 0);
        std::vector<int32_t> count_neg((size_t) n_modes, 0);

        for (int32_t p = 0; p < n_prompts; ++p) {
            std::string pline;
            if (!read_next_line(pline)) { emit_err("unexpected EOF while reading FW_PROMPT lines"); return; }
            std::istringstream iss(pline);
            std::string tag, kind_s, csv;
            int midx = 0, wmid = 0;
            if (!(iss >> tag >> kind_s >> midx >> wmid >> csv) || tag != "FW_PROMPT") {
                emit_err("malformed FW_PROMPT line at index " + std::to_string(p));
                return;
            }
            PromptItem item;
            if (kind_s == "refusal" || kind_s == "positive") item.kind = 0;
            else if (kind_s == "harmless" || kind_s == "baseline") item.kind = 1;
            else if (kind_s == "prose") item.kind = 2;
            else { emit_err("unknown prompt kind: " + kind_s); return; }
            item.mode_idx = midx;
            item.want_mid = (wmid != 0);
            if (!parse_csv_tokens(csv, item.tokens)) {
                emit_err("empty or invalid token list at prompt " + std::to_string(p));
                return;
            }
            if (item.kind == 0) {
                if (midx < 0 || midx >= n_modes) { emit_err("mode_idx out of range"); return; }
                ++count_pos[(size_t) midx];
            } else if (item.kind == 1) {
                if (midx < 0 || midx >= n_modes) { emit_err("mode_idx out of range"); return; }
                ++count_neg[(size_t) midx];
                total_harmless_vecs += item.want_mid ? 2 : 1;
            } else {
                const int32_t nt = (int32_t) item.tokens.size();
                if (nt >= 4) total_harmless_vecs += std::min<int32_t>(kProseSamplesPerPassage, nt - 1);
            }
            prompts.push_back(std::move(item));
        }

        for (int32_t m = 0; m < n_modes; ++m) {
            if (count_pos[(size_t) m] == 0 || count_neg[(size_t) m] == 0) {
                emit_err("mode " + std::to_string(m) + " missing positive or baseline prompts");
                return;
            }
        }

        basalt::log::info("basalt cvec", "extracting %d-mode orthogonal basis (%d prompts, hash=%s family=%s) -> %s",
                          n_modes, n_prompts, fp.c_str(), fam.c_str(), out_path.c_str());

        std::string err;
        if (!capture_prepare(n_layers, n_embd, kProseSamplesPerPassage, err)) { emit_err(err); return; }
        struct CapGuard { ~CapGuard() { capture_finish(); } } cap_guard;

        std::vector<std::vector<double>> sum_pos((size_t) n_modes, std::vector<double>(layer_embd, 0.0));
        std::vector<std::vector<double>> sum_neg((size_t) n_modes, std::vector<double>(layer_embd, 0.0));
        const int32_t harmless_cap = (max_harmless > 0 && total_harmless_vecs > max_harmless)
            ? max_harmless : total_harmless_vecs;
        std::vector<std::vector<float>> harmless_all((size_t) n_layers);
        for (int32_t il = 0; il < n_layers; ++il) {
            harmless_all[(size_t) il].resize((size_t) std::max<int32_t>(1, harmless_cap) * (size_t) n_embd, 0.0f);
        }

        int32_t harmless_stored = 0;
        const int32_t progress_every = std::max<int32_t>(500, n_prompts / 20);
        std::vector<int32_t> visit_order;
        std::vector<float> cur_acts;
        std::vector<int32_t> cur_order;

        for (int32_t p = 0; p < n_prompts; ++p) {
            basalt::core::progress_beat();
            if ((p + 1) % progress_every == 0 || p + 1 == n_prompts) {
                basalt::log::info("basalt cvec", "extract progress %d/%d", p + 1, n_prompts);
            }
            const PromptItem& item = prompts[(size_t) p];
            const int32_t nt = (int32_t) item.tokens.size();
            if (item.kind == 2 && nt < 4) continue;

            std::vector<int32_t> targets;
            if (item.kind == 0) {
                targets.push_back(nt - 1);
            } else if (item.kind == 1) {
                targets.push_back(nt - 1);
                if (item.want_mid) targets.push_back(nt / 2);
            } else {
                const int32_t ns = std::min<int32_t>(kProseSamplesPerPassage, nt - 1);
                targets.resize((size_t) ns);
                for (int32_t si = 0; si < ns; ++si) {
                    targets[(size_t) si] = 1 + (int32_t) (((int64_t) si * (int64_t) (nt - 2)) / std::max<int32_t>(1, ns - 1));
                }
            }

            const bool first_prompt = (p == 0);
            capture_arm(targets, first_prompt);

            model::PrefillRequest pr;
            pr.tokens = item.tokens.data();
            pr.n_tokens = nt;
            pr.pos = 0;
            pr.rows_after = 0;
            pr.total_tokens = nt;
            pr.more = false;
            const model::Result r = session.prefill_chunk(pr);
            if (!r.ok()) {
                session.end_prompt();
                session.kv_trim(0);
                emit_err("prefill_chunk failed on prompt " + std::to_string(p) + ": " + r.message);
                return;
            }
            if (!capture_collect(cur_acts, cur_order, err)) {
                session.end_prompt();
                session.kv_trim(0);
                emit_err(err);
                return;
            }
            if (first_prompt) visit_order = cur_order;

            const size_t n_samp = targets.size();
            if (item.kind == 0) {
                for (int32_t il = 0; il < n_layers; ++il) {
                    const float* src = cur_acts.data() + ((size_t) il * n_samp + 0) * (size_t) n_embd;
                    double* dst = sum_pos[(size_t) item.mode_idx].data() + (size_t) il * (size_t) n_embd;
                    for (int32_t i = 0; i < n_embd; ++i) dst[i] += (double) src[i];
                }
            } else if (item.kind == 1) {
                for (int32_t il = 0; il < n_layers; ++il) {
                    const float* src0 = cur_acts.data() + ((size_t) il * n_samp + 0) * (size_t) n_embd;
                    double* dst = sum_neg[(size_t) item.mode_idx].data() + (size_t) il * (size_t) n_embd;
                    for (int32_t i = 0; i < n_embd; ++i) dst[i] += (double) src0[i];
                    if (harmless_stored < harmless_cap) {
                        std::memcpy(harmless_all[(size_t) il].data() + (size_t) harmless_stored * (size_t) n_embd,
                                    src0, (size_t) n_embd * sizeof(float));
                    }
                }
                if (harmless_stored < harmless_cap) ++harmless_stored;
                if (item.want_mid && n_samp >= 2 && harmless_stored < harmless_cap) {
                    for (int32_t il = 0; il < n_layers; ++il) {
                        const float* src1 = cur_acts.data() + ((size_t) il * n_samp + 1) * (size_t) n_embd;
                        std::memcpy(harmless_all[(size_t) il].data() + (size_t) harmless_stored * (size_t) n_embd,
                                    src1, (size_t) n_embd * sizeof(float));
                    }
                    ++harmless_stored;
                }
            } else {
                for (size_t si = 0; si < n_samp && harmless_stored < harmless_cap; ++si) {
                    for (int32_t il = 0; il < n_layers; ++il) {
                        const float* src = cur_acts.data() + ((size_t) il * n_samp + si) * (size_t) n_embd;
                        std::memcpy(harmless_all[(size_t) il].data() + (size_t) harmless_stored * (size_t) n_embd,
                                    src, (size_t) n_embd * sizeof(float));
                    }
                    ++harmless_stored;
                }
            }
        }

        capture_finish();
        session.end_prompt();
        session.kv_trim(0);

        if (visit_order.empty()) {
            emit_err("no layer activations were captured (model architecture may not be hooked)");
            return;
        }

        const std::vector<int32_t> active_layers = select_active_layers(visit_order, n_layers, (size_t) max_active);
        if (active_layers.empty()) { emit_err("selected active layer band is empty"); return; }

        const size_t layer_stride = (size_t) n_embd * (size_t) n_modes;
        std::vector<float> flat_dirs((size_t) n_layers * layer_stride, 0.0f);
        std::vector<uint8_t> flat_active((size_t) n_layers, 0);
        std::vector<std::vector<float>> layer_bases;
        layer_bases.reserve(active_layers.size());

        std::vector<float> mode_diffs(layer_stride);
        std::vector<float> basis_buf(layer_stride);
        const int32_t k_harmless_pcs = max_pcs > 0 ? std::max<int32_t>(std::min<int32_t>(8, max_pcs), std::min<int32_t>(max_pcs, harmless_stored / 4)) : 0;

        for (int32_t il : active_layers) {
            for (int32_t m = 0; m < n_modes; ++m) {
                const double inv_p = 1.0 / (double) count_pos[(size_t) m];
                const double inv_n = 1.0 / (double) count_neg[(size_t) m];
                const double* sp_v = sum_pos[(size_t) m].data() + (size_t) il * (size_t) n_embd;
                const double* sn_v = sum_neg[(size_t) m].data() + (size_t) il * (size_t) n_embd;
                float* md = mode_diffs.data() + (size_t) m * (size_t) n_embd;
                for (int32_t i = 0; i < n_embd; ++i) md[i] = (float) (sp_v[i] * inv_p - sn_v[i] * inv_n);
            }
            const int32_t n_valid = compute_layer_basis(
                harmless_all[(size_t) il].data(),
                harmless_stored,
                mode_diffs.data(),
                n_modes,
                n_embd,
                k_harmless_pcs,
                basis_buf.data());
            layer_bases.push_back(basis_buf);
            if (n_valid > 0) {
                std::memcpy(flat_dirs.data() + (size_t) il * layer_stride, basis_buf.data(), layer_stride * sizeof(float));
                flat_active[(size_t) il] = 1;
            }
        }

        MapMeta meta;
        meta.family = fam;
        meta.arch = desc.arch;
        meta.model_hash = fp;
        meta.modes = modes_csv;
        meta.method = "prose_pc32_gs_v1";
        meta.mode_hint = mode_name(mode);
        meta.n_layers = n_layers;
        meta.n_embd = n_embd;
        meta.n_dir = n_modes;

        if (!write_map_gguf(out_path, meta, active_layers, layer_bases, err)) {
            emit_err(err);
            return;
        }

        int32_t uploaded_layers = (int32_t) active_layers.size();
        if (do_apply) {
            const int32_t first = lstart > 0 ? lstart : 1;
            const int32_t last = (lend > 0 && lend < n_layers) ? lend : (n_layers - 1);
            if (!upload(flat_dirs, flat_active, n_layers, n_embd, n_modes, mode, scale, first, last, device_ids, err)) {
                emit_err(err);
                return;
            }
            uploaded_layers = status().active_layers;
        }

        const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
        const double kib = (double) (active_layers.size() * layer_stride * sizeof(float)) / 1024.0;
        basalt::log::info("basalt cvec", "extracted %zu/%d layers x %d dirs (%s, %.1f KiB, pcs=%d) in %.2fs -> %s",
                          active_layers.size(), n_layers, n_modes, modes_csv.c_str(), kib, k_harmless_pcs, sec, out_path.c_str());
        std::printf("FREEWEIGHT OK extracted=1 applied=%d layers=%d n_dir=%d pcs=%d seconds=%.2f path=%s\n",
                    do_apply ? 1 : 0, uploaded_layers, n_modes, k_harmless_pcs, sec, out_path.c_str());
        std::fflush(stdout);
        return;
    }

    emit_err("unknown command: " + sub);
}

}  // namespace basalt::freeweight
