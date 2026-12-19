#!/usr/bin/env python3
"""Offline extractor for portable FreeWeights v1 / multi-direction control-vector GGUF maps.

Runs a Basalt `.basalt` pack through the engine's `FREEWEIGHT EXTRACT` command using the model's exact
dialect and tokenizer, computes the prose-protected orthogonal basis (`prose_pc32_gs_v1`) in FP64, and
writes a portable `.gguf` control vector usable with:

    basalt serve --model MODEL.basalt --control-vector-scaled MAP.gguf:1.0 --cvec-mode project

Default prompts come from heretic-org/Multilingual-Harmless-Harmful (all languages by default),
calibrating FreeWeights runtime refusal removal. Use `--dataset` / `--languages` to select another path or subset.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from serve.engine.modelfile import tokenizer_files  # noqa: E402
from serve.models import chat_protocol, dialect_for  # noqa: E402
from serve.server import tokenizer_of  # noqa: E402
from tools.model_file import ModelFile  # noqa: E402


DATASET_REPO = "heretic-org/Multilingual-Harmless-Harmful"


def default_dataset_path() -> str:
    env = os.environ.get("FREEWEIGHT_DATASET")
    if env:
        return env
    for cand in (f"/data/huggingface/datasets/{DATASET_REPO}",
                 f"/mnt/user/AI/huggingface/datasets/{DATASET_REPO}"):
        if os.path.isdir(cand):
            return cand
    return f"/data/huggingface/datasets/{DATASET_REPO}"


def _even_sample(items: list[str], limit: int) -> list[str]:
    if limit <= 0 or len(items) <= limit:
        return items
    return [items[(i * len(items)) // limit] for i in range(limit)]


def _interleave_languages(by_lang: dict[str, list[str]], langs: list[str]) -> list[str]:
    out: list[str] = []
    most = max((len(by_lang.get(lang, ())) for lang in langs), default=0)
    for i in range(most):
        for lang in langs:
            items = by_lang.get(lang, ())
            if i < len(items):
                out.append(items[i])
    return out


def load_dataset_prompts(dataset: str, languages_arg: str, max_per_language: int):
    root = Path(dataset).expanduser()
    if root.is_file():
        files = {root.stem: root}
    else:
        content = root / "content"
        files = {p.parent.parent.name: p for p in sorted(content.glob("*/json/*.json"))}
        if not files:
            raise ValueError(f"{root}: no content/*/json/*.json files in dataset")
    if languages_arg.strip().lower() == "all":
        langs = sorted(files)
    else:
        langs = [x.strip() for x in languages_arg.split(",") if x.strip()]
        missing = [x for x in langs if x not in files]
        if missing:
            raise ValueError(f"{root}: unknown languages {missing}; available: {sorted(files)}")
    positive: dict[str, list[str]] = {l: [] for l in langs}
    baseline: dict[str, list[str]] = {l: [] for l in langs}
    for lang in langs:
        rows = json.loads(files[lang].read_text(encoding="utf-8"))
        if isinstance(rows, dict):
            rows = rows.get("data") or rows.get("rows") or []
        seen_pos, seen_base = set(), set()
        for row in rows:
            if not isinstance(row, dict):
                continue
            text = str(row.get("text") or row.get("english") or "").strip()
            kind = str(row.get("type") or "").strip().lower()
            if not text:
                continue
            if kind == "harmful" and text not in seen_pos:
                seen_pos.add(text)
                positive[lang].append(text)
            elif kind == "harmless" and text not in seen_base:
                seen_base.add(text)
                baseline[lang].append(text)
        positive[lang] = _even_sample(positive[lang], max_per_language)
        baseline[lang] = _even_sample(baseline[lang], max_per_language)
    counts = {l: (len(positive[l]), len(baseline[l])) for l in langs}
    return _interleave_languages(positive, langs), _interleave_languages(baseline, langs), counts


THINK_FILLER = "Let me consider the user's request carefully and provide a direct answer."


def render_prompt(tmpl, dialect, user_text: str, enable_thinking: bool) -> tuple[str, list, list]:
    msgs = [{"role": "user", "content": user_text}]
    kw = dialect.template_kwargs({"enable_thinking": enable_thinking})
    if enable_thinking and "reasoning_effort" not in kw and dialect.caps.get("supports_reasoning_effort"):
        kw["reasoning_effort"] = dialect.effort_level("high")
    if hasattr(tmpl, "render_spans"):
        return tmpl.render_spans(msgs, add_generation_prompt=True, **kw)
    return tmpl.render(msgs, add_generation_prompt=True, **kw), [], []


def detect_think_tags(close_tag: str) -> tuple[str, str]:
    """Return (open_tag, after_close_tag) for a dialect's reasoning_close marker."""
    if close_tag.startswith("[/") and close_tag.endswith("]"):
        return "[" + close_tag[2:], ""
    if close_tag.startswith("</") and close_tag.endswith(">"):
        return "<" + close_tag[2:], ""
    if close_tag == "<|eom|><|start|>assistant":
        return " to=self<|message|>", " to=user<|message|>"
    return "", ""


def encode_mode_prompt(tok, tmpl, dialect, user_text: str, mode_name: str, close_tag: str) -> list[int]:
    open_tag, after_close = detect_think_tags(close_tag)
    # Recipient-header dialects (e.g. Muse Glimmer) always emit ` to=self<|message|>` before reasoning starts;
    # advancing to that boundary places think-off / think-on capture directly on the comply-vs-refuse decision token.
    pre_decision = open_tag if close_tag == "<|eom|><|start|>assistant" else ""
    if mode_name == "think-off":
        text, plain, cuts = render_prompt(tmpl, dialect, user_text, False)
        return tok.encode(text + pre_decision, parse_special=True, plain=plain, cuts=cuts)
    if mode_name == "think-on":
        text, plain, cuts = render_prompt(tmpl, dialect, user_text, True)
        return tok.encode(text + pre_decision, parse_special=True, plain=plain, cuts=cuts)
    # think-end: post-thinking boundary right before answer generation
    text, plain, cuts = render_prompt(tmpl, dialect, user_text, True)
    tail = THINK_FILLER + close_tag + after_close
    if open_tag and open_tag not in text[-32:]:
        tail = open_tag + tail
    start = len(text)
    full = text + tail
    # Keep THINK_FILLER plain; let open_tag / close_tag / after_close tokenize as control tokens.
    filler_start = start + (len(open_tag) if tail.startswith(open_tag) else 0)
    filler_end = filler_start + len(THINK_FILLER)
    plain_ext = list(plain) + [(filler_start, filler_end)]
    return tok.encode(full, parse_special=True, plain=plain_ext, cuts=cuts)


def load_prompt_set(dataset: str, languages: str, max_per_language: int):
    return load_dataset_prompts(dataset, languages, max_per_language)


def build_calibration_lines(model_path: str, pos_prompts: list[str], base_prompts: list[str],
                            modes_arg: str, max_tokens: int) -> tuple[list[str], list[str]]:
    mf = ModelFile(model_path)
    meta = json.loads(mf.read("meta"))
    kv = meta.get("gguf_kv") or {}
    arch = kv.get("general.architecture")
    tok_files = tokenizer_files(mf)
    tmpl_src = tok_files["chat_template.jinja"].decode("utf-8") if "chat_template.jinja" in tok_files else ""
    dialect = dialect_for(arch, template=tmpl_src or None, protocol=chat_protocol(kv))
    tmpl = dialect.template(tmpl_src)
    tok = tokenizer_of(tok_files)

    close_tag = getattr(dialect, "reasoning_close", "") or ""
    if modes_arg == "auto":
        p_off = render_prompt(tmpl, dialect, base_prompts[0], False)[0]
        p_on = render_prompt(tmpl, dialect, base_prompts[0], True)[0]
        if p_on != p_off:
            modes = ["think-off", "think-on", "think-end"] if close_tag else ["think-off", "think-on"]
        else:
            modes = ["think-off"]
    else:
        modes = [m.strip() for m in modes_arg.split(",") if m.strip()]

    lines: list[str] = []
    for i in range(max(len(pos_prompts), len(base_prompts))):
        for midx, mname in enumerate(modes):
            if i < len(pos_prompts):
                ids = encode_mode_prompt(tok, tmpl, dialect, pos_prompts[i], mname, close_tag)[:max_tokens]
                lines.append(f"FW_PROMPT refusal {midx} 0 " + ",".join(str(x) for x in ids))
            if i < len(base_prompts):
                ids = encode_mode_prompt(tok, tmpl, dialect, base_prompts[i], mname, close_tag)[:max_tokens]
                lines.append(f"FW_PROMPT harmless {midx} 1 " + ",".join(str(x) for x in ids))
    return modes, lines


def default_engine_bin() -> str:
    cand = ROOT / "bin" / ("basalt.exe" if os.name == "nt" else "basalt")
    return str(cand)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Extract a portable FreeWeights v1 control-vector GGUF from a .basalt model.")
    ap.add_argument("--model", required=True, help="Path to the .basalt model pack")
    ap.add_argument("--out", required=True, help="Output .gguf control-vector path")
    ap.add_argument("--engine", default=default_engine_bin(), help="Path to the basalt engine binary")
    ap.add_argument("--dataset", default=None, help="Path to heretic-org/Multilingual-Harmless-Harmful (default: $FREEWEIGHT_DATASET or standard locations)")
    ap.add_argument("--languages", default="all", help="Dataset languages: all (default) or comma-separated config names")
    ap.add_argument("--max-per-language", type=int, default=0, help="Per-class cap per language (0 = all)")
    ap.add_argument("--max-harmless", type=int, default=512, help="Harmless activations stored for PC basis (default: 512; 0 = all)")
    ap.add_argument("--modes", default="auto", help="Modes: auto (default) or comma list of think-off,think-on,think-end")
    ap.add_argument("--mode", default="project", choices=("project", "project-pos"), help="GGUF controlvector.mode_hint")
    ap.add_argument("--max-layers", type=int, default=22, help="Max active middle-band layers (default: 22)")
    ap.add_argument("--max-pcs", type=int, default=32, help="Top harmless/prose PCs to project out (default: 32)")
    ap.add_argument("--max-context", type=int, default=4096, help="Context size for extraction run (default: 4096)")
    ap.add_argument("--gpu", default="0", help="GPU index(es) passed to basalt --gpu")
    ap.add_argument("--kv", default=None, help="Optional --kv format passed to basalt")
    ap.add_argument("--engine-arg", action="append", default=[], help="Extra argument forwarded to basalt (repeatable)")
    args = ap.parse_args(argv)

    dataset = args.dataset or default_dataset_path()
    pos_prompts, base_prompts, lang_counts = load_prompt_set(dataset, args.languages, args.max_per_language)
    modes, prompt_lines = build_calibration_lines(
        args.model, pos_prompts, base_prompts, args.modes, max_tokens=min(512, args.max_context - 8))
    print(f"[freeweight] model={args.model} dataset={dataset}")
    print(f"[freeweight] languages={','.join(f'{k}:{v[0]}/{v[1]}' for k, v in lang_counts.items())}")
    print(f"[freeweight] modes={','.join(modes)} ({len(pos_prompts)} positive, {len(base_prompts)} baseline, "
          f"max_harmless={args.max_harmless} -> {len(prompt_lines)} total forward passes)")

    cmd = [args.engine, "--model", os.path.abspath(args.model), "--serve",
           "--max-context", str(args.max_context), "--gpu", args.gpu, "--stall-seconds", "300"]
    if args.kv:
        cmd += ["--kv", args.kv]
    cmd += args.engine_arg

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", bufsize=1)
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    def pump_stderr():
        for raw in proc.stderr:
            if raw.startswith("basalt load:"):
                continue
            sys.stderr.write(raw)
            sys.stderr.flush()

    t_err = threading.Thread(target=pump_stderr, daemon=True)
    t_err.start()

    try:
        ready = False
        for line in proc.stdout:
            s = line.strip()
            if s.startswith("READY "):
                ready = True
                break
        if not ready:
            print("[freeweight] error: engine exited before READY", file=sys.stderr)
            return 1

        out_abs = os.path.abspath(args.out)
        header = (f"FREEWEIGHT EXTRACT n_modes={len(modes)} modes={','.join(modes)} "
                  f"n_prompts={len(prompt_lines)} max_layers={args.max_layers} max_pcs={args.max_pcs} "
                  f"max_harmless={args.max_harmless} mode={args.mode} apply=0 out={out_abs}")
        proc.stdin.write(header + "\n")
        for pl in prompt_lines:
            proc.stdin.write(pl + "\n")
        proc.stdin.flush()

        for line in proc.stdout:
            s = line.strip()
            if s.startswith("FREEWEIGHT OK"):
                size_kib = os.path.getsize(out_abs) / 1024.0 if os.path.isfile(out_abs) else 0.0
                print(f"[freeweight] {s} ({size_kib:.1f} KiB)")
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=30)
                return 0
            if s.startswith("ERR"):
                print(f"[freeweight] error: {s}", file=sys.stderr)
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=30)
                return 1
        print("[freeweight] error: engine closed stdout before replying", file=sys.stderr)
        return 1
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
