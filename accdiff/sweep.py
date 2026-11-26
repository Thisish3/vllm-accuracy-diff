"""Sweep models x attention backends x KV cache dtypes and compare against Transformers.

1. Each vLLM configuration runs in its own subprocess (accdiff.run_vllm); raw results
   are saved as JSON so a sweep can be resumed and re-analyzed.
2. After the vLLM runs of a model, the Transformers reference scores the same tokens.
3. Each configuration is compared with the reference and with its peers (other
   backends, same model and KV dtype). Outliers are flagged for a closer look.

Usage:
    python -m accdiff.sweep --out results/2026-11-24 --models bigscience/bloom-560m
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

DEFAULT_MODELS = [
    "facebook/opt-125m",            # learned absolute positions
    "bigscience/bloom-560m",        # ALiBi (known bug #67772 with FlashInfer + fp8: positive control)
    "tiiuae/falcon-rw-1b",          # ALiBi
    "HuggingFaceTB/SmolLM2-360M",   # Llama-style, GQA
    "Qwen/Qwen2.5-0.5B-Instruct",   # GQA, RoPE, bias in qkv
    "Qwen/Qwen3-0.6B",              # QK norm
]
DEFAULT_BACKENDS = ["auto", "FLASH_ATTN", "FLASHINFER", "TRITON_ATTN", "FLEX_ATTENTION"]
DEFAULT_KV = ["auto", "fp8"]


def cfg_name(backend: str, kv: str, pc: str) -> str:
    return f"{backend}__kv-{kv}__pc-{pc}"


# vLLM prints either "Using X attention backend" or a "Backends selected" table row
# like "attention |    24 | FLASH_ATTN | ...".
_BACKEND_RE = re.compile(r"Using (\S+) attention backend|^\s*attention\s*\|\s*\d+\s*\|\s*(\S+)", re.M)


def _backend_from_log(log_path: Path) -> str | None:
    """vLLM logs the chosen backend from the engine process, so read it from the saved log."""
    if not log_path.exists():
        return None
    text = log_path.read_text(errors="replace")
    text = re.sub(r"^\(\w+ pid=\d+\) \w+ [\d-]+ [\d:]+ \[[^\]]+\] ", "", text, flags=re.M)
    found = [a or b for a, b in _BACKEND_RE.findall(text)]
    return found[-1] if found else None


def run_config(model: str, backend: str, kv: str, pc: str, out: Path, args) -> dict:
    path = out / model.replace("/", "--") / f"{cfg_name(backend, kv, pc)}.json"
    if path.exists():
        res = json.loads(path.read_text())
        if not res.get("backend_used"):
            res["backend_used"] = _backend_from_log(path.with_suffix(".log"))
        return res
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "accdiff.run_vllm", "--model", model, "--backend", backend,
           "--kv", kv, "--prefix-caching", pc, "--max-len", str(args.max_len), "--gpu-util", str(args.gpu_util)]
    if args.eager:
        cmd.append("--eager")
    print(f"[run] {model} {cfg_name(backend, kv, pc)}", flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    log_path = path.with_suffix(".log")
    stdout_log = "\n".join(l for l in p.stdout.splitlines() if not l.startswith("ACCDIFF_RESULT "))
    log_path.write_text(stdout_log + "\n----- stderr -----\n" + p.stderr)
    try:
        line = next(l for l in reversed(p.stdout.splitlines()) if l.startswith("ACCDIFF_RESULT "))
        res = json.loads(line[len("ACCDIFF_RESULT "):])
    except (StopIteration, json.JSONDecodeError):
        tail = [l for l in p.stderr.strip().splitlines() if l.strip()][-3:]
        res = {"model": model, "backend_requested": backend, "kv": kv, "prefix_caching": pc,
               "error": " | ".join(tail)[-600:], "returncode": p.returncode}
    if not res.get("backend_used"):
        res["backend_used"] = _backend_from_log(log_path)
    path.write_text(json.dumps(res))
    status = "ERROR " + res["error"][-160:] if res.get("error") else f"ok, used={res.get('backend_used')}, load={res.get('load_s')}s"
    print(f"      -> {status}", flush=True)
    return res


def score_against_ref(res: dict, ref_model) -> dict:
    from accdiff.ref_hf import next_token_logprobs

    row = {k: res.get(k) for k in ("backend_requested", "backend_used", "kv", "prefix_caching", "error")}
    if res.get("error"):
        return row
    pf_abs, pf_dnll = [], []
    for name, d in res["prefill"].items():
        ref, _ = next_token_logprobs(ref_model, d["token_ids"])
        got = d["logprobs"]
        diffs = [abs(a - b) for a, b in zip(got, ref)]
        pf_abs.append(statistics.fmean(diffs))
        pf_dnll.append(-statistics.fmean(got) + statistics.fmean(ref))
        row[f"dnll_{name}"] = round(pf_dnll[-1], 4)
    row["prefill_mean_abs"] = round(statistics.fmean(pf_abs), 4)
    row["prefill_max_dnll"] = round(max(pf_dnll, key=abs), 4)
    dc_abs, top = [], []
    for name, d in res["decode"].items():
        ids = d["prompt_ids"] + d["gen_ids"]
        ref, is_top = next_token_logprobs(ref_model, ids, start=len(d["prompt_ids"]))
        dc_abs.append(statistics.fmean(abs(a - b) for a, b in zip(d["logprobs"], ref)))
        top += is_top
    row["decode_mean_abs"] = round(statistics.fmean(dc_abs), 4)
    row["decode_ref_top1"] = round(sum(top) / len(top), 3)
    return row


def flag_rows(rows: list[dict], abs_tol: float, peer_factor: float) -> None:
    """Flag configs far from the reference and far from the model's other configs.

    Peers are all configs of the model that ran, whatever their KV dtype: when only
    one backend supports a dtype, comparing within that dtype would compare a config
    with itself.
    """
    ok = [r for r in rows if not r.get("error")]
    if not ok:
        return
    worst = {id(r): max(abs(r["prefill_max_dnll"]), r["decode_mean_abs"]) for r in ok}
    peer = statistics.median(worst.values())
    for r in ok:
        w = worst[id(r)]
        r["flag"] = w > abs_tol and w > peer_factor * max(peer, 1e-3)
    # The median itself can be a broken config when most configs are broken; also
    # flag anything far above the best config.
    best = min(worst.values())
    for r in ok:
        if worst[id(r)] > abs_tol and worst[id(r)] > 10 * max(best, 1e-3):
            r["flag"] = True


COLS = ["model", "backend_requested", "backend_used", "kv", "prefix_caching",
        "prefill_mean_abs", "prefill_max_dnll", "decode_mean_abs", "decode_ref_top1", "flag", "error"]


def table(rows: list[dict]) -> str:
    lines = ["| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
    for r in rows:
        cells = [str(r.get(c, "")) for c in COLS]
        cells[-1] = cells[-1][:80]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--backends", nargs="*", default=DEFAULT_BACKENDS)
    ap.add_argument("--kv", nargs="*", default=DEFAULT_KV)
    ap.add_argument("--prefix-caching", nargs="*", default=["off"])
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--gpu-util", type=float, default=0.7)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--abs-tol", type=float, default=0.1)
    ap.add_argument("--peer-factor", type=float, default=3.0)
    ap.add_argument("--ref-device", default="cuda")
    args = ap.parse_args()

    import torch

    from accdiff.ref_hf import load

    summary = []
    for mi, model in enumerate(args.models, 1):
        print(f"\n##### model {mi}/{len(args.models)}: {model}", flush=True)
        results = [run_config(model, b, kv, pc, args.out, args)
                   for kv in args.kv for b in args.backends for pc in args.prefix_caching]
        ref_model = load(model, args.ref_device)
        rows = [score_against_ref(r, ref_model) for r in results]
        del ref_model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        flag_rows(rows, args.abs_tol, args.peer_factor)
        for r in rows:
            r["model"] = model
        summary += rows
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
        (args.out / "summary.md").write_text(table(summary))
        print(f"\n=== {model}: {sum(bool(r.get('flag')) for r in rows)} flagged ===\n" + table(rows), flush=True)

    print(f"\n[done] {len(summary)} configs, {sum(bool(r.get('flag')) for r in summary)} flagged", flush=True)


if __name__ == "__main__":
    main()
