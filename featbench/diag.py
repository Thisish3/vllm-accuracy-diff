"""Scheduler diagnostics for a few featbench configs.

For each config, runs one random 512/128 point at concurrency 32 with per-request
details, and records the per-step token histogram (vllm:iteration_tokens_total)
before and after the run, so the difference is this run's step-size distribution.

Usage:
    python -m featbench.diag --out results/diag-2026-11-27
"""

import argparse
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path

from featbench.run import CONFIGS, MODEL, PORT, WORKLOADS, bench, wait_ready

DIAG_CONFIGS = ["baseline", "no_chunked_prefill", "chunk_512"]


def scrape() -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=5) as r:
        return r.read().decode()


def histogram(text: str, name: str) -> dict[str, float]:
    """Cumulative bucket counts of a histogram, keyed by `le`."""
    out = {}
    for m in re.finditer(rf'^{re.escape(name)}_bucket\{{[^}}]*le="([^"]+)"[^}}]*\}} ([0-9.e+]+)$', text, re.M):
        out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    for suffix in ("sum", "count"):
        for m in re.finditer(rf"^{re.escape(name)}_{suffix}(?:\{{[^}}]*\}})? ([0-9.e+]+)$", text, re.M):
            out[suffix] = out.get(suffix, 0.0) + float(m.group(1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for cfg in DIAG_CONFIGS:
        log = open(args.out / f"server_{cfg}.log", "w")
        server = subprocess.Popen(
            ["vllm", "serve", MODEL, "--port", str(PORT), "--gpu-memory-utilization", "0.85",
             "--max-model-len", "2048", "--seed", "0", *CONFIGS[cfg]],
            stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            wait_ready()
            bench(args.out, f"_warmup_{cfg}", WORKLOADS["random_512_128"], 8, 16, 999)
            before = histogram(scrape(), "vllm:iteration_tokens_total")
            name = f"{cfg}__random_512_128__c32"
            cmd_extra = ["--save-detailed"]
            # reuse bench() but with --save-detailed appended through the workload list
            bench(args.out, name, WORKLOADS["random_512_128"] + cmd_extra, 32, 256, seed=0)
            after = histogram(scrape(), "vllm:iteration_tokens_total")
            diff = {k: after.get(k, 0) - before.get(k, 0) for k in after}
            (args.out / f"{cfg}__iteration_tokens.json").write_text(json.dumps(diff, indent=1))
            print(f"{cfg}: steps={diff.get('count', 0):.0f} mean tokens/step={diff.get('sum', 0) / max(diff.get('count', 1), 1):.0f}", flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
            log.close()
            time.sleep(5)
    print("DIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
