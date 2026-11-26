"""Feature-isolation serving benchmark: change one vLLM feature at a time.

For each config a fresh `vllm serve` is started, warmed up once, then every
(workload, concurrency, repeat) point runs `vllm bench serve` and saves its JSON.
Existing result files are skipped, so an interrupted sweep resumes where it stopped.

Usage:
    python -m featbench.run --out results/feat-2026-11-27
"""

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PORT = 8100

# One change at a time against the defaults. baseline_b repeats baseline on a fresh
# server, to show how much a server restart alone moves the numbers.
CONFIGS: dict[str, list[str]] = {
    "baseline": [],
    "no_prefix_cache": ["--disable-prefix-caching"],
    "no_chunked_prefill": ["--disable-chunked-prefill"],
    "chunk_512": ["--max-num-batched-tokens", "512"],
    "eager": ["--enforce-eager"],
    "baseline_b": [],
}

WORKLOADS: dict[str, list[str]] = {
    "random_512_128": ["--dataset-name", "random", "--random-input-len", "512", "--random-output-len", "128"],
    "shared_prefix_1024": [
        "--dataset-name", "prefix_repetition",
        "--prefix-repetition-prefix-len", "1024",
        "--prefix-repetition-suffix-len", "128",
        "--prefix-repetition-num-prefixes", "4",
        "--prefix-repetition-output-len", "128",
    ],
}

CONCURRENCY = [1, 8, 32]


def num_prompts(conc: int) -> int:
    return max(32, 8 * conc)


def wait_ready(timeout: float = 600) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(2)
    raise TimeoutError("server did not become ready")


def bench(out: Path, name: str, workload: list[str], conc: int, prompts: int, seed: int) -> None:
    cmd = [
        "vllm", "bench", "serve", "--backend", "vllm", "--model", MODEL, "--port", str(PORT),
        *workload, "--num-prompts", str(prompts), "--max-concurrency", str(conc),
        "--seed", str(seed), "--ignore-eos",
        "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,90,99",
        "--save-result", "--result-dir", str(out), "--result-filename", f"{name}.json",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    (out / f"{name}.log").write_text(p.stdout[-8000:] + "\n----- stderr -----\n" + p.stderr[-8000:])
    if p.returncode != 0:
        print(f"    !! {name} failed (rc={p.returncode}), see {name}.log", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    args = ap.parse_args()
    raw = args.out / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    for cfg in args.configs:
        todo = [
            (wl, conc, rep)
            for wl in WORKLOADS for conc in CONCURRENCY for rep in range(args.reps)
            if not (raw / f"{cfg}__{wl}__c{conc}__r{rep}.json").exists()
        ]
        if not todo:
            continue
        print(f"\n##### {cfg}: {len(todo)} runs", flush=True)
        log = open(args.out / f"server_{cfg}.log", "w")
        server = subprocess.Popen(
            ["vllm", "serve", MODEL, "--port", str(PORT), "--gpu-memory-utilization", str(args.gpu_util),
             "--max-model-len", "2048", "--seed", "0", *CONFIGS[cfg]],
            stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            wait_ready()
            bench(raw, f"_warmup_{cfg}", WORKLOADS["random_512_128"], 8, 16, 999)
            for wl, conc, rep in todo:
                name = f"{cfg}__{wl}__c{conc}__r{rep}"
                t = time.time()
                bench(raw, name, WORKLOADS[wl], conc, num_prompts(conc), seed=rep)
                path = raw / f"{name}.json"
                if path.exists():
                    r = json.loads(path.read_text())
                    print(f"  {name}: {r.get('output_throughput', 0):.0f} tok/s, "
                          f"TTFT p50 {r.get('median_ttft_ms', 0):.0f} ms, "
                          f"ITL p50 {r.get('median_itl_ms', 0):.1f} ms ({time.time() - t:.0f}s)", flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
            log.close()
            time.sleep(5)
    print("FEATBENCH_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
