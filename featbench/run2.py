"""Second featbench batch: speculative decoding, and an open-loop check of chunk size.

spec:  baseline vs n-gram and draft-model speculative decoding, on random tokens
       (nothing to predict) and on InstructCoder (code edits that copy the prompt).
open:  baseline vs chunk_512 under Poisson arrivals, to see how much of chunk_512's
       median TTFT gain in the closed-loop run came from requests arriving in bunches.

Usage:
    python -m featbench.run2 --out results/feat2-2026-11-27
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

from featbench.run import MODEL, PORT, WORKLOADS, bench, num_prompts, wait_ready

SPEC_NGRAM = '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4, "prompt_lookup_min": 2}'
SPEC_DRAFT = '{"method": "draft_model", "model": "Qwen/Qwen2.5-0.5B-Instruct", "num_speculative_tokens": 4}'

CONFIGS = {
    "baseline": [],
    "spec_ngram": ["--speculative-config", SPEC_NGRAM],
    # Target + draft + two sets of CUDA graphs leave no KV cache on 8 GB at the default
    # max_num_seqs=256; 64 is enough for concurrency 32. baseline_s64 checks that this
    # setting alone does not move the numbers.
    "spec_draft": ["--speculative-config", SPEC_DRAFT, "--max-num-seqs", "64"],
    "baseline_s64": ["--max-num-seqs", "64"],
    "chunk_512": ["--max-num-batched-tokens", "512"],
}

INSTRUCTCODER = ["--dataset-name", "hf", "--dataset-path", "likaixin/InstructCoder", "--hf-output-len", "128"]
OPEN_RATE = ["--request-rate", "8", "--burstiness", "1.0"]

# (config, workload name, workload args, concurrency list, prompts per run or None)
PLAN = [
    *[(cfg, wl, args, [1, 8, 32], None)
      for cfg in ["baseline", "spec_ngram", "spec_draft"]
      for wl, args in [("random_512_128", WORKLOADS["random_512_128"]), ("instructcoder_128", INSTRUCTCODER)]],
    *[("baseline_s64", wl, args, [32], None)
      for wl, args in [("random_512_128", WORKLOADS["random_512_128"]), ("instructcoder_128", INSTRUCTCODER)]],
    *[(cfg, "open_random_r8", WORKLOADS["random_512_128"] + OPEN_RATE, [1000], 400)
      for cfg in ["baseline", "chunk_512"]],
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    raw = args.out / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    for cfg in CONFIGS:
        todo = [
            (wl, wargs, conc, prompts, rep)
            for c, wl, wargs, concs, prompts in PLAN if c == cfg
            for conc in concs for rep in range(args.reps)
            if not (raw / f"{cfg}__{wl}__c{conc}__r{rep}.json").exists()
        ]
        if not todo:
            continue
        print(f"\n##### {cfg}: {len(todo)} runs", flush=True)
        log = open(args.out / f"server_{cfg}.log", "w")
        server = subprocess.Popen(
            ["vllm", "serve", MODEL, "--port", str(PORT), "--gpu-memory-utilization", "0.85",
             "--max-model-len", "2048", "--seed", "0", *CONFIGS[cfg]],
            stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            wait_ready()
            bench(raw, f"_warmup_{cfg}", WORKLOADS["random_512_128"], 8, 16, 999)
            for wl, wargs, conc, prompts, rep in todo:
                name = f"{cfg}__{wl}__c{conc}__r{rep}"
                t = time.time()
                bench(raw, name, wargs, conc, prompts or num_prompts(conc), seed=rep)
                path = raw / f"{name}.json"
                if path.exists():
                    r = json.loads(path.read_text())
                    acc = r.get("spec_decode_acceptance_rate")
                    print(f"  {name}: {r.get('output_throughput', 0):.0f} tok/s, "
                          f"TTFT p50 {r.get('median_ttft_ms', 0):.0f} ms, "
                          f"ITL p50 {r.get('median_itl_ms', 0):.1f} ms"
                          + (f", accept {acc:.1f}%" if acc is not None else "")
                          + f" ({time.time() - t:.0f}s)", flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
            log.close()
            time.sleep(5)
    print("FEATBENCH2_DONE", flush=True)


if __name__ == "__main__":
    main()
