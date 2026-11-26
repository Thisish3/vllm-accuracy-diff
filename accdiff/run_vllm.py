"""Run one vLLM configuration and print its JSON result on a line starting with ACCDIFF_RESULT.

Each configuration runs in its own process: vLLM does not fully release GPU
memory between LLM instances, and a crash in one backend must not end the sweep.

Usage:
    python -m accdiff.run_vllm --model M --backend FLASHINFER --kv fp8 --max-len 4096
"""

import argparse
import json
import logging
import re
import sys
import time
import os

# Run the engine in this process so the backend-selection log reaches our handler.
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from accdiff.texts import DECODE_PROMPTS, TEXTS

DECODE_TOKENS = 48


class _BackendSniffer(logging.Handler):
    """Capture the 'Using X attention backend' line vLLM logs at startup."""

    pattern = re.compile(r"Using (\S+) attention backend")

    def __init__(self) -> None:
        super().__init__()
        self.backends: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        m = self.pattern.search(record.getMessage())
        if m:
            self.backends.append(m.group(1))


def _token_logprobs(prompt_logprobs, token_ids) -> list[float]:
    # prompt_logprobs[0] is None (no prediction for the first token).
    return [d[t].logprob for d, t in zip(prompt_logprobs[1:], token_ids[1:])]


def _model_max_len(model: str, cap: int) -> int:
    """Smaller of `cap` and the model's own position limit (when it declares one)."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model)
    cfg = getattr(cfg, "text_config", cfg)
    limits = [getattr(cfg, k) for k in ("max_position_embeddings", "n_positions", "seq_length")
              if isinstance(getattr(cfg, k, None), int)]
    return min([cap, *limits])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--kv", default="auto", help="kv_cache_dtype: auto, fp8, fp8_e5m2, ...")
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--gpu-util", type=float, default=0.7)
    ap.add_argument("--prefix-caching", choices=["on", "off"], default="off")
    ap.add_argument("--eager", action="store_true", help="disable CUDA graphs / compile")
    args = ap.parse_args()

    sniffer = _BackendSniffer()
    logging.getLogger("vllm").addHandler(sniffer)

    from vllm import LLM, SamplingParams

    kwargs = dict(
        model=args.model,
        max_model_len=_model_max_len(args.model, args.max_len),
        gpu_memory_utilization=args.gpu_util,
        kv_cache_dtype=args.kv,
        enable_prefix_caching=args.prefix_caching == "on",
        enforce_eager=args.eager,
        seed=0,
    )
    if args.backend != "auto":
        kwargs["attention_config"] = {"backend": args.backend}

    t0 = time.time()
    llm = LLM(**kwargs)
    load_s = time.time() - t0
    tok = llm.get_tokenizer()

    # Prefill path: teacher-forced log-probabilities of fixed texts.
    prefill = {}
    sp = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0)
    for name, text in TEXTS.items():
        ids = tok(text)["input_ids"][: kwargs["max_model_len"] - 2]
        out = llm.generate([{"prompt_token_ids": ids}], sp, use_tqdm=False)[0]
        prefill[name] = {"token_ids": ids, "logprobs": _token_logprobs(out.prompt_logprobs, ids)}

    # Decode path: greedy tokens and their log-probabilities.
    decode = {}
    sp = SamplingParams(max_tokens=DECODE_TOKENS, temperature=0.0, logprobs=0)
    for name, prompt in DECODE_PROMPTS.items():
        ids = tok(prompt)["input_ids"]
        out = llm.generate([{"prompt_token_ids": ids}], sp, use_tqdm=False)[0].outputs[0]
        gen = list(out.token_ids)
        decode[name] = {
            "prompt_ids": ids,
            "gen_ids": gen,
            "logprobs": [lp[t].logprob for lp, t in zip(out.logprobs, gen)],
        }

    result = {
        "model": args.model,
        "backend_requested": args.backend,
        "backend_used": sniffer.backends[-1] if sniffer.backends else None,
        "kv": args.kv,
        "prefix_caching": args.prefix_caching,
        "eager": args.eager,
        "load_s": round(load_s, 1),
        "prefill": prefill,
        "decode": decode,
    }
    sys.stdout.write("\nACCDIFF_RESULT " + json.dumps(result) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
