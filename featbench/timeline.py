"""Reconstruct engine steps from per-request token times (`vllm bench serve --save-detailed`).

Every running request receives one token at the end of each engine step, so token
arrival times cluster at step boundaries. Clustering them gives step end times,
step durations, and how many requests got their first token in each step.

Client-side times include streaming and network jitter, so steps are clustered with
a small gap threshold and short steps are only approximate.

Usage:
    python -m featbench.timeline results/diag-2026-11-27/baseline__random_512_128__c32.json
"""

import json
import statistics
import sys
from itertools import accumulate


def steps(path: str, gap_s: float = 0.003) -> list[dict]:
    r = json.loads(open(path).read())
    events = []  # (time, is_first_token)
    for start, ttft, itls in zip(r["start_times"], r["ttfts"], r["itls"]):
        first = start + ttft
        events.append((first, True))
        events += [(first + t, False) for t in accumulate(itls)]
    events.sort()
    out, cur = [], [events[0]]
    for e in events[1:]:
        if e[0] - cur[-1][0] <= gap_s:
            cur.append(e)
        else:
            out.append(cur)
            cur = [e]
    out.append(cur)
    res = []
    for prev, c in zip(out, out[1:]):
        res.append({
            "end": c[-1][0],
            "dur_ms": (c[-1][0] - prev[-1][0]) * 1000,
            "first_tokens": sum(1 for _, f in c if f),
            "tokens": len(c),
        })
    return res


def main() -> None:
    for path in sys.argv[1:]:
        s = steps(path)
        durs = sorted(x["dur_ms"] for x in s)
        q = lambda p: durs[min(len(durs) - 1, int(p * len(durs)))]
        name = path.rsplit("/", 1)[-1].split("__")[0]
        print(f"== {name}: {len(s)} steps, step ms p50 {q(.5):.1f} p90 {q(.9):.1f} p99 {q(.99):.1f} max {durs[-1]:.1f}")
        by_first: dict[int, list[float]] = {}
        for x in s:
            by_first.setdefault(min(x["first_tokens"], 4), []).append(x["dur_ms"])
        for k in sorted(by_first):
            v = by_first[k]
            label = f"{k}+" if k == 4 else str(k)
            print(f"   steps finishing {label} prefill(s): {len(v):4d} steps, duration mean {statistics.fmean(v):6.1f} ms, max {max(v):6.1f} ms")


if __name__ == "__main__":
    main()
