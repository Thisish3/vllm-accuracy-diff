"""Summarize featbench results: mean, 95% CI and CV per point, and each config vs baseline.

The CI is a t interval over the repeats. The difference vs baseline uses Welch's
interval, so a feature only "moves" a metric when the interval excludes zero.

Usage:
    python -m featbench.analyze results/feat-2026-11-27
"""

import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

METRICS = [
    ("output_throughput", "tok/s", "higher"),
    ("median_ttft_ms", "TTFT p50 ms", "lower"),
    ("p99_ttft_ms", "TTFT p99 ms", "lower"),
    ("median_itl_ms", "ITL p50 ms", "lower"),
    ("p99_itl_ms", "ITL p99 ms", "lower"),
]

# Two-sided 97.5% t quantiles by degrees of freedom (enough for a handful of repeats).
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
         9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042}


def t975(df: float) -> float:
    if df < 1:
        return float("nan")
    keys = sorted(_T975)
    for k in keys:
        if df <= k:
            return _T975[k]
    return 1.96


def ci(xs: list[float]) -> tuple[float, float]:
    """Mean and half-width of the 95% t interval."""
    m = statistics.fmean(xs)
    if len(xs) < 2:
        return m, float("nan")
    return m, t975(len(xs) - 1) * statistics.stdev(xs) / math.sqrt(len(xs))


def welch(a: list[float], b: list[float]) -> tuple[float, float]:
    """Difference of means (b - a) and its 95% half-width (Welch)."""
    va, vb = statistics.variance(a) / len(a), statistics.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1)) if se > 0 else len(a) + len(b) - 2
    return statistics.fmean(b) - statistics.fmean(a), t975(df) * se


def main() -> None:
    root = Path(sys.argv[1])
    data: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for f in sorted((root / "raw").glob("*__*__c*__r*.json")):
        cfg, wl, c, _ = f.stem.split("__")
        data[(cfg, wl, int(c[1:]))].append(json.loads(f.read_text()))

    out = ["# Feature-isolation benchmark", "", f"Source: `{root}`", ""]
    workloads = sorted({k[1] for k in data})
    concs = sorted({k[2] for k in data})
    cfgs = [c for c in ["baseline", "baseline_b", "no_prefix_cache", "no_chunked_prefill", "chunk_512", "eager"]
            if any(k[0] == c for k in data)]

    for wl in workloads:
        out += [f"## {wl}", ""]
        for key, label, better in METRICS:
            out += [f"### {label}", "", "| config | " + " | ".join(f"c={c}" for c in concs) + " |",
                    "|---|" + "---|" * len(concs)]
            for cfg in cfgs:
                cells = []
                for c in concs:
                    runs = data.get((cfg, wl, c), [])
                    xs = [r[key] for r in runs if key in r]
                    if not xs:
                        cells.append("–")
                        continue
                    m, h = ci(xs)
                    cell = f"{m:.1f} ± {h:.1f}"
                    cv = statistics.stdev(xs) / m * 100 if len(xs) > 1 and m else float("nan")
                    cell += f" (CV {cv:.1f}%)"
                    base = [r[key] for r in data.get(("baseline", wl, c), []) if key in r]
                    if cfg != "baseline" and len(base) > 1 and len(xs) > 1:
                        d, dh = welch(base, xs)
                        pct = d / statistics.fmean(base) * 100
                        sig = abs(d) > dh
                        good = (d > 0) == (better == "higher")
                        mark = ("▲" if good else "▼") if sig else "≈"
                        cell += f"<br>{mark} {pct:+.1f}% (±{dh / statistics.fmean(base) * 100:.1f}%)"
                    cells.append(cell)
                out.append(f"| {cfg} | " + " | ".join(cells) + " |")
            out.append("")
    out += ["▲/▼: better/worse than baseline with the 95% Welch interval excluding zero; ≈: not distinguishable.", ""]
    (root / "summary.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
