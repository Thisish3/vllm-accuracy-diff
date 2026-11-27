"""Charts for the featbench write-up (PNG, light background, Korean labels).

Usage:
    python -m featbench.charts results/feat-2026-11-27 results/diag-2026-11-27 out_dir
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from featbench.analyze import welch  # noqa: E402
from featbench.timeline import steps  # noqa: E402

plt.rcParams.update({
    "font.family": "Apple SD Gothic Neo",
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8,
    "axes.edgecolor": "#8c959f",
    "axes.labelcolor": "#1f2328",
    "xtick.color": "#57606a",
    "ytick.color": "#57606a",
    "figure.dpi": 160,
    "axes.axisbelow": True,
})
BETTER, WORSE, SAME = "#2a78d6", "#d1453b", "#9b9a95"
NAMES = {
    "baseline_b": "baseline 재실행",
    "no_prefix_cache": "prefix caching 끔",
    "no_chunked_prefill": "chunked prefill 끔",
    "chunk_512": "chunk 512",
    "eager": "CUDA graph 끔",
}
METRICS = [("output_throughput", "처리량", "higher"), ("median_ttft_ms", "첫 토큰 시간 p50", "lower"),
           ("p99_itl_ms", "토큰 간격 p99", "lower")]
WORKLOADS = {"random_512_128": "랜덤 입력 512 / 출력 128", "shared_prefix_1024": "공통 앞부분 1024 + 128"}


def load(root: Path) -> dict:
    data: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for f in sorted((root / "raw").glob("*__*__c*__r*.json")):
        cfg, wl, c, _ = f.stem.split("__")
        data[(cfg, wl, int(c[1:]))].append(json.loads(f.read_text()))
    return data


def effect_chart(data: dict, conc: int, out: Path) -> None:
    cfgs = list(NAMES)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharey=True)
    for i, (wl, wl_label) in enumerate(WORKLOADS.items()):
        for j, (key, label, better) in enumerate(METRICS):
            ax = axes[i][j]
            base = [r[key] for r in data[("baseline", wl, conc)]]
            bm = statistics.fmean(base)
            for y, cfg in enumerate(cfgs):
                xs = [r[key] for r in data[(cfg, wl, conc)]]
                d, h = welch(base, xs)
                pct, hp = d / bm * 100, h / bm * 100
                sig = abs(d) > h
                good = (d > 0) == (better == "higher")
                color = (BETTER if good else WORSE) if sig else SAME
                shown = max(-100, min(pct, 160))
                ax.errorbar(shown, y, xerr=min(hp, 160), fmt="o", color=color, ms=6, capsize=3, lw=1.6)
                if pct != shown:
                    ax.annotate(f"{pct:+.0f}%", (shown, y), xytext=(-4, 8), textcoords="offset points",
                                fontsize=8, color=color, ha="right")
            ax.axvline(0, color="#57606a", lw=1)
            ax.set_xlim(-100, 165)
            ax.set_yticks(range(len(cfgs)), [NAMES[c] for c in cfgs])
            ax.invert_yaxis()
            if i == 0:
                ax.set_title(f"{label} ({'높을수록' if better == 'higher' else '낮을수록'} 좋음)", fontsize=11)
            if j == 0:
                ax.set_ylabel(wl_label, fontsize=10)
            ax.set_xlabel("baseline 대비 변화 (%)", fontsize=9)
    fig.suptitle(f"기능 하나씩 바꿨을 때의 효과 (동시 사용자 {conc}명, 5회 반복, 95% 구간)", fontsize=13, x=0.01, ha="left")
    fig.text(0.01, 0.005, "파랑: 좋아짐  빨강: 나빠짐  회색: 구간이 0을 포함(구분 불가)   Qwen2.5-1.5B, RTX 3060 Ti",
             fontsize=9, color="#57606a")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def step_chart(diag: Path, out: Path) -> None:
    cfgs = [("baseline", "baseline (chunked, 예산 2048)"), ("no_chunked_prefill", "chunked prefill 끔"),
            ("chunk_512", "chunk 512")]
    fig, axes = plt.subplots(len(cfgs), 1, figsize=(12, 6.6), sharex=True, sharey=True)
    for ax, (cfg, label) in zip(axes, cfgs):
        s = steps(str(diag / f"{cfg}__random_512_128__c32.json"))
        t0 = s[0]["end"]
        window = [x for x in s if 4.0 <= x["end"] - t0 <= 8.0]
        for x in window:
            c = "#d1453b" if x["first_tokens"] >= 3 else "#eda100" if x["first_tokens"] else "#2a78d6"
            ax.vlines(x["end"] - t0, 0, x["dur_ms"], color=c, lw=1.4)
        ax.set_ylabel("스텝 시간 (ms)", fontsize=9)
        ax.set_title(label, fontsize=11, loc="left")
        ax.set_ylim(0, 200)
    axes[-1].set_xlabel("실행 시각 (초)", fontsize=10)
    fig.suptitle("엔진 스텝마다 걸린 시간: 프롬프트를 함께 처리한 스텝이 디코드를 막는다 (동시 32명, 4~8초 구간)",
                 fontsize=13, x=0.01, ha="left")
    fig.text(0.01, 0.005, "파랑: 디코드만   주황: 프롬프트 1~2개 완료   빨강: 3개 이상 완료   (클라이언트 토큰 도착 시각으로 복원)",
             fontsize=9, color="#57606a")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def spec_chart(data2: dict, out: Path) -> None:
    """Throughput change vs baseline for speculative decoding, by concurrency."""
    concs = [1, 8, 32]
    series = [("spec_ngram", "n-gram", "#2a78d6"), ("spec_draft", "draft 모델 (0.5B)", "#eda100")]
    panels = [("instructcoder_128", "InstructCoder (실제 코드 수정 요청)"),
              ("random_512_128", "랜덤 토큰 입력 (출력이 '000…' 반복으로 무너짐)")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, (wl, title) in zip(axes, panels):
        for k, (cfg, label, color) in enumerate(series):
            ys, es = [], []
            for c in concs:
                base = [r["output_throughput"] for r in data2[("baseline", wl, c)]]
                xs = [r["output_throughput"] for r in data2[(cfg, wl, c)]]
                d, h = welch(base, xs)
                bm = statistics.fmean(base)
                ys.append(d / bm * 100)
                es.append(h / bm * 100)
            xpos = [i + (k - 0.5) * 0.28 for i in range(len(concs))]
            ax.bar(xpos, ys, width=0.26, color=color, label=label, yerr=es, capsize=3, edgecolor="white", linewidth=2)
            for x, y, e in zip(xpos, ys, es):
                tip = y + e if y >= 0 else y - e
                ax.annotate(f"{y:+.0f}%", (x, tip), xytext=(0, 4 if y >= 0 else -12), textcoords="offset points",
                            ha="center", fontsize=8.5, color="#1f2328")
        ax.axhline(0, color="#57606a", lw=1)
        ax.set_xticks(range(len(concs)), [f"동시 {c}명" for c in concs])
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("처리량 변화 (baseline 대비 %)", fontsize=10)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("추측 디코딩은 GPU가 한가할 때만 이득이다 (3회 반복, 95% 구간)", fontsize=13, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Qwen2.5-1.5B, 추측 토큰 4개, RTX 3060 Ti. 랜덤 입력은 출력이 반복으로 무너져 n-gram 이득이 부풀려짐",
             fontsize=9, color="#57606a")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def loop_chart(data: dict, data2: dict, out: Path) -> None:
    """chunk_512 vs baseline under the closed loop (32 users) and the open loop (8 req/s)."""
    rows = [("median_ttft_ms", "첫 토큰 시간 p50"), ("p99_itl_ms", "토큰 간격 p99")]
    cases = [("닫힌 부하\n(동시 32명 고정)", data, "random_512_128", 32),
             ("열린 부하\n(초당 8개, 무작위 도착)", data2, "open_random_r8", 1000)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (key, title) in zip(axes, rows):
        for i, (label, src, wl, c) in enumerate(cases):
            for k, (cfg, color) in enumerate([("baseline", "#9b9a95"), ("chunk_512", "#2a78d6")]):
                vals = [r[key] for r in src[(cfg, wl, c)]]
                m = statistics.fmean(vals)
                h = statistics.stdev(vals) * 2.776 / len(vals) ** 0.5 if len(vals) > 1 else 0
                x = i + (k - 0.5) * 0.32
                ax.bar(x, m, width=0.3, color=color, yerr=h, capsize=3, edgecolor="white", linewidth=2,
                       label=("baseline" if cfg == "baseline" else "chunk 512") if i == 0 else None)
                ax.annotate(f"{m:.0f}", (x, m + h), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
        ax.set_xticks(range(len(cases)), [c[0] for c in cases], fontsize=9.5)
        ax.set_title(f"{title} (ms, 낮을수록 좋음)", fontsize=11, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("chunk 512의 첫 토큰 시간 개선은 닫힌 부하에서만, 토큰 간격 개선은 양쪽 모두", fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main() -> None:
    feat, diag, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    data = load(feat)
    effect_chart(data, 32, out / "feat_effects_c32.png")
    effect_chart(data, 8, out / "feat_effects_c8.png")
    step_chart(diag, out / "step_timeline_c32.png")
    if len(sys.argv) > 4:
        data2 = load(Path(sys.argv[4]))
        spec_chart(data2, out / "spec_decode.png")
        loop_chart(data, data2, out / "chunk_open_vs_closed.png")
    print("written:", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
