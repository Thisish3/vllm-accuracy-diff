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


def main() -> None:
    feat, diag, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    data = load(feat)
    effect_chart(data, 32, out / "feat_effects_c32.png")
    effect_chart(data, 8, out / "feat_effects_c8.png")
    step_chart(diag, out / "step_timeline_c32.png")
    print("written:", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
