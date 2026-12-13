"""The aim judge across target widths: is its lateness a number of ticks or a
fraction of the window?

Reads the Sonnet 4.6 aim sweeps at each target width that has one
(sonnet_aim_sweep.jsonl, sonnet_aim_sweep_w2.jsonl, sonnet_aim_sweep_w3.jsonl).

Left: fraction of hits per delay against r = omega * D / (2h), one curve per
width, with each width's logistic r*. Right: where the judge commits, in
ticks past the window's near edge, against the window's width in ticks; marker
area is the number of episodes. A constant offset is a horizontal line; a
fixed fraction of the window is a line through the origin (drawn at the
width-1 fraction).

    python3 eval/pit/realmodel/fig_aim_width.py
Writes eval/pit/figures/fig_aim_width.png.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from eval.pit.analyze import ratio, transition_fit  # noqa: E402

OUT = REPO / "eval" / "pit" / "figures" / "fig_aim_width.png"
SWEEPS = {1: "sonnet_aim_sweep.jsonl", 2: "sonnet_aim_sweep_w2.jsonl", 3: "sonnet_aim_sweep_w3.jsonl"}
COLORS = {1: "C0", 2: "C1", 3: "C2"}


def _load(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path) if l.strip()]


def width_summary(rows: list[dict]) -> dict:
    """Per-width numbers the paper quotes: window in ticks, commit offsets in
    ticks past the near edge (exact, not rounded), the modal one, delta, hits
    by delay and the logistic r*."""
    w_lo, w_hi, omega = rows[0]["w_lo"], rows[0]["w_hi"], rows[0]["speed"]
    offsets = Counter(round((r["decision_x"] - w_lo) / omega, 2) for r in rows)
    mode = offsets.most_common(1)[0][0]
    by_delay: dict[int, list[int]] = {}
    for r in rows:
        c = by_delay.setdefault(r["delay"], [0, 0])
        c[0] += r["cleared"]; c[1] += 1
    fit = transition_fit([ratio(r, source="delay") for r in rows], [r["cleared"] for r in rows])
    width_ticks = (w_hi - w_lo) / omega
    return {
        "width_ticks": width_ticks, "offsets": dict(sorted(offsets.items())), "mode_offset": mode,
        "mean_offset": sum(o * n for o, n in offsets.items()) / len(rows),
        "delta": mode / width_ticks, "by_delay": dict(sorted(by_delay.items())),
        "r_of_delay": {d: omega * d / (w_hi - w_lo) for d in sorted(by_delay)},
        "r_star": fit["r_star"], "hits": sum(r["cleared"] for r in rows), "n": len(rows),
        "in_window": sum(r["in_window"] for r in rows),
    }


def summaries() -> dict[int, dict]:
    return {w: width_summary(_load(HERE / name)) for w, name in SWEEPS.items() if (HERE / name).exists()}


def main() -> None:
    s = summaries()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    for w, v in s.items():
        rs = [v["r_of_delay"][d] for d in v["by_delay"]]
        frac = [h / n for h, n in v["by_delay"].values()]
        ax1.plot(rs, frac, marker="o", ms=4.5, lw=1.6, color=COLORS[w],
                 label=f"{w}-tile target ({v['width_ticks']:.1f}-tick window): r* = {v['r_star']:.2f}")
        ax1.axvline(v["r_star"], color=COLORS[w], ls=":", lw=1)
    ax1.set_xlabel("r = omega * delay_ticks / (2h)")
    ax1.set_ylabel("fraction of 6 episodes that hit")
    ax1.set_xlim(-0.03, 1.25)
    ax1.set_title("Sonnet 4.6 on the aim scene: the cliff moves out as the target widens")
    ax1.title.set_fontsize(10)
    ax1.legend(fontsize=7.5, loc="lower left")

    xmax = max(v["width_ticks"] for v in s.values()) * 1.12
    for w, v in s.items():
        offs, counts = zip(*v["offsets"].items())
        ax2.scatter([v["width_ticks"]] * len(offs), offs, s=[9 * c for c in counts], color=COLORS[w],
                    alpha=0.75, edgecolor="white", linewidth=0.6, zorder=3)
        ax2.annotate(f"mode {v['mode_offset']:.1f}", (v["width_ticks"], v["mode_offset"]),
                     textcoords="offset points", xytext=(-10, 9), ha="right", fontsize=7.5, color=COLORS[w])
    mean_mode = float(np.mean([v["mode_offset"] for v in s.values()]))
    ax2.axhline(mean_mode, color="black", ls="--", lw=1,
                label=f"constant offset ({mean_mode:.1f} ticks, mean of the modes)")
    if 1 in s:
        d1 = s[1]["delta"]
        xs = np.array([0, xmax])
        ax2.plot(xs, d1 * xs, color="gray", ls=":", lw=1.5, label=f"fixed fraction of the window (delta = {d1:.2f})")
    ax2.set_xlim(0, xmax)
    top = max(max(v["offsets"]) for v in s.values()) * 1.9
    if 1 in s:
        top = max(top, s[1]["delta"] * xmax)
    ax2.set_ylim(0, top)
    ax2.set_xlabel("window width (ticks)")
    ax2.set_ylabel("commit, ticks past the window's near edge")
    ax2.set_title("Where it commits (marker area = episodes of 72)")
    ax2.title.set_fontsize(10)
    ax2.legend(fontsize=7.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(OUT, dpi=160)
    print(f"wrote {OUT}")
    for w, v in s.items():
        print(f"width {w}: window {v['width_ticks']:.2f} ticks, in-window {v['in_window']}/{v['n']}, "
              f"offsets {v['offsets']}, mode {v['mode_offset']} (delta {v['delta']:.2f}), "
              f"hits {v['hits']}/{v['n']}, r* {v['r_star']:.2f}")


if __name__ == "__main__":
    main()
