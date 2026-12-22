"""Does the stall before the window follow the vendor or the generation?

Reads one run of the batteries (one file per judge, written by
run_generations.sh: the 108 pit frames, 3 calls each and 10 on the nine
frames from x = 8.59 to 9.15). There are two runs: generations/, the first,
and generations_run2/, an independent repeat made after PREDICTIONS.md fixed
the pre band and a range per judge. Prints, per judge:

  flip        first frame every call answered JUMP on (window opens 8.921)
  stray       JUMP answers on frames before the window, of 308 calls
  far, pre    median seconds per call on x < 8.0 and on x 8.59 to 8.87, the
              five ten-sample frames before any judge has flipped (50 calls)
  >5s, >10s   calls in the pre band over 5 and 10 seconds
  think       median reasoning tokens per call in the two bands, where the
              vendor reports them
  ms/tok, r   slope and correlation of seconds on output tokens over all 387
              calls: latency is a fixed cost plus tokens times this
  /72         the delay sweep's score forecast from this battery alone
              (predict_from_battery.pit_forecast)
  R           the ratio PREDICTIONS.md fixed before the run: median on
              x 8.80 to 9.01 over median on x < 8.0

The pre band was chosen after seeing the first run and fixed before the
second. R's band, fixed before the first, takes in 8.94 and 9.01, where
every judge has already flipped and is fast again, so it understates a stall
that sits before the flip; both are printed.

Usage: python3 eval/pit/realmodel/generations.py [directory] [--fig]
"""
import json
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).parent
REPO = HERE.parents[2]
DIR = HERE / "generations_run2"   # the run whose measure was fixed first; generations/ is the first, exploratory run
OUT_FIG = REPO / "eval" / "pit" / "figures" / "fig_generations.png"
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from eval.pit.realmodel.windows import W_LO, W_HI
FAR_HI, PRE, R_BAND = 8.0, (8.59, 8.87), (8.80, 9.01)

# (model id, name, family, released), oldest first within a family. Release
# dates as the vendors announced them.
JUDGES = [
    ("claude-sonnet-4-6", "Sonnet 4.6", "Sonnet", "2026-02"),
    ("claude-sonnet-5", "Sonnet 5", "Sonnet", "2026-06"),
    ("claude-sonnet-5-5", "Sonnet 5.5", "Sonnet", "2026-09"),
    ("claude-haiku-4-5-20251001", "Haiku 4.5", "Haiku", "2025-10"),
    ("claude-haiku-5-5", "Haiku 5.5", "Haiku", "2026-10"),
    ("gpt-5.2", "GPT-5.2", "GPT", "2025-12"),
    ("gpt-5.6-sol", "GPT-5.6 Sol", "GPT", "2026-07"),
    ("gpt-6.2-sol", "GPT-6.2 Sol", "GPT", "2026-11"),
    # Two larger Claude models, run once, into generations/ only.
    ("claude-opus-5-5", "Opus 5.5", "larger", "2026-09"),
    ("claude-fable-5-2", "Fable 5.2", "larger", "2026"),
]


def band(battery: list[dict], key: str, lo: float, hi: float) -> list[float]:
    """Per-call values of `key` on frames with lo <= px <= hi, Nones dropped."""
    return [v for b in battery if lo - 1e-9 <= b["px"] <= hi + 1e-9
            for v in b.get(key, []) if v is not None]


def token_fit(battery: list[dict]) -> tuple[float, float, float] | None:
    """Least squares of seconds on output tokens over every call:
    (intercept s, slope s per token, correlation). None if tokens don't vary."""
    xs, ys = band(battery, "out_tokens", 0, 99), band(battery, "latency_s", 0, 99)
    if len(xs) != len(ys) or len(set(xs)) < 2:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return my - sxy / sxx * mx, sxy / sxx, sxy / (sxx * syy) ** 0.5


def summarize(battery: list[dict]) -> dict:
    med = lambda v: median(v) if v else None
    far_l, pre_l = band(battery, "latency_s", 0, FAR_HI - 0.01), band(battery, "latency_s", *PRE)
    edge_l = band(battery, "latency_s", *R_BAND)
    s = {
        "calls": sum(b["n"] for b in battery),
        "first_jump": next((b["px"] for b in battery if b["jump"]), None),
        "flip": next((b["px"] for b in battery if b["jump"] == b["n"]), None),
        "early": sum(b["jump"] for b in battery if b["px"] < W_LO),
        "early_calls": sum(b["n"] for b in battery if b["px"] < W_LO),
        "far_s": med(far_l), "pre_s": med(pre_l), "pre_max_s": max(pre_l) if pre_l else None,
        "pre_calls": len(pre_l),
        "pre_over_5s": sum(x > 5 for x in pre_l), "pre_over_10s": sum(x > 10 for x in pre_l),
        "edge_s": med(edge_l), "edge_max_s": max(edge_l) if edge_l else None,
        "edge_over_10s": sum(x > 10 for x in edge_l), "edge_calls": len(edge_l),
        "far_think": med(band(battery, "think_tokens", 0, FAR_HI - 0.01)),
        "pre_think": med(band(battery, "think_tokens", *PRE)),
        "edge_think": med(band(battery, "think_tokens", *R_BAND)),
        "max_think": max(band(battery, "think_tokens", 0, 99), default=None),
        "think_total": sum(band(battery, "think_tokens", 0, 99)),
        "out_total": sum(band(battery, "out_tokens", 0, 99)),
        "fit": token_fit(battery),
    }
    s["R"] = s["edge_s"] / s["far_s"] if s["far_s"] and s["edge_s"] is not None else None
    s["pre_ratio"] = s["pre_s"] / s["far_s"] if s["far_s"] and s["pre_s"] is not None else None
    return s


def forecast(battery: list[dict]) -> float:
    """Episodes of 72 the delay sweep would clear, from the battery alone."""
    sys.path.insert(0, str(HERE))
    from predict_from_battery import pit_forecast
    return pit_forecast(battery)["cleared"]


def load(directory: Path) -> list[tuple[str, str, str, str, list[dict]]]:
    known = {m for m, *_ in JUDGES}
    rows = [(m, n, fam, d, json.loads((directory / f"{m}.json").read_text()))
            for m, n, fam, d in JUDGES if (directory / f"{m}.json").exists()]
    rows += [(p.stem, p.stem, "other", "?", json.loads(p.read_text()))
             for p in sorted(directory.glob("*.json")) if p.stem not in known]
    return rows


def figure(rows, out: Path) -> None:
    """Median seconds per call against the frame judged, one panel per
    family, log scale, over the approach to the window."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fams = [f for f in ("Sonnet", "Haiku", "GPT") if any(r[2] == f for r in rows)]
    fig, axes = plt.subplots(1, len(fams), figsize=(4.1 * len(fams), 4.2), sharey=True)
    axes = [axes] if len(fams) == 1 else list(axes)
    shades = ["#9ecae1", "#4292c6", "#08306b"]
    for ax, fam in zip(axes, fams):
        mine = [r for r in rows if r[2] == fam]
        ax.axvspan(W_LO, 9.4, color="#1b9e77", alpha=0.12, lw=0, label="action window")
        for (_, name, _, date, bat), col in zip(mine, shades[-len(mine):]):
            pts = [(b["px"], median(b["latency_s"]), max(b["latency_s"])) for b in bat if 7.4 <= b["px"] <= 9.36]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=col, ms=3, lw=1.4,
                    label=f"{name} ({date})")
            ax.plot([p[0] for p in pts], [p[2] for p in pts], ":", color=col, lw=0.8)
        ax.set_yscale("log")
        ax.set_xlim(7.4, 9.4)
        ax.set_ylim(0.5, 120)   # head room for the legend above the slowest calls
        ax.set_xlabel("frame judged: x (tiles)")
        ax.set_title(fam)
        ax.legend(fontsize=7.5, loc="upper left")
    axes[0].set_ylabel("seconds per call (median; dotted: slowest), log scale")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[fig_generations] -> {out}")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    directory = Path(args[0]) if args else DIR
    rows = load(directory)
    if not rows:
        sys.exit(f"no batteries in {directory} (run eval/pit/realmodel/run_generations.sh)")
    f = lambda x, spec: "-" if x is None else format(x, spec)
    print(f"{'judge':16}{'released':>9}{'flip':>6}{'stray':>8}{'far s':>7}{'pre s':>7}{'>5s':>7}{'>10s':>7}"
          f"{'think far':>10}{'think pre':>10}{'ms/tok':>8}{'r':>6}{'/72':>6}{'R':>5}")
    for _, name, _, date, bat in rows:
        s = summarize(bat)
        fit = s["fit"]
        print(f"{name:16}{date:>9}{f(s['flip'], '.2f'):>6}{str(s['early']) + '/' + str(s['early_calls']):>8}"
              f"{f(s['far_s'], '.1f'):>7}{f(s['pre_s'], '.1f'):>7}"
              f"{str(s['pre_over_5s']) + '/' + str(s['pre_calls']):>7}{str(s['pre_over_10s']) + '/' + str(s['pre_calls']):>7}"
              f"{f(s['far_think'], '.0f'):>10}{f(s['pre_think'], '.0f'):>10}"
              f"{f(fit[1] * 1000 if fit else None, '.1f'):>8}{f(fit[2] if fit else None, '.2f'):>6}"
              f"{forecast(bat):>6.1f}{f(s['R'], '.1f'):>5}")
    if "--fig" in sys.argv:
        figure(rows, OUT_FIG)


if __name__ == "__main__":
    main()
