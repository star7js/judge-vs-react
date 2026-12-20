"""Does the stall at the window's edge follow the vendor or the generation?

Reads the batteries in generations/ (one per judge, written by
run_generations.sh: the 108 pit frames, 3 calls each and 10 on the nine
frames around the window's near edge) and prints, per judge:

  first JUMP    the first frame any call answered JUMP on (window opens 8.921)
  early         JUMP answers before the window
  far / edge    median seconds per call on px < 8.0 and on px 8.80 to 9.01,
                the two bands the paper compares for the Sonnet 4.6 and
                GPT-6.2 Sol sweeps
  R             edge median / far median. R >= 2 is what PREDICTIONS.md
                calls a stall.
  think         median reasoning tokens per call in the same two bands,
                where the vendor reports them. Latency is tokens generated
                times time per token, so this is what says whether a slow
                edge is more deliberation or a slower server.

Usage: python3 eval/pit/realmodel/generations.py [directory of batteries]
"""
import json
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).parent
DIR = HERE / "generations"
W_LO = 8.921
FAR_HI, EDGE = 8.0, (8.80, 9.01)

# (model id, vendor, released) in the order printed. Release dates as the
# vendors announced them.
JUDGES = [
    ("claude-haiku-4-5-20251001", "Anthropic", "2025-10"),
    ("claude-sonnet-4-6", "Anthropic", "2026-02"),
    ("claude-sonnet-5", "Anthropic", "2026"),
    ("claude-sonnet-5-5", "Anthropic", "2026"),
    ("claude-haiku-5-5", "Anthropic", "2026"),
    ("gpt-5.2", "OpenAI", "2025-12"),
    ("gpt-5.6-sol", "OpenAI", "2026-07"),
    ("gpt-6.2-sol", "OpenAI", "2026-11"),
]


def band(battery: list[dict], key: str, lo: float, hi: float) -> list[float]:
    """Per-call values of `key` on frames with lo <= px <= hi, Nones dropped."""
    return [v for b in battery if lo - 1e-9 <= b["px"] <= hi + 1e-9
            for v in b.get(key, []) if v is not None]


def summarize(battery: list[dict]) -> dict:
    far_l, edge_l = band(battery, "latency_s", 0, FAR_HI - 0.01), band(battery, "latency_s", *EDGE)
    far_t, edge_t = band(battery, "think_tokens", 0, FAR_HI - 0.01), band(battery, "think_tokens", *EDGE)
    far_o, edge_o = band(battery, "out_tokens", 0, FAR_HI - 0.01), band(battery, "out_tokens", *EDGE)
    med = lambda v: median(v) if v else None
    s = {
        "calls": sum(b["n"] for b in battery),
        "first_jump": next((b["px"] for b in battery if b["jump"]), None),
        "early": sum(b["jump"] for b in battery if b["px"] < W_LO),
        "far_s": med(far_l), "edge_s": med(edge_l),
        "edge_max_s": max(edge_l) if edge_l else None,
        "edge_over_10s": sum(x > 10 for x in edge_l), "edge_calls": len(edge_l),
        "far_think": med(far_t), "edge_think": med(edge_t),
        "far_out": med(far_o), "edge_out": med(edge_o),
    }
    s["R"] = s["edge_s"] / s["far_s"] if s["far_s"] and s["edge_s"] is not None else None
    return s


def main() -> None:
    global DIR
    if len(sys.argv) > 1:
        DIR = Path(sys.argv[1])
    known = {m for m, _, _ in JUDGES}
    extra = sorted(p.stem for p in DIR.glob("*.json") if p.stem not in known)
    rows = [(m, v, d) for m, v, d in JUDGES if (DIR / f"{m}.json").exists()]
    rows += [(m, "?", "?") for m in extra]
    if not rows:
        sys.exit(f"no batteries in {DIR} (run eval/pit/realmodel/run_generations.sh)")
    f = lambda x, spec: "-" if x is None else format(x, spec)
    print(f"{'judge':28}{'released':>9}{'first JUMP':>11}{'early':>6}"
          f"{'far s':>7}{'edge s':>7}{'R':>6}{'edge max':>9}{'>10s':>7}"
          f"{'think far':>10}{'think edge':>11}{'out far':>8}{'out edge':>9}")
    for m, _, date in rows:
        s = summarize(json.loads((DIR / f"{m}.json").read_text()))
        print(f"{m:28}{date:>9}{f(s['first_jump'], '.2f'):>11}{s['early']:>6}"
              f"{f(s['far_s'], '.1f'):>7}{f(s['edge_s'], '.1f'):>7}{f(s['R'], '.1f'):>6}"
              f"{f(s['edge_max_s'], '.1f'):>9}{str(s['edge_over_10s']) + '/' + str(s['edge_calls']):>7}"
              f"{f(s['far_think'], '.0f'):>10}{f(s['edge_think'], '.0f'):>11}"
              f"{f(s['far_out'], '.0f'):>8}{f(s['edge_out'], '.0f'):>9}")


if __name__ == "__main__":
    main()
