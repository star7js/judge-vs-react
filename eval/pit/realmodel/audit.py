"""Offline comparison on the seven fixed sweep grids. Run with python -m."""
import json
from collections import Counter
from math import floor
from statistics import mean

import numpy as np
from scipy.stats import binomtest

from eval.pit.analyze import battery_prediction, ratio, transition_fit
from eval.pit.realmodel.predict_from_battery import CASES, HERE
from eval.pit.realmodel.windows import PIT_IN, PIT_X, W_LO, W_HI


def shared_threshold(battery):
    """One uniform draw per episode, preserving every empirical marginal.

    For any adjacent pair, both answers fire below min(p[t-1],p[t]).
    Only the increase over the running maximum is newly committed mass.
    """
    mass, prev, high = {}, 0., 0.
    for t, row in enumerate(battery):
        p = row["jump"] / row["n"]
        threshold = min(prev, p)
        if threshold > high:
            mass[t] = threshold - high
            high = threshold
        prev = p
    return mass


def predictive_interval(probs):
    """Central 95% count interval conditional on fixed, independent trials."""
    pmf = np.array([1.])
    for p in probs:
        pmf = np.convolve(pmf, [1 - p, p])
    return np.searchsorted(pmf.cumsum(), [.025, .975]).tolist()


def compare(battery, rows, hit, inside):
    counts = Counter((r["delay"], r["seed"]) for r in rows)
    delays = sorted({d for d, _ in counts})
    seeds = sorted({s for _, s in counts})
    if len(delays) != 12 or seeds != list(range(1, 7)) or any(
        counts[d, s] != 1 for d in delays for s in seeds
    ):
        raise ValueError("Expected one row for each delay and replicate")
    for t, b in enumerate(battery):
        if b.get("tick", t) != t or (inside is PIT_IN and abs(b["px"] - PIT_X(t)) > .001):
            raise ValueError("Battery frames are out of order")
    for r in rows:
        t = r["decision_tick"]
        if t < 0 or inside(t) != r["in_window"] or hit(t, r["delay"]) != r["cleared"]:
            raise ValueError(f"Episode conflicts with geometry: {r['delay']}, {r['seed']}")
    p = battery_prediction(battery, rows, hit, inside)
    edge = next(t for t in range(len(battery)) if inside(t))
    models = {
        "edge": {edge: 1.},
        "mode": {p["pred_mode"]: 1.},
        "mean": {floor(p["pred_mean"] + .5): 1.},
        "full": p["pred_dist"],
        "shared": shared_threshold(battery),
    }
    forecast = {
        key: {d: sum(m for t, m in dist.items() if hit(t, d)) for d in delays}
        for key, dist in models.items()
    }
    cells = []
    for d in delays:
        n, k = len(seeds), p["obs_by_delay"][d]
        ci = binomtest(k, n).proportion_ci()
        cells.append(dict(delay=d, n=n, hits=k, exact95=list(ci),
                          probabilities={key: f[d] for key, f in forecast.items()}))

    def fit(omit=None):
        group = [r for r in rows if r["in_window"] and r["seed"] != omit]
        return transition_fit([ratio(r, source="delay") for r in group],
                              [r["cleared"] for r in group])["r_star"]

    refits = [fit(s) for s in seeds]
    scores = {}
    for key, f in forecast.items():
        scores[key] = dict(
            expected=sum(f[r["delay"]] for r in rows),
            mae=mean(abs(f[c["delay"]] - c["hits"] / c["n"]) for c in cells),
            brier=mean((f[r["delay"]] - r["cleared"])**2 for r in rows),
        )
    return dict(
        cells=cells, scores=scores, observed=p["obs_cleared"],
        mode=[p["pred_mode"], p["obs_mode"]], early=[p["pred_early"], p["obs_early"]],
        rescued=sum(r["cleared"] for r in rows if not r["in_window"]),
        nominal_misses=sum(inside(r["decision_tick"] + r["delay"]) != r["cleared"] for r in rows),
        conditional95=predictive_interval(forecast["full"][r["delay"]] for r in rows),
        r_star=fit(), omit_replicate_range=[min(refits), max(refits)],
    )


def run():
    out = {}
    for name, battery, sweep, hit, inside in CASES:
        rows = [json.loads(line) for line in (HERE / sweep).read_text().splitlines()]
        out[name] = compare(json.loads((HERE / battery).read_text()), rows, hit, inside)
        if sweep.startswith("gpt-"):
            calls = [(x, a) for r in rows for x, _, a in r["call_log"]]
            out[name]["frame_counts"] = {
                "total": len(calls),
                "cue_disagreements": sum((a == "jump") != (x >= 9.01) for x, a in calls),
                "label_disagreements": sum((a == "jump") != (W_LO <= x <= W_HI) for x, a in calls),
            }
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
