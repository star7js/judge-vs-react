"""What each judge's offline frame battery predicts for its closed-loop sweep.

A battery asks the judge about every approach frame a few times, with no sim
in the loop. From its per-frame JUMP/FIRE rates and the commit rule alone,
analyze.commit_first_passage gives a commit-tick distribution (assuming
independent answers across frames), and the landing rule turns that into
clears per delay. This script puts that prediction next to what the
72-episode sweep did, for the five injected-delay sweeps.

    python3 eval/pit/realmodel/predict_from_battery.py
    # a pit battery with no sweep yet (a new judge): the forecast to record
    # in PREDICTIONS.md before running boundary_sweep.py
    python3 eval/pit/realmodel/predict_from_battery.py --battery battery_v4_high_fog0_gpt-6.2-sol.json

No API calls: it reads the committed batteries and sweeps.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from eval.pit.analyze import battery_prediction  # noqa: E402

# Pit: frame k of the 108-frame battery is the frame the judge sees on tick k
# (x = 2.57 + 0.07 k); a commit on tick t at x lands at x + 0.07 D and clears
# iff that is in [w_lo, w_hi + same-tick tolerance] = [8.921, 10.065].
PIT_X = lambda t: 2.5 + 0.07 * (t + 1)
PIT_HIT = lambda t, d: 8.921 <= PIT_X(t) + 0.07 * d <= 10.065
PIT_IN = lambda t: 8.921 <= PIT_X(t) <= 9.999
# Aim scene: ticks 45..55 are inside the window; a commit on tick t hits iff
# 45 <= t + D <= 55.
AIM_HIT = lambda t, d: 45 <= t + d <= 55
AIM_IN = lambda t: 45 <= t <= 55
# The same scene with a 2-tile target (--aim-target-width 2): ticks 39..61.
AIM_W2_HIT = lambda t, d: 39 <= t + d <= 61
AIM_W2_IN = lambda t: 39 <= t <= 61
# ...and with a 3-tile target (--aim-target-width 3): ticks 33..67.
AIM_W3_HIT = lambda t, d: 33 <= t + d <= 67
AIM_W3_IN = lambda t: 33 <= t <= 67

CASES = [
    ("Sonnet 4.6, pit, clear", "battery_v4_high.json", "sonnet_boundary_sweep.jsonl", PIT_HIT, PIT_IN),
    ("Sonnet 4.6, pit, fog 1", "battery_v4_high_fog1.json", "sonnet_boundary_sweep_fog1.jsonl", PIT_HIT, PIT_IN),
    ("Haiku 4.5, pit, clear", "battery_v4_high_fog0_haiku.json", "haiku_boundary_sweep.jsonl", PIT_HIT, PIT_IN),
    ("GPT-6.2 Sol, pit, clear", "battery_v4_high_fog0_gpt-6.2-sol.json", "gpt-6.2-sol_boundary_sweep.jsonl", PIT_HIT, PIT_IN),
    ("Sonnet 4.6, aim scene", "battery_aim_high.json", "sonnet_aim_sweep.jsonl", AIM_HIT, AIM_IN),
    ("Sonnet 4.6, aim scene, 2-tile target", "battery_aim_high_w2.json", "sonnet_aim_sweep_w2.jsonl", AIM_W2_HIT, AIM_W2_IN),
    ("Sonnet 4.6, aim scene, 3-tile target", "battery_aim_high_w3.json", "sonnet_aim_sweep_w3.jsonl", AIM_W3_HIT, AIM_W3_IN),
]


# The aim scene also has a dense battery: 30 samples per frame on ticks
# 40..57, the frames around the window where the 3-sample battery is split.
AIM_DENSE = "battery_aim_high_t40-57_n30.json"
AIM_DENSE_NAME = "Sonnet 4.6, aim scene, dense battery"


def aim_dense_battery() -> list[dict]:
    """The 68-frame aim battery with the dense battery's rates substituted on
    the ticks it covers (the rest keep their 3-sample rates, all zero)."""
    base = json.load(open(HERE / "battery_aim_high.json"))
    dense = {b["tick"]: b for b in json.load(open(HERE / AIM_DENSE))}
    return [dense.get(b["tick"], b) for b in base]


def predictions() -> dict[str, dict]:
    out = {}
    for name, battery, sweep, hit, in_window in CASES:
        b = json.load(open(HERE / battery))
        rows = [json.loads(l) for l in open(HERE / sweep) if l.strip()]
        out[name] = battery_prediction(b, rows, hit, in_window)
    rows = [json.loads(l) for l in open(HERE / "sonnet_aim_sweep.jsonl") if l.strip()]
    out[AIM_DENSE_NAME] = battery_prediction(aim_dense_battery(), rows, AIM_HIT, AIM_IN)
    return out


PIT_DELAYS = [0, 4, 8, 12, 14, 15, 16, 17, 18, 20, 24, 31]   # boundary_sweep.py's grid


def pit_forecast(battery: list[dict], delays: list[int] = PIT_DELAYS, per_delay: int = 6, k: int = 2) -> dict:
    """What a pit battery alone says a sweep will do, for a judge that has no
    sweep yet: commit distribution by tick and x, early commits, clears per
    delay and in total, and the cliff. This is what goes in PREDICTIONS.md
    before the sweep is run."""
    from eval.pit.analyze import commit_first_passage
    dist, never = commit_first_passage([b["jump"] / b["n"] for b in battery], k)
    by_delay = {d: per_delay * sum(m for t, m in dist.items() if PIT_HIT(t, d)) for d in delays}
    n = per_delay * len(delays)
    full = [d for d in delays if by_delay[d] > per_delay - 0.05]
    none = [d for d in delays if by_delay[d] < 0.05]
    return {
        "commit": {t: (round(PIT_X(t), 2), m) for t, m in sorted(dist.items()) if m >= 0.005},
        "never": never,
        "early_of_n": n * sum(m for t, m in dist.items() if not PIT_IN(t)),
        "by_delay": by_delay, "cleared": sum(by_delay.values()), "n": n,
        "last_full_delay": max(full) if full else None, "first_zero_delay": min(none) if none else None,
    }


def forecast_main(path: str) -> None:
    f = pit_forecast(json.load(open(path)))
    w = 1.078
    print(f"battery: {path}")
    if not f["commit"]:
        print(f"no commit predicted (the judge never says JUMP on two consecutive frames); P(never) = {f['never']:.2f}")
        return
    print("predicted commit (tick: x, probability): " + ", ".join(f"{t}: x={x}, {m:.2f}" for t, (x, m) in f["commit"].items()))
    print(f"P(never commits) = {f['never']:.2f}; early (pre-window) commits: {f['early_of_n']:.1f} of {f['n']}")
    print("predicted clears by delay: " + "  ".join(f"D={d} (r={0.07 * d / w:.2f}): {v:.1f}/6" for d, v in f["by_delay"].items()))
    print(f"predicted total: {f['cleared']:.1f} of {f['n']}; all clear through D={f['last_full_delay']}, none from D={f['first_zero_delay']}")


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--battery":
        forecast_main(sys.argv[2])
        return
    print(f"{'sweep':36s} {'modal commit tick':>18s} {'mean commit tick':>18s} {'early commits':>15s} {'cleared /72':>13s}")
    print(f"{'':36s} {'pred':>9s}{'obs':>9s} {'pred':>9s}{'obs':>9s} {'pred':>8s}{'obs':>7s} {'pred':>7s}{'obs':>6s}")
    for name, p in predictions().items():
        print(f"{name:36.36s} {p['pred_mode']:9d}{p['obs_mode']:9d} {p['pred_mean']:9.1f}{p['obs_mean']:9.1f} "
              f"{p['pred_early']:8.1f}{p['obs_early']:7d} {p['pred_cleared']:7.1f}{p['obs_cleared']:6d}")
        if name == AIM_DENSE_NAME:
            n = sum(p["obs_ticks"].values())
            print("    commit tick, expected/observed of 72: " + "  ".join(
                f"{t}: {n * p['pred_dist'].get(t, 0):.1f}/{p['obs_ticks'].get(t, 0)}"
                for t in sorted(set(p["pred_dist"]) | set(p["obs_ticks"])) if n * p["pred_dist"].get(t, 0) >= 0.05 or p["obs_ticks"].get(t, 0)))
        print("    by delay (pred/obs): " + "  ".join(
            f"D={d}: {p['pred_by_delay'][d]:.1f}/{p['obs_by_delay'][d]}" for d in p["pred_by_delay"]))


if __name__ == "__main__":
    main()
