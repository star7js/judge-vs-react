"""Regression tests pinning every headline number in the paper to the
committed data, through the same code paths analyze.py uses. If a data
regen or an analyze.py change shifts any published value, this fails
before the paper silently drifts from the repo."""
import json
import os
import statistics

import pytest

from eval.pit.analyze import load_jsonl, ratio, transition_fit, window_width

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def _rows(name):
    return load_jsonl(os.path.join(DATA, name))


def _fit(rows):
    usable = [r for r in rows if window_width(r) > 0]
    return usable, transition_fit(
        [ratio(r) for r in usable], [r["cleared"] for r in usable]
    )


def _unique_oracle_configs(rows):
    # The oracle ignores fog and seed, so the 1680 rows are 60x replicates of
    # 28 (pit_width, delay) configurations. Collapse to one row per config.
    uniq = {}
    for r in rows:
        uniq.setdefault((r["pit_width"], r["delay"]), r)
    return list(uniq.values())


def test_s1_calibration_r_star_and_counts():
    rows = _rows("oracle_sweep.jsonl")
    assert len(rows) == 1680
    assert sum(window_width(r) <= 0 for r in rows) == 420
    # Paper: 28 unique configs, 7 empty-window (pit width 4), 21 informative;
    # every fog/seed replicate of a config is identical.
    uniq = _unique_oracle_configs(rows)
    assert len(uniq) == 28
    assert sum(window_width(r) <= 0 for r in uniq) == 7
    by_cfg = {}
    for r in rows:
        by_cfg.setdefault((r["pit_width"], r["delay"]), set()).add(
            (r["cleared"], r["decision_x"])
        )
    assert all(len(v) == 1 for v in by_cfg.values())
    usable, fit = _fit(rows)
    assert round(fit["r_star"], 2) == 1.17
    _, fit_uniq = _fit(uniq)
    assert round(fit_uniq["r_star"], 2) == 1.17


def test_s1_step_edge_bracket():
    # The paper reports the discrete-grid bracket around the transition:
    # last clear at r = 1.04, first failure at r = 1.30, both at pit width 2.
    # Within the default grid width 1 never fails and width 3 never clears
    # past D = 0, so the edge is bracketed at one width only.
    rows = [r for r in _rows("oracle_sweep.jsonl") if window_width(r) > 0]
    last_clear = max(rows, key=lambda r: ratio(r) if r["cleared"] else -1)
    first_fail = min(rows, key=lambda r: ratio(r) if not r["cleared"] else float("inf"))
    assert (round(ratio(last_clear), 2), last_clear["pit_width"]) == (1.04, 2)
    assert (round(ratio(first_fail), 2), first_fail["pit_width"]) == (1.30, 2)
    assert all(r["cleared"] for r in rows if r["pit_width"] == 1)
    assert all(not r["cleared"] for r in rows if r["pit_width"] == 3 and r["delay"] > 0)


def test_s1_edge_sweep_brackets_every_width():
    # 1-tick delay grid, widths 1-3, one seed, fog 0: 123 rows. Paper: the
    # edge is bracketed within a tick at every width -- width 1 [1.01, 1.04],
    # width 2 [1.04, 1.10], width 3 [0.89, 1.77] (its window is ~1.1 ticks
    # wide) -- and the pooled logistic fit gives r* = 1.04.
    from eval.pit.analyze import edge_brackets
    rows = _rows("oracle_edge_sweep.jsonl")
    assert len(rows) == 123
    assert {r["pit_width"] for r in rows} == {1, 2, 3}
    assert {r["fog"] for r in rows} == {0.0} and {r["seed"] for r in rows} == {0}
    b = edge_brackets(rows)
    got = {pw: (round(v["last_clear_r"], 2), round(v["first_fail_r"], 2)) for pw, v in b.items()}
    assert got == {1: (1.01, 1.04), 2: (1.04, 1.10), 3: (0.89, 1.77)}
    assert {pw: (v["last_clear_delay"], v["first_fail_delay"]) for pw, v in b.items()} == {
        1: (30, 31), 2: (16, 17), 3: (1, 2),
    }
    # Each width is a clean step: every delay below the edge clears, every
    # delay at or above it fails.
    for pw in (1, 2, 3):
        g = sorted((r for r in rows if r["pit_width"] == pw), key=lambda r: r["delay"])
        edge = b[pw]["first_fail_delay"]
        assert all(r["cleared"] == (r["delay"] < edge) for r in g), pw
    _, fit = _fit(rows)
    assert round(fit["r_star"], 2) == 1.04


def test_s2_same_decision_flip():
    # Unique configs, oracle-correct decisions only: 3/3 clear at delay 0;
    # of the 9 configs past r = 1, only the r = 1.04 same-tick case clears,
    # and 0/8 clear at r >= 1.30. The paper reports these counts, not a
    # pooled rate (six of the nine are pit width 3 at r = 3.5-21).
    correct = [
        r for r in _unique_oracle_configs(_rows("oracle_sweep.jsonl"))
        if window_width(r) > 0 and r["in_window"] == 1
    ]
    d0 = [r for r in correct if r["delay"] == 0]
    late = [r for r in correct if r["delay"] > 0 and ratio(r) > 1]
    past_edge = [r for r in late if round(ratio(r), 2) >= 1.30]
    assert (sum(r["cleared"] for r in d0), len(d0)) == (3, 3)
    assert (sum(r["cleared"] for r in late), len(late)) == (1, 9)
    assert [round(ratio(r), 2) for r in late if r["cleared"]] == [1.04]
    assert (sum(r["cleared"] for r in past_edge), len(past_edge)) == (0, 8)
    assert sum(r["pit_width"] == 3 for r in late) == 6


def test_s3_action_repeat_ladder():
    rows = _rows("oracle_repeat_sweep.jsonl")
    expected = {1: 1.10, 2: 0.97, 4: 0.97, 8: 0.71, 16: 0.71}
    for k, want in expected.items():
        _, fit = _fit([r for r in rows if r["repeat"] == k])
        assert round(fit["r_star"], 2) == want, f"k={k}"


def test_s4_aim_calibration():
    rows = _rows("aim_sweep.jsonl")
    assert len(rows) == 205
    assert len({(r["pit_width"], r["delay"]) for r in rows}) == 205  # all unique
    usable, fit = _fit(rows)
    assert round(fit["r_star"], 2) == 0.98
    # Paper: at every width the last hit lies at r = 0.87-0.96 and the first
    # miss at exactly r = 1.00.
    for wid in sorted({r["pit_width"] for r in usable}):
        g = [r for r in usable if r["pit_width"] == wid]
        last_hit = max(ratio(r) for r in g if r["cleared"])
        first_miss = min(ratio(r) for r in g if not r["cleared"])
        assert 0.87 <= round(last_hit, 2) <= 0.96, wid
        assert round(first_miss, 2) == 1.00, wid


def test_perception_v2_api_battery():
    # Paper's perception table: API battery, 100 balanced frames per cell
    # (50 in-window, 50 out), two prompts x two fog levels x three hosted
    # models, plus local Qwen2.5-VL 7B. Neutral prompt: all at chance
    # (Sonnet/Opus answered WAIT on 199/200 each). Cue prompt: 97/91/99%
    # clear; 68/93/94% fog. Qwen: constant WAIT (neutral) / constant JUMP
    # (cue), 50% in all four cells.
    from eval.pit.analyze import perception_v2_table
    rows = _rows("perception_judgments_v2.jsonl")
    assert len(rows) == 1600
    assert all(r["decision"] in ("JUMP", "WAIT") for r in rows)
    hosted = [r for r in rows if "API" in r["judge"]]
    assert len(hosted) == 1200
    cells = perception_v2_table(hosted)
    want = {
        ("claude-haiku-4-5 (API)", "blind-v1", 0.0): 52, ("claude-haiku-4-5 (API)", "blind-v1", 1.0): 48,
        ("claude-haiku-4-5 (API)", "cue-v1", 0.0): 97, ("claude-haiku-4-5 (API)", "cue-v1", 1.0): 68,
        ("claude-sonnet-4-6 (API)", "blind-v1", 0.0): 50, ("claude-sonnet-4-6 (API)", "blind-v1", 1.0): 50,
        ("claude-sonnet-4-6 (API)", "cue-v1", 0.0): 91, ("claude-sonnet-4-6 (API)", "cue-v1", 1.0): 93,
        ("claude-opus-4-8 (API)", "blind-v1", 0.0): 49, ("claude-opus-4-8 (API)", "blind-v1", 1.0): 50,
        ("claude-opus-4-8 (API)", "cue-v1", 0.0): 99, ("claude-opus-4-8 (API)", "cue-v1", 1.0): 94,
    }
    got = {(j, p, f): c["correct"] for (j, p, e, f), c in cells.items()}
    assert got == want
    for c in cells.values():
        assert (c["n"], c["n_in"], c["n_out"]) == (100, 50, 50)
    neutral_jumps = {
        j: sum(r["jump"] for r in hosted if r["judge"] == j and r["prompt"] == "blind-v1")
        for j in ("claude-sonnet-4-6 (API)", "claude-opus-4-8 (API)")
    }
    assert neutral_jumps == {"claude-sonnet-4-6 (API)": 0, "claude-opus-4-8 (API)": 1}
    # Sonnet's cue/clear errors are pre-window false JUMPs, not misses.
    s_clear = [r for r in hosted if r["judge"] == "claude-sonnet-4-6 (API)" and r["prompt"] == "cue-v1" and r["fog"] == 0.0]
    assert (sum(r["jump"] for r in s_clear if not r["in_window"]),
            sum(not r["jump"] for r in s_clear if r["in_window"])) == (9, 0)
    # Haiku under fog misses 30 of 50 in-window frames.
    h_fog = [r for r in hosted if r["judge"] == "claude-haiku-4-5 (API)" and r["prompt"] == "cue-v1" and r["fog"] == 1.0]
    assert sum(not r["jump"] for r in h_fog if r["in_window"]) == 30
    # Qwen2.5-VL 7B (local): a constant answer in each arm, so exactly chance.
    qwen = [r for r in rows if r["judge"] == "qwen2.5-vl-7b (local, Ollama)"]
    assert len(qwen) == 400 and all(r["effort"] == "n/a" for r in qwen)
    q_cells = perception_v2_table(qwen)
    assert {(p, f): c["correct"] for (j, p, e, f), c in q_cells.items()} == {
        ("blind-v1", 0.0): 50, ("blind-v1", 1.0): 50, ("cue-v1", 0.0): 50, ("cue-v1", 1.0): 50}
    assert sum(r["jump"] for r in qwen if r["prompt"] == "blind-v1") == 0
    assert sum(r["jump"] for r in qwen if r["prompt"] == "cue-v1") == 200
    # Under the cue prompt it echoed the prompt's first line, then said JUMP.
    assert all(r["raw"].startswith("What touches the bottom border") for r in qwen if r["prompt"] == "cue-v1")


def test_perception_table_counts():
    # The retracted subagent-judged pilot (n = 10 per cell); kept for the
    # record, no longer the paper's perception table.
    rows = _rows("perception_judgments.jsonl")
    correct = {}
    for r in rows:
        key = (r["judge"].split(" ")[0].split("(")[0], r["fog"])
        n_ok, n = correct.get(key, (0, 0))
        correct[key] = (n_ok + r["correct"], n + 1)
    assert correct == {
        ("claude-opus", 0.0): (9, 10), ("claude-opus", 1.0): (5, 10),
        ("claude-sonnet", 0.0): (8, 10), ("claude-sonnet", 1.0): (5, 10),
        ("qwen2.5-vl-7b", 0.0): (6, 10), ("qwen2.5-vl-7b", 1.0): (6, 10),
        ("claude-haiku-4-5", 0.0): (4, 10), ("claude-haiku-4-5", 1.0): (4, 10),
    }


def test_perception_fog_inwindow_misses():
    # Opus and Sonnet each missed every in-window frame under fog (0/5).
    rows = _rows("perception_judgments.jsonl")
    for judge in ("claude-opus", "claude-sonnet"):
        fog_iw = [
            r for r in rows
            if r["judge"].startswith(judge) and r["fog"] == 1.0 and r["in_window"] == 1
        ]
        assert (sum(r["jump"] for r in fog_iw), len(fog_iw)) == (0, 5), judge


def test_latency_medians():
    rows = _rows("vlm_latency.jsonl")
    by_model = {}
    for r in rows:
        by_model.setdefault(r["model"].split(" ")[0], []).append(r["latency_s"])
    medians = {m: round(statistics.median(v), 2) for m, v in by_model.items()}
    assert all(len(v) == 20 for v in by_model.values())
    # Paper: in the fast configuration the hosted models answered WAIT on
    # nearly every frame (Haiku, Sonnet 20/20; Opus 18/20) -- these are
    # time-to-answer measurements, not judgments.
    waits = {}
    for r in rows:
        m = r["model"].split(" ")[0]
        waits[m] = waits.get(m, 0) + (r["decision"] == "WAIT")
    assert waits["claude-haiku-4-5"] == 20
    assert waits["claude-sonnet-4-6"] == 20
    assert waits["claude-opus-4-8"] == 18
    assert medians == {
        "claude-haiku-4-5": 0.95,
        "claude-sonnet-4-6": 1.45,
        "claude-opus-4-8": 1.53,
        "qwen2.5-vl-7b": 7.85,
        "llama3.2-vision:11b": 12.15,
    }


def test_window_budget_257ms():
    # T_window = (W / v) * tick = 257 ms at pit_width 2 (W = 1.078, v = 0.07).
    rows = [
        r for r in _rows("oracle_sweep.jsonl")
        if r["pit_width"] == 2 and window_width(r) > 0
    ]
    widths = {round(window_width(r), 3) for r in rows}
    assert widths == {1.078}
    t_ms = (1.078 / 0.07) * (1 / 60) * 1000
    assert round(t_ms) == 257


def test_s5_judge_battery_and_first_passage():
    # Paper (first-passage section): the final judge's battery is 108 approach
    # frames x 3 samples; zero JUMPs on the first 79 frames; isolated JUMPs at
    # x = 8.10 (1/3) and 8.24 (2/3); unanimous JUMP from x = 8.87 on (one
    # frame before the window opens at 8.921). With independent per-frame
    # errors over 90 approach frames, a single-JUMP commit rule fires early
    # with probability 60% at p = 1% and 84% at p = 2%; the two-consecutive
    # rule 0.9% and 3.4%.
    from eval.pit.realmodel.fig_firstpassage import (
        load_battery, p_false_commit_single, p_false_commit_two_consecutive,
    )
    rows = load_battery()
    assert len(rows) == 108 and {r["n"] for r in rows} == {3}
    assert all(r["jump"] == 0 for r in rows[:79])
    assert rows[79]["px"] == 8.1
    pre_window = {r["px"]: r["jump"] for r in rows if r["px"] < 8.921 and r["jump"] > 0}
    assert pre_window == {8.1: 1, 8.24: 2, 8.87: 3}
    assert all(r["jump"] == 3 for r in rows if r["px"] >= 8.87)
    assert sum(r["n"] for r in rows if r["px"] < 8.1) == 237  # far-field samples, zero JUMPs
    assert round(p_false_commit_single(0.01), 2) == 0.60
    assert round(p_false_commit_single(0.02), 2) == 0.84
    assert round(p_false_commit_two_consecutive(0.01), 3) == 0.009
    assert round(p_false_commit_two_consecutive(0.02), 3) == 0.034
    # Sanity on the exact chain: p = 0 never fires, p = 1 always does.
    assert p_false_commit_two_consecutive(0.0) == 0.0
    assert abs(p_false_commit_two_consecutive(1.0) - 1.0) < 1e-12


def test_fog_judge_battery():
    # Paper (fog section): the S5 judge's battery at fog 1, 108 frames x 3
    # samples. Still unanimous on most in-window frames, but a far-field
    # false JUMP at x = 2.85 (1/3), isolated early JUMPs at 8.38, 8.73, 8.80,
    # unanimous from 8.87, and two non-unanimous in-window frames.
    import json
    path = os.path.join(os.path.dirname(__file__), "..", "realmodel", "battery_v4_high_fog1.json")
    rows = json.load(open(path))
    assert len(rows) == 108 and {r["n"] for r in rows} == {3}
    pre = {r["px"]: r["jump"] for r in rows if r["px"] < 8.921 and r["jump"]}
    assert pre == {2.85: 1, 8.38: 1, 8.73: 2, 8.8: 2, 8.87: 3}
    missed = {r["px"]: r["jump"] for r in rows if 8.921 <= r["px"] < 9.999 and r["jump"] < 3}
    assert missed == {9.01: 2, 9.78: 1}


def test_fog_realmodel_boundary_sweep():
    # Paper (fog section): same judge, fog 1, 72 episodes. Commit point
    # spreads over five ticks; 35/72 commit early (vs 9/72 at fog 0).
    # In-window: 19/19 clear through r = 0.97, 0/18 from r = 1.04; r* = 1.01.
    # 22/35 early commits rescued, all with 4 <= D <= 17. Both sweeps clear
    # 41/72. Every episode in both sweeps obeys: cleared iff the takeoff
    # lands inside the window extended by the same-tick tolerance,
    # w_lo <= commit + v*D <= 10.06.
    from collections import Counter
    base = os.path.join(os.path.dirname(__file__), "..", "realmodel")
    fog0 = _rows(os.path.join(base, "sonnet_boundary_sweep.jsonl"))
    fog1 = _rows(os.path.join(base, "sonnet_boundary_sweep_fog1.jsonl"))
    assert len(fog1) == 72 and {r["fog"] for r in fog1} == {1.0}
    assert {(r["delay"], r["seed"]) for r in fog1} == {(r["delay"], r["seed"]) for r in fog0}
    r_of = lambda row: ratio(row, source="delay")

    commits = Counter(round(r["decision_x"], 2) for r in fog1)
    assert commits == {8.8: 11, 8.87: 24, 8.94: 19, 9.01: 17, 9.08: 1}
    inw = [r for r in fog1 if r["in_window"] == 1]
    out = [r for r in fog1 if r["in_window"] == 0]
    assert (len(inw), len(out)) == (37, 35)
    assert (sum(r["cleared"] for r in inw if r_of(r) <= 0.98), sum(1 for r in inw if r_of(r) <= 0.98)) == (19, 19)
    assert (sum(r["cleared"] for r in inw if r_of(r) >= 1.0), sum(1 for r in inw if r_of(r) >= 1.0)) == (0, 18)
    fit = transition_fit([r_of(r) for r in inw], [r["cleared"] for r in inw])
    assert round(fit["r_star"], 2) == 1.01
    assert sum(r["cleared"] for r in out) == 22
    # 21 rescued with 4 <= D <= 17 (every early commit in that band), plus one
    # 8.80 commit at D = 18 that lands exactly on the 10.06 tolerance edge.
    assert sum(1 for r in out if r["cleared"] and 4 <= r["delay"] <= 17) == 21
    assert all(r["cleared"] for r in out if 4 <= r["delay"] <= 17)
    assert [(r["decision_x"], r["delay"]) for r in out if r["cleared"] and r["delay"] > 17] == [(8.8, 18)]
    assert sum(r["cleared"] for r in fog1) == 41 == sum(r["cleared"] for r in fog0)
    assert (sum(r["cleared"] for r in fog0 if r["in_window"]), sum(r["cleared"] for r in fog0 if not r["in_window"])) == (36, 5)
    assert (sum(r["cleared"] for r in fog1 if r["in_window"]), sum(r["cleared"] for r in fog1 if not r["in_window"])) == (19, 22)
    for rows in (fog0, fog1):
        for r in rows:
            landing = r["decision_x"] + 0.07 * r["delay"]
            assert (8.921 <= landing <= 10.065) == bool(r["cleared"]), (r["decision_x"], r["delay"], r["cleared"])
    pooled = transition_fit([r_of(r) for r in fog1], [r["cleared"] for r in fog1])
    assert round(pooled["r_star"], 2) == 1.07 and pooled["slope"] < 20 and fit["slope"] > 300


def test_s5_realmodel_boundary_sweep():
    # S5: Sonnet 4.6 swept through the boundary by injected delay, its own
    # frame judgment in the loop. Paper: 72 episodes, in-window decisions
    # clear 32/32 through r = 0.97, 4/5 at r = 1.04, 0/26 from r = 1.10 on;
    # logistic r* = 1.05; 9 early (out-of-window) decisions of which 5 are
    # delay-rescued; commit position 51x at x=8.94 and 12x at x=9.01.
    rows = _rows(os.path.join("..", "realmodel", "sonnet_boundary_sweep.jsonl"))
    assert len(rows) == 72
    assert {round(window_width(r), 3) for r in rows} == {1.078}
    # Rows carry both the injected delay and the model's measured latency;
    # the sweep's r axis is the injected delay, and the shared helper must be
    # told so (it refuses to guess).
    with pytest.raises(ValueError):
        ratio(rows[0])
    r_of = lambda row: ratio(row, source="delay")

    inw = [r for r in rows if r["in_window"] == 1]
    out = [r for r in rows if r["in_window"] == 0]
    assert (len(inw), len(out)) == (63, 9)
    assert sum(r["cleared"] for r in out) == 5  # delay-rescued misjudgments

    below = [r for r in inw if r_of(r) <= 0.98]
    edge = [r for r in inw if 1.0 < r_of(r) < 1.09]
    above = [r for r in inw if r_of(r) >= 1.09]
    assert (sum(r["cleared"] for r in below), len(below)) == (32, 32)
    assert (sum(r["cleared"] for r in edge), len(edge)) == (4, 5)
    assert (sum(r["cleared"] for r in above), len(above)) == (0, 26)

    fit = transition_fit([r_of(r) for r in inw], [r["cleared"] for r in inw])
    assert round(fit["r_star"], 2) == 1.05

    commits = [round(r["decision_x"], 2) for r in rows]
    assert commits.count(8.94) == 51
    assert commits.count(9.01) == 12


def test_delay_sweep_invariance():
    # Eq. (sweep): expected clears from each sweep's own commit distribution
    # match the observed 41/72 in both weathers, and a dense grid gives the
    # F-independent limit (x_hi - w_lo)/v per seed (16.3 ticks) to within
    # discretisation.
    from eval.pit.analyze import delay_sweep_expectation
    grid = [0, 4, 8, 12, 14, 15, 16, 17, 18, 20, 24, 31]
    want = {"sonnet_boundary_sweep.jsonl": 41.8, "sonnet_boundary_sweep_fog1.jsonl": 41.3}
    for fname, exp in want.items():
        rows = _rows(os.path.join("..", "realmodel", fname))
        e = delay_sweep_expectation(rows, grid, per_delay=6)
        assert sum(r["cleared"] for r in rows) == 41
        assert round(e["expected"], 1) == exp
        assert abs(e["dense_expected"] - 101) <= 1.0 and round(e["dense_limit"], 1) == 98.1


def test_clock_sweep():
    # The judge's own latency through the boundary (clock-rate emulation):
    # 72 episodes, no retries; 0/30 for tau <= 0.4 s, first clears at 0.5 s
    # (r = 0.32), 18/18 for tau >= 1.5 s; 10 of the 11 failures between
    # 0.5 and 1.0 s contain a >= 10 s call on a frame in [7.9, 8.4]; the
    # deliberation stall: 70 such calls, median 13.6 s, 47 over 10 s, vs
    # 1,878 others, median 2.6 s, 12 over 10 s; in-window frames JUMP 96/96.
    import statistics
    rows = _rows(os.path.join("..", "realmodel", "sonnet_clock_sweep.jsonl"))
    assert len(rows) == 72 and sum(r["cleared"] for r in rows) == 31
    assert sum(r["n_retried_calls"] for r in rows) == 0
    assert all(r["effort"] == "high" for r in rows)
    by_tau = {}
    for r in rows:
        by_tau.setdefault(r["clock_s"], []).append(r)
    cleared = {round(t, 4): sum(x["cleared"] for x in g) for t, g in by_tau.items()}
    assert cleared == {round(1 / 60, 4): 0, 0.1: 0, 0.2: 0, 0.3: 0, 0.4: 0, 0.5: 2, 0.6: 3,
                       0.8: 5, 1.0: 3, 1.5: 6, 2.0: 6, 4.0: 6}
    calls = [c for r in rows for c in r["call_log"]]
    assert len(calls) == 1948
    hot = [c[1] for c in calls if 7.9 <= c[0] <= 8.4]
    cold = [c[1] for c in calls if not 7.9 <= c[0] <= 8.4]
    assert (len(hot), len(cold)) == (70, 1878)
    assert round(statistics.median(hot), 1) == 13.6 and round(statistics.median(cold), 1) == 2.6
    assert (sum(h >= 10 for h in hot), sum(c >= 10 for c in cold)) == (47, 12)
    assert round(max(hot), 1) == 32.4
    inw = [c for c in calls if 8.921 <= c[0] <= 9.999]
    assert len(inw) == 96 and all(c[3] == "jump" for c in inw)
    fails = [r for r in rows if 0.5 <= r["clock_s"] <= 1.0 and not r["cleared"]]
    stalled = [r for r in fails if any(7.9 <= c[0] <= 8.4 and c[1] >= 10 for c in r["call_log"])]
    assert (len(fails), len(stalled)) == (11, 10)
    # takeoff = judged frame + v * emulated delay, for every committed episode
    for r in rows:
        if r["judge_x"] is not None and r["decision_x"] > 0:
            n = [c[2] for c in r["call_log"] if c[0] == r["judge_x"]][0]
            assert abs(r["decision_x"] - (r["judge_x"] + 0.07 * n)) < 0.011


def test_clock_sweep_low_effort():
    # Same clock sweep at low effort: no stall (median 1.0 s, max 2.5 s on
    # the [7.9, 8.4] frames), in-window JUMP 18/18, but 54% false JUMP on
    # x in [7.5, 8.921) (233/429; 122/128 on [8.0, 8.5)), 58/72 early
    # commits (every episode at tau >= 0.4 s), 8/72 cleared, all at
    # tau = 0.1-0.3 s. High-effort band rate for comparison: 17/223.
    import statistics
    rows = _rows(os.path.join("..", "realmodel", "sonnet_clock_sweep_low.jsonl"))
    assert len(rows) == 72 and sum(r["cleared"] for r in rows) == 8
    assert all(r["effort"] == "low" for r in rows) and sum(r["n_retried_calls"] for r in rows) == 0
    calls = [c for r in rows for c in r["call_log"]]
    assert len(calls) == 3416
    assert round(statistics.median(c[1] for c in calls), 1) == 1.0
    assert max(c[1] for c in calls if 7.9 <= c[0] <= 8.4) < 2.6
    inw = [c for c in calls if 8.921 <= c[0] <= 9.999]
    assert len(inw) == 18 and all(c[3] == "jump" for c in inw)
    band = [c for c in calls if 7.5 <= c[0] < 8.921]
    assert (sum(c[3] == "jump" for c in band), len(band)) == (233, 429)
    near = [c for c in band if 8.0 <= c[0] < 8.5]
    assert (sum(c[3] == "jump" for c in near), len(near)) == (122, 128)
    early = [r for r in rows if r["judge_x"] is not None and r["judge_x"] < 8.921]
    assert len(early) == 58
    assert all(r["judge_x"] is not None and r["judge_x"] < 8.921 for r in rows if r["clock_s"] >= 0.4)
    assert {round(r["clock_s"], 2) for r in rows if r["cleared"]} == {0.1, 0.2, 0.3}
    hi = _rows(os.path.join("..", "realmodel", "sonnet_clock_sweep.jsonl"))
    hband = [c for r in hi for c in r["call_log"] if 7.5 <= c[0] < 8.921]
    assert (sum(c[3] == "jump" for c in hband), len(hband)) == (17, 223)


def test_haiku_boundary_sweep():
    # A second judge through the same grid: Haiku 4.5 commits at 9.08
    # (57/72), two ticks later than Sonnet; in-window commits clear 24/24
    # through D = 14, 1/6 at D = 15, 0/31 from D = 16 (r* = 0.96); 11 early
    # commits, 10 far-field (< 8.0) and unrescued, 1 at 8.73 rescued at
    # D = 17; 26/72 cleared; Eq. (sweep) predicts 27.1; same landing rule.
    from eval.pit.analyze import delay_sweep_expectation, ratio, transition_fit
    rows = _rows(os.path.join("..", "realmodel", "haiku_boundary_sweep.jsonl"))
    assert len(rows) == 72 and sum(r["cleared"] for r in rows) == 26
    assert sum(r["n_calls"] for r in rows) == 6540
    commits = {}
    for r in rows:
        commits[round(r["decision_x"], 2)] = commits.get(round(r["decision_x"], 2), 0) + 1
    assert commits[9.08] == 57
    inw = [r for r in rows if r["in_window"]]
    assert len(inw) == 61
    assert (sum(r["cleared"] for r in inw if r["delay"] <= 14), sum(1 for r in inw if r["delay"] <= 14)) == (24, 24)
    assert (sum(r["cleared"] for r in inw if r["delay"] == 15), sum(1 for r in inw if r["delay"] == 15)) == (1, 6)
    assert (sum(r["cleared"] for r in inw if r["delay"] >= 16), sum(1 for r in inw if r["delay"] >= 16)) == (0, 31)
    fit = transition_fit([ratio(r, source="delay") for r in inw], [r["cleared"] for r in inw])
    assert round(fit["r_star"], 2) == 0.96
    early = [r for r in rows if not r["in_window"]]
    assert len(early) == 11 and sum(r["decision_x"] < 8.0 for r in early) == 10
    assert [(r["delay"], round(r["decision_x"], 2)) for r in early if r["cleared"]] == [(17, 8.73)]
    assert all(r["cleared"] == (8.921 <= r["decision_x"] + 0.07 * r["delay"] <= 10.065) for r in rows)
    e = delay_sweep_expectation(rows, [0, 4, 8, 12, 14, 15, 16, 17, 18, 20, 24, 31], per_delay=6)
    assert round(e["expected"], 1) == 27.1


def test_aim_judge_battery():
    # The aim judge (sweep_agent.AIM_PROMPT, high effort) on the 68 frames of
    # the aim sweep x 3 samples: unanimous FIRE on ticks 48-54, late on the
    # first in-window frames (45: 0/3; 46, 47: 2/3; 55: 1/3), one pre-window
    # frame with FIREs (44: 2/3), none after the window.
    path = os.path.join(DATA, "..", "realmodel", "battery_aim_high.json")
    b = json.load(open(path))
    assert len(b) == 68 and all(x["n"] == 3 for x in b)
    inw = [x for x in b if x["in_window"]]
    assert [x["tick"] for x in inw] == list(range(45, 56))
    assert {x["tick"]: x["jump"] for x in inw if x["jump"] < 3} == {45: 0, 46: 2, 47: 2, 55: 1}
    assert all(x["jump"] == 3 for x in inw if 48 <= x["tick"] <= 54)
    assert {x["tick"]: x["jump"] for x in b if x["jump"] and not x["in_window"]} == {44: 2}


def test_boundary_sweep_call_accounting():
    # The three committed boundary sweeps were run when the agent still made
    # one model call on the end-of-episode message, so n_calls is the judged
    # frames (every tick up to the commit) plus exactly one. The paper quotes
    # both totals. Clock sweeps log emulated calls only and have no such call.
    expected = {
        "sonnet_boundary_sweep.jsonl": (6540, 6612),
        "sonnet_boundary_sweep_fog1.jsonl": (6597, 6669),
        "haiku_boundary_sweep.jsonl": (6468, 6540),
    }
    for name, (judged, calls) in expected.items():
        rows = _rows(os.path.join("..", "realmodel", name))
        assert all(r["n_calls"] == r["decision_tick"] + 2 for r in rows), name
        assert sum(r["decision_tick"] + 1 for r in rows) == judged, name
        assert sum(r["n_calls"] for r in rows) == calls, name


def test_aim_realmodel_sweep():
    # The Sonnet judge on the rendered aim scene (section "The same judge on
    # a second scene"): 72/72 commits in-window on ticks 45-49 (mode 49,
    # delta = 0.41 of the 11.76-tick window); 30/30 through D = 6, 5/6 at
    # D = 7, 2/6 at D = 8, 0/30 from D = 9; r* = 0.65; modal commit predicts
    # 0.59; every episode hits iff commit tick + D <= 55; Eq. (sweep)
    # predicts 36.0 against 37 observed; 3,528 judged frames.
    from eval.pit.analyze import delay_sweep_expectation, ratio, transition_fit
    rows = _rows(os.path.join("..", "realmodel", "sonnet_aim_sweep.jsonl"))
    assert len(rows) == 72 and sum(r["cleared"] for r in rows) == 37
    assert all(r["in_window"] == 1 for r in rows)
    w_lo, w_hi, omega = rows[0]["w_lo"], rows[0]["w_hi"], rows[0]["speed"]
    assert round((w_hi - w_lo) / omega, 2) == 11.76
    ticks = {}
    for r in rows:
        ticks[r["decision_tick"]] = ticks.get(r["decision_tick"], 0) + 1
    assert ticks == {45: 4, 46: 6, 47: 9, 48: 20, 49: 33}
    by_delay = {}
    for r in rows:
        c = by_delay.setdefault(r["delay"], [0, 0])
        c[0] += r["cleared"]; c[1] += 1
    assert sorted(by_delay) == [0, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14]
    assert all(by_delay[d] == [6, 6] for d in (0, 2, 4, 5, 6))
    assert by_delay[7] == [5, 6] and by_delay[8] == [2, 6]
    assert all(by_delay[d] == [0, 6] for d in (9, 10, 11, 12, 14))
    # The two graded cells are the commit spread: the D = 7 miss committed at
    # tick 49, the D = 8 hits at ticks 46 and 47.
    assert [r["decision_tick"] for r in rows if r["delay"] == 7 and not r["cleared"]] == [49]
    assert sorted(r["decision_tick"] for r in rows if r["delay"] == 8 and r["cleared"]) == [46, 47]
    assert all(r["cleared"] == (r["decision_tick"] + r["delay"] <= 55) for r in rows)
    assert all(r["cleared"] == (w_lo <= r["decision_x"] + omega * r["delay"] <= w_hi) for r in rows)
    fit = transition_fit([ratio(r, source="delay") for r in rows], [r["cleared"] for r in rows])
    assert round(fit["r_star"], 2) == 0.65
    x_mode = max(set(r["decision_x"] for r in rows), key=[r["decision_x"] for r in rows].count)
    assert round((x_mode - w_lo) / (w_hi - w_lo), 2) == 0.41       # delta
    assert round((w_hi - x_mode) / (w_hi - w_lo), 2) == 0.59       # predicted cliff
    assert round((x_mode - w_lo) / omega, 1) == 4.9                # ticks into the window
    e = delay_sweep_expectation(rows, sorted(by_delay), per_delay=6, speed=omega, w_lo=w_lo, x_hi=w_hi)
    assert round(e["expected"], 1) == 36.0
    # Call accounting: the D <= 7 rows predate the end-of-episode fix.
    assert sum(r["decision_tick"] + 1 for r in rows) == 3528
    assert sum(r["n_calls"] for r in rows) == 3564
    assert all(r["n_calls"] == r["decision_tick"] + (2 if r["delay"] <= 7 else 1) for r in rows)
    # No row comes from a dead agent: every episode has a commit.
    assert all(r["decision_tick"] >= 0 for r in rows)
    # r values quoted in the text and table.
    assert [round(omega * d / (w_hi - w_lo), 2) for d in (6, 7, 8, 9, 10, 11, 14)] == [0.51, 0.60, 0.68, 0.77, 0.85, 0.94, 1.19]


def test_commit_first_passage_basics():
    from eval.pit.analyze import commit_first_passage
    # Certain FIRE from tick 3 on: a two-consecutive rule commits on tick 4.
    dist, never = commit_first_passage([0, 0, 0, 1, 1, 1], k=2)
    assert dist == {4: 1.0} and never == 0
    # k = 1 commits on the first FIRE.
    assert commit_first_passage([0, 0, 1, 1], k=1)[0] == {2: 1.0}
    # An isolated FIRE never commits under k = 2.
    dist, never = commit_first_passage([0, 1, 0, 0], k=2)
    assert dist == {} and never == 1.0
    # Probabilities: p = 1/2 on two frames -> 1/4 commit on the second.
    dist, never = commit_first_passage([0.5, 0.5], k=2)
    assert dist == {1: 0.25} and never == 0.75


def test_battery_predicts_sweeps():
    # Table "each sweep predicted from its judge's offline battery alone".
    import importlib.util
    path = os.path.join(DATA, "..", "realmodel", "predict_from_battery.py")
    spec = importlib.util.spec_from_file_location("predict_from_battery", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    p = mod.predictions()
    got = {name: (v["pred_mode"], v["obs_mode"], round(v["pred_early"]), v["obs_early"],
                  round(v["pred_cleared"], 1), v["obs_cleared"]) for name, v in p.items()}
    assert got == {
        "Sonnet 4.6, pit, clear": (91, 91, 0, 9, 42.0, 41),
        "Sonnet 4.6, pit, fog 1": (89, 90, 48, 35, 44.7, 41),
        "Haiku 4.5, pit, clear": (93, 93, 0, 11, 30.0, 26),
        "GPT-6.2 Sol, pit, clear": (93, 93, 0, 0, 30.0, 30),
        "Sonnet 4.6, aim scene": (47, 49, 0, 0, 36.7, 37),
        "Sonnet 4.6, aim scene, 2-tile target": (43, 43, 0, 0, 54.0, 55),
        "Sonnet 4.6, aim scene, 3-tile target": (37, 37, 0, 0, 62.0, 64),
        "Sonnet 4.6, aim scene, dense battery": (49, 49, 0, 0, 37.9, 37),
    }
    # The dense battery (30 samples on ticks 40-57) puts weight on all five
    # commit ticks the sweep used; expected counts of 72 against observed.
    dense = p["Sonnet 4.6, aim scene, dense battery"]
    assert {t: round(72 * m, 1) for t, m in dense["pred_dist"].items() if 72 * m >= 0.05} == \
        {45: 3.6, 46: 9.0, 47: 16.0, 48: 21.7, 49: 21.8}
    assert dense["obs_ticks"] == {45: 4, 46: 6, 47: 9, 48: 20, 49: 33}
    assert (round(dense["pred_mean"], 1), round(dense["obs_mean"], 1)) == (47.7, 48.0)
    assert [round(dense["pred_by_delay"][d], 1) for d in (7, 8, 9, 10)] == [4.2, 2.4, 1.0, 0.3]
    aim = p["Sonnet 4.6, aim scene"]
    assert {t: round(m, 2) for t, m in aim["pred_dist"].items()} == {47: 0.44, 48: 0.22, 49: 0.33}
    assert (round(aim["pred_mean"], 1), round(aim["obs_mean"], 1)) == (47.9, 48.0)
    assert (round(aim["pred_by_delay"][7], 1), round(aim["pred_by_delay"][8], 1)) == (4.0, 2.7)
    assert aim["obs_ticks"][45] + aim["obs_ticks"][46] == 10


def test_aim_deliberation_stall():
    # "The judge deliberates on the same kind of frame": per-call latency by
    # tick band on the aim sweep.
    import importlib.util
    path = os.path.join(DATA, "..", "realmodel", "fig_aim_real.py")
    spec = importlib.util.spec_from_file_location("fig_aim_real", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = _rows(os.path.join("..", "realmodel", "sonnet_aim_sweep.jsonl"))
    by = mod.call_latencies(rows)
    assert sum(len(v) for v in by.values()) == 3516          # 3,528 judged frames less 12 retried calls
    prof = mod.latency_profile(rows)
    far, edge, after = prof[(0, 29)], prof[(43, 47)], prof[(48, 49)]
    assert (round(far["median"], 1), round(far["over_10s"], 3)) == (3.7, 0.001)
    assert (round(edge["median"], 1), round(edge["p90"], 1), round(edge["max"], 1)) == (11.7, 21.3, 27.9)
    assert round(edge["over_10s"], 2) == 0.71
    assert (round(edge["share_calls"], 3), round(edge["share_time"], 3)) == (0.096, 0.246)
    assert round(after["median"], 1) == 4.8
    # Both halves of the sweep (run a month apart) show it.
    import statistics
    for sel, want in ((lambda r: r["delay"] <= 7, 11.5), (lambda r: r["delay"] >= 8, 11.9)):
        half = mod.call_latencies([r for r in rows if sel(r)])
        assert round(statistics.median([x for t in range(43, 48) for x in half[t]]), 1) == want


def _predict_from_battery():
    import importlib.util
    path = os.path.join(DATA, "..", "realmodel", "predict_from_battery.py")
    spec = importlib.util.spec_from_file_location("predict_from_battery", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_aim_dense_battery():
    # "A dense battery on this scene (30 samples on each of ticks 40-57, 540
    # calls)": the file itself, then the residual against the sweep.
    path = os.path.join(DATA, "..", "realmodel", "battery_aim_high_t40-57_n30.json")
    b = json.load(open(path))
    assert [x["tick"] for x in b] == list(range(40, 58))
    assert all(x["n"] == 30 == len(x["raw"]) for x in b) and sum(x["n"] for x in b) == 540
    assert {x["tick"]: x["jump"] for x in b if x["jump"]} == {
        44: 5, 45: 9, 46: 15, 47: 19, 48: 30, 49: 30, 50: 30, 51: 30, 52: 30,
        53: 30, 54: 22, 55: 12, 57: 1,
    }
    assert [x["tick"] for x in b if x["in_window"]] == list(range(45, 56))
    # "The residual is one-sided (chi^2 = 10.0, 4 d.f., p = 0.04)": observed
    # commits on ticks 45-49 against the dense battery's expectation; 33
    # against 21.8 on the last tick, 16 and 17 of 36 in the two halves.
    from scipy.stats import chi2
    dense = _predict_from_battery().predictions()["Sonnet 4.6, aim scene, dense battery"]
    ticks = range(45, 50)
    exp = [72 * dense["pred_dist"][t] for t in ticks]
    obs = [dense["obs_ticks"][t] for t in ticks]
    stat = sum((o - e) ** 2 / e for o, e in zip(obs, exp))
    assert round(stat, 1) == 10.0 and round(chi2.sf(stat, 4), 2) == 0.04
    rows = _rows(os.path.join("..", "realmodel", "sonnet_aim_sweep.jsonl"))
    assert [sum(r["decision_tick"] == 49 for r in rows if sel(r)) for sel in
            (lambda r: r["delay"] <= 7, lambda r: r["delay"] >= 8)] == [16, 17]


def test_aim_width2_battery_prediction():
    # PREDICTIONS.md, recorded before the width-2 aim sweep: what the 2-tile
    # battery says and the commit it implies under the two-consecutive rule.
    from eval.pit.analyze import commit_first_passage
    path = os.path.join(DATA, "..", "realmodel", "battery_aim_high_w2.json")
    b = json.load(open(path))
    assert len(b) == 86 and all(x["n"] == 3 for x in b)
    assert [x["tick"] for x in b] == list(range(86))
    assert [x["tick"] for x in b if x["in_window"]] == list(range(39, 62))
    assert {x["tick"]: x["jump"] for x in b if x["in_window"] and x["jump"] < 3} == {39: 0, 40: 1, 41: 0, 61: 0}
    assert not any(x["jump"] for x in b if not x["in_window"])
    dist, never = commit_first_passage([x["jump"] / x["n"] for x in b], k=2)
    assert dist == {43: 1.0} and never == 0


def test_aim_width2_sweep():
    # Paragraph "The lateness is a number of ticks, not a fraction of the
    # window": the sweep PREDICTIONS.md called on 2026-11-21, run 2026-12-09.
    # 72/72 commits in-window on ticks 40-43 (58 on 43, 4.7 ticks into the
    # 23.42-tick window, delta = 0.20); 6/6 at each delay through D = 18,
    # 1/6 at D = 19, 0/12 beyond; 55 hits; r* = 0.81; every episode hits iff
    # 39 <= commit tick + D <= 61.
    from eval.pit.analyze import delay_sweep_expectation, ratio, transition_fit
    rows = _rows(os.path.join("..", "realmodel", "sonnet_aim_sweep_w2.jsonl"))
    assert len(rows) == 72 and len({(r["delay"], r["seed"]) for r in rows}) == 72
    assert all(r["target_width"] == 2 and r["effort"] == "high" and r["model"] == "claude-sonnet-4-6" for r in rows)
    assert all(r["in_window"] == 1 for r in rows) and sum(r["cleared"] for r in rows) == 55
    w_lo, w_hi, omega = rows[0]["w_lo"], rows[0]["w_hi"], rows[0]["speed"]
    assert round(w_hi - w_lo, 4) == 0.2342 and round((w_hi - w_lo) / omega, 2) == 23.42
    ticks = {}
    for r in rows:
        ticks[r["decision_tick"]] = ticks.get(r["decision_tick"], 0) + 1
    assert ticks == {40: 1, 41: 4, 42: 9, 43: 58}
    by_delay = {}
    for r in rows:
        c = by_delay.setdefault(r["delay"], [0, 0])
        c[0] += r["cleared"]; c[1] += 1
    # The grid and the prediction's cells: 6/6 through D = 18, then the cliff.
    assert sorted(by_delay) == [0, 8, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22]
    assert all(by_delay[d] == [6, 6] for d in (0, 8, 12, 13, 14, 15, 16, 17, 18))
    assert by_delay[19] == [1, 6] and by_delay[20] == [0, 6] and by_delay[22] == [0, 6]
    # The one hit past the predicted cliff is the D = 19 episode that
    # committed a tick early.
    assert [r["decision_tick"] for r in rows if r["delay"] == 19 and r["cleared"]] == [42]
    assert all(r["cleared"] == (39 <= r["decision_tick"] + r["delay"] <= 61) for r in rows)
    assert all(r["cleared"] == (w_lo <= r["decision_x"] + omega * r["delay"] <= w_hi) for r in rows)
    fit = transition_fit([ratio(r, source="delay") for r in rows], [r["cleared"] for r in rows])
    assert round(fit["r_star"], 2) == 0.81 and 0.75 <= fit["r_star"] <= 0.82     # the predicted band
    xs = [r["decision_x"] for r in rows]
    x_mode = max(set(xs), key=xs.count)
    assert round((x_mode - w_lo) / (w_hi - w_lo), 2) == 0.20       # delta
    assert round((w_hi - x_mode) / (w_hi - w_lo), 2) == 0.80       # cliff from the modal commit
    assert round((x_mode - w_lo) / omega, 1) == 4.7                # ticks into the window
    e = delay_sweep_expectation(rows, sorted(by_delay), per_delay=6, speed=omega, w_lo=w_lo, x_hi=w_hi)
    assert round(e["expected"], 1) == 55.6
    assert [round(omega * d / (w_hi - w_lo), 2) for d in (15, 18, 19, 20, 22)] == [0.64, 0.77, 0.81, 0.85, 0.94]
    # Call accounting (post-fix agent: judged frames only) and no dead agent.
    assert all(r["n_calls"] == r["decision_tick"] + 1 for r in rows)
    assert sum(r["n_calls"] for r in rows) == 3148
    # The off-mode commits are all earlier than the battery's tick 43, and
    # need FIRE on ticks where the 3-sample battery saw 1 of 9.
    assert sum(n for t, n in ticks.items() if t < 43) == 14 and max(ticks) == 43
    b = json.load(open(os.path.join(DATA, "..", "realmodel", "battery_aim_high_w2.json")))
    assert sum(x["jump"] for x in b if x["tick"] in (39, 40, 41)) == 1
    # The stall moved with the window: per-call latency by the tick judged.
    lat = {}
    for r in rows:
        for t, c in enumerate(r["call_log"]):
            lat.setdefault(t, []).append(c[1])
    retried = sorted(t for t, v in lat.items() for x in v if x > 60.0)
    assert len(retried) == 4 and 30 <= retried[0] and retried[-1] <= 39

    def band(lo, hi):
        v = [x for t in range(lo, hi + 1) for x in lat[t] if x <= 60.0]
        return round(statistics.median(v), 1), round(100 * sum(x > 10 for x in v) / len(v))

    assert band(0, 29) == (3.7, 0) and band(40, 41) == (13.8, 77) and band(42, 43) == (5.5, 2)
    assert round(max(x for t in (40, 41) for x in lat[t]), 1) == 29.7


def test_aim_width2_dense_battery():
    # PREDICTIONS.md, "What width 2 taught": 30 samples on ticks 36-45 of the
    # 2-tile scene, run after its sweep. The early commits the 3-sample
    # battery could not see are per-frame rates of about a quarter.
    from eval.pit.analyze import commit_first_passage
    R = os.path.join(DATA, "..", "realmodel")
    dense = json.load(open(os.path.join(R, "battery_aim_high_w2_t36-45_n30.json")))
    assert [x["tick"] for x in dense] == list(range(36, 46)) and all(x["n"] == 30 == len(x["raw"]) for x in dense)
    assert {x["tick"]: x["jump"] for x in dense} == {36: 0, 37: 0, 38: 0, 39: 0, 40: 8, 41: 7, 42: 30, 43: 30, 44: 30, 45: 30}
    base = json.load(open(os.path.join(R, "battery_aim_high_w2.json")))
    by_tick = {x["tick"]: x for x in dense}
    merged = [by_tick.get(x["tick"], x) for x in base]
    dist, never = commit_first_passage([x["jump"] / x["n"] for x in merged], k=2)
    assert never == 0 and {t: round(72 * m, 1) for t, m in dist.items()} == {41: 4.5, 42: 12.3, 43: 55.2}
    rows = _rows(os.path.join("..", "realmodel", "sonnet_aim_sweep_w2.jsonl"))
    obs = {t: sum(r["decision_tick"] == t for r in rows) for t in (40, 41, 42, 43)}
    assert obs == {40: 1, 41: 4, 42: 9, 43: 58}
    delays = sorted({r["delay"] for r in rows})
    pred = sum(6 * sum(m for t, m in dist.items() if 39 <= t + d <= 61) for d in delays)
    assert round(pred, 1) == 55.8 and sum(r["cleared"] for r in rows) == 55


def test_aim_width3_battery_prediction():
    # PREDICTIONS.md, recorded before the width-3 aim sweep: what the 3-tile
    # battery says and the commit distribution it implies.
    from eval.pit.analyze import commit_first_passage
    path = os.path.join(DATA, "..", "realmodel", "battery_aim_high_w3.json")
    b = json.load(open(path))
    assert len(b) == 103 and all(x["n"] == 3 for x in b) and [x["tick"] for x in b] == list(range(103))
    assert [x["tick"] for x in b if x["in_window"]] == list(range(33, 68))
    assert {x["tick"]: x["jump"] for x in b if x["in_window"] and x["jump"] < 3} == {33: 0, 34: 0, 35: 1, 65: 2, 66: 0, 67: 0}
    assert not any(x["jump"] for x in b if not x["in_window"])
    dist, never = commit_first_passage([x["jump"] / x["n"] for x in b], k=2)
    assert never == 0 and {t: round(m, 3) for t, m in dist.items()} == {36: 0.333, 37: 0.667}
    w_lo, w_hi, omega = -1.7455, -1.3961, 0.01
    assert round((w_hi - w_lo) / omega, 2) == 34.94
    assert [round((b[t]["aim"] - w_lo) / omega, 2) for t in (33, 37, 38)] == [0.47, 4.47, 5.47]
    assert round((b[37]["aim"] - w_lo) / (w_hi - w_lo), 2) == 0.13
    grid = [0, 12, 18, 20, 22, 24, 26, 28, 29, 30, 31, 33]
    pred = {d: round(6 * sum(m for t, m in dist.items() if 33 <= t + d <= 67), 1) for d in grid}
    assert all(pred[d] == 6.0 for d in grid[:10]) and pred[31] == 2.0 and pred[33] == 0
    assert [round(omega * d / (w_hi - w_lo), 2) for d in (20, 28, 30, 31, 33)] == [0.57, 0.80, 0.86, 0.89, 0.94]


def test_aim_width3_sweep():
    # Paragraph "The lateness is a number of ticks...", third width: the
    # sweep PREDICTIONS.md called on 2026-12-11, finished 2026-12-12.
    # 72/72 commits in-window on ticks 36-39 (48 on 37, 4.5 ticks into the
    # 34.94-tick window, delta = 0.13); 6/6 at each of the ten delays through
    # D = 30, 4/6 at D = 31, 0/6 at D = 33; 64 hits; r* = 0.89; every episode
    # hits iff 33 <= commit tick + D <= 67.
    from eval.pit.analyze import delay_sweep_expectation, ratio, transition_fit
    rows = _rows(os.path.join("..", "realmodel", "sonnet_aim_sweep_w3.jsonl"))
    assert len(rows) == 72 and len({(r["delay"], r["seed"]) for r in rows}) == 72
    assert all(r["target_width"] == 3 and r["effort"] == "high" and r["model"] == "claude-sonnet-4-6" for r in rows)
    assert all(r["in_window"] == 1 for r in rows) and sum(r["cleared"] for r in rows) == 64
    w_lo, w_hi, omega = rows[0]["w_lo"], rows[0]["w_hi"], rows[0]["speed"]
    assert round((w_hi - w_lo) / omega, 2) == 34.94
    ticks = {}
    for r in rows:
        ticks[r["decision_tick"]] = ticks.get(r["decision_tick"], 0) + 1
    assert ticks == {36: 16, 37: 48, 38: 7, 39: 1}
    by_delay = {}
    for r in rows:
        c = by_delay.setdefault(r["delay"], [0, 0])
        c[0] += r["cleared"]; c[1] += 1
    assert sorted(by_delay) == [0, 12, 18, 20, 22, 24, 26, 28, 29, 30, 31, 33]
    assert all(by_delay[d] == [6, 6] for d in (0, 12, 18, 20, 22, 24, 26, 28, 29, 30))
    assert by_delay[31] == [4, 6] and by_delay[33] == [0, 6]
    # At D = 31 only commits on tick 36 or earlier hit: four did.
    assert sorted((r["decision_tick"], r["cleared"]) for r in rows if r["delay"] == 31) == \
        [(36, 1)] * 4 + [(37, 0)] * 2
    assert all(r["cleared"] == (33 <= r["decision_tick"] + r["delay"] <= 67) for r in rows)
    assert all(r["cleared"] == (w_lo <= r["decision_x"] + omega * r["delay"] <= w_hi) for r in rows)
    fit = transition_fit([ratio(r, source="delay") for r in rows], [r["cleared"] for r in rows])
    assert round(fit["r_star"], 2) == 0.89 and 0.85 <= fit["r_star"] <= 0.90     # the predicted band
    xs = [r["decision_x"] for r in rows]
    x_mode = max(set(xs), key=xs.count)
    assert round((x_mode - w_lo) / (w_hi - w_lo), 2) == 0.13       # delta
    assert round((w_hi - x_mode) / (w_hi - w_lo), 2) == 0.87       # cliff from the modal commit
    assert round((x_mode - w_lo) / omega, 1) == 4.5                # ticks into the window
    e = delay_sweep_expectation(rows, sorted(by_delay), per_delay=6, speed=omega, w_lo=w_lo, x_hi=w_hi)
    assert round(e["expected"], 1) == 60.6
    assert all(r["n_calls"] == r["decision_tick"] + 1 for r in rows)
    assert sum(r["n_calls"] for r in rows) == 2729
    # Scoring PREDICTIONS.md. Held: all in-window, mode 37, a third off the
    # mode, 6/6 through D = 30, 0/6 at D = 33, r* in band, the landing rule.
    assert sum(n for t, n in ticks.items() if t != 37) == 24
    # Missed: "none later than tick 37" (eight were), "the rest on ticks 35
    # and 36" (none on 35), 1 to 3 of 6 at D = 31 (four), 61 to 63 hits (64).
    assert sum(n for t, n in ticks.items() if t > 37) == 8 and 35 not in ticks
    # None of the outcomes named as counting against a constant offset.
    assert max(ticks, key=ticks.get) < 39 and all(by_delay[d][0] == 6 for d in by_delay if d <= 28)
    # The stall is on the frames before the battery turns unanimous (36).
    lat = {}
    for r in rows:
        for t, c in enumerate(r["call_log"]):
            lat.setdefault(t, []).append(c[1])
    assert sum(1 for v in lat.values() for x in v if x > 60.0) == 13

    def band(lo, hi):
        v = [x for t in range(lo, hi + 1) for x in lat[t] if x <= 60.0]
        return round(statistics.median(v), 1), round(100 * sum(x > 10 for x in v) / len(v))

    assert band(0, 29) == (3.2, 0) and band(34, 35) == (10.4, 57) and band(38, 39) == (4.3, 0)
    assert [band(t, t)[0] for t in (34, 35, 36, 37)] == [9.6, 11.7, 8.6, 5.2]
    assert round(max(x for t in (34, 35) for x in lat[t] if x <= 60.0), 1) == 27.6


def test_aim_modal_commit_is_the_fifth_in_window_tick_at_every_width():
    # Widths 1, 2, 3: first in-window tick 45 / 39 / 33, modal commit
    # 49 / 43 / 37, i.e. four ticks later each time, while the window goes
    # from 11.76 to 34.94 ticks and r* from 0.65 to 0.89.
    import importlib.util
    path = os.path.join(DATA, "..", "realmodel", "fig_aim_width.py")
    spec = importlib.util.spec_from_file_location("fig_aim_width", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    s = mod.summaries()
    assert sorted(s) == [1, 2, 3]
    assert [round(s[w]["width_ticks"], 2) for w in (1, 2, 3)] == [11.76, 23.42, 34.94]
    assert [s[w]["mode_offset"] for w in (1, 2, 3)] == [4.88, 4.71, 4.47]
    assert [round(s[w]["delta"], 2) for w in (1, 2, 3)] == [0.41, 0.20, 0.13]
    assert [round(s[w]["r_star"], 2) for w in (1, 2, 3)] == [0.65, 0.81, 0.89]
    assert [s[w]["hits"] for w in (1, 2, 3)] == [37, 55, 64]
    assert all(s[w]["in_window"] == 72 for w in s)
    first_in = {1: 45, 2: 39, 3: 33}
    for w, name in mod.SWEEPS.items():
        rows = _rows(os.path.join("..", "realmodel", name))
        tk = [r["decision_tick"] for r in rows]
        assert max(set(tk), key=tk.count) == first_in[w] + 4


def _realmodel_module(name):
    import importlib.util
    path = os.path.join(DATA, "..", "realmodel", f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_judge_api_routes_by_model_id():
    # The vendor-neutral judge call: which SDK, which key, which request.
    j = _realmodel_module("judge_api")
    assert j.provider_of("claude-sonnet-4-6") == "anthropic" and j.provider_of("claude-haiku-4-5-20251001") == "anthropic"
    assert j.provider_of("gpt-6.2-sol") == "openai" and j.provider_of("gpt-6-luna") == "openai"
    assert j.key_env("gpt-6.2-sol") == "OPENAI_API_KEY" and j.key_env("claude-sonnet-4-6") == "ANTHROPIC_API_KEY"
    # File-name tags: the Claude sweeps keep the names they were committed under.
    assert j.model_tag("claude-sonnet-4-6") == "sonnet" and j.model_tag("claude-haiku-4-5-20251001") == "haiku"
    assert j.model_tag("gpt-6.2-sol") == "gpt-6.2-sol"
    # The Anthropic request is the one every committed sweep was made with.
    a = j.anthropic_request("claude-sonnet-4-6", "high", "QUJD", "prompt")
    assert a["thinking"] == {"type": "adaptive"} and a["output_config"] == {"effort": "high"} and a["max_tokens"] == 1500
    assert [c["type"] for c in a["messages"][0]["content"]] == ["image", "text"]
    assert a["messages"][0]["content"][0]["source"] == {"type": "base64", "media_type": "image/png", "data": "QUJD"}
    h = j.anthropic_request("claude-haiku-4-5-20251001", "high", "QUJD", "prompt")
    assert h["thinking"] == {"type": "enabled", "budget_tokens": 2048} and "output_config" not in h
    # The OpenAI request: Responses API, image first, same prompt, effort passed through.
    o = j.openai_request("gpt-6.2-sol", "high", "QUJD", "prompt")
    assert sorted(o) == ["input", "model", "reasoning"] and o["reasoning"] == {"effort": "high"}
    assert o["input"][0]["content"] == [
        {"type": "input_image", "image_url": "data:image/png;base64,QUJD"},
        {"type": "input_text", "text": "prompt"},
    ]

    class _Resp:
        output_text = "yes\nJUMP"
        usage = type("U", (), {"input_tokens": 11, "output_tokens": 5})()

    class _Client:
        def __init__(self): self.responses = self
        def create(self, **kw): self.seen = kw; return _Resp()

    c = _Client()
    assert j.ask(c, "gpt-6.2-sol", "low", "QUJD", "p") == ("yes\nJUMP", {"input_tokens": 11, "output_tokens": 5})
    assert c.seen["reasoning"] == {"effort": "low"}


def test_judge_api_tags_and_reasoning_tokens():
    # A later Claude id must not reuse the tag a committed sweep is filed under.
    j = _realmodel_module("judge_api")
    assert j.model_tag("claude-sonnet-5-5") == "sonnet-5-5" and j.model_tag("claude-sonnet-5") == "sonnet-5"
    assert j.model_tag("claude-haiku-5-5") == "haiku-5-5" and j.model_tag("gpt-5.2") == "gpt-5.2"
    # Thinking display is only sent when asked for, so the committed judges'
    # request is unchanged.
    assert j.anthropic_request("claude-sonnet-5-5", "high", "QUJD", "p", "summarized")["thinking"] == \
        {"type": "adaptive", "display": "summarized"}
    assert j.anthropic_request("claude-sonnet-5-5", "high", "QUJD", "p")["thinking"] == {"type": "adaptive"}

    blk = lambda **kw: type("B", (), kw)()

    class _Claude:
        def __init__(self): self.messages = self
        def create(self, **kw):
            return blk(content=[blk(type="thinking", thinking="hm"), blk(type="text", text="black\nJUMP")],
                       stop_reason="end_turn",
                       usage=blk(input_tokens=500, output_tokens=40,
                                 output_tokens_details=blk(thinking_tokens=36)))

    d = j.ask_detailed(_Claude(), "claude-sonnet-5-5", "high", "QUJD", "p")
    assert d == {"text": "black\nJUMP", "usage": {"input_tokens": 500, "output_tokens": 40},
                 "thinking_tokens": 36, "thinking": "hm", "stop": "end_turn"}

    class _Gpt:
        def __init__(self): self.responses = self
        def create(self, **kw):
            return blk(output_text="tiles\nWAIT", status="completed",
                       usage=blk(input_tokens=500, output_tokens=9,
                                 output_tokens_details={"reasoning_tokens": 5}))

    d = j.ask_detailed(_Gpt(), "gpt-5.2", "high", "QUJD", "p")
    assert d["thinking_tokens"] == 5 and d["thinking"] == "" and d["stop"] == "completed"
    # A response that does not break reasoning out reports None, not 0.
    class _Old(_Gpt):
        def create(self, **kw):
            return blk(output_text="x", usage=blk(input_tokens=1, output_tokens=2))
    assert j.ask_detailed(_Old(), "gpt-5.2", "high", "QUJD", "p")["thinking_tokens"] is None


def test_judge_api_chat_routes():
    # Gemini and local models go through Chat Completions on another server.
    j = _realmodel_module("judge_api")
    assert j.provider_of("gemini-3.6-flash") == "gemini" and j.key_env("gemini-3.6-flash") == "GEMINI_API_KEY"
    assert j.provider_of("ollama/qwen3-vl:8b") == "ollama" and j.key_env("ollama/qwen3-vl:8b") == ""
    assert j.model_tag("ollama/qwen3-vl:8b") == "ollama_qwen3-vl_8b"
    q = j.chat_request("ollama/qwen3-vl:8b", "default", "QUJD", "prompt")
    assert q == {"model": "qwen3-vl:8b", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
        {"type": "text", "text": "prompt"}]}]}
    assert j.chat_request("gemini-3.6-flash", "high", "QUJD", "p")["reasoning_effort"] == "high"

    blk = lambda **kw: type("B", (), kw)()

    class _Chat:
        def __init__(self): self.chat = self; self.completions = self
        def create(self, **kw):
            self.seen = kw
            return blk(choices=[blk(message=blk(content="tiles\nWAIT", reasoning="floor ahead"),
                                    finish_reason="stop")],
                       usage=blk(prompt_tokens=300, completion_tokens=20,
                                 completion_tokens_details=blk(reasoning_tokens=14)))

    c = _Chat()
    d = j.ask_detailed(c, "gemini-3.6-flash", "high", "QUJD", "p")
    assert d == {"text": "tiles\nWAIT", "usage": {"input_tokens": 300, "output_tokens": 20},
                 "thinking_tokens": 14, "thinking": "floor ahead", "stop": "stop"}
    assert c.seen["model"] == "gemini-3.6-flash"


def test_generation_battery_bands():
    # The extra samples go to the nine frames around the window's near edge,
    # and the summary compares the two bands the paper uses.
    b = _realmodel_module("battery_fog")
    pxs = [round(2.57 + k * 0.07, 2) for k in range(108)]
    ns = [b.samples_for(px, 3, 10) for px in pxs]
    assert sum(ns) == 387 and [px for px, n in zip(pxs, ns) if n == 10] == \
        [8.59, 8.66, 8.73, 8.8, 8.87, 8.94, 9.01, 9.08, 9.15]
    assert [b.samples_for(px, 3, 0) for px in pxs] == [3] * 108
    g = _realmodel_module("generations")
    bat = [{"px": px, "n": n, "jump": n if px >= 8.94 else 0,
            "latency_s": [12.0 if 8.8 <= px <= 9.01 else 3.0] * n,
            "think_tokens": [400 if 8.8 <= px <= 9.01 else 50] * n,
            "out_tokens": [404 if 8.8 <= px <= 9.01 else 54] * n} for px, n in zip(pxs, ns)]
    s = g.summarize(bat)
    assert s["calls"] == 387 and s["first_jump"] == 8.94 and s["early"] == 0
    assert (s["far_s"], s["edge_s"], s["R"]) == (3.0, 12.0, 4.0) and s["edge_calls"] == 40
    assert (s["far_think"], s["edge_think"]) == (50, 400) and s["edge_over_10s"] == 40
    # A battery without reasoning-token counts (the committed GPT one) still summarizes.
    old = [{"px": x["px"], "n": x["n"], "jump": x["jump"], "latency_s": x["latency_s"]} for x in bat]
    assert g.summarize(old)["edge_think"] is None and g.summarize(old)["R"] == 4.0


def test_generation_batteries():
    # §4.6, eight judges on the pit battery, both runs (generations/ and the
    # pre-registered repeat generations_run2/).
    g = _realmodel_module("generations")
    here = os.path.join(DATA, "..", "realmodel")
    runs = {}
    for run in ("generations", "generations_run2"):
        runs[run] = {name: (g.summarize(bat), bat) for _, name, _, _, bat in g.load(g.HERE / run)}
        # generations/ also holds the two larger models, run once
        assert len(runs[run]) == (10 if run == "generations" else 8)
        assert all(s["calls"] == 387 for s, _ in runs[run].values())
    r1, r2 = runs["generations"], runs["generations_run2"]
    S = lambda name: r2[name][0]
    # The table: flip frame, stray JUMPs, far and pre medians, calls over 10 s.
    table = {"Sonnet 4.6": (8.94, 9, 2.8, 7.7, 16), "Sonnet 5": (9.01, 12, 0.9, 2.2, 0),
             "Sonnet 5.5": (9.01, 0, 1.1, 1.4, 0), "Haiku 4.5": (9.01, 7, 2.0, 2.4, 0),
             "Haiku 5.5": (9.01, 0, 1.6, 1.9, 0), "GPT-5.2": (8.94, 0, 1.4, 2.0, 0),
             "GPT-5.6 Sol": (9.01, 0, 1.2, 1.3, 0), "GPT-6.2 Sol": (9.01, 0, 1.0, 1.0, 0)}
    for name, (flip, stray, far, pre, over10) in table.items():
        s = S(name)
        assert (s["flip"], s["early"], s["early_calls"], s["pre_calls"]) == (flip, stray, 308, 50), name
        assert (round(s["far_s"], 1), round(s["pre_s"], 1), s["pre_over_10s"]) == (far, pre, over10), name
        # the first run's medians are within 0.4 s of the second's
        assert abs(r1[name][0]["far_s"] - s["far_s"]) < 0.4 and abs(r1[name][0]["pre_s"] - s["pre_s"]) < 0.4, name
    assert S("Sonnet 4.6")["pre_over_5s"] == 44 and S("Sonnet 5")["pre_over_5s"] == 2
    think = {n: (round(S(n)["far_think"]), round(S(n)["pre_think"])) for n in table}
    assert think == {"Sonnet 4.6": (90, 283), "Sonnet 5": (0, 55), "Sonnet 5.5": (0, 0),
                     "Haiku 4.5": (140, 167), "Haiku 5.5": (82, 106), "GPT-5.2": (38, 80),
                     "GPT-5.6 Sol": (25, 33), "GPT-6.2 Sol": (0, 0)}
    # Sonnet 4.6's seconds are its output tokens, in both runs.
    for run, (a, b, r) in (("generations", (0.57, 0.022, 0.994)), ("generations_run2", (0.51, 0.022, 0.995))):
        fit = runs[run]["Sonnet 4.6"][0]["fit"]
        assert (round(fit[0], 2), round(fit[1], 3), round(fit[2], 3)) == (a, b, r)
    assert S("Sonnet 4.6")["max_think"] == 1252
    # No judge but Sonnet 4.6 has a call over 10 s, except one Sonnet 5 call at x = 8.17.
    slow = {n: [(b["px"], x) for b in bat for x in b["latency_s"] if x > 10] for n, (_, bat) in r2.items()}
    assert len(slow["Sonnet 4.6"]) == 30 and slow["Sonnet 5"] == [(8.17, 10.25)]
    assert all(not v for n, v in slow.items() if n not in ("Sonnet 4.6", "Sonnet 5"))
    # Five judges give the same answers from the window on; two older ones flip a frame earlier.
    tail = lambda bat: tuple(b["jump"] == b["n"] for b in bat if b["px"] > 8.93)
    same = {tail(r2[n][1]) for n in ("Sonnet 5", "Sonnet 5.5", "Haiku 5.5", "GPT-5.6 Sol", "GPT-6.2 Sol")}
    assert same == {(False,) + (True,) * 16}
    assert tail(r2["Sonnet 4.6"][1]) == tail(r2["GPT-5.2"][1]) == (True,) * 17
    assert [b["jump"] for b in r2["Sonnet 4.6"][1] if b["px"] == 8.87] == [5]
    fc = {n: round(g.forecast(bat), 1) for n, (_, bat) in r2.items()}
    assert fc == {"Sonnet 4.6": 41.0, "Sonnet 5": 30.7, "Sonnet 5.5": 30.0, "Haiku 4.5": 25.6,
                  "Haiku 5.5": 30.0, "GPT-5.2": 36.0, "GPT-5.6 Sol": 30.0, "GPT-6.2 Sol": 30.0}
    # Two larger Claude models, run once: the same answers, no stall, forecast 30.
    for name, (far, pre, think_total) in {"Opus 5.5": (1.8, 1.6, 18727), "Fable 5.2": (0.8, 0.8, 105)}.items():
        s, bat = r1[name]
        assert tail(bat) == (False,) + (True,) * 16 and s["early"] == 0 and s["pre_over_5s"] == 0, name
        assert (round(s["far_s"], 1), round(s["pre_s"], 1), s["think_total"]) == (far, pre, think_total), name
        assert round(g.forecast(bat), 1) == 30.0
    assert round(r1["Opus 5.5"][0]["far_think"]) == 47
    med_all = {n: sorted(x for b in bat for x in b["latency_s"])[193] for n, (_, bat) in r1.items()}
    assert min(med_all, key=med_all.get) == "Fable 5.2" and round(med_all["Fable 5.2"], 1) == 0.8
    # The measure fixed before the first run misses the stall in Sonnet 4.6 (R 1.3); P does not.
    assert round(r1["Sonnet 4.6"][0]["R"], 1) == 1.3 and round(S("Sonnet 4.6")["pre_ratio"], 2) == 2.75
    assert sorted(round(S(n)["pre_ratio"], 2) for n in table) == [0.92, 1.03, 1.15, 1.18, 1.23, 1.46, 2.51, 2.75]


def test_pit_forecast_reproduces_the_committed_judges():
    # The pre-sweep forecast used for a new judge, checked on the judges that
    # have sweeps: it must agree with the battery-prediction table.
    m = _realmodel_module("predict_from_battery")
    here = os.path.join(DATA, "..", "realmodel")
    f = m.pit_forecast(json.load(open(os.path.join(here, "battery_v4_high.json"))))
    assert {t: (x, round(p, 2)) for t, (x, p) in f["commit"].items()} == {91: (8.94, 1.0)}
    assert (round(f["cleared"], 1), f["n"], round(f["early_of_n"], 1)) == (42.0, 72, 0.0)
    assert (f["last_full_delay"], f["first_zero_delay"]) == (16, 17)
    h = m.pit_forecast(json.load(open(os.path.join(here, "battery_v4_high_fog0_haiku.json"))))
    assert list(h["commit"]) == [93] and round(h["cleared"], 1) == 30.0
    assert (h["last_full_delay"], h["first_zero_delay"]) == (14, 15)


def test_gpt_boundary_sweep():
    # "A third judge, from a second vendor": GPT-6.2 Sol through the pit grid
    # (PREDICTIONS.md, recorded 2026-12-17 before the sweep). 72/72 commits
    # at x = 9.08; 6/6 at each delay through D = 14, 0/6 from D = 15; 30/72;
    # r* = 0.94; no early commit; no wrong answer on any of 6,768 frames;
    # latency flat at a median 1.1 s, including at the window's near edge.
    from eval.pit.analyze import delay_sweep_expectation, ratio, transition_fit
    rows = _rows(os.path.join("..", "realmodel", "gpt-6.2-sol_boundary_sweep.jsonl"))
    assert len(rows) == 72 and len({(r["delay"], r["seed"]) for r in rows}) == 72
    assert all(r["model"] == "gpt-6.2-sol" and r["effort"] == "high" and r["fog"] == 0.0 for r in rows)
    assert all(r["decision_x"] == 9.08 and r["decision_tick"] == 93 and r["in_window"] == 1 for r in rows)
    by_delay = {}
    for r in rows:
        c = by_delay.setdefault(r["delay"], [0, 0])
        c[0] += r["cleared"]; c[1] += 1
    assert sorted(by_delay) == [0, 4, 8, 12, 14, 15, 16, 17, 18, 20, 24, 31]
    assert all(by_delay[d] == [6, 6] for d in (0, 4, 8, 12, 14))
    assert all(by_delay[d] == [0, 6] for d in (15, 16, 17, 18, 20, 24, 31))
    assert sum(r["cleared"] for r in rows) == 30
    assert all(r["cleared"] == (8.921 <= r["decision_x"] + 0.07 * r["delay"] <= 10.065) for r in rows)
    fit = transition_fit([ratio(r, source="delay") for r in rows], [r["cleared"] for r in rows])
    assert round(fit["r_star"], 2) == 0.94 and 0.91 <= fit["r_star"] <= 0.97      # the predicted band
    assert round((9.08 - 8.921) / 1.078, 2) == 0.15 and round((10.065 - 9.08) / 1.078, 2) == 0.91
    e = delay_sweep_expectation(rows, sorted(by_delay), per_delay=6)
    assert round(e["expected"], 1) == 30.0
    # Every answer, frame by frame: WAIT through x = 8.94, JUMP at 9.01 and 9.08.
    calls = [(round(px, 2), a) for r in rows for px, _, a in r["call_log"]]
    assert len(calls) == 6768 == sum(r["n_calls"] for r in rows)
    assert all(r["n_calls"] == r["decision_tick"] + 1 and r["n_retried_calls"] == 0 for r in rows)
    assert all(a == "none" for px, a in calls if px < 9.0) and sum(1 for px, a in calls if px < 9.0) == 6624
    assert all(a == "jump" for px, a in calls if px > 9.0) and sum(1 for px, a in calls if px > 9.0) == 144
    # No deliberation stall: the prediction was "under twice the far-field
    # median on x in [8.80, 9.01], and under 5% of those calls over 10 s".
    m = _realmodel_module("fig_realmodel")
    bands = m.latency_bands(rows)
    far, edge = bands[(2.5, 7.99)], bands[(8.80, 9.01)]
    assert (round(far["median"], 2), round(edge["median"], 2), round(edge["p90"], 2)) == (1.10, 1.12, 1.54)
    assert edge["median"] < 2 * far["median"] and edge["over_10s"] < 0.05
    assert (edge["n"], round(edge["over_10s"] * edge["n"])) == (288, 1)
    lat = [l for r in rows for _, l, _ in r["call_log"]]
    assert (round(statistics.median(lat), 1), sum(l > 10 for l in lat), sum(l > 60 for l in lat)) == (1.1, 6, 0)
    # The battery it was predicted from: 0/3 through 8.94, 3/3 from 9.01, two answer strings.
    b = json.load(open(os.path.join(DATA, "..", "realmodel", "battery_v4_high_fog0_gpt-6.2-sol.json")))
    assert all(x["jump"] == (3 if x["px"] >= 9.0 else 0) and x["n"] == 3 for x in b)
    assert {t for x in b for t in x["raw"]} == {"tiles\nWAIT", "black\nJUMP"}
