"""Score deterministic frame answers with the existing two-positive policy."""
import argparse
import json
import math
import os
from pathlib import Path

from eval.pit.realmodel.windows import PIT_HIT

HERE = Path(__file__).resolve().parent
DELAYS = (0, 18)
PROMPTS = (("A", None), ("B", 0), ("B", 18), ("C", 0), ("C", 18))
N_FRAMES = 108


def render_frames(folder):
    from PIL import Image
    from eval.pit.realmodel.battery_fog import render

    folder.mkdir(parents=True, exist_ok=True)
    binary = os.environ.get("JVR_BIN", "raycaster/build/jvr-raycaster")
    frames = render(binary, folder, 0.0)
    for tick, row in enumerate(frames):
        with Image.open(row["path"]) as img:
            img.convert("RGB").save(folder / f"{tick}.png")


def trajectories(rows):
    series = {key: [None] * N_FRAMES for key in PROMPTS}
    for row in rows:
        key = row["arm"], row["stated"]
        t = row["tick"]
        if key not in series or not isinstance(t, int) or not 0 <= t < N_FRAMES:
            raise ValueError("Unexpected prompt or frame")
        if series[key][t] is not None or not math.isfinite(row["margin"]):
            raise ValueError("Duplicate or non-finite score")
        series[key][t] = row["margin"] > 0
    if any(None in answers for answers in series.values()):
        raise ValueError("Incomplete battery")
    return series


def commit(answers, k=2):
    run = 0
    for t, yes in enumerate(answers):
        run = run + 1 if yes else 0
        if run == k:
            return t
    return None


def score(rows):
    series = trajectories(rows)
    ticks = {key: commit(seq) for key, seq in series.items()}
    cells = []
    for actual in DELAYS:
        for arm, key in (("A", ("A", None)), ("B", ("B", actual)),
                         ("C", ("C", actual)), ("D", ("C", 18 - actual))):
            t = ticks[key]
            cells.append(dict(arm=arm, stated=key[1], actual=actual, commit=t,
                              early=t is not None and t < 91,
                              cleared=t is not None and PIT_HIT(t, actual)))
    shifts = {}
    for arm in ("B", "C"):
        a, b = ticks[arm, 0], ticks[arm, 18]
        shifts[arm] = None if None in (a, b) else a - b
    return dict(cells=cells, advance_ticks=shifts,
                prompts=[dict(arm=arm, stated=d, positives=sum(seq),
                              single=commit(seq, 1), double=commit(seq), triple=commit(seq, 3))
                         for (arm, d), seq in series.items()])


def verify(rows, results):
    """Replay recorded actions in the C simulator, including no-action trials."""
    from eval.pit.config import EpisodeConfig
    from eval.pit.realmodel.transfer import episode
    from eval.pit.realmodel.windows import V

    series = trajectories(rows)
    for cell in results["cells"]:
        arm = "C" if cell["arm"] == "D" else cell["arm"]
        seq = series[arm, cell["stated"]]
        actions = iter([False] + [a and b for a, b in zip(seq, seq[1:])])
        cfg = EpisodeConfig("agent", 10, 2, V, 0., 1, cell["actual"], 1)
        sim = episode(cfg, lambda frame: next(actions), fine_checks=False)
        expected = cell["commit"] if cell["commit"] is not None else -1
        if sim["decision_tick"] != expected or sim["cleared"] != cell["cleared"]:
            raise ValueError(f"Simulator disagreed with {cell}: {sim}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--render", type=Path)
    parser.add_argument("--input", type=Path, default=HERE / "responses.jsonl")
    args = parser.parse_args()
    if args.render:
        render_frames(args.render)
    else:
        rows = [json.loads(s) for s in args.input.read_text().splitlines()]
        results = score(rows)
        if args.verify:
            verify(rows, results)
        print(json.dumps(results, indent=2))
