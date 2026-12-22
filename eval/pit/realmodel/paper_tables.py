"""Build every numerical table in the paper from the committed records."""
import calendar
import json
from statistics import mean, median

from eval.pit.analyze import _JUDGE_SHORT, perception_v2_table
from eval.pit.realmodel import audit, generations, sweep_agent
from eval.pit.realmodel.fig_clock import clock_summary
from eval.pit.realmodel.predict_from_battery import CASES, HERE
from eval.pit.realmodel.windows import W, V, LAST_EXECUTABLE_X, W_LO

PAPER = HERE.parents[2] / "paper"
DATA = HERE.parent / "data"
# Git evidence for the seven forecasts. Dates are collection dates only
# where documented. See the realmodel README for outages and retries.
PROVENANCE = {
    # short label, forecast commit, data commit, collection date(s)
    "sonnet_boundary_sweep.jsonl": ("Sonnet clear", None, "085a63c", None),
    "sonnet_boundary_sweep_fog1.jsonl": ("Sonnet fog", None, "c0a6df7", None),
    "haiku_boundary_sweep.jsonl": ("Haiku", None, "705c0d4", None),
    "gpt-6.2-sol_boundary_sweep.jsonl": ("GPT-6.2 Sol", "dfa5532", "9c3da12", ["2026-12-17"]),
    "sonnet_aim_sweep.jsonl": ("Aim 1", None, "128342f", ["2026-10", "2026-11-21"]),
    "sonnet_aim_sweep_w2.jsonl": ("Aim 2", "294e9de", "a31e704", ["2026-12-09"]),
    "sonnet_aim_sweep_w3.jsonl": ("Aim 3", "93cea29", "6f5b13a", ["2026-12-12"]),
}


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def manifest():
    sweeps = {}
    for name, battery, sweep, *_ in CASES:
        label, prediction, data, dates = PROVENANCE[sweep]
        rows = read(HERE / sweep)
        first = rows[0]
        config = {k: first[k] for k in ("model", "speed", "fog", "pit_width", "w_lo", "w_hi")}
        if any(r[k] != v for k, v in config.items() for r in rows):
            raise ValueError(f"Mixed configuration in {sweep}")
        task = "aim" if first["policy"] == "aim-agent" else "pit"
        sweeps[sweep] = dict(name=name, task=task, battery=battery, **config,
                             effort=first.get("effort", "2k budget" if label == "Haiku" else "high"),
                             delays=sorted({r["delay"] for r in rows}),
                             collection_dates=dates, prediction_commit=prediction, data_commit=data)
    return dict(scope="Seven injected-delay comparisons. Dates unknown where null. "
                      "Aim width uses pit_width. Dates on split runs are partial or completion dates.",
                samples_per_frame=3, consecutive=2, replicate_ids=list(range(1, 7)),
                prompts={task: prompt for task, (prompt, _) in sweep_agent.TASKS.items()},
                sweeps=sweeps)


def clock_rows():
    high, low = [clock_summary(read(HERE / f"sonnet_clock_sweep{suffix}.jsonl"))
                 for suffix in ("", "_low")]
    for tau, h in high.items():
        line = ["1/60" if tau < .02 else f"{tau:.1f}", f"{tau * (LAST_EXECUTABLE_X-W_LO)/V:.1f}"]
        for cell in (h, low[tau]):
            line.extend([f"{cell['calls_per_episode']:.0f}", f"{cell['n_ticks_median']:g}",
                         f"{cell['r_median']:.2f}", f"{cell['cleared']}/{cell['n']}"])
        yield line


def generation_rows(results):
    actual = {read(HERE / sweep)[0]["model"]: results[name]["observed"]
              for name, _, sweep, *_ in CASES if "boundary" in sweep and "fog" not in sweep}
    for model, name, _, date, bat in generations.load(generations.DIR):
        s = generations.summarize(bat)
        released = calendar.month_abbr[int(date[5:])] + " " + date[:4]
        score = f"{generations.forecast(bat):.1f}"
        if model in actual:
            score += f" ({actual[model]})"
        yield [name, released, s["flip"], s["early"], f"{s['far_s']:.1f}, {s['pre_s']:.1f}",
               f"{s['pre_over_10s']}/{s['pre_calls']}", f"{s['far_think']:.0f}, {s['pre_think']:.0f}", score]


def perception_rows():
    cells = perception_v2_table(read(DATA / "perception_judgments_v2.jsonl"))
    for judge, label in _JUDGE_SHORT.items():
        rates = {(p, f): v["acc"] for (j, p, _, f), v in cells.items() if j == judge}
        yield [label.replace("\n", " ")] + [fr"{rates[p,f]*100:.0f}\%" for p in ("blind-v1", "cue-v1")
                                            for f in (0, 1)]


def latency_rows():
    rows = read(DATA / "vlm_latency.jsonl")
    for key, label in [("claude-haiku", "Haiku 4.5"), ("claude-sonnet", "Sonnet 4.6"),
                       ("claude-opus", "Opus 4.8"), ("qwen", "Qwen2.5-VL 7B"),
                       ("llama", "llama3.2-vision 11B")]:
        value = median(r["latency_s"] for r in rows if r["model"].startswith(key))
        yield [label + (" (hosted API)" if key.startswith("claude") else " (local)"),
               fr"{value:.2f}\,s", fr"$\approx {value*60*V/W:.0f}$"]


def tables(results):
    battery, comparisons = [], []
    for name, _, sweep, *_ in CASES:
        a = results[name]
        label, pred, *_ = PROVENANCE[sweep]
        if pred:
            label += r"$^\dagger$"
        score = a["scores"]["full"]
        battery.append([label, *a["mode"], f"{a['early'][0]:.0f}", a["early"][1],
                        f"{score['expected']:.1f}", a["observed"]])
        lo, hi = a["omit_replicate_range"]
        comparisons.append([label, *(f"{100*x['mae']:.1f}" for x in a["scores"].values()),
                            "%d--%d" % tuple(a["conditional95"]), f"{lo:.2f}--{hi:.2f}"])
    metrics = [("Delay MAE (pp)", "mae", 100), ("Brier score", "brier", 1)]
    for label, metric, scale in metrics:
        comparisons.append([label] + [f"{scale*mean(a['scores'][k][metric] for a in results.values()):.3f}"
                                      for k in ("edge", "mode", "mean", "full", "shared")] + ["", ""])
    return dict(battery=battery, comparisons=comparisons, clock=clock_rows(),
                generations=generation_rows(results), perception=perception_rows(), latency=latency_rows())


def render():
    results = audit.run()
    files = {HERE / "manifest.json": json.dumps(manifest(), indent=2) + "\n"}
    for key, rows in tables(results).items():
        files[PAPER / "tables" / (key + ".tex")] = "".join(
            " & ".join(map(str, row)) + r" \\" + "\n" for row in rows) + "\\bottomrule\n"
    return files


if __name__ == "__main__":
    for file, contents in render().items():
        file.parent.mkdir(exist_ok=True)
        file.write_text(contents)
