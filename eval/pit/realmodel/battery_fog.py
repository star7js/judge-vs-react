"""Frame battery for the S5 judge at a chosen fog level.

Renders every tick-grid approach frame (x = 2.57 .. 10.06, step 0.07; the
108 frames the final judge was validated on at fog 0) at the given fog, asks
the S5 judge (sweep_agent.VISION_PROMPT, high effort) `--samples` times per
frame, and writes battery_v4_high_fog{F}.json in the same schema as
battery_v4_high.json: [{"px", "jump", "n"}, ...]. Prints the JUMP map, the
early/missed frames, and token usage so cost is auditable.

This is the gate before a fog sweep: if the judge never answers JUMP inside
the window under fog, the sweep would measure a perception failure at every
delay and a shorter grid suffices.

Usage (repo root, ANTHROPIC_API_KEY set):
    python3 eval/pit/realmodel/battery_fog.py --fog 1.0 --samples 3

Each frame's record also keeps, per call, the answer, the seconds it took, the
output tokens, how many of those were reasoning (where the vendor reports it)
and any thinking text returned. `--edge-samples N` asks N times instead of
`--samples` on the frames around the window's near edge (px 8.59 to 9.15),
where a latency comparison between judges needs more than three calls.
"""
import argparse
import base64
import io
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

HERE = Path(__file__).parent
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(HERE))
import judge_api  # noqa: E402
from sweep_agent import VISION_PROMPT  # noqa: E402  (the S5 judge's prompt)

sys.path.insert(0, str(REPO))
from eval.pit.realmodel.windows import W_LO, W_HI, V, PIT_X
PIT_NEAR = 10.0
X0, STEP, N_FRAMES = PIT_X(0), V, 108
MODEL = "claude-sonnet-4-6"
EDGE_LO, EDGE_HI = 8.59, 9.15   # frames that get --edge-samples (9 of the 108)


def samples_for(px: float, samples: int, edge_samples: int) -> int:
    """How many times a frame is asked: `edge_samples` around the window's
    near edge when that is larger, `samples` everywhere else."""
    return max(samples, edge_samples) if EDGE_LO - 1e-9 <= px <= EDGE_HI + 1e-9 else samples


def render(binary: str, workdir: Path, fog: float) -> list[dict]:
    pxs = [round(X0 + k * STEP, 2) for k in range(N_FRAMES)]
    offs = ",".join(f"{px - PIT_NEAR:.3f}" for px in pxs)
    proc = subprocess.run(
        [binary, "--shoot", str(workdir / f"f_fog{fog:.0f}"), "--pit-width", "2",
         "--fog", repr(fog), "--offsets", offs],
        env={**os.environ, "SDL_VIDEODRIVER": "dummy"}, capture_output=True, text=True, check=True,
    )
    rows = [json.loads(l) for l in proc.stdout.splitlines() if l.strip().startswith("{")]
    assert len(rows) == N_FRAMES, len(rows)
    for r, px in zip(rows, pxs):
        r["px"] = px
    return rows


def b64_of(path: str) -> str:
    img = Image.open(path).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode()


def ask(client, model: str, b64: str, effort: str = "high",
        thinking_display: str | None = None) -> tuple[bool, dict, str, float, dict]:
    """(said JUMP, token usage, raw answer, seconds for the successful call,
    the full judge_api.ask_detailed record)."""
    for attempt in range(8):
        try:
            t0 = time.time()
            d = judge_api.ask_detailed(client, model, effort, b64, VISION_PROMPT, thinking_display)
            dt = time.time() - t0
            text, usage = d["text"], d["usage"]
            break
        except Exception as exc:
            if attempt == 7:
                raise
            if attempt == 0:
                print(f"  API error, retrying: {exc}", flush=True)
            time.sleep(min(2.0 * 2 ** attempt, 60))
    return "JUMP" in text.strip().upper(), usage, text.strip(), dt, d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fog", type=float, required=True)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--binary", default=os.environ.get("JVR_BIN", str(REPO / "raycaster/build/jvr-raycaster")))
    ap.add_argument("--workdir", default="/tmp/jvr_battery_fog")
    ap.add_argument("--model", default=MODEL,
                    help="judge model (default the S5 judge; e.g. claude-haiku-4-5-20251001, "
                         "or an OpenAI id such as gpt-6.2-sol, which uses OPENAI_API_KEY)")
    ap.add_argument("--effort", default="high",
                    help="thinking/reasoning effort (default high, the S5 judge's)")
    ap.add_argument("--edge-samples", type=int, default=0,
                    help=f"samples per frame for px {EDGE_LO} to {EDGE_HI} (default: same as --samples)")
    ap.add_argument("--thinking-display", choices=["summarized", "omitted"], default=None,
                    help="Claude only: ask for the thinking text (summarized) or not (omitted); "
                         "default is the model's own default")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    if judge_api.key_env(a.model) and not os.environ.get(judge_api.key_env(a.model)):
        sys.exit(f"{judge_api.key_env(a.model)} is not set (needed for {a.model})")
    tag = "" if a.model == MODEL else "_" + judge_api.model_tag(a.model)   # e.g. _haiku, _gpt-6.2-sol
    eff = "" if a.effort == "high" else f"_{a.effort}"
    out = Path(a.out) if a.out else HERE / f"battery_v4_high_fog{a.fog:.0f}{tag}{eff}.json"
    workdir = Path(a.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    rows = render(a.binary, workdir, a.fog)
    client = judge_api.make_client(a.model)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        b64s = list(pool.map(b64_of, [r["path"] for r in rows]))
        ns = [samples_for(r["px"], a.samples, a.edge_samples) for r in rows]
        jobs = [(i, s) for i in range(len(rows)) for s in range(ns[i])]
        results = list(pool.map(
            lambda j: ask(client, a.model, b64s[j[0]], a.effort, a.thinking_display), jobs))

    jumps = [0] * len(rows)
    per: list[dict] = [{"raw": [], "latency_s": [], "out_tokens": [], "think_tokens": [],
                        "thinking": [], "stop": []} for _ in rows]
    usage = {"input_tokens": 0, "output_tokens": 0}
    for (i, _), (j, u, text, dt, d) in zip(jobs, results):
        jumps[i] += int(j)
        per[i]["raw"].append(text)
        per[i]["latency_s"].append(round(dt, 2))
        per[i]["out_tokens"].append(u["output_tokens"])
        per[i]["think_tokens"].append(d["thinking_tokens"])
        per[i]["thinking"].append(d["thinking"])
        per[i]["stop"].append(d["stop"])
        for k in usage:
            usage[k] += u[k]
    raws = [p["raw"] for p in per]
    lats = [p["latency_s"] for p in per]
    # "px", "jump", "n" are the schema the earlier batteries have; the rest is
    # per call, in the order asked, so a judge's answers, latency and
    # reasoning can be inspected without re-running it.
    battery = [{"px": r["px"], "jump": jumps[i], "n": ns[i], **per[i]} for i, r in enumerate(rows)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(battery))

    line = "".join("J" if b["jump"] == b["n"] else ("j" if b["jump"] else ".") for b in battery)
    print(f"fog={a.fog} model={a.model} samples={a.samples} ({len(rows)} frames, {len(jobs)} calls)")
    print(line)
    early = [(b["px"], b["jump"]) for b in battery if b["jump"] and b["px"] < W_LO]
    missed = [(b["px"], b["jump"]) for b in battery if b["jump"] < b["n"] and W_LO <= b["px"] < W_HI]
    first = next((b["px"] for b in battery if b["jump"]), None)
    print(f"pre-window JUMPs (px, count): {early}")
    print(f"in-window frames not unanimous (px, count): {missed}")
    print(f"first JUMP at px={first}; wrote {out}")
    print(f"token usage: {usage}")
    all_l = sorted(x for v in lats for x in v)
    near = sorted(x for b, v in zip(battery, lats) if 8.6 <= b["px"] < W_LO + 0.2 for x in v)
    if all_l and near:
        print(f"latency per call: median {all_l[len(all_l) // 2]:.1f}s overall, "
              f"{near[len(near) // 2]:.1f}s on the frames around the window's near edge (px 8.6-9.1), "
              f"max {all_l[-1]:.1f}s")
    odd = sorted({t.replace(chr(10), ' / ')[:60] for v in raws for t in v
                  if "JUMP" not in t.upper() and "WAIT" not in t.upper()})
    if odd:
        print(f"answers with neither JUMP nor WAIT ({len(odd)} distinct), e.g.: {odd[:3]}")
    cut = sum(s in ("max_tokens", "incomplete", "length") for p in per for s in p["stop"])
    if cut:
        print(f"WARNING: {cut} of {len(jobs)} answers were cut off at the token limit and count as WAIT")


if __name__ == "__main__":
    main()
