"""Prospective transfer protocol. Default smoke test is local and uses no model."""
import argparse
import json
from math import floor
from statistics import mean
import os
import random
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image

from eval.pit.analyze import commit_first_passage
from eval.pit.config import EpisodeConfig
from eval.pit.realmodel import battery_fog, sweep_agent
from eval.pit.realmodel.windows import PIT_DELAYS

BIN = os.environ.get("JVR_BIN", "raycaster/build/jvr-raycaster")
MODEL = "claude-sonnet-4-6"
SCENES = {"near": (9, .065), "far": (11, .085)}


def config(scene, delay, seed):
    near, speed = SCENES[scene]
    return EpisodeConfig("agent", near, 2, speed, .25, seed, delay, 1)


def episode(cfg, decide, *, fine_checks=True):
    """Give the callback only the rendered image. A rejected call aborts the episode."""
    with tempfile.TemporaryDirectory() as tmp, socket.socket(socket.AF_UNIX) as sock:
        path = str(Path(tmp) / "sim.sock")
        frame = Path(tmp) / "frame.bmp"
        env = dict(os.environ, JVR_AGENT_SOCK=path, JVR_FINE_CHECKS="1" if fine_checks else "0", SDL_VIDEODRIVER="dummy")
        cmd = [BIN, *cfg.cli_args(), "--frame-out", frame]
        with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, text=True,
                              stderr=subprocess.DEVNULL) as sim:
            try:
                for _ in range(500):
                    try:
                        sock.connect(path)
                        break
                    except (FileNotFoundError, ConnectionRefusedError):
                        if sim.poll() is not None:
                            raise RuntimeError(f"Simulator failed at startup ({sim.returncode})")
                        time.sleep(.01)
                else:
                    raise TimeoutError("Simulator did not start")
                with sock.makefile("r") as stream:
                    for line in stream:
                        state = json.loads(line)
                        done = state["dead"] or state["won"]
                        fire = not done and decide(frame)
                        sock.sendall(b'{"action":"jump"}\n' if fire else b'{"action":"none"}\n')
                        if done:
                            break
                out, _ = sim.communicate(timeout=10)
                if sim.returncode:
                    raise RuntimeError(f"Simulator failed ({sim.returncode})")
                return json.loads(out.splitlines()[-1])
            finally:
                if sim.poll() is None:
                    sim.kill()


def forecast(scene, ask):
    # Walk without jumping to obtain exactly the sequence the agent will see.
    battery = []

    def sample(frame):
        answers = [ask(frame) for _ in range(3)]
        battery.append(dict(tick=len(battery), jump=sum("JUMP" in a.upper() for a in answers),
                            n=3, raw=answers))
        return False

    episode(config(scene, 0, 1), sample)
    oracle = config(scene, 0, 1)
    oracle.policy = "oracle"
    first = json.loads(subprocess.check_output([BIN, *oracle.cli_args()]))["decision_tick"]
    last = len(battery) - 1  # final crossing tick, before the fall check
    if not 0 <= first <= last:
        raise ValueError("Missing action window")
    dist, never = commit_first_passage([b["jump"]/b["n"] for b in battery])
    by_delay = {str(d): sum(m for t, m in dist.items() if first <= t+d <= last) for d in PIT_DELAYS}
    mass = sum(dist.values())
    tick = floor(sum(t*m for t, m in dist.items()) / mass + .5) if mass else None
    baseline = {str(d): int(tick is not None and first <= tick+d <= last) for d in PIT_DELAYS}
    return dict(scene=scene, baseline=baseline, first=first, last=last, battery=battery,
                never=never, probabilities=by_delay)


def play(scene, d, seed, ask):
    answers = []

    def commit(frame):
        answers.append(ask(frame))
        return len(answers) >= 2 and all("JUMP" in a.upper() for a in answers[-2:])

    return dict(episode(config(scene, d, seed), commit), raw=answers, scene=scene)


def pixel_rule(frame):
    """Mechanical control only. Never pass simulator coordinates to the judge."""
    with Image.open(frame) as img:
        return "JUMP" if img.getpixel((img.width // 2, img.height - 1))[0] < 20 else "WAIT"


def score(forecasts, rows):
    expected = {(s, d, n) for s in SCENES for d in PIT_DELAYS for n in range(1, 7)}
    if len(rows) != len(expected) or {(r["scene"], r["delay"], r["seed"]) for r in rows} != expected:
        raise ValueError("Need exactly six episodes for every scene and delay")
    result = {}
    for f in forecasts:
        group = [r for r in rows if r["scene"] == f["scene"]]
        rates = {str(d): mean(r["cleared"] for r in group if r["delay"] == d) for d in PIT_DELAYS}
        result[f["scene"]] = {key: mean(abs(f[key][d] - rate) for d, rate in rates.items())
                              for key in ("probabilities", "baseline")}
    result["pooled"] = {k: mean(result[s][k] for s in SCENES) for k in ("probabilities", "baseline")}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", nargs="?", choices=["smoke", "battery", "sweep", "score"], default="smoke")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.phase == "smoke":
        for scene in SCENES:
            f = forecast(scene, pixel_rule)
            for d in PIT_DELAYS:
                row = play(scene, d, 1, pixel_rule)
                assert row["cleared"] == f["probabilities"][str(d)]
            print(f"{scene}: pixel control matched all {len(PIT_DELAYS)} delays")
        return
    if not args.out:
        parser.error("Hosted runs require --out DIRECTORY")
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    results = root / "episodes.jsonl"
    path = root / "forecasts.json"
    if args.phase == "score":
        rows = [json.loads(line) for line in results.read_text().splitlines()]
        print(json.dumps(score(json.loads(path.read_text())["forecasts"], rows), indent=2))
        return
    client = sweep_agent.judge_api.make_client(MODEL)

    def ask(frame):
        return sweep_agent._ask_with_retry(client, MODEL, "high", battery_fog.b64_of(frame),
                                           sweep_agent.VISION_PROMPT)

    settings = dict(model=MODEL, effort="high", prompt=sweep_agent.VISION_PROMPT,
                    scenes={k: list(v) for k, v in SCENES.items()}, delays=PIT_DELAYS,
                    fog=.25, width=2, fine_checks=True, consecutive=2)
    if args.phase == "battery":
        if path.exists() or results.exists():
            parser.error("Use a fresh directory for a new battery")
        forecasts = [forecast(s, ask) for s in SCENES]
        with path.open("x") as out:
            json.dump(dict(settings=settings, forecasts=forecasts), out, indent=2)
        return
    if json.loads(path.read_text())["settings"] != settings:
        raise ValueError("Settings differ from the recorded forecast")
    jobs = [(s, d, n) for s in SCENES for d in PIT_DELAYS for n in range(1, 7)]
    random.Random(31415).shuffle(jobs)
    done = set()
    if results.exists():
        for line in results.read_text().splitlines():
            r = json.loads(line)
            done.add((r["scene"], r["delay"], r["seed"]))
    with results.open("a") as out:
        for job in jobs:
            if job not in done:
                print(json.dumps(play(*job, ask)), file=out, flush=True)


if __name__ == "__main__":
    main()
