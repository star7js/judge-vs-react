# Judge vs. React

**Predicting Delayed Actions from Offline Visual Judgments**

A vision-language agent cleared **41 of 72** pit jumps in clear weather and
**41 of 72** in fog. Did fog matter? It nearly quadrupled early commitments.
Delay carried many of them back into the execution window.

| Sonnet 4.6 | Early commits | Valid commits that cleared | Early commits rescued | Total |
|---|---:|---:|---:|---:|
| Clear | 9 | 36 | 5 | 41 |
| Fog | 35 | 19 | 22 | 41 |

[Paper](paper/judge-vs-react.pdf) · [Readable draft](paper/judge-vs-react.md) ·
[Blog](paper/blog.md) · [Recorded forecasts](eval/pit/realmodel/PREDICTIONS.md)

![Same agent and decision, different clock](raycaster/demo/ai_judge_vs_react.gif)

On the left, the world pauses during inference. On the right, it keeps
moving and the jump arrives too late.

## How well can a frame battery predict a sweep?

We ask a model about each frame three times, calculate when two consecutive
positive answers first occur, and apply the simulator's execution rule at
each delay. Across seven sweeps of 72 episodes the totals are within four.
Three forecasts were recorded in Git before their sweeps. The other four
comparisons are retrospective. These are repetitions on familiar frames.
The seed field does not generate new scenes.

| Forecast | Mean absolute error across 84 delay cells | Episode Brier score |
|---|---:|---:|
| First valid tick | 17.9 pp | 0.179 |
| Modal commit | 8.3 pp | 0.083 |
| Rounded mean commit | 7.1 pp | 0.071 |
| Full first-commit distribution | 5.8 pp | 0.060 |
| One shared random draw per episode | 6.3 pp | 0.063 |

The full model beats the rounded mean on three grids and ties on four.
The small batteries missed rare early commits. Three of seven totals fell
outside the conditional 95% prediction intervals, which treat estimated
frame probabilities as known.

## What the score hides

- **The cue and the action window differ.** GPT-6.2 Sol followed the cue on
  6,768 logged frames but waited on the first valid frame in all 72 episodes.
  It committed two ticks later than Sonnet's mode and scored 30/72.
- **Delay can rescue a premature jump.** One of Haiku's eleven early commits
  cleared. The ten far-field commits failed at their assigned delays.
- **An extra tick matters.** The nominal label covers pit ticks 91–106.
  The simulator can apply a jump on crossing tick 107 before the fall check.
  Omitting it misclassifies 22 pit outcomes. The discrete execution rules
  reproduce all 504 outcomes on the two tasks.
- **Changing the clock changes observations.** In a separate emulated loop,
  long calls near the cue caused Sonnet to skip useful frames. It cleared
  31/72 at high effort and 8/72 at low effort, with 58 premature commits at
  low effort. A live system could change the sampling phase again.

## Can the agent use a stated delay?

A separate [local pilot](eval/pit/realmodel/informed/README.md) tested
SmolVLM-500M with the delay omitted, stated accurately, paired with an
instruction to anticipate it, or stated incorrectly. All eight simulator
replays failed. The baseline never committed and neither anticipation
sequence produced two consecutive jump answers. The effect on commitment
timing remains unresolved. These replays are excluded from the 504 episodes.

## Reproduce

Install Python 3.12, uv, CMake, a C compiler, SDL2 development headers and
pdfLaTeX (or Tectonic). Run from the repository root.

```bash
./reproduce.sh
```

This builds the simulator, regenerates the figures and all six numerical
tables, checks the transfer runner with a pixel rule, runs the Python and
shell suites, and builds the PDF and source-only arXiv archive. The script
uses [pinned Python dependencies](requirements-analysis.txt). Package setup
can require network access. Reproduction makes no hosted model calls.

The [manifest](eval/pit/realmodel/manifest.json) records the seven sweep
configurations, prompts, known collection dates and Git evidence.
`raycaster/build/audit.json` contains per-delay forecasts, outcomes,
exact binomial intervals, conditional prediction intervals and fit sensitivity.
To run just that analysis without compiling the simulator, use

```bash
uv run --no-project --python 3.12 --with-requirements requirements-analysis.txt python -m eval.pit.realmodel.audit
```

[Transfer protocol](eval/pit/realmodel/TRANSFER.md) describes a separate,
prospective test. Hosted collection requires an API key and incurs charges.
No transfer outcomes from hosted models are included.

## Layout

| Path | What it is |
|---|---|
| `raycaster/` | Deterministic C/SDL2 first-person sim: pit-jump episode, `--task aim` (second task), injected control delay, headless modes. `pit_agent.py` drives it as an external agent (rules / Claude vision / Ollama backends). |
| `eval/pit/` | Analysis (`analyze.py`: all figures + fits), sweep runners, committed data (`data/*.jsonl`), figures, tests. |
| `paper/` | Preprint (`.tex`/`.pdf`), working draft (`.md`), blog post, arXiv bundle + `make-arxiv.sh`. |
| `docs/prior-art-fulltext.md` | Full-text prior-art check behind the related-work section. |

## Origin

This apparatus was extracted from a larger project exploring first-person
play with vision models. The pit-jump task started as
"the hard part is judging jump depth from a flat frame" and became the
measurement instrument here.
