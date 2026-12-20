# Predictions recorded before the data

Each entry is committed before the run it predicts, so the git history shows
the order.

## Aim scene, target width 2 (recorded 2026-11-21, before `aim_sweep.py --target-width 2`)

**Question.** At width 1 the Sonnet 4.6 judge's modal commit is 4.9 ticks
past the window's near edge (`δ = 0.41` of an 11.76-tick window) and its
cliff is at `r* = 0.65`. Is that lateness a fixed number of ticks or a fixed
fraction of the window?

- Fixed ticks: at width 2 (23.42-tick window, in-window ticks 39..61) the
  commit stays about 4.9 ticks in, `δ ≈ 0.21`, and the cliff moves out to
  `r ≈ 0.79`.
- Fixed fraction: `δ` stays 0.41 and the cliff stays near `r ≈ 0.59`
  (`D ≈ 13.8`).

**What the battery says** (`battery_aim_high_w2.json`, 86 frames × 3
samples, run 2026-11-21): 0/3 on ticks 39 and 41, 1/3 on tick 40, 3/3 on
every tick 42..60, 0/3 on tick 61, no FIRE outside the window. Through
`analyze.commit_first_passage` with the two-consecutive rule that is a commit
on tick 43 with probability 1.0, which is 4.7 ticks past the near edge
(`δ = 0.20`).

**Prediction for the 72-episode sweep** (delays 0, 8, 12, 13, 14, 15, 16,
17, 18, 19, 20, 22; six seeds each):

- Commits: all in-window, mode tick 43. Going by width 1, where the closed
  loop ran later than a 3-sample battery predicted, expect a spread over
  roughly ticks 41..44 rather than a single tick.
- Hits: 6/6 through `D = 18` (`r = 0.77`), 0/6 from `D = 19` (`r = 0.81`)
  for a commit on tick 43; so `r*` between 0.75 and 0.82, 54 hits of 72.
  A commit one tick later or earlier moves the last clearing delay by one.
- Every episode obeys hit iff `39 <= commit tick + D <= 61`.

**What would count against it.** A cliff at or below `D = 15` (`r = 0.64`)
would favor the fixed-fraction reading. Out-of-window commits would mean the
prompt does not transfer to the wider target, and the sweep would not test
the question.

**Outcome** (`sonnet_aim_sweep_w2.jsonl`, run 2026-12-09, added after the
sweep; the text above is unchanged).

| | predicted | observed |
|---|---|---|
| commits in-window | all | 72/72 |
| modal commit | tick 43 | tick 43 (58/72) |
| spread | roughly ticks 41..44 | ticks 40..43 (1, 4, 9, 58) |
| hits through `D = 18` | 6/6 each | 6/6 at all nine delays |
| hits from `D = 19` | 0/6 each | 1/6, 0/6, 0/6 |
| total | 54/72 | 55/72 |
| `r*` | 0.75 to 0.82 | 0.81 |
| hit iff `39 <= commit tick + D <= 61` | every episode | every episode |

The cliff is between `D = 18` and `D = 19`, so the lateness is a fixed number
of ticks; `D = 15` through `18` are all 6/6, where the fixed-fraction reading
needed the cliff. The extra hit is the `D = 19` episode that committed on
tick 42. One miss: the spread was expected on both sides of tick 43, as at
width 1 where the closed loop ran later than the battery; all 14 off-mode
commits are earlier and none is on tick 44. Pinned in
`eval/pit/tests/test_paper_numbers.py::test_aim_width2_sweep`.

## Aim scene, target width 3 (recorded 2026-12-11, before `aim_sweep.py --target-width 3`)

**Question.** Widths 1 and 2 put the Sonnet 4.6 judge's modal commit 4.9 and
4.7 ticks past the window's near edge. Two points separate "a fixed number of
ticks" from "a fixed fraction of the window"; they do not show the offset is
constant. Does it hold at a third width? The 3-tile target is a 34.94-tick
window, in-window ticks 33..67 (tick 33 is 0.47 ticks past the near edge).

- Constant offset: the commit is again 4.5 to 5 ticks in, which is tick 37
  (4.47 ticks, `δ = 0.13`), or tick 38 (5.47) if it runs a tick late; the
  cliff is at `D = 30/31` (`r = 0.86/0.89`).
- Offset growing with the target (anything between the two earlier readings):
  a later commit and a cliff further in. The width-1 fraction, `δ = 0.41`,
  would be tick 47 and a cliff near `D = 20`.

**What the battery says** (`battery_aim_high_w3.json`, 103 frames × 3
samples, run 2026-12-11): 0/3 on ticks 33 and 34, 1/3 on tick 35, 3/3 on
every tick 36..64, 2/3 on tick 65, 0/3 on ticks 66 and 67, no FIRE outside
the window. Through `analyze.commit_first_passage` with the two-consecutive
rule: tick 36 with probability 1/3 and tick 37 with probability 2/3.

**What width 2 taught** (`battery_aim_high_w2_t36-45_n30.json`, 30 samples
on ticks 36..45, run 2026-12-11 after the width-2 sweep): the early commits
that sweep's prediction missed are per-frame rates a 3-sample battery cannot
resolve (ticks 40 and 41 fire 8/30 and 7/30, not 1/3 and 0/3). The dense
rates expect 4.5 / 12.3 / 55.2 commits on ticks 41 / 42 / 43 against 4 / 9 /
58 observed (and 1 on tick 40). So here, too, expect the spread on the early
side of the mode only.

**Prediction for the 72-episode sweep** (delays 0, 12, 18, 20, 22, 24, 26,
28, 29, 30, 31, 33; six seeds each):

- Commits: all in-window, mode tick 37, the rest on ticks 35 and 36; none
  later than tick 37. Between a third and a half of episodes off the mode.
- Hits: 6/6 at each of the ten delays through `D = 30` (`r = 0.86`). At
  `D = 31` (`r = 0.89`) only commits on tick 36 or earlier hit: 1 to 3 of 6.
  At `D = 33` (`r = 0.94`) only commits on tick 34 or earlier hit: 0/6.
  61 to 63 hits of 72; `r*` between 0.85 and 0.90.
- Every episode obeys hit iff `33 <= commit tick + D <= 67`.

**What would count against it.** A modal commit on tick 39 or later (6.5 or
more ticks in), or any miss at `D <= 28`, would mean the offset grows with
the target. A modal commit on tick 35 or earlier would mean it shrinks.
Out-of-window commits would mean the prompt does not transfer to this
target, and the sweep would not test the question.

**Result** (`sonnet_aim_sweep_w3.jsonl`, finished 2026-12-12):

| | predicted | observed |
|---|---|---|
| commits in-window | all | 72/72 |
| modal commit | tick 37 | tick 37 (48/72) |
| off the mode | a third to a half | 24/72 |
| spread | ticks 35 and 36, none later than 37 | ticks 36, 38, 39 (16, 7, 1); none on 35 |
| hits through `D = 30` | 6/6 each | 6/6 at all ten delays |
| hits at `D = 31` | 1 to 3 of 6 | 4/6 |
| hits at `D = 33` | 0/6 | 0/6 |
| total | 61 to 63 of 72 | 64/72 |
| `r*` | 0.85 to 0.90 | 0.89 |
| hit iff `33 <= commit tick + D <= 67` | every episode | every episode |

The constant offset holds at a third width: the modal commit is 4.47 ticks
past the near edge, against 4.71 and 4.88, while the window triples; `δ` is
0.13 and the cliff is between `D = 30` and `D = 33`. None of the outcomes
named as counting against it occurred (modal commit on tick 39 or later, a
miss at `D <= 28`, a modal commit on tick 35 or earlier, out-of-window
commits). At all three widths the modal commit is the fifth in-window tick
(45→49, 39→43, 33→37).

Two misses, both about the spread. Eight commits were later than tick 37,
where the prediction said none, and none was on tick 35. So the direction of
the off-mode commits is not something these batteries predict: later than
the battery at width 1, earlier only at width 2, both sides here. And
`D = 31` had 4 hits where 1 to 3 were expected, because four of its six
episodes happened to commit on tick 36; that is the extra hit in the total.
Pinned in `eval/pit/tests/test_paper_numbers.py::test_aim_width3_sweep`.

## A second vendor on the pit: GPT-6.2 Sol (recorded 2026-12-17, before `boundary_sweep.py --model gpt-6.2-sol`)

**Question.** Every judge so far is a Claude model. Does a judge from
another vendor, given the same prompt, image and commit rule, obey the same
commit-offset law, and does it show the deliberation stall?

**What the battery says** (`battery_v4_high_fog0_gpt-6.2-sol.json`, the 108
pit frames × 3 samples at fog 0, reasoning effort high, run 2026-12-13
through `judge_api.py`; 324 calls):

- It answers JUMP on 0/3 at every frame through `x = 8.94` and 3/3 at every
  frame from `x = 9.01`. No JUMP anywhere before the window (0 of 276
  answers), where Sonnet's battery has 3 and Haiku's 6. Every answer is one
  of two strings, `tiles / WAIT` and `black / JUMP`.
- `x = 8.94` is inside the window (`w_lo = 8.921`) and it says WAIT there,
  as Haiku does; Sonnet says JUMP from `x = 8.87`, one frame before the
  window.
- Latency is flat: median 1.3 s per call overall, 1.4 s on the frames around
  the window's near edge (`x` 8.6 to 9.1), maximum 4.8 s. About 7 output
  tokens per call.

Through `analyze.commit_first_passage` with the two-consecutive rule
(`predict_from_battery.py --battery ...`): a commit on tick 93, `x = 9.08`,
with probability 1.0. That is Haiku's modal commit, two ticks after
Sonnet's.

**Prediction for the 72-episode sweep** (delays 0, 4, 8, 12, 14, 15, 16,
17, 18, 20, 24, 31; six seeds each):

- Commits: mode `x = 9.08`, in at least 66 of 72 episodes. At most 2 early
  (pre-window) commits, against 9 for Sonnet and 11 for Haiku: the battery
  has no stray JUMP for a first-passage error to start from. Any off-mode
  commit is more likely one tick late (`x = 9.15`) than early.
- Hits: 6/6 at each delay through `D = 14` (`r = 0.91`), 0/6 from `D = 15`
  (`r = 0.97`); 30 of 72, within 2; `r*` between 0.91 and 0.97. This is
  where Haiku's cliff is (0.96), and below Sonnet's (1.05).
- Every episode obeys clear iff `8.921 <= x_c + 0.07 D <= 10.065`.
- No deliberation stall. The median call on the frames from `x = 8.80` to
  `x = 9.01` is under twice the median on frames before `x = 8.0`, and
  fewer than 5% of calls on those frames exceed 10 s. (For Sonnet on the
  aim scene the ratio is about 3 and 71% exceed 10 s.)

**What would count against it.** A modal commit other than `x = 9.08`; a
cliff anywhere but between `D = 14` and `D = 15`; more than 5 early commits;
an episode that breaks the landing rule. A stall (median near the edge at
least twice the far-field median) would mean the stall is not specific to
Claude's thinking; its absence, which is what the battery predicts, would
mean the paper's stall result has to be stated as a property of the Claude
judges and not of slow judges in general.

**Result** (`gpt-6.2-sol_boundary_sweep.jsonl`, run 2026-12-17):

| | predicted | observed |
|---|---|---|
| modal commit | `x = 9.08`, in at least 66 of 72 | `x = 9.08` in 72/72 |
| early commits | at most 2 | 0 |
| hits through `D = 14` | 6/6 each | 6/6 at all five delays |
| hits from `D = 15` | 0/6 each | 0/6 at all seven delays |
| total | 30 of 72, within 2 | 30/72 |
| `r*` | 0.91 to 0.97 | 0.94 |
| landing rule | every episode | every episode |
| stall: median on `x` 8.80 to 9.01 vs before 8.0 | under 2× | 1.12 s vs 1.10 s |
| stall: calls over 10 s on those frames | under 5% | 1 of 288 |

Every line held, and nothing named as counting against it occurred. The
sweep is the battery repeated 72 times: on all 6,768 frames the judge said
WAIT before `x = 9.01` and JUMP from it, with no retries.

So the commit-offset law holds for a judge from a second vendor, at the
commit its battery gave. The stall does not: this judge's latency is flat
at about 1.1 s across the approach and it is not wrong on the frames where
the Sonnet judge deliberates or, at low effort, misjudges. The stall, and
the trade between stalling and misjudging, are therefore results about the
Sonnet judge and not about the task. Pinned in
`eval/pit/tests/test_paper_numbers.py::test_gpt_boundary_sweep`.

## Vendor or generation: the stall across eight judges (recorded 2026-12-20, before `run_generations.sh`)

The paper has the stall in one judge (Sonnet 4.6, February 2026) and its
absence in another (GPT-6.2 Sol, November 2026). Those two differ in vendor
and in generation, so the comparison cannot say which one matters.
`run_generations.sh` runs the pit frame battery (108 frames, 3 calls each, 10
on the nine frames from `x` 8.59 to 9.15) on three Sonnets (4.6, 5, 5.5), two
Haikus (4.5, 5.5) and three GPTs (5.2, 5.6 Sol, 6.2 Sol), recording seconds
and reasoning tokens per call.

The measure, fixed here before any of it is run: **R** = median seconds per
call on `x` 8.80 to 9.01 divided by the median on `x` below 8.0, the two
bands the paper already compares. A judge stalls if R is at least 2.

What I expect, with how sure I am:

| judge | R | confidence |
|---|---|---|
| Sonnet 4.6 | at least 2 | high: it is the sweep's result again |
| GPT-6.2 Sol | under 1.5 | high: likewise |
| Sonnet 5, Sonnet 5.5 | at least 1.5, and below Sonnet 4.6's | low |
| Haiku 5.5 | at least 1.5 | low |
| Haiku 4.5 | under 2 | low: it thinks to a fixed budget, not adaptively |
| GPT-5.2, GPT-5.6 Sol | under 1.5 | low to moderate |

That is a guess that the stall follows how the Claude models spend
adaptive thinking, and so follows the vendor more than the generation. It
would be wrong if Sonnet 5.5 came in under 1.5 (the newer Claude does not
stall: generation) or if GPT-5.2 came in at 2 or more (the older GPT does:
generation again, on the other side).

One more, about mechanism, moderate confidence: wherever R is at least 2,
the median reasoning tokens per call in the edge band are at least twice the
far band's. Latency is tokens generated times seconds per token; this says
the slow edge is more reasoning and not a slower server. It would be wrong
if a judge stalled with the same token count in both bands.

**Result** (`generations/`, run 2026-12-20, 387 calls per judge):

| judge | R predicted | R observed | |
|---|---|---|---|
| Sonnet 4.6 | at least 2 | 1.3 | missed |
| GPT-6.2 Sol | under 1.5 | 0.9 | held |
| Sonnet 5 | at least 1.5, below Sonnet 4.6's | 1.7 | half: over 1.5, not below |
| Sonnet 5.5 | at least 1.5 | 1.4 | missed |
| Haiku 5.5 | at least 1.5 | 1.1 | missed |
| Haiku 4.5 | under 2 | 1.1 | held |
| GPT-5.2, GPT-5.6 Sol | under 1.5 | 1.2, 1.1 | held |

The guess was wrong where it said it could be: Sonnet 5.5 came in under
1.5, so the newer Claude does not stall, and the stall does not follow the
vendor. The mechanism line was never tested, because no judge reached R = 2.

That includes Sonnet 4.6, and there the measure is at fault, not the judge.
The band fixed above, `x` 8.80 to 9.01, was taken from the sweeps, where an
episode ends at the commit and the frames past the flip are rarely asked.
The battery asks every frame, and on 8.94 and 9.01 Sonnet 4.6 has already
flipped to JUMP and answers in 3 s. Its slow frames are the ones before the
flip: on `x` 8.59 to 8.87 its median is 8.0 s against 2.8 s far away, with
45 of 50 calls over 5 s and 16 over 10 s. On that band Sonnet 5 shows a
smaller version (2.5 s against 0.9 s, none over 10 s) and no other judge
shows anything. That band was chosen after looking, so it is a description
of this run and not a test. The next section fixes it and runs again.

## The same eight judges again, with the band moved (recorded 2026-12-20, before the second `run_generations.sh`)

A second, independent run of the same batteries into `generations_run2/`,
to test what the first run suggested with the band fixed beforehand this
time.

**P** = median seconds per call on `x` 8.59 to 8.87 (50 calls) divided by
the median on `x` below 8.0 (234 calls). Counts are of the 50 calls in that
band.

| judge | P | calls over 5 s | calls over 10 s | flips at | forecast of 72 |
|---|---|---|---|---|---|
| Sonnet 4.6 | at least 2 | at least 35 | at least 8 | 8.94 | 39 to 44 |
| Sonnet 5 | at least 1.8 | at most 8 | 0 | 9.01 | 30 |
| Sonnet 5.5 | under 1.5 | 0 | 0 | 9.01 | 30 |
| Haiku 4.5 | under 1.5 | 0 | 0 | 9.01 | 25 to 31 |
| Haiku 5.5 | under 1.5 | 0 | 0 | 9.01 | 30 |
| GPT-5.2 | 1.1 to 1.8 | at most 2 | 0 | 8.94 | 36 |
| GPT-5.6 Sol | under 1.5 | 0 | 0 | 9.01 | 30 |
| GPT-6.2 Sol | under 1.5 | 0 | 0 | 9.01 | 30 |

Also:

- Within each family the median reasoning tokens per call on that band do
  not rise from an older judge to a newer one (Sonnet 4.6, 5, 5.5; Haiku
  4.5, 5.5; GPT-5.2, 5.6 Sol, 6.2 Sol), and Sonnet 5.5 and GPT-6.2 Sol have
  a median of zero.
- For Sonnet 4.6, seconds against output tokens over all 387 calls has a
  correlation of at least 0.95 and a slope between 18 and 26 ms per token,
  and its median reasoning tokens on the band are at least twice its median
  far away. That is the mechanism line from the first prediction, which the
  first run could not test.
- The five newest judges (Sonnet 5.5, Haiku 5.5, GPT-5.6 Sol, GPT-6.2 Sol,
  and Sonnet 5 apart from stray answers) give the same answer on every
  frame from 8.94 on: WAIT at 8.94, JUMP from 9.01. Sonnet 5.5, Haiku 5.5
  and the three GPTs have at most one JUMP among their 308 calls before the
  window.

These are the first run's numbers with room for noise, so they should hold;
the point is that they are now stated first. Any cell outside its range
counts against, and so would a call over 10 s from any judge but Sonnet 4.6.

**Result** (`generations_run2/`, run 2026-12-20, 387 calls per judge, no retries):

| judge | P | over 5 s | over 10 s | flips at | forecast of 72 |
|---|---|---|---|---|---|
| Sonnet 4.6 | 2.75 | 44 | 16 | 8.94 | 41.0 |
| Sonnet 5 | 2.51 | 2 | 0 | 9.01 | **30.7** |
| Sonnet 5.5 | 1.23 | 0 | 0 | 9.01 | 30.0 |
| Haiku 4.5 | 1.15 | 0 | 0 | 9.01 | 25.6 |
| Haiku 5.5 | 1.18 | 0 | 0 | 9.01 | 30.0 |
| GPT-5.2 | 1.46 | 0 | 0 | 8.94 | 36.0 |
| GPT-5.6 Sol | 1.03 | 0 | 0 | 9.01 | 30.0 |
| GPT-6.2 Sol | 0.92 | 0 | 0 | 9.01 | 30.0 |

39 of the 40 cells are in range. The one outside is Sonnet 5's forecast,
30.7 against 30: it gave 12 stray JUMPs before the window, twice the first
run's 6, and four of them fell on one frame (`x = 8.80`), enough for the
two-in-a-row rule to give an early commit a small chance.

The other lines:

- Reasoning tokens on the band fall with each release in every family:
  Sonnet 283, 55, 0; Haiku 167, 106; GPT 80, 33, 0. Held.
- Sonnet 4.6: seconds = 0.51 + 0.0222 x output tokens, correlation 0.995;
  283 reasoning tokens on the band against 90 far away. Held. The stall is
  reasoning volume.
- Sonnet 5, Sonnet 5.5, Haiku 5.5, GPT-5.6 Sol and GPT-6.2 Sol all answer
  WAIT at 8.94 and JUMP on every frame from 9.01. Sonnet 5.5, Haiku 5.5 and
  the three GPTs gave no JUMP before the window in 308 calls each. Held.
- No call over 10 s from any judge but Sonnet 4.6: **missed by one call.**
  Sonnet 5 took 10.2 s once, at `x = 8.17`, outside the band (636 reasoning
  tokens).

So the pattern the first run suggested is confirmed with the measure stated
first: the stall is Sonnet 4.6's, Sonnet 5 shows a smaller version, and
no other judge of the eight has it, older or newer, from either vendor. Both
misses are Sonnet 5 being less settled than I allowed for. Pinned in
`eval/pit/tests/test_paper_numbers.py::test_generation_batteries`.
