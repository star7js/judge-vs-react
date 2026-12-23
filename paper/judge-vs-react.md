# Judge vs. React — Predicting Delayed Actions from Offline Visual Judgments

> Readable draft. The [PDF](judge-vs-react.pdf) and [TeX](judge-vs-react.tex) are canonical.

## Abstract

A vision-language agent cleared the same pit in 41 of 72 episodes in clear
weather and 41 of 72 in fog. Yet delay rescued five early jumps in clear
weather and 22 in fog. How much of this behavior can we predict before
running the agent? We measure how often a model requests an action on
each frame, compute when its policy first commits, and apply the simulator's
execution rule at each delay. We test this procedure on 504 single-action
episodes across three models, two tasks and seven delay sweeps. With three
samples per frame, the predicted totals differ from observations by at most
four episodes per sweep. Across 84 delay settings the mean absolute error
is 5.8 percentage points, compared with 8.3 for using the modal commit
alone. Three forecasts were recorded before their sweeps. The method misses
rare early actions and understates uncertainty. The prompts were tuned on
these scenes. When measured response time also determines which frames the
agent sees, long calls near the visual cue can prevent a timely response.
Reporting frame judgments, commitment and execution separately reveals why
the same score can call for different changes to an agent.

## 1. Introduction

Suppose a game-playing agent scores 41/72 twice, once in clear weather and
once in fog. Did fog leave its ability to time a jump intact? Our Sonnet 4.6
agent committed before a jump could clear the pit in 9 episodes in clear
weather and 35 in fog. In the first run, 36 successful jumps began with a
valid decision and five with an early one. In the second, only 19 began
with a valid decision. Delay carried the other 22 into the execution window
(§4.5). Counting successes alone hides the change.

We ask whether a cheaper test can predict the outcome at each delay.
A model sees a sequence of frames and answers WAIT or JUMP on each.
Its policy commits on the second consecutive JUMP. The simulator advances
a fixed number of ticks before applying the action. This separates three
questions. Does the answer describe the cue? When does the policy commit?
Where does the action land? The cue can appear after a jump first becomes
possible, so even a perfectly literal answer can cost time.

The simulator makes the last question a calculation. The empirical test is
whether a few independent judgments of each frame recover enough of the
commit distribution to forecast a closed-loop sweep. We compare forecasts
with three simpler policies on a pit jump and an aiming task
(Tables 1 and 2). The repository records
three forecasts before the corresponding sweeps. We treat the remaining
four comparisons as retrospective. Even the prospective tests reuse the
renderer and, within a condition, the frame sequence. Transfer to unseen
scenes remains open.

Finally, we study a different deployment regime. When the model's own
response time determines both action delay and the next observation,
a single slow answer can skip the useful frames. We measure that effect
with one judge in an emulated real-time loop (§4.8).

## 2. Related work

Five works on VLM agents are closest; we differentiate from each (full prior-art check:
`docs/prior-art-fulltext.md`):

- **OmniGameArena** (Lin et al., 2026, arXiv:2606.09826) — has paused (PDQ) vs.
  latency-controlled real-time (LCRT) clock modes, but only as **aggregate
  whole-game** comparisons; no per-decision in-window label, no single-decision
  flip. We add both, and the `r` coordinate that makes latency measurements
  comparable across tasks.
- **VideoGameBench** (Zhang et al., 2025, arXiv:2505.18134) — "Lite" (paused) vs.
  real-time; names the stale-action mechanism but leaves perception confounded
  ("it's not just latency"). We resolve exactly that confound by isolating one
  decision.
- **"Win Fast or Lose Slow"** (Kang et al., NeurIPS 2025, arXiv:2505.19481) —
  owns the latency–quality tradeoff, but its latency lever is
  quantization/model-size, which *also* degrades quality, and its ≈200ms point
  is an environment action-rate cap, not a task-window threshold. Our sweep
  varies latency **independently** of the model — the apparatus injects control
  delay `D` with the policy fixed.
- **BLINK** (Fu et al., ECCV 2024, arXiv:2404.12390) — canonical "MLLMs fail at
  depth," but static MCQ. Ours is interactive, parametric, oracle-normalized.
- **Ramstedt & Pal, "Real-Time RL"** (NeurIPS 2019, arXiv:1911.04448) [+ "At
  Human Speed," arXiv:1810.07286] — the RL parent of the real-time/delay result
  (monotone degradation for learned policies). We express the same delay cost as
  `r` for *pausable VLM agents*, show a real VLM crossing it, and show
  turn-based deployment stepping back over it.

Related work on robot control and driving also studies how policies
respond to delays during inference.

- **VLALagBench** (Wen et al., 2026, arXiv:2611.03103) — concurrent, and the
  closest in aim. Vision-language-action manipulation policies (π0.5, GR00T,
  MolmoAct2) on LIBERO with latency injected as a fixed number of control
  steps; it relates success to observation staleness and idle time and fits an
  empirical model that predicts success at untested latencies to within 6–8%
  RMS. Our approach estimates the commit distribution offline and maps it to success on the delay grid.
    VLALagBench holds latency fixed
  per condition; our judge's latency depends on the frame and peaks before the
  decision changes (§4.8, §4.6), which a fixed-step injection does not
  represent.
- **Reflex / ReflexBench** (Chen, Zhang & Li, 2026, arXiv:2608.14379) —
  concurrent. Six reaction-critical manipulation tasks in a simulator whose
  stepping is decoupled from control, so that a policy's measured inference
  time can be injected as delay, synchronously or asynchronously. That is the
  device of our delay sweep and clock sweep. Their use of it is to build a
  faster, predictive policy; ours is to locate the boundary and decompose what
  fails at it.
- **[LAGEN](https://arxiv.org/abs/2612.08038)** profiles hardware latency, replays
    delays and trains policies to compensate. In its qualitative Appendix I
    example a hosted model reviews another policy's actions with a known
    100 ms delay while simulation pauses. The reviewer sometimes predicts
    misses but rarely recovers. Our exploratory control gives the delay to
    the acting model itself and varies whether that information is accurate.
- **Asynchronous inference for VLA policies** (compared in Agouzoul, 2026,
  arXiv:2605.08168) — methods that make a policy act well on stale
  observations, by inpainting at inference time, by training with simulated
  delay, or by conditioning on the predicted future state. They show a policy
  can be *trained* to act ahead of what it sees. The agents in the seven main sweeps receive no delay information, so an early action alone does not establish intentional compensation.

- **Fast–slow driving stacks**: DriveVLM-Dual (Tian et al., 2024,
  arXiv:2402.12289), FASIONAD (Qian et al., 2025, arXiv:2503.08162), "Think at
  5 Hz, Act at 20 Hz" (Li et al., 2026, arXiv:2607.15621) — a VLM runs at a low
  rate beside a fast planner, in the last case with the fast expert trained on
  randomized staleness. These designs take as their premise what we measure,
  that the VLM cannot sit in the reflex loop; `r` says by how much (4–47 for the
  models measured here). FASIONAD invokes the slow system when uncertainty is
  high, which is where our Sonnet 4.6 judge is slowest.
- **DualCoT-VLA** (Zhong et al., 2026, arXiv:2603.22280) — reports
  autoregressive chain-of-thought raising a VLA's forward pass from 54 ms to
  3.2 s. Our stall is the same cost in a hosted model, 22 ms per reasoning
  token (§4.6); what we add is that the amount of reasoning depends on the
  frame.

We explicitly do **not** claim to be first to study the latency–quality
tradeoff (Win Fast), nor first to predict task success from latency
(VLALagBench), nor first to inject a measured latency into simulation
(Reflex), nor first to isolate timing from competence in the aggregate
(Real-Time Deadlines, arXiv:2601.13206; OmniGameArena). We study how a distribution of judgments and a commit rule predict outcomes at different delays, including rescues of premature actions.

## 3. Task and apparatus

The agent walks toward a pit or turns toward a target. During the injected-delay
sweeps the simulator pauses during inference. Actions requested at tick $t$
execute at $t+D$. Seeds label repetitions of an identical visual trajectory.

**Three ways to score a decision.**
Cue agreement asks whether a response matches the visible feature named in
the prompt. Immediate validity asks whether committing on this tick would
succeed at zero delay. Execution success asks whether the action succeeds
at the assigned delay. An early commitment can fail the immediate test
and pass the execution test. Its timing alone cannot establish what the
agent saw or intended.

Let $W=w_{hi}-w_{lo}$, $r=vD/W$ and $\delta=(x_c-w_{lo})/W$.
The nominal grounded window for the width-2 pit is [8.921, 9.999], ticks
91–106. The simulator moves, applies the action and then checks for a fall,
so execution can still succeed on tick 107 at 10.06. The numerical cutoff
10.065 selects this sample. With $x_{hi}$ the last executable position,
success requires $-\delta \le r \le 1-\delta+(x_{hi}-w_{hi})/W$ at feasible
ticks. The nominal label alone misses 22 of 288 outcomes. The aiming windows
are ticks 45–55, 39–61 and 33–67. The discrete rules reproduce all 504 outcomes.

Each offline battery estimates the probability of a positive answer at each
frame. Under independence we propagate the probability that no action has
been committed and the previous answer was positive or negative. The first
two consecutive positives commit. Summing their first-commit mass over ticks
whose delayed execution succeeds gives the predicted success probability.

## 4. Results

Across 84 cells the mean absolute error was 5.8 percentage points, versus
17.9 for immediate action at the first valid tick, 8.3 using the battery mode,
7.1 using the rounded mean and 6.3 using one shared uniform draw per episode.
The full forecast improved on the mean on three grids and tied on four.
Six successes in six independent trials give an exact 95% interval of
[0.54, 1]. With battery probabilities held fixed, three of seven conditional
95% prediction intervals missed their totals. See [Table 2](tables/comparisons.tex)
and the per-delay output of `python -m eval.pit.realmodel.audit`. Only the
GPT and wider-target forecasts were recorded before their sweeps.

### 4.1 Calibration: the oracle boundary — Fig. `fig_edge.png`, `fig_timing.png`

The oracle acts on the first nominal tick, giving a transition near r = 1 up to sampling phase and the crossing tick.

The default grid (4 pit widths × 7 delays,
`D ∈ {0, 4, …, 24}`) has 28 unique configurations. The 1680 committed rows
replicate each 60× across fog and seed, which the oracle ignores (every
replicate is identical), and the 7 configurations at pit width 4 have an empty
window (`W ≤ 0`, unclearable) and are excluded. On the remaining 21
configurations the pooled logistic fit gives `r* = 1.17`, but that number is a
grid artifact: the last clear is at `r = 1.04` and the first failure at
`r = 1.30`, both at pit width 2, and 1.17 is the logistic midpoint of a 4-tick
gap. The other widths do not straddle the edge within this grid — width 1
(`W = 2.08`) never exceeds `r = 0.81` and always clears, and width 3
(`W = 0.08`) is already at `r = 3.5` at the first nonzero delay and always
fails.

A 1-tick delay grid (`D ∈ {0, …, 40}`, widths 1–3, one seed, fog 0; 123
configurations; Fig. `fig_edge.png`) removes the artifact. Each width brackets
the edge within a single tick of delay: width 1 between `r = 1.01` (`D = 30`)
and 1.04 (`D = 31`), width 2 between 1.04 (`D = 16`) and 1.10 (`D = 17`), and
width 3 between 0.89 (`D = 1`) and 1.77 (`D = 2`), its window being only 1.1
ticks wide. Every width is a clean step (every delay below its edge clears,
every delay at or above it fails), and the pooled logistic fit gives
**`r* = 1.04`**. This is the calibration number used below. The clears just
past `r = 1` are physical: a jump that fires on the same tick can take off from
just past the near edge, extending tolerance a fraction of a tick beyond the
nominal window. The transition is a step because the oracle is deterministic.

The oracle's same-decision flip and the same calibration on the rotational
aiming task are in Appendix A.

### 4.2 A real model through the boundary — Fig. `fig_realmodel.png`

The oracle sections calibrate the boundary; here a real model is swept *through*
it with its own judgment in the loop. Because the apparatus decouples sim time
from wall-clock, the model's (slow, variable) API latency is free, and `r` is
engineered exactly as in §4.1: Sonnet 4.6 judges *every grounded frame* of a
closed-loop blocking episode (pit_width 2, `v = 0.07`, fog 0, seeds 1–6), its
committed jump is applied `D` ticks later, and sweeping `D ∈ {0..31}` sweeps
`r = v·D/W` from 0 to 2, densely around `r = 1` (72 episodes; 6,540 judged
frames, plus one redundant call per episode after it ended: 6,612 vision calls).

**Judge protocol.** The episode prompt used for the latency battery (§4.10)
turns out never to elicit JUMP near the window from *any* hosted model: it
describes the pit as "the black band across the floor ahead," which stops
matching the close-range view — inside the window the pit is a black region
filling the bottom of the frame, and the visible checkered floor is the pit's
*far* side. The judge used here instead answers a literal perceptual question
("what touches the bottom border of the image: tiles or black?") at high
reasoning effort, and commits only on two consecutive JUMP answers; §4.3
explains why that commit rule is forced rather than cosmetic. We validated the
final judge on all 108 approach frames × 3 samples (Fig. `fig_firstpassage.png`,
left): zero JUMPs on the first 79 frames, isolated JUMPs at `x = 8.10` (1/3)
and 8.24 (2/3), and unanimous JUMP from `x = 8.87` on. This judge was developed
against, and validated on, the same renderer, pit width, and fog level the
sweep uses; it is a judge tuned to this scene, and we make no claim that it
transfers. The bottom-edge cue is nearly ideal in this renderer: the pit's
black region first touches the frame's bottom edge at `x = 9.01`, one tick
after the window opens (`w_lo = 8.92`).

**The boundary holds for a real judge.** Episodes whose decision lands in the
window clear **32/32 through `r = 0.97`**, 4/5 at `r = 1.04`, and **0/26 from
`r = 1.10` on**; the same logistic fit as §4.1 gives `r* = 1.05`, coinciding
with the oracle's width-2 bracket `[1.04, 1.10]` on the 1-tick grid: the real
judge's edge sits where the perfect judge's does, same-tick tolerance included.
The transition is nearly as sharp as the oracle's because the model's commit
position is almost deterministic (§4.4); given that commit point, the
*location* of `r*` follows from the kinematics exactly as in §4.1. What this
sweep establishes that the oracle cannot is the dissociation itself on a real
judge: the same model, making the same frame-by-frame decisions, clears every
in-window decision below the boundary and none above it, with nothing varied
but `D`.

**Early commitments rescued by delay.** 9/72 episodes commit early (`x = 8.10–8.24`, before
the window opens, excluded from the timing fit above).
At `D ≤ 8` every such episode fails, landing short. In the band `D = 15–24`
(`r = 0.97–1.56`), *every* early episode **clears** (5/5): the delay pushes the
too-early takeoff into the window. Past `r ≈ 1.1` the *only* surviving episodes
began with early commits. By `r = 2.01` the delay overshoots even the early
takeoff and the rescue band closes. The two failure axes do not merely
dissociate — on opposite sides of the boundary they *compensate*, which is only
visible because the apparatus labels each decision in- or out-of-window.

### 4.3 A frame-by-frame judge is a first-passage process — Fig. `fig_firstpassage.png`

The commit rule above is not a prompt-engineering detail; the structure of the
task forces it. A frame-by-frame controller is consulted on every approach
frame, and the episode is decided by the *first* JUMP it commits to, so any
per-frame false-positive rate compounds over the approach. With a per-frame
false-JUMP rate `p` over the `N ≈ 90` frames before the window, a single-JUMP
commit rule fires somewhere early with probability `1 − (1−p)^N`: **60% at
`p = 1%` and 84% at `p = 2%`**, the rates we measured for earlier prompt
versions far from the pit. Under the same independent-error assumption the
two-consecutive rule fires with probability 0.9% and 3.4% respectively (exact
two-state chain). A single-frame accuracy battery — the standard way to
evaluate a VLM judge — scores a 1% false-positive rate as 99% accuracy and
cannot see this. The final judge's own battery shows the residual: its only
pre-window JUMPs are in the tile before the window (`x = 8.10–8.24`), and
committing there requires two consecutive misfires, which is what the sweep's
9/72 early episodes are. Its unanimous JUMP from `x = 8.87`, one frame before
the window opens, is converted by the commit rule into a commit at 8.94, inside
the window. The residual errors are not independent across frames — they
cluster where the floor sliver below the pit becomes thin — so the
independent-error curves are an idealization; the mechanism is not. Any
deployment of a VLM as a per-frame trigger needs a commit rule or an
equivalent, and needs to be evaluated per episode, not per frame.

### 4.4 The commit point is nearly deterministic

The sweep's in-window decisions commit at `x = 8.94` in 51/72 episodes and at
`x = 9.01` in 12 — within one tick of each other across 63 episodes and six
seeds, with the judge's own sampling stochasticity (adaptive thinking at high
effort) in the loop. We expected a noisy psychometric curve and got a
near-step. Two readings. The optimistic one: on a rendered depth cue with a
pixel-sharp onset, a frontier VLM's judgment is effectively deterministic at
the tick scale, so in a deployment like this one timing failures are failures
of latency, not of judgment variance — the clean separation this paper's
framing assumes. The cautious one: the judge was tuned to this cue, and its
one-tick lead (answering "black" at 8.94, before the region literally reaches
the bottom edge at 9.01) shows it is reading a thinning sliver of floor rather
than the edge itself. A cue without a sharp onset would presumably spread the
commit point, and that spread is the quantity a real-time deployment needs to
know, because it sets how much of the window is left after the commit.
Measuring it on weaker cues (fog) and weaker judges is the obvious next
experiment.

### 4.5 Equal scores in clear weather and fog — Fig. `fig_realmodel_fog.png`

The single-frame battery of §4.9 says fog costs the cue-prompted Sonnet
nothing per frame. The §4.2 judge's own battery under fog (108 approach frames
× 3 samples at high effort) says it costs
something per approach: the judge still fires on every in-window frame, but it
also fires early more often — isolated JUMPs at `x = 8.38`, 8.73 and 8.80, a
far-field false JUMP at `x = 2.85` (1/3), and two in-window frames that were
not unanimous. We therefore repeated the §4.2 sweep at fog 1: same judge, same
prompt, same 12 delays × 6 seeds (72 episodes; 6,597 judged frames, 6,669
vision calls), with
nothing changed but the renderer's fog.

**The commit point spreads.** In clear weather 63/72 commits sat at `x = 8.94`
or 9.01, inside the window. Under fog the commits spread over five ticks —
8.80 (11), 8.87 (24), 8.94 (19), 9.01 (17), 9.08 (1) — and **35/72 land before
the window opens**, against 9/72 in clear weather. This is the perception
failure in closed loop: the same prompt reads the thinning sliver of floor
less reliably when fog lowers its contrast, and the judge fires a frame or two
early about half the time. It is also the commit-point spread that §4.4 asked
for, obtained by weakening the cue rather than the judge.

**The timing boundary does not move.** Among in-window commits the law is as
sharp as before: **19/19 clear through `r = 0.97` and 0/18 from `r = 1.04`
on**; the logistic fit gives `r* = 1.01` (clear weather: 1.05). The small shift
is the commit-offset term of the Discussion: the fog judge's in-window commits
at `D = 16` sat at 9.01 and 9.08 rather than 8.94, so less of the window was
left and the same delay overshot. Across both sweeps every one of the 144
episodes obeys a single rule — it clears iff the takeoff lands inside the
window extended by the same-tick tolerance, `w_lo ≤ x_commit + v·D ≤ 10.06` —
so the judge's entire contribution to the outcome is where it commits.

**The axes compensate at scale.** 22 of the 35 early commits clear: 21 with
`4 ≤ D ≤ 17`, where the delay carries an 8.80 or 8.87 takeoff into the window,
and one 8.80 commit at `D = 18` that lands exactly on the tolerance edge. Below the boundary early commitments are invisible (21/21 early
commits in that band clear, exactly like the correct decisions), and at
`D = 17` (`r = 1.10`) the only four clears in six episodes come from early commitments.
**Both sweeps clear exactly 41/72.** In clear weather that is 36 correct
decisions plus 5 rescued early commits; under fog it is 19 plus 22. An aggregate
success rate cannot tell these apart. Pooling all 72 fog episodes into one
logistic fit even produces the smooth psychometric curve a benchmark would
report (`r* = 1.07`, slope 14, against slope 409 for the in-window fit) — a
curve that describes the mixture of correct and early commits, not the judge.

**When can scores coincide?** Assuming the commit distribution is stable
across delays, the chance of clearing is $F(x_{hi}-vD)-F((w_{lo}-vD)^-)$.
The left limit includes mass exactly at the lower endpoint. The area over
all real delays is $(x_{hi}-w_{lo})/v$ for certain commitment. On our uneven
nonnegative grid there is no such guarantee. Reweighting the observed
commits gives 41.8 and 41.3 expected clears. The independent offline forecasts
were 42.0 and 44.7.

### 4.6 A second judge through the boundary — Fig. `fig_realmodel_haiku.png`

The sweeps above are one judge. To see which of their results belong to the
judge and which to the apparatus, we ran the §4.2 grid again with Haiku 4.5 as
the judge: same prompt, same two-consecutive commit rule, same 12 delays × 6
seeds, pit width 2, fog 0 (72 episodes; 6,468 judged frames, 6,540 calls). Haiku predates adaptive
thinking, so it runs with a 2k-token thinking budget; its per-episode mean
latency is 2.6 s. On the 108-frame battery it is a worse judge than Sonnet in
the ways §4.9 predicts: it fires on every in-window frame except the first
(`x = 8.94`, 0/3), and it fires early on scattered far-field frames
(`x = 5.02, 6.49 (2/3), 7.12, 7.40, 8.66`) where Sonnet's rate was zero.

**The step moves by exactly its commit offset.** Haiku commits at `x = 9.08`
in 57/72 episodes, two ticks later than Sonnet's 8.94 (51/72), and its
in-window boundary moves by exactly those two ticks: in-window commits clear
**24/24 through `D = 14` (`r = 0.91`), 1/6 at `D = 15` and 0/31 from
`D = 16`**; the logistic fit gives `r* = 0.96` against Sonnet's 1.05. At
`D = 14` all six takeoffs land at `x = 10.06`, on the same-tick tolerance; at
`D = 15` the five from 9.08 land at 10.13 and fall, and the one from 9.01
lands at 10.06 and clears. This is the commit-offset term of the Discussion
measured directly, `r* = (x_hi − x_c)/W`: a judge that commits two ticks later
has a cliff two ticks earlier. The transition is a step for Haiku as it was
for Sonnet, and every one of its 72 episodes obeys the same rule, cleared iff
`w_lo ≤ x_c + v·D ≤ 10.06`.

**Rescues.** Ten of Haiku's 11 early jumps failed at their assigned delays.
The one at 8.73 cleared at D = 17. A different pairing could have rescued
some of the ten, since 7.26 + 0.07 × 24 = 8.94. Haiku cleared 26/72.
Reweighting its own commits gives 27.1, compared with the offline forecast of 30.

**A third judge, from a second vendor (Fig. `fig_realmodel_gpt.png`).** Both
judges above are Claude models. We ran the same grid with OpenAI's GPT-6.2 Sol
at reasoning effort high: same prompt, same frames, same two-consecutive commit
rule, the only change being the API the image and prompt are sent to
(`judge_api.py`). Its 108-frame battery (× 3) is the cleanest of the three:
JUMP on 0/3 at every frame through `x = 8.94` and 3/3 at every frame from
`x = 9.01`, no JUMP before the window where Sonnet's battery has 3 and Haiku's
6. From that battery we recorded a forecast before the sweep (`PREDICTIONS.md`,
2026-12-17): every commit at `x = 9.08`, at most 2 early; 6/6 through `D = 14`
and 0/6 from `D = 15`; 30 of 72; `r*` between 0.91 and 0.97; and no
deliberation stall. The sweep (72 episodes, 6,768 judged frames, no retries) is
that forecast exactly. All **72/72 commits are at `x = 9.08`**, Haiku's modal
commit, two ticks after Sonnet's; the judge clears **6/6 at each delay through
`D = 14` (`r = 0.91`) and 0/6 at each delay from `D = 15` (`r = 0.97`)**,
30/72, with `r* = 0.94`; all 72 episodes obey the landing rule. Its logged actions matched cue onset on all 6,768 frames. It waited at 8.94
in every episode, giving 72 disagreements with the nominal takeoff label.

The commit-offset law therefore holds for a judge from a second
vendor, with the cliff where its commit puts it, `(x_hi − x_c)/W = 0.91` plus
the tick grid.

| judge | modal commit | early commits | cleared | `r*` |
|---|---|---|---|---|
| Sonnet 4.6 | 8.94 (51/72) | 9 | 41/72 | 1.05 |
| Haiku 4.5 | 9.08 (57/72) | 11 | 26/72 | 0.96 |
| GPT-6.2 Sol | 9.08 (72/72) | 0 | 30/72 | 0.94 |

The stall does not carry over. GPT-6.2 Sol's latency is flat across the
approach: a median 1.10 s on frames before `x = 8.0` and 1.12 s on the frames
from `x = 8.80` to 9.01 (90th percentile 1.54 s; 1 of 288 calls over 10 s),
where the Sonnet judge takes 10–32 s. It also spends almost nothing
deliberating, about 7 output tokens per call in the battery. So on this task
there is a judge that is consistent in following the cue with stable latency, and
the stall of §4.8, with its trade against misjudgment at low effort, is a
property of how the Sonnet judge reaches its answer, not of the frames or the
task. We did not run a clock sweep for this judge; with a flat 1.1 s latency
the arithmetic of §4.8 predicts its real-time boundary from the commit rule
alone.

**Vendor or generation: eight judges on one battery (Fig.
`fig_generations.png`).** GPT-6.2 Sol differs from the Sonnet judge in vendor
and in age: it was released nine months later. To separate the two we ran the
pit battery, not the sweep, on eight judges: three Sonnets (4.6, 5, 5.5), two
Haikus (4.5, 5.5) and three GPTs (5.2, 5.6 Sol, 6.2 Sol), each on the 108
approach frames with three calls per frame and ten on the nine frames from
`x = 8.59` to `9.15` (387 calls), recording seconds and reasoning tokens per
call. We ran it twice. The first run was exploratory, and the measure we had
fixed for it, taken from the sweeps, turned out to straddle the flip, where
every judge is fast again. We then fixed the band `x = 8.59` to `8.87` (the
five ten-sample frames before any judge flips, 50 calls) and a range for every
judge in `PREDICTIONS.md`, and ran all eight again. The table is that second
run; 39 of its 40 predicted cells fell in range, and the first run's medians
are within 0.4 s of it in every cell.

| judge | released | flips at | stray | far, pre (s) | over 10 s | reasoning | forecast (sweep) |
|---|---|---|---|---|---|---|---|
| Sonnet 4.6 | Feb 2026 | 8.94 | 9 | 2.8, 7.7 | 16/50 | 90, 283 | 41.0 (41) |
| Sonnet 5 | Jun 2026 | 9.01 | 12 | 0.9, 2.2 | 0/50 | 0, 55 | 30.7 |
| Sonnet 5.5 | Sep 2026 | 9.01 | 0 | 1.1, 1.4 | 0/50 | 0, 0 | 30.0 |
| Haiku 4.5 | Oct 2025 | 9.01 | 7 | 2.0, 2.4 | 0/50 | 140, 167 | 25.6 (26) |
| Haiku 5.5 | Oct 2026 | 9.01 | 0 | 1.6, 1.9 | 0/50 | 82, 106 | 30.0 |
| GPT-5.2 | Dec 2025 | 8.94 | 0 | 1.4, 2.0 | 0/50 | 38, 80 | 36.0 |
| GPT-5.6 Sol | Jul 2026 | 9.01 | 0 | 1.2, 1.3 | 0/50 | 25, 33 | 30.0 |
| GPT-6.2 Sol | Nov 2026 | 9.01 | 0 | 1.0, 1.0 | 0/50 | 0, 0 | 30.0 (30) |

*Flips at*: first frame every call answers JUMP on; the window opens at
`x = 8.921`. *Stray*: JUMP answers among the 308 calls before the window.
*Far*, *pre*: median seconds per call on `x < 8.0` and on `x = 8.59` to
`8.87`. *Reasoning*: median reasoning tokens per call in the same two bands.
*Forecast*: episodes of 72 the delay sweep would clear, from this battery
alone, with the sweep's count where one was run.

The stall is neither vendor's. It is Sonnet 4.6's: a median 7.7 s on the
frames before the flip against 2.8 s far from it, 44 of 50 calls over 5 s and
16 over 10 s, and slower still on the three-sample frames from `x = 8.0` to
`8.3`, where the clock sweep found it (§4.8). Sonnet 5 shows a smaller version
(2.2 s against 0.9 s, nothing over 10 s on the band) and Sonnet 5.5 none.
Haiku 4.5 and GPT-5.2, both older than Sonnet 4.6, do not have it either, so
it is not simply a matter of age. What does follow the release order, in
every family, is how much the judge reasons on those frames: a median 283, 55
and 0 tokens for the three Sonnets, 167 and 106 for the Haikus, 80, 33 and 0
for the GPTs. The newest judge from each vendor answers this task without
reasoning at all.

The token counts also say what the stall is. Over Sonnet 4.6's 387 calls,
seconds = 0.51 + 0.022 × output tokens with correlation 0.995 (0.57, 0.022 and
0.994 in the first run): the slow calls are long ones, up to 1,252 reasoning
tokens against 90 on an ordinary frame, at the same 22 ms per token. The stall
is reasoning volume and nothing else. The summarized thinking the API returns
shows the same thing from the inside. On the slow frames Sonnet 4.6 goes back
and forth over whether a thin strip at the bottom edge is tiles; Sonnet 5.5
and Haiku 5.5, on the same frames, name the pixel rows the strip occupies and
answer.

The table's last columns carry a second result. Five judges, Sonnet 5,
Sonnet 5.5, Haiku 5.5, GPT-5.6 Sol and GPT-6.2 Sol, give the same answer on
every frame from the window on: WAIT at `x = 8.94`, the first frame inside it,
and JUMP from `9.01`, which is where the prompt's cue (black touching the
bottom border) is literally true. Four of them gave no JUMP before the window
in 308 calls. Their batteries all forecast 30 of 72, the score GPT-6.2 Sol
got. Two older judges flip a frame earlier and are forecast
higher: GPT-5.2 at 36, and Sonnet 4.6, which also answers JUMP on 5 of 10
calls a frame before the window, at 41, its sweep's score. Across these
releases the judges have become faster, more exact and more alike, and the
exact reading of the cue is the later one. The forecasts for the five judges
without sweeps are forecasts; §4.7 is the evidence that such forecasts land
within a few episodes.

A larger model changes none of this. Run once on the same battery, outside the
two runs above and with no prediction recorded, Anthropic's two larger current
models give the same answers as those five on every frame: Opus 5.5 in a
median 1.8 s with 47 reasoning tokens per call, Fable 5.2 in 0.8 s with 105
reasoning tokens across all 387 calls, the fastest of the ten. Neither slows
before the flip (1.6 s and 0.8 s on the band), neither gave a JUMP before the
window, and both are forecast at 30. On this task there is nothing left for a
more capable judge to see; what limits the score is when the cue becomes true.

### 4.7 The same judge on a second scene — Fig. `fig_aim_real.png`

Everything above is one scene. To see whether the commit-offset account
survives a change of scene with the judge held fixed, we rendered the aiming
task of Appendix A as a first-person view: the player turns in place at
`ω = 0.01` rad/tick, a crosshair line runs down the center of the frame, and
one target tile in the far wall subtends `2h = 0.1176` rad, so the window is
11.76 ticks wide and ticks 45–55 of the sweep are inside it. The single action
is FIRE, applied `D` ticks after the commit, and `r = ω·D / 2h`. The judge is
Sonnet 4.6 at high effort with the same two-consecutive commit rule; only the
prompt changes, to name this scene's cue (FIRE iff the target shows on both
sides of the line). On the scene's 68-frame battery (× 3 samples) it is
unanimous on ticks 48–54, late on the first in-window frames (tick 45: 0/3; 46
and 47: 2/3) and fires on one pre-window frame (tick 44: 2/3). The grid is 12
delays × 6 seeds, `D ∈ {0..14}`, `r` from 0 to 1.19 (72 episodes; 3,528 judged
frames).

**Every commit is in the window, but not at its edge.** All 72 episodes commit
inside the window and none early. The commit point spreads over five ticks:
tick 49 in 33 episodes, 48 in 20, 47 in 9, 46 in 6 and 45 in 4, that is, 0.9 to
4.9 ticks past the near edge, with the mode 4.9 ticks in (`δ = 0.41` of the
window). On the pit the same judge committed at the leading edge (`δ ≈ 0.02`).
The oracle on this scene fires at tick 45 and hits through `D = 10`
(`r = 0.85`), missing from `D = 11` (`r = 0.94`).

**The cliff sits where the commit offset puts it.** The judge hits **30/30
through `D = 6` (`r = 0.51`), 5/6 at `D = 7`, 2/6 at `D = 8` and 0/30 from
`D = 9` (`r = 0.77`)**; the logistic fit gives `r* = 0.65` against 1.05 for the
same judge on the pit. The modal commit predicts a cliff at `1 − δ = 0.59`, and
commits from tick 49 do hit at `D = 6` (`r = 0.51`) and miss at `D = 7`
(`r = 0.60`). The two intermediate cells are the commit spread and nothing
else: a commit at tick `t` hits iff `t + D ≤ 55`, so the one miss at `D = 7` is
the episode that committed at tick 49, and the two hits at `D = 8` are the
episodes that committed at ticks 46 and 47. All 72 episodes obey that rule,
which is `w_lo ≤ x_c + ω·D ≤ w_hi` in ticks, and the sweep equation of §4.5 on
the commit distribution predicts 36.0 hits against the 37 observed. Here the
commit varies *within* the window, so the pooled transition is graded over two
delays where the pit's was a step; each episode is still deterministic given
its commit.

| `D` | 0 | 2 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `r` | 0.00 | 0.17 | 0.34 | 0.43 | 0.51 | 0.60 | 0.68 | 0.77 | 0.85 | 0.94 | 1.02 | 1.19 |
| hits | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 5/6 | 2/6 | 0/6 | 0/6 | 0/6 | 0/6 | 0/6 |

**A forecast during data collection.** The delay grid was
laid out around a predicted cliff "near `D ≈ 8` (`r ≈ 0.7`)", read off the
68-frame battery and committed with the sweep driver when only 20 episodes
existed, all at `D ≤ 5`. The following point forecast is retrospective. Under the
two-consecutive rule, and assuming answers on different frames are independent,
the battery's per-frame FIRE rates give a commit distribution
(`analyze.commit_first_passage`): tick 47 with probability 0.44, 48 with 0.22,
49 with 0.33, mean 47.9 against the 48.0 observed. Through the landing rule
that is 36.7 hits on this grid against 37 observed, with 4.0 and 2.7 of 6 at
`D = 7` and 8 against 5 and 2. What it misses is the spread: it gives no weight
to commits on ticks 45 and 46, where 10 of the 72 fell, because three samples
saw no FIRE on tick 45. The table repeats the exercise for every
injected-delay sweep in the paper. Three samples miss rare early actions. More calls recover some of the spread.

A dense battery on
this scene (30 samples on each of ticks 40–57, 540 calls) expects 3.6, 9.0,
16.0, 21.7 and 21.8 of 72 commits on ticks 45–49 against 4, 6, 9, 20 and 33
observed, and 37.9 hits against 37. Tick 49 saw 33 commits in place of 21.8 expected. This comparison is descriptive
because rates are estimated and one expected cell count falls below five.

| sweep | modal commit tick (battery / sweep) | early commits (battery / sweep) | cleared of 72 (battery / sweep) |
|---|---|---|---|
| Sonnet 4.6, pit, clear (§4.2) | 91 / 91 | 0 / 9 | 42.0 / 41 |
| Sonnet 4.6, pit, fog 1 (§4.5) | 89 / 90 | 48 / 35 | 44.7 / 41 |
| Haiku 4.5, pit, clear (§4.6) | 93 / 93 | 0 / 11 | 30.0 / 26 |
| GPT-6.2 Sol, pit, clear (§4.6) | 93 / 93 | 0 / 0 | 30.0 / 30 |
| Sonnet 4.6, aiming scene | 47 / 49 | 0 / 0 | 36.7 / 37 |
| Sonnet 4.6, aiming scene, 2-tile target | 43 / 43 | 0 / 0 | 54.0 / 55 |
| Sonnet 4.6, aiming scene, 3-tile target | 37 / 37 | 0 / 0 | 62.0 / 64 |

(Each sweep predicted from its judge's offline battery alone: three samples per
frame, two-consecutive commit rule, independent frames. Pit ticks 91 and 93 are
`x = 8.94` and 9.08. The last two rows are the two- and three-tile targets
taken up at the end of this section; their predictions were committed before
their sweeps.)

**The judge deliberates on the same kind of frame.** The sweep is blocking, so
latency costs nothing in it, but every call's latency was logged, and it is not
flat. On ticks 0–29 the judge answers in a median 3.7 s and 0.1% of calls
exceed 10 s. On ticks 43–47, the two frames before the window and its first
three, the median is 11.7 s, the 90th percentile 21.3 s and the maximum 27.9 s,
and 71% of calls exceed 10 s; on ticks 48–49, where the battery is unanimous,
it is back to 4.8 s. Those five frames are 9.6% of the calls and 24.6% of the
thinking time, and they are the frames the battery is split on (tick 44: 2/3;
45: 0/3; 46 and 47: 2/3). The two halves of the sweep were run a month apart
and agree (medians 11.5 and 11.9 s on those ticks). This is the deliberation
stall of §4.8, found here without a clock sweep and on a different scene with a
different prompt: the judge is slowest where its answer is least certain, and
on this scene three of those frames are inside the window. (Latencies are over
3,516 judged frames; 12 calls above the client's 60 s timeout went through a
retry and are excluded.)

The judge did not get worse on this scene: every one of its 72 commits would
have hit with no delay. It got later, by four ticks at the mode, and four ticks
is a third of this window. A change of scene and prompt moved `δ` from 0.02 to
0.41 and the cliff from `r ≈ 1` to 0.65 with no change to the model or the
commit rule.

**The lateness is a number of ticks, not a fraction of the window.** One
target width leaves open what those 4.9 ticks are. If the judge waits a fixed
number of ticks after the target reaches the line, a wider target makes `δ`
smaller and moves the cliff out; if it waits for a fixed fraction of the
target to cross, `δ` stays 0.41 and the cliff stays near `r = 0.59`. We
widened the target to two tiles (`2h = 0.2342` rad, a 23.42-tick window, ticks
39–61) with the prompt unchanged, ran the three-sample battery (258 calls),
and committed a prediction to the repository before the sweep
(`PREDICTIONS.md`, 2026-11-21): a commit on tick 43, 4.7 ticks in
(`δ = 0.20`); 6/6 through `D = 18` (`r = 0.77`) and 0/6 from `D = 19`
(`r = 0.81`); 54 hits of 72; `r*` between 0.75 and 0.82. A cliff at or below
`D = 15` (`r = 0.64`) was named there as the outcome that would favor the
fixed fraction. The sweep (12 delays × 6 seeds; 3,148 judged frames) has all
72 commits in the window: tick 43 in 58 episodes, 42 in 9, 41 in 4 and 40 in
1.

| `D` | 0 | 8 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 22 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `r` | 0.00 | 0.34 | 0.51 | 0.56 | 0.60 | 0.64 | 0.68 | 0.73 | 0.77 | 0.81 | 0.85 | 0.94 |
| predicted | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 0/6 | 0/6 | 0/6 |
| hits | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 1/6 | 0/6 | 0/6 |

The judge hits **6/6 at each of the nine delays through `D = 18`, 1/6 at
`D = 19` and 0/12 beyond**, 55 of 72, and the fit gives `r* = 0.81`. The one
hit at `D = 19` is the episode that committed on tick 42; all 72 episodes obey
hit iff `39 ≤ t + D ≤ 61`, and the sweep equation on the commit distribution
predicts 55.6. The modal commit is 4.7 ticks past the near edge on the
two-tile target against 4.9 on the one-tile target, while `δ` halves from 0.41
to 0.20 and the cliff moves from 0.65 to 0.81. The prediction was wrong
in one respect: we expected the closed loop to spread later than the battery,
as it did at width 1, and all 14 off-mode commits are earlier, on frames where
the battery saw one FIRE in nine samples (ticks 39–41). The stall moved with
the window. The median call takes 13.8 s on ticks 40–41, two in-window frames
the battery mostly does not fire on (1/3 and 0/3), with 77% of calls over 10 s
and a maximum of 29.7 s, against 3.7 s on ticks 0–29 and 5.5 s on ticks 42–43.
(Four calls above the 60 s timeout, all on ticks 30–39, are excluded.)

Two widths separate the two readings; they do not show the offset is constant.
A three-tile target (`2h = 0.3494` rad, a 34.94-tick window, ticks 33–67)
tests that, again with the prompt unchanged and a prediction committed first
(`PREDICTIONS.md`, 2026-12-11, from a 309-call battery): modal commit on tick
37, 4.5 ticks in (`δ = 0.13`); 6/6 at each of the ten delays through `D = 30`
(`r = 0.86`), 1 to 3 of 6 at `D = 31`, 0/6 at `D = 33`; `r*` between 0.85 and
0.90. A modal commit on tick 39 or later, or any miss at `D ≤ 28`, was named
as the outcome that would mean the offset grows with the target. The sweep (12
delays × 6 seeds; 2,729 judged frames) has all 72 commits in the window: tick
37 in 48 episodes, 36 in 16, 38 in 7 and 39 in 1.

| `D` | 0 | 12 | 18 | 20 | 22 | 24 | 26 | 28 | 29 | 30 | 31 | 33 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `r` | 0.00 | 0.34 | 0.52 | 0.57 | 0.63 | 0.69 | 0.74 | 0.80 | 0.83 | 0.86 | 0.89 | 0.94 |
| predicted | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 1–3/6 | 0/6 |
| hits | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 4/6 | 0/6 |

The judge hits **6/6 at each of the ten delays through `D = 30`, 4/6 at
`D = 31` and 0/6 at `D = 33`**, 64 of 72, with `r* = 0.89`, and all 72 episodes
obey hit iff `33 ≤ t + D ≤ 67` (Fig. `fig_aim_width.png`). Across the three
widths the window goes from 11.76 to 34.94 ticks and the modal commit from 4.9
to 4.7 to 4.5 ticks past the near edge; it is the fifth in-window tick every
time (ticks 49, 43 and 37, with the window opening on 45, 39 and 33). So `δ`
falls as `1/W`, 0.41, 0.20, 0.13, and the cliff moves out, 0.65, 0.81, 0.89:
for this judge the cost of committing late is a fixed number of ticks, and how
much of the real-time budget that takes depends on how long the window is. The
prediction missed on the spread again. It allowed no commit later than tick 37
and there were eight; with four of the six `D = 31` episodes committing on
tick 36, that cell came out 4/6 and the total one above the predicted 61 to
63. The off-mode commits ran later than the battery at width 1, earlier at
width 2 and both ways here, so a three-sample battery fixes the mode and not
the direction of the spread. The stall is here too, on the frames before the
battery turns unanimous at tick 36: the median call takes 9.6 and 11.7 s on
ticks 34 and 35 (57% over 10 s, maximum 27.6 s) against 3.2 s on ticks 0–29
and 4.3 s on ticks 38–39. (Thirteen calls above the 60 s timeout are
excluded.)

### 4.8 When response time changes the next observation — Fig. `fig_clock.png`

Every sweep above injects the delay; the judge's real latency enters only
through the placement of §4.10. Here we remove the knob. The same judge runs
in an emulated real-time loop, and the only thing swept is how fast the world
moves while it thinks. Each decision's measured wall-clock latency `L` is
applied as its own delay of `max(1, round(L/τ))` ticks, where `τ` is the clock period
(seconds of wall-clock per sim tick), and the judge is not shown another frame
until it has answered. That is what a real-time loop running at `τ` per tick
does, replayed in sim time so the sim stays deterministic and every call's
latency is logged (retries are logged too; there were none). We swept `τ` from
the sim's native 1/60 s, the regime §4.10 places models in, to 4 s per tick,
which approaches blocking mode: 12 clock periods × 6 seeds, 72 episodes, 1,948
vision calls, pit width 2, fog 0, the §4.2 judge unchanged (cue prompt, high
effort, two-consecutive commit rule).

**Constant sampling.** Two positive answers require two response intervals plus
the phase of the next sample. On the nominal r scale the execution interval
gives a reference band of 0.35–0.53. Variable calls need not follow that bound.

| τ (s/tick) | window (s) | high: calls/ep | n | r | cleared | low: calls/ep | n | r | cleared |
|---|---|---|---|---|---|---|---|---|---|
| 1/60 | 0.3 | 1 | 168 | 10.91 | 0/6 | 2 | 63.25 | 4.11 | 0/6 |
| 0.1 | 1.6 | 4 | 28.75 | 1.87 | 0/6 | 11 | 10 | 0.65 | 3/6 |
| 0.2 | 3.3 | 7 | 14 | 0.91 | 0/6 | 20 | 5 | 0.32 | 4/6 |
| 0.3 | 4.9 | 10 | 9 | 0.58 | 0/6 | 27 | 3 | 0.19 | 1/6 |
| 0.4 | 6.5 | 14 | 7 | 0.45 | 0/6 | 36 | 2 | 0.13 | 0/6 |
| 0.5 | 8.1 | 16 | 5 | 0.32 | 2/6 | 40 | 2 | 0.13 | 0/6 |
| 0.6 | 9.8 | 17 | 5 | 0.32 | 3/6 | 47 | 2 | 0.13 | 0/6 |
| 0.8 | 13.0 | 26 | 3 | 0.19 | 5/6 | 71 | 1 | 0.06 | 0/6 |
| 1.0 | 16.3 | 32 | 3 | 0.19 | 3/6 | 78 | 1 | 0.06 | 0/6 |
| 1.5 | 24.4 | 41 | 2 | 0.13 | 6/6 | 78 | 1 | 0.06 | 0/6 |
| 2.0 | 32.5 | 73 | 1 | 0.06 | 6/6 | 79 | 1 | 0.06 | 0/6 |
| 4.0 | 65.1 | 84 | 1 | 0.06 | 6/6 | 80 | 1 | 0.06 | 0/6 |

(`τ` is the wall-clock period of one sim tick; the window is open for `16.3·τ`
seconds of wall-clock; `n` is the median emulated delay in ticks; "high" is the
§4.2 judge, "low" the same prompt at low effort; six seeds per cell.)

**Observed transition.** High effort cleared 0/30 through 0.4 seconds per tick,
then 13/24 at 0.5 to 1.0 seconds per tick and 18/18 from 1.5 seconds onward.

**The deliberation stall.** Between those regimes, `τ = 0.5` to 1.0 s, the
judge clears 13/24, and 10 of the 11 failures are one event. Per-call latency
is not a constant of the model (figure, right panel). Outside
`x ∈ [7.9, 8.4]` the 1,878 calls have median 2.6 s and 90th percentile 3.4 s;
the 70 calls on frames in `[7.9, 8.4]` have median 13.6 s, 90th percentile
25.9 s and maximum 32.4 s, and 47 of them exceed 10 s against 12 of 1,878
elsewhere. Those are the frames where the pit's black band approaches, but
does not yet touch, the bottom edge — the hardest discrimination the prompt
asks for. Three probe calls on the `x = 8.10` frame returned 273–722 output
tokens in 6.6–16.2 s with stop reason `end_turn`, against 107–124 tokens in
2.4–2.9 s at `x = 8.94`: adaptive thinking deliberates on the ambiguous frame
and finishes on its own, well short of the token cap. In blocking mode that
costs patience. In real time the agent keeps walking: at `τ = 1` s the window
is 16 s of wall-clock and a 30 s deliberation on the 8.1 frame carries the
agent from 8.1 to past the pit's edge before it answers. Ten of the eleven
failures between `τ = 0.5` and 1.0 s contain such a call (≥ 10 s on a frame
in `[7.9, 8.4]`), after which the next sample is at `x ≥ 9.85` or in the pit.
The judge is not wrong on those episodes — in-window frames drew JUMP on 96/96
calls across the sweep — it is late because it was careful, on exactly the
frame before the decision.

The real-time budget is therefore set by the longest latency on the approach,
not the median, and the longest one falls on the frame the judge finds
hardest, which is the one just before the window opens. A table of median
latencies understates a real-time `r` by the ratio of the deliberation to the
median, here about 5×.

**Taking the deliberation away.** If the stall is the price of care, a less
careful judge should not stall. We ran the same sweep with the same prompt at
low effort (72 episodes, 3,416 calls; table right, red in the figure). The
stall is gone: latency is 1.0 s at the median everywhere, 1.3 s at the 90th
percentile, and the maximum on the `[7.9, 8.4]` frames is 2.5 s. So is the
judgment. In-window frames still draw JUMP (18/18), but on the frames between
`x = 7.5` and the window's edge the low-effort judge answers JUMP 54% of the
time (233/429; on `x ∈ [8.0, 8.5)`, 122/128), against 7.6% for the high-effort
judge on the same frames. The frames that stall the careful judge are the
frames that fool the fast one. With a 54% false-JUMP rate on the approach band
and a two-consecutive commit rule, §4.3 says the judge commits early almost
surely once it gets more than a handful of looks at that band, and it does:
58/72 episodes commit before the window, every episode at `τ ≥ 0.4` s, and the
sweep clears **8/72**. The two-state chain with the band rate and the band's
calls per episode predicts 48 early commits; the residual is clustering within
the band (36/36 JUMPs at `x ≈ 8.25`), the dependence the first-passage model
assumes away. The only clears are at `τ = 0.1–0.3` s (8/18), where the clock
is fast enough that the judge sees the band only two to four times and slow
enough that its 1 s latency fits the window (`r = 0.2–0.65`): a narrow band
where the first-passage term and the timing term, which pull in opposite
directions as the clock changes, both happen to be survivable. Effort does not
move the judge along the timing axis; it trades the stall for the
first-passage failure, and in real time neither judge is viable at the native
clock. That trade is this judge's. GPT-6.2 Sol on the same frames (§4.6)
answers in a median 1.1 s with no early commits.

### 4.9 Perception axis — Fig. `fig_perception_v2.png`

Does a vision model judge this jump from a single frame? We measured it
through the API, blind, on a balanced battery. For each fog level we render
100 standing frames at pit width 2 — 50 at distinct out-of-window positions
(`x = 6.00–8.85`) and 50 inside the window (`x = 8.93–9.99`) — shuffle them
into neutral names with a fixed seed, and show each alone (no coordinates,
window, or labels) to three hosted models and one local open model, which
answer JUMP or WAIT; each
answer is scored against the sim's `in_window` label, so chance on this set is
50%. We ran two prompts. The *neutral* prompt describes the task (auto-walking
toward a pit you must jump, too early lands short, too late walks in) and says
nothing about what the pit looks like or where in the frame to look. The *cue*
prompt is the §4.2 judge's: it tells the model to read the strip touching the
bottom border of the frame and answer tiles or black. Sonnet 4.6 and Opus 4.8
run adaptive thinking at medium effort; Haiku 4.5 predates adaptive thinking
and runs with a 2k-token thinking budget; Qwen2.5-VL 7B runs locally through
Ollama with no thinking. 1,600 calls in all.

| Model | Neutral, clear | Neutral, fog | Cue, clear | Cue, fog |
|---|---|---|---|---|
| Haiku 4.5 | 52% | 48% | **97%** | 68% |
| Sonnet 4.6 | 50% | 50% | **91%** | 93% |
| Opus 4.8 | 49% | 50% | **99%** | 94% |
| Qwen2.5-VL 7B (local) | 50% | 50% | 50% | 50% |

(n = 100 per cell; Wilson 95% intervals are ±5–10 points at the extremes and
±10 at chance.)

Four things fall out. **(1) Unprompted, no model judges the cue at all.** With
the neutral prompt every model is at chance at both fog levels; Sonnet and
Opus answered WAIT on 199 of 200 frames each without engaging extended
thinking, Qwen on all 200, and Haiku's JUMPs are scattered across the
approach. **(2) Told
where to look, every model judges it, including the smallest.** The cue prompt
lifts clear-weather accuracy to 97% (Haiku), 91% (Sonnet) and 99% (Opus); each
contrast with the neutral prompt is Fisher exact p < 1e-9. **(3) Fog degrades
the cued judgment where the model is weakest, not where it is strongest.**
Haiku falls from 97% to 68% (p = 3.5e-8), missing 30 of 50 in-window frames;
Opus from 99% to 94% (p = 0.12); Sonnet is unchanged (91% vs. 93%, p = 0.8),
its clear-weather errors being false JUMPs in the tile before the window
(`x = 7.98–8.73`, 9/50 at medium effort) rather than misses. The capability
ordering is visible only under fog and only with the cue. **(4) The local 7B
model never judges it.** Qwen2.5-VL answered WAIT on every neutral frame and
JUMP on every cue frame, clear or fog; under the cue prompt it echoed the
prompt's first line verbatim instead of answering it, then emitted JUMP. Both
arms are a constant answer, so both sit at exactly 50% on the balanced set. A
model that follows the cue instruction (the hosted three) and one that cannot
(Qwen) are indistinguishable with the neutral prompt and 49 points apart with
the cue.

**Retraction of the pilot result.** An earlier draft reported, from a
10-frame-per-cell battery judged by Claude Code subagents rather than API
calls, that Opus and Sonnet read the depth cue unprompted (90% and 80%) and
collapsed to chance under fog, and called the collapse a signature of genuine
depth reading. That result does not replicate under the controlled protocol
above: unprompted, the same models are at chance in both conditions. We keep
the pilot file in the repository for the record (`perception_judgments.jsonl`)
and withdraw the claim; the subagent path evidently supplied context that a
single-frame API call does not.

This reframes the perception half of the dissociation. "Perception" of this
scene is not a fixed property of the model: it is almost entirely whether the
prompt names the cue, and once it does, capability shows up as the robustness
of that reading to fog. Both measurements are at zero delay and independent of
the timing axis. The §4.2 judge is the cue-prompted Sonnet at high effort, so
its per-frame accuracy at fog 0 is the 91% cell above with the effort raised;
§4.3 shows why a 9/50 pre-window false-JUMP rate at medium effort would be
fatal in closed loop, and §4.5 is that judge taken through the boundary under
fog.

### 4.10 Placing real models' latency on the axis — Fig. `fig_latency.png`

`r = L / T_window` places a measured decision latency on the same axis. At pit
width 2 and `v = 0.07` tiles/tick the window is open for
`T_window = (W/v)·tick = 257 ms` (tick = 1/60 s), so the calibrated boundary
corresponds to `r*·T_window ≈ 270 ms`. We timed five vision models on the same
20-frame battery, in each model's fastest single-call configuration: hosted
frontier models answer in 1–1.5 s (`r ≈ 4–6`) and local open VLMs in 8–12 s
(`r ≈ 31–47`). All five medians exceed the nominal window at this clock rate.
Increasing the duration of a tick fourfold divides the ratios by four at
fixed physics. In this configuration Haiku and Sonnet answered WAIT on
all 20 frames, Opus on 18, and the local models usually answered JUMP.
Changing the prompt or effort can affect both latency and accuracy. And each local model's first call is an order of magnitude faster
than the rest (0.4–0.6 s against 8–12 s), consistent with a warm cache; the
medians are unaffected.

| Model | Median L | r = L / window |
|---|---|---|
| Haiku 4.5 (hosted API) | 0.95 s | **≈ 4** |
| Sonnet 4.6 (hosted API) | 1.45 s | ≈ 6 |
| Opus 4.8 (hosted API) | 1.53 s | ≈ 6 |
| Qwen2.5-VL 7B (local) | 7.85 s | ≈ 31 |
| llama3.2-vision 11B (local) | 12.15 s | ≈ 47 |

### 4.11 Does stating the delay change commitment?

We ran a separate exploratory control with SmolVLM-500M-Instruct
(quantized ONNX, CPU). We scored the same 108 clear pit frames under
five prompt variants. Each frame was processed independently at a
maximum image dimension of 512 pixels. We compared the next-token logits
for jump and wait, breaking ties in favor of wait. Two consecutive jumps
trigger the action. These shorter forced-choice prompts and this local
model differ from the hosted sweeps. We exclude the pilot from the 504
episodes and the forecasting comparison.

We chose two delays with disjoint success windows. At zero delay the
agent must commit on ticks 91–107. With an 18-tick delay it must commit
on ticks 73–89. All prompts give the walking speed and the commit rule.
A asks for a jump on the visual cue with no delay information. B adds
the true delay but retains the cue instruction. C asks the agent to
anticipate the stated delay. D uses the same instruction with the two
delay values swapped. Since execution cannot change any pre-commit
image, we replayed the same C answers at the opposite actual delay to
obtain D. The eight simulator replays share five deterministic answer
sequences. They provide no independent repetitions.

All eight replays failed. A produced three isolated jump answers.
B committed on tick 21 when told zero and tick 23 when told 18, too early
in both cases. C produced just one positive answer per sequence, at tick
106 for zero and tick 25 for 18. Neither C nor D ever committed. The
primary contrast, how much earlier C commits when told 18 instead of
zero, is therefore undefined. Even with a single-answer rule, the
tick-25 action would execute at tick 43, well before the pit window.
Because the baseline also failed, this pilot cannot distinguish difficulty
with the visual task from difficulty using delay information. Testing a
judge that already clears the pit at zero delay remains necessary.

[Prompt variants, recorded margins and replay protocol](../eval/pit/realmodel/informed/README.md)

## 5. Discussion

The most informative comparison is the change in what produced the 41
successes. Fog increased early commitments, yet delay rescued enough of
them to leave the total unchanged. A test that scores only task completion
could miss a deterioration in when the policy commits. A test that scores
only frame judgments could miss the benefit of anticipating the cue.

GPT-6.2 Sol followed the prompted visual cue consistently and cleared 30/72.
Sonnet often answered JUMP before the cue appeared. Its modal commit
left two more ticks for delay and it cleared 41/72. Neither model knew
its delay. An earlier action could be purposeful anticipation, a perceptual
error, or a response to the prompt. These data cannot distinguish the
explanations. We test the effect of stating a delay separately in the local pilot.

What can a cheap battery replace? On these scenes it estimates the location
of the transition and the aggregate score. On four grids even a single
representative commit from the battery matches the full forecast's delay
error. In fog and on two aiming grids, retaining the distribution helps.
Rare early commits remain hard to predict. In particular, collecting more
answers only around the window can miss mistakes far down the approach.

The clock experiment exposes a second limit. A slow answer changes which
frame is seen next, so a forecast based on seeing every frame does not
apply directly. For Sonnet, high effort coincides with long responses on
ambiguous frames. Low effort reduces those delays but produces 58 early
commits in 72 episodes. We would report a per-delay success curve, the
commit distribution including early and missing actions, and latency by
frame alongside any aggregate score.

## 6. Limitations

- **The real-model sweeps (§4.2, §4.5, §4.6, §4.7) are three models from two
  vendors at one pit width, one of them at two fog levels and on one further
  scene at three target widths.** The three are not matched: GPT-6.2 Sol was
  released nine months after Sonnet 4.6 and thirteen after Haiku 4.5. The
  eight-judge comparison that separates vendor from generation (§4.6) is an
  offline battery, 387 calls per judge run twice, on one scene with one prompt
  at one effort setting; five of its eight scores are forecasts, not sweeps,
  and it says how these judges behave on these frames, not why they were built
  to. All three swept judges use a revised prompt (the latency-battery
  prompt elicits no JUMPs near the window from any hosted model) plus a
  two-consecutive-JUMP commit rule, developed against and validated on the
  same 108 approach frames the sweep draws from — a judge tuned to this
  scene, and a documented apparatus change, not the shipped default. Their
  `r` axis is engineered by injected delay with the model's judgment in the
  loop; §4.8 puts the judge's own latency in the loop, but in an emulated
  loop and for Sonnet only. The anticipated *noisy* psychometric curve did not materialize in either
  sweep: fog spread the commit point, but mostly *before* the window, and
  outcome is a deterministic function of commit position and delay, so the
  in-window transition stayed a step. On the aiming scene the commit does vary
  within the window, over five ticks, and the pooled transition is graded over
  two delays (§4.7); that is one judge, one prompt and six seeds per delay, and
  the aiming judge's prompt was tuned on the same 68 frames the sweep draws
  from.
- **The location `r ≈ 1` is definitional for leading-edge policies.** The
  agreement between the pit and aiming oracles (§4.1, Appendix A) checks the
  apparatus; it is not evidence that real agents on other tasks share a
  boundary. Whether real judges on richer, multi-decision tasks have a stable
  commit point — the quantity that would make `r` predictive for them — is
  untested; §4.4 and §4.7 show one judge does on two single-decision scenes,
  with a different offset on each.
- **The first-passage curves assume independent per-frame errors.** The final
  judge's residual errors cluster in the tile before the window, so the curves
  in `fig_firstpassage.png` are an idealization of the mechanism, and the 1–2%
  per-frame rates they are evaluated at come from earlier prompt versions, not
  from the final judge (whose far-field rate on the battery was zero in 237
  samples).
- **The perception axis (§4.9) is one scene, two prompts, three hosted models at
  medium effort and one local 7B model.** The cue prompt is the §4.2 judge's, so the cue-arm numbers
  are that judge's single-frame accuracy at a lower effort than the sweep
  used; a prompt that named a different cue, or a scene without a pixel-sharp
  cue, could land anywhere between the two arms. Judges are blind to
  coordinates and labels but not to the task. The local model's chance result
  is an instruction-following failure (a constant answer), not a measurement
  of its depth perception.
- **The real-time loop of §4.8 is emulated.** Each call's measured latency is
  replayed as ticks of delay in a deterministic sim; there is no render
  jitter, no dropped frame, and the sim never lags. In a live loop, jitter could rescue early commitments or lose viable ones.

- **The latency battery measures time-to-answer, not judgment, at one
  arbitrary sim speed.** In the fast configuration the hosted models answered
  WAIT on nearly every frame; a configuration that discriminates is slower, so
  the measurements apply to those configurations. The "4–47×" multiples scale with
  speed at fixed window width and latency. Speed can also change jump reach.
  Latencies are network- and hardware-dependent, but they are real decision
  latencies, not stand-ins.
- **No human baseline** in v1 — the oracle stands in as the perfect-judgment
  ceiling. Human psychophysics is future work.

## 7. Future work

The [transfer protocol](../eval/pit/realmodel/TRANSFER.md) changes floor
appearance, pit location and speed with the prompt and commit rule frozen.
Hosted outcomes on these new scenes have yet to be measured.

A larger test would vary the stated delay across several values and
repeat the intervention on the same hosted judges as the main sweeps. A matched clock sweep
for a judge with stable latency would test whether stalls explain the
difference between injected and measured delay. Multi-action tasks and a
human comparison would then test the scope of the result.

## Appendix A. Calibration details

The oracle's same-decision flip and the rotational aiming oracle. Both are
calibration (§4.1): a leading-edge policy transitions near r = 1 up to
sampling phase and crossing-tick tolerance.

### A.1 Same-decision flip on the oracle — Fig. `fig_flip.png`

Restricting to oracle-correct decisions (`in_window = 1`; the oracle's commit
position does not depend on `D`), the **identical** decision clears 3/3 unique
configurations at `D = 0` and 0/8 once `r ≥ 1.30`. The one in-window decision
past `r = 1` that clears is the `r = 1.04` same-tick case above. Only execution
timing changed. We do not summarize this as a pooled probability: six of the 9
configurations with `r > 1` are at pit width 3, where `r` runs from 3.5 to 21,
so a rate over them would describe the delay grid rather than the task. The
flip on a real judge, with decisions on both sides of the edge, is §4.2.

### A.2 The same calibration on a second task — Fig. `fig_aim.png`

Is the apparatus's behaviour specific to jump-timing? We built a second task in
a different modality: a **sweeping-aim** task. The player rotates in place at
constant angular speed `ω`; a target subtends an angular window `[θ−h, θ+h]`
(width `2h`); the single decision is *fire*, and a control delay `D` rotates the
aim `ω·D` further before the shot lands — overshoot if it exceeds the window. By
construction the dimensionless cost is `r = ω·D / (2h)`, the exact angular
analog of the pit's `v·D / W`. For the oracle the aim episode is pure
kinematics; it emits the same schema, so the *identical* fit machinery applies,
and §4.7 renders it as a scene for a real judge.

Because the aim oracle also fires at the leading edge, a hit iff `r < 1` is
again arithmetic; the test is whether an independent implementation of the
kinematics and the label reproduces it. It does: across 205 unique
configurations at five target widths (4.6°–13.8°; one seed, the aim oracle
being deterministic) the pooled logistic fit gives `r* = 0.98`, and at every
width the last hit lies at `r = 0.87–0.96` and the first miss at exactly
`r = 1.00`. The offset from the pit's 1.04 is the oracles' firing phase: the
pit's takeoff can extend just *past* the near edge (a hair above 1), while the
aim fires just *inside* the near edge, forfeiting a sub-tick of tolerance (a
hair below 1). Two tasks agreeing on `r ≈ 1` shows that `r` is the right
coordinate for both and that neither implementation leaks tolerance. It is not
evidence of an empirical law: a policy that fired at the window's center would
place its boundary at `r = 0.5` in the same apparatus. What the next section
asks is where a real judge's commit point actually falls.

## Appendix B. Control: action-repeat does not rescue — Fig. `fig_repeat.png`

Consulting the policy only every `k` ticks and holding its last decision is a
common cost lever. It adds up to `k−1` ticks of polling delay on top of the
explicit `D`, so it must shift the transition to *lower* explicit `r`, and it
does. Measured `r*` vs. `k` at pit width 2 (`D ∈ {0, 2, …, 40}`, one seed):
`k=1 → 1.10`, `k=2,4 → 0.97`, `k=8,16 → 0.71`; the ties are grid quantization (a
2-tick delay step is 0.13 in `r` at this width). This is a control, confirming
that the apparatus charges polling delay the same as injected delay.
Action-repeat is a compute/cost lever, not a latency fix.

## Figures
- `../eval/pit/figures/fig_edge.png` — §4.1, oracle calibration on a 1-tick delay grid (r*=1.04; 123 configurations, each width brackets the edge within one tick: width 1 [1.01, 1.04], width 2 [1.04, 1.10], width 3 [0.89, 1.77]).
- `../eval/pit/figures/fig_timing.png` — the default oracle grid (r*=1.17 is the midpoint of a 4-tick gap at pit width 2; superseded by the 1-tick grid).
- `../eval/pit/figures/fig_flip.png` — Appendix A.1, oracle same-decision flip (3/3 at D=0; of 9 configs past r=1 only the r=1.04 same-tick case clears, 0/8 at r≥1.30).
- `../eval/pit/figures/fig_aim.png` — Appendix A.2, the same calibration on a rotational aiming task (r*=0.98, 205 configurations, 5 target widths).
- `../eval/pit/figures/fig_realmodel.png` — §4.2, Sonnet 4.6 swept through the boundary in closed loop (r*=1.05; 32/32 below, 0/26 above; early decisions fail below the boundary and are the only survivors past it; data + driver in `../eval/pit/realmodel/`).
- `../eval/pit/figures/fig_realmodel_fog.png` — §4.5, the same judge swept through the boundary in clear weather and fog (in-window r* 1.05 vs 1.01; commit-point histograms; 35/72 early commits under fog, 22 rescued).
- `../eval/pit/figures/fig_firstpassage.png` — §4.3, the final judge's per-frame JUMP rate on all 108 approach frames, and the probability that a per-frame false-JUMP rate fires somewhere over the 90-frame approach under single-JUMP vs. two-consecutive commit rules.
- `../eval/pit/figures/fig_realmodel_gpt.png` — §4.6, three judges from two vendors: cleared fraction per delay (GPT-6.2 Sol r* 0.94, Haiku 0.96, Sonnet 1.05) and GPT-6.2 Sol's per-call latency by frame (flat at a median 1.1 s, including at the window's near edge).
- `../eval/pit/figures/fig_generations.png` — §4.6, eight judges on the pit battery (three Sonnets, two Haikus, three GPTs): median and slowest seconds per call by frame; Sonnet 4.6 slows from x ≈ 7.8 until it flips at 8.94, Sonnet 5 shows a smaller version, the rest are flat.
- `../eval/pit/figures/fig_realmodel_haiku.png` — §4.6, two judges through the same grid (Sonnet 4.6 vs Haiku 4.5): in-window fits r* 1.05 vs 0.96, commit histograms, far-field early commits.
- `../eval/pit/figures/fig_aim_real.png` — §4.7, the Sonnet judge on the rendered aiming scene: outcome vs r (all 72 commits in-window, r*=0.65 against 1.05 on the pit, cliff predicted from the modal commit at 0.59) the commit-position histogram (five ticks, mode 4.9 ticks into the 11.76-tick window), and per-call latency by frame (median 3.7 s far from the window, 11.7 s on the five frames around its near edge).
- `../eval/pit/figures/fig_aim_width.png` — §4.7, the aiming judge at three target widths: hits per delay against r (r* = 0.65, 0.81, 0.89) and commit position against window width (modal commit 4.9, 4.7, 4.5 ticks past the near edge while the window goes from 11.76 to 34.94 ticks).
- `../eval/pit/figures/fig_clock.png` — §4.8, the judge's own latency through the boundary: outcome vs r from emulated real-time delay, fraction cleared per clock period, and per-call latency vs frame position (the deliberation stall on x ∈ [7.9, 8.4]); the low-effort sweep overlaid in red.
- `../eval/pit/figures/fig_perception_v2.png` — §4.9, perception axis through the API (neutral vs cue prompt × clear vs fog, 3 hosted models + local Qwen2.5-VL 7B, n=100 per cell). `fig_perception.png` is the retracted subagent-judged pilot, kept for the record.
- `../eval/pit/figures/fig_latency.png` — §4.10, real per-model decision latency vs. the time budget at this sim speed, 5 models: hosted Haiku/Sonnet/Opus (r≈4–6) and local Qwen/llama3.2-vision (r≈31/47); all past the ≈270ms budget.
- `../eval/pit/figures/fig_repeat.png` — Appendix B, action-repeat control.

Perception data + method: `../eval/pit/data/perception_judgments_v2.jsonl`
(1,600 rows: pit_width=2, fog∈{0,1}, 100 balanced positions per fog,
prompts `blind-v1` and `cue-v1`, judged by Haiku 4.5 / Sonnet 4.6 / Opus 4.8
through the Messages API and by Qwen2.5-VL 7B locally through Ollama, each
seeing the image alone, seed-42 shuffled,
scored against the sim's `in_window`; per-row latency and token usage
recorded). Generated by `eval/pit/run_perception_api.py`; frames by
`jvr-raycaster --shoot --offsets`. `perception_judgments.jsonl` is the
retracted n=10 subagent-judged pilot.

Latency data + method: `../eval/pit/data/vlm_latency.jsonl` (100 per-decision
latencies across 5 models — hosted `claude-haiku-4-5`, `claude-sonnet-4-6`,
`claude-opus-4-8` and local `llama3.2-vision:11b`, `qwen2.5-vl:7b` — one
JUMP/WAIT call per frame, each model's fastest single-call config) and
`../eval/pit/data/vlm_runs.jsonl` (one closed-loop `--policy agent` episode).
Reproduce the local models with `pit_agent.py --backend ollama --model <vlm>`
(no API key). Note: the fast single-call config is a *latency* measurement; the
hosted models default to WAIT in it (so it is not a fair perception config — the
perception numbers in §4.9 come from the deliberate blind-judge setup).
- Demo: `../raycaster/demo/ai_clears_pit.mp4`, `../raycaster/demo/ai_misses_pit_latency.mp4`.
