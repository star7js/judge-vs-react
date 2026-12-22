# When the AI isn't dumb, it's just late

*A first-person jumping game where the hard part is judging distance — and what it
teaches about why vision models "can't play games."*

It started as a toy: a little first-person raycaster with one pit in the floor.
You walk forward, and the only thing you ever decide is *when to jump*. In first
person there's no map, no bird's-eye view — you're guessing at depth from a flat
image, the same handicap a person gets. That made it an interesting thing to point
a vision model at: the difficulty is *perception*, and perception is exactly what
these models are supposed to be good at now.

So I let an agent play it. And the result was more interesting than "it works" or
"it doesn't."

![judge vs react — side by side](../raycaster/demo/ai_judge_vs_react.gif)

Same agent, same rules, both panels. On the **left** the world pauses while the
agent thinks — it clears the pit every time. On the **right** the world runs in
real time and the decision lands 0.2 seconds late — it walks straight into the
pit, over and over. It made the **right call** both times. The only thing that
changed was whether it had time to act on it.

That gap — between judging right and acting in time — turned out to be measurable,
and it splits cleanly into two independent failures. This is the short version;
the [full writeup](judge-vs-react.md) has the method and the prior-art
positioning.

## The setup

You auto-walk toward a pit. The only decision is *when* to jump. Jump too early
and you land short, inside the pit; too late and you walk into it. There's a
narrow window of positions from which a jump clears — that window is the whole
game.

To study it, the sim is deterministic and headless, and it lets you inject a
control **delay**: a decision made at tick *t* gets applied at tick *t+D*. That
knob is the trick — it lets us vary *lateness* completely separately from
*judgment quality*. A perfect-judgment "oracle" that knows the true distance
still fails if its action is applied too late.

## The number

Define

> **r = how far you travel while thinking ÷ how wide the safe-jump window is.**

If you decide to jump the moment the window opens, your delayed jump lands
inside it exactly when `r < 1`. That isn't a discovery, it's arithmetic, and it
is the reason `r` is the right unit: it turns "how slow is too slow" into a
number you can compare across any task with a window. The perfect-judgment
oracle exists to check that the simulator honours that arithmetic with no hidden
slack. It does: sweeping the delay one tick at a time across three pit widths,
every width flips from clearing to falling within a single tick, and the fitted
edge lands at **r ≈ 1.04** (the hair above 1 is a same-tick takeoff tolerance).

![timing collapse](../eval/pit/figures/fig_edge.png)

And holding your last decision across frames — the usual "just act faster" hack —
doesn't rescue it. A stale "don't jump" still walks you in; if anything it fails
slightly *earlier*, because the decision lands staler.

## The twist: it's not that the model judges wrong

Watch the two panels again. The decision is identical — same position, same "jump
now." The only thing that differs is how long after the decision the jump
actually fires. That is the experiment in the next section, with a real model
making the call.

## But can it even see the jump?

Latency is one axis. The other is whether the model can judge the gap at all — so
we tested that directly, blind. We froze the game at a spread of standing
positions, shuffled the frames into neutral names, and asked vision models to call
JUMP or WAIT from the **image alone** — no coordinates, no window, no labels — then
scored each call against the true window.

![perception vs fog](../eval/pit/figures/fig_perception_v2.png)

The honest version of this result surprised me. Asked neutrally — "would a jump
from here clear the pit?" — **no model judges it at all.** Haiku, Sonnet and
Opus all sit at chance on a balanced set, and the two big models simply answer
WAIT on every frame. Tell them *where to look* — "what touches the bottom edge
of the image, tiles or black?" — and all three jump to **91–99%**, the small
one included. Add fog and the ordering finally appears: Haiku drops to 68%,
Opus to 94%, Sonnet doesn't move. So "can the model see the gap" turns out to
be mostly "did the prompt name the cue", and the model's size shows up only as
how well the cued reading survives fog. (A local 7B open model, Qwen2.5-VL,
never got that far: it said WAIT to every neutral frame and JUMP to every cued
frame, parroting the prompt back instead of answering it. Chance both ways.)

(An earlier version of this post said Opus and Sonnet read the depth
unprompted and collapsed under fog, from a small battery judged by Claude Code
subagents. Rerun through the API with ten times the frames, that didn't hold
up, so it's withdrawn.)

Crucially, this is all at **zero delay**. Perception and timing are separate axes:
a model can fail because it can't see the gap, or because it sees it and acts too
late — and now we can tell which.

## How slow is "too slow"?

Because `r = latency ÷ window`, and the window here is open for only about **257
milliseconds**, the boundary sets a hard budget: your decision has to arrive in
under ~**270 ms**. So we measured how long a real decision actually takes, for five
vision models on the same frames.

![decision latency vs budget](../eval/pit/figures/fig_latency.png)

**Nobody makes the budget.** The fastest hosted frontier model decides in ~1
second — already ~4× too slow. Local open models run 8–12 seconds — 30–47× too
slow. Every real model we tried lands on the failing side of the line, in its
*fastest* configuration. The gap isn't a quirk of one model; it's the time regime.

## Is it just the pit?

Fair question. So we built a second, deliberately *different* task: instead of
jumping a gap, you spin in place and have to **fire the instant your crosshair
sweeps across a target**. Different motion (rotation, not walking), different
action (shoot, not jump) — but the same shape: act inside a window, and a delay
drags you past it.

![generality — the same boundary on an aiming task](../eval/pit/figures/fig_aim.png)

Same boundary, at **r ≈ 1** again. To be clear about what that shows: it is
arithmetic that any fire-at-the-leading-edge policy lands at `r ≈ 1`, so two
tasks agreeing on it tells you `r` is the right unit for both and that neither
simulator leaks tolerance. It is a calibration, not a law of nature. The
question with real content is where an actual model's decision falls, and
whether its outcome flips there. We ask it on the pit first, and come back to
this aiming task with a real model further down.

## Flying a real model through the boundary

Everything above maps the boundary with a perfect-judgment oracle. Does a *real*
model actually feel it? We put Sonnet in the loop for 72 full episodes: it looks
at every frame of the approach, calls WAIT or JUMP from the image alone, and its
committed jump is applied D ticks later. Sweeping D sweeps r straight through
the boundary — with the model's own judgment, and its own mistakes, in the loop.

![a real model through the boundary](../eval/pit/figures/fig_realmodel.png)

Below the boundary it clears **32/32**. Above it, **0/26**. The fit lands at
**r\* = 1.05**. Same model, same frame-by-frame decisions, and the only thing
that changed between clearing every pit and falling into every one was when the
jump fired. (Two honest footnotes: it needed a rewritten prompt to judge
close-range frames at all — up close the pit stops looking like a "band" and
becomes the whole bottom of the screen — and a rule that it must say JUMP on two
consecutive frames, because even a rare hallucinated JUMP — a percent or two per
frame in our early prompt tests — fires almost surely *somewhere* over 90 frames
of approach. That prompt was tuned on this exact scene; we don't claim it
transfers. And because the model turned out to commit at almost the same spot
every time, the *location* of its cliff follows from the arithmetic above. What
the oracle can't show, and this does, is the flip itself happening to a real
judge.)

That second footnote turned out to be a result in its own right. A model that
answers "jump" wrongly on 1% of frames looks like a 99%-accurate judge on any
per-frame benchmark. But it gets asked on *every* frame of the approach, about
90 of them, and the episode ends at the first "jump" it commits to. One
percent per frame is a 60% chance of jumping into the pit somewhere on the way
there; two percent is 84%. Requiring two consecutive "jump" answers drops that
to about 1% and 3%. If you deploy a vision model as a per-frame trigger, you
have to evaluate it per episode, not per frame, and you need a commit rule.

The best part is what happens past the cliff. Nine episodes misjudged and
committed early — a perception error, and at small delays they all die, landing
short. But in a middle band of delays, **every one of them cleared**: the delay
pushed their too-early jump right into the window. Past the boundary, the only
survivors are the episodes that judged *wrong*. The two failure axes don't just
separate — on opposite sides of the line they cancel, and an aggregate score
can't see it happening.

We also ran a cheaper judge, Haiku, through the same grid. It commits two
frames later than Sonnet, and its cliff sits exactly two frames earlier,
which is what the arithmetic says it should. Its mistakes are different in
kind, though: where Sonnet's early jumps were a frame or two before the window
and lag could rescue them, Haiku's were two to three tiles out, the per-frame
false alarm compounding over the approach, and no lag reaches those.

Then we fogged the world and ran the same 72 episodes again. The judge got
worse in exactly the way you'd hope to measure: instead of committing at the
same spot every time, it spread over five frames, and jumped early in 35
episodes instead of 9. The timing cliff didn't move. And here's the kicker:
**both runs cleared exactly 41 of 72.** Clear weather: 36 right calls plus 5
lucky early ones. Fog: 19 right calls plus 22 lucky early ones. Same score,
completely different agent. If all you had was the score, you'd call them
equal.

![the same judge, clear vs fog](../eval/pit/figures/fig_realmodel_fog.png)

## Putting its own latency in the loop

Everything so far injects the delay with a knob. So we took the knob away:
same judge, but now each decision's real latency, measured on the call, is the
delay, and the only thing we vary is how fast the world moves while it thinks.
At the game's real speed the window is open for a third of a second and the
model gets exactly one look per episode. It never makes it. Slow the world
down 90 times and it clears every pit. In between, the flip lands at `r` of
about one third, not one, because the judge has to say "jump" twice in a row
and both answers have to fit inside the window.

![own latency through the boundary](../eval/pit/figures/fig_clock.png)

The part I didn't predict is in the right panel. The model answers in about
2.6 seconds on almost every frame. On the handful of frames just before the
window opens, where the pit is close but not quite at your feet, it thinks
for 10 to 32 seconds. It isn't stuck; it is deliberating, several hundred
tokens of it, and it finishes on its own. In a paused game that costs
nothing. In a running game you walk into the pit while it decides. Nearly
every failure in the middle of the sweep was that one event, on that one
frame, and the model was never actually wrong on those episodes. It was late
because it was careful, on exactly the frame that mattered.

So we turned the care off and ran it again at low reasoning effort. The stall
vanished, a flat one second everywhere. And the same frames that made the
careful judge think now make the quick one guess: it says "jump" on more than
half of them, jumps early in 58 of 72 episodes, and clears 8. The frames that
stall the careful judge are the frames that fool the fast one. Effort doesn't
buy you time; it trades one failure for the other on the same few frames.

(That is true of this model. A model from another company, further down, does
neither, which changes what this section means.)

## The same model, a different scene

All of that is one scene. So we went back to the aiming task and rendered it
as a first-person view: you turn in place, a line runs down the middle of the
screen, and you fire while the target tile sits under it. Same model, same
"say it twice" rule, a new prompt that names this scene's cue, and the delay
knob back on. The window is 12 frames wide.

![the same judge on the aiming scene](../eval/pit/figures/fig_aim_real.png)

The model never got it wrong. In all 72 episodes it committed inside the
window; with no delay, every shot would have hit. But it did not fire at the
window's leading edge the way it jumped on the pit. It fired one to five
frames in, most often five, and five frames is 40% of this window gone before
any delay is added.

So its cliff moved. On the pit it sat at `r ≈ 1.05`. Here the model hits
**30/30** up to `r = 0.51`, then 5 of 6, then 2 of 6, then **0/30** from
`r = 0.77`, and the fit lands at **r\* = 0.65**. Nothing about the model's
eyesight changed. Every one of the 72 episodes follows one rule, the same one
as on the pit: the shot hits if the frame it committed on, plus the delay,
is still inside the window. The cliff is set by *where* the judge commits,
not by how well it sees, and a change of scene and prompt was enough to move
that by 40% of the window.

The stall is here too, without anyone looking for it. This sweep pauses the
world while the model thinks, so latency costs nothing, but we logged it
anyway. Far from the target the model answers in 3.7 seconds. On the five
frames around the window's near edge the median is 11.7 seconds, and seven
calls in ten take longer than ten. Those five frames are a tenth of the calls
and a quarter of the thinking time. Different scene, different prompt, same
habit: it is slowest exactly where the answer is about to change.

## Calling the cliff before flying it

A 72-episode sweep is thousands of model calls. Before each one we ran a
cheap check: show the model every frame of the approach three times, offline,
and count how often it says "jump" on each. It turns out that check, plus the
say-it-twice rule, is enough to predict the sweep.

For both models on the clear pit it names the exact frame they most often
commit on. And it gets the final score of each sweep to within a few
episodes: 42 predicted against 41 cleared, 44.7 against 41 under fog, 30
against 26 for Haiku, 36.7 against 37 on the aiming scene. We laid out the
aiming sweep's delays around the predicted cliff when only the easy end had
been run, and the cliff showed up where the check said.

What three looks per frame can't see is the rare stuff. It predicted zero
early jumps in clear weather, and there were 9 and 11; a mistake that happens
on a few percent of frames doesn't show up in three samples. Thirty looks per
frame on the aiming scene recover most of the spread, and leave one thing I
can't explain: in the real episodes the model commits later than its
frame-by-frame answers say it should, 33 times on the last of the five frames
where the check expects about 22. Something about answering frame after frame
in sequence makes it wait, and we don't know what.

After that we started writing the prediction down first, in
[`PREDICTIONS.md`](../eval/pit/realmodel/PREDICTIONS.md), and committing it
before the sweep so the git history shows the order.

## Late by five frames, however wide the target

The aiming result left a question open. The model fired five frames into a
twelve-frame window. Is it late by five frames, or late by 40% of whatever
window it is given? Those sound alike and predict different things. Make the
target twice as wide: if the lateness is a fraction, the cliff stays put near
`r = 0.6`; if it is five frames, those five frames are now a fifth of the
window and the cliff moves out to about `r = 0.8`.

The offline check on the wider target said five frames. So that was the
prediction, written down, and then the sweep: the model's most common commit
was 4.7 frames in and the cliff landed at **r\* = 0.81**. We did it once more
at three times the width, same procedure: 4.5 frames in, cliff at
**r\* = 0.89**.

![the aiming judge at three target widths](../eval/pit/figures/fig_aim_width.png)

| target | window | most common commit | cleared | cliff |
|---|---|---|---|---|
| 1 tile | 12 frames | 4.9 frames in | 37 of 72 | 0.65 |
| 2 tiles | 23 frames | 4.7 frames in | 55 of 72 | 0.81 |
| 3 tiles | 35 frames | 4.5 frames in | 64 of 72 | 0.89 |

At all three widths it commits on the fifth frame inside the window. The
window tripled and the lateness didn't move. So this model's cost for being
careful is a fixed number of frames, and how much that hurts depends entirely
on how long the window is. A slow, wide target forgives it; a narrow one
doesn't.

Both predictions got the commit frame and the cliff right, and both got one
thing wrong, the same thing: which way the stragglers would fall. At double
width I expected the odd episodes to commit later than the check, and they
committed earlier. At triple width I allowed for none later, and there were
eight. Three looks per frame tell you where the model usually fires. They
don't tell you which side its exceptions land on.

## A model from another company

Every judge so far was a Claude model, which leaves an obvious objection: maybe
all of this is how Claude models behave and nothing more. So we ran the pit
again with OpenAI's GPT-6.2 Sol. Same prompt, same frames, same say-it-twice
rule; the only thing that changed was which API the picture was sent to.

Its offline check was the cleanest of the lot. WAIT on every frame up to one
point, JUMP on every frame after it, three for three, with not a single stray
"jump" anywhere on the approach. From that we wrote the prediction down: it
will commit on the same frame every time, the frame Haiku favours, two after
Sonnet's; it will clear everything up to a delay of 14 frames and nothing
after; 30 of 72. And one more line, because the check showed it answering in
about a second on every frame: it will not stall.

![three judges from two vendors](../eval/pit/figures/fig_realmodel_gpt.png)

The sweep was the prediction, exactly. All 72 episodes committed on the same
frame. It cleared **30 of 72**, with the cliff at **r\* = 0.94**, where that
commit puts it. Across 6,768 frames it did not give one wrong answer.

So the rule holds for a model from a different company: find where the judge
commits, and you know where its cliff is.

The stall does not hold. On the frames where Sonnet thinks for 10 to 32
seconds, GPT-6.2 Sol answers in 1.1, the same as everywhere else, and it is
right. It doesn't trade the stall for mistakes the way low-effort Sonnet
did; it has neither. Which means the stall I was so pleased to find is a fact
about how one model reaches its answer, not a law about careful models. What
survives is narrower and more useful: you can't know whether a model stalls
from its average latency. You have to measure it frame by frame, on the frames
where the answer is about to change.

One more thing fell out of this, and it is my favourite. GPT-6.2 Sol never
made a mistake and scored **30**. Sonnet jumped early nine times and scored
**41**. Sonnet says "jump" a frame or two before the black has literally
reached the bottom of the screen, where the prompt says to look. That is
technically wrong, and it buys two extra frames of slack against the delay.
When your actions land late, the judge that anticipates beats the judge that
is exactly right, and any test that grades frame by frame would rank them the
other way round.

## Was that the company, or the year?

A fair objection to the last section: GPT-6.2 Sol is not only from another
company, it is nine months newer than Sonnet 4.6. So which was it? I guessed
the company, wrote the guess down, and ran the offline check on eight models:
three Sonnets, two Haikus, three GPTs, oldest to newest, timing every call and
counting how many tokens each one spent thinking.

I was wrong. The newest Sonnet doesn't stall either.

![eight judges](../eval/pit/figures/fig_generations.png)

The stall belongs to one model. Sonnet 4.6 takes a median 7.7 seconds on the
frames just before it changes its answer, against 2.8 on ordinary ones.
Sonnet 5, four months newer, shows a small version. Sonnet 5.5 shows nothing.
Neither do the Haikus or any GPT, including two models older than Sonnet 4.6.

And the token counts say what a stall is made of. For Sonnet 4.6, seconds
track tokens almost perfectly: about half a second, plus 22 milliseconds for
every token it writes. A slow call is a long think, up to 1,252 tokens of it,
going back and forth over whether a sliver at the bottom of the picture is
floor. The newer models look at the same sliver, say which rows of pixels it
covers, and answer. In each family the thinking shrinks release by release,
and the newest model from both companies spends none at all.

(I ran this twice. The first time, the yardstick I had fixed in advance was
measuring the wrong frames, and I only saw the pattern by looking. So I wrote
down the right yardstick and a range for every model, and ran all eight again.
Thirty-nine of forty numbers landed in range.)

The part I didn't see coming: the five newest models are the same judge. From
two companies, in three sizes, they give identical answers on every frame that
matters, flipping exactly where the prompt says black touches the bottom of
the screen. Their offline checks all forecast the same score, 30 of 72. The
two older models that flip a frame sooner are forecast at 36 and 41. A year
of progress made these models faster, more accurate and indistinguishable,
and none of that helps when the action lands late, because the exact answer
is the later one.

I also tried the two biggest Claude models, to see whether raw capability buys
anything. It doesn't. Opus 5.5 and Fable 5.2 give the same answers as the
other five on every frame, and the same forecast of 30. Fable was the fastest
of all ten, at 0.8 seconds a frame, and thought about it not at all. There is
nothing left in the picture for a smarter model to notice.

Here is what I think is going on, offered as a reading and not a result. A
sentence's next word is equally right whenever it arrives. An action is right
only if it lands in time. These models were trained on the first kind of
problem. Each one tells you, correctly, what is in the frame it was shown,
and on any normal test that is all "correct" means. But by the time the
answer acts, the world has moved on. The right answer to "what is true in
this picture" is the wrong answer to "what should I do now", and the better a
model gets at the first question, the more exactly it is late.

## Who else is looking at this

While I was finishing this, robotics groups published three benchmarks on the
same wall, for robot policies trained to act rather than general models asked
to judge: [VLALagBench](https://arxiv.org/abs/2611.03103),
[Reflex](https://arxiv.org/abs/2608.14379) and
[LAGEN](https://arxiv.org/abs/2612.08038). LAGEN runs the same policies with
the world paused and with the clock running, and finds they keep a median
6.6% of their score. VLALagBench fits a model that predicts success from
latency. They are bigger and broader than this.

What this adds is small and sharp. There is one decision, so every failure
has a name: saw it wrong, or saw it right and landed late. The latency is the
model's own, in the loop, and it turns out to depend on the picture: one
model slows down exactly where the picture is hardest to read. And the cliff
was called from still frames before each flight. LAGEN did try telling a
hosted model its delay, with the world paused while it answered, and reports
that describing the delay was not enough. Whether a model can be told to jump
early, with the clock running, is the experiment I would run next.

## Why it matters

"VLMs are too slow to play games" is half true, and the missing half is the
useful one. In a game that lets you **pause to think** — turn-based, or a
paused-decision mode — a slow-but-accurate model is fine: `r → 0`, and the same
model that faceplants in real time clears every pit. In a real-time game it fails
not because it's a bad judge but because it's late.

If you're deploying a vision model as a controller, the first lever most people
reach for is "make the model faster." This says the other lever is often bigger:
**does the environment let it stop the clock?** Judge versus react — and most of
the time, the model can judge.

And when you measure one, measure *when* it commits, not only whether it is
right. A model that is right every time but five frames into a twelve-frame
window has already spent 40% of its time budget. You can find that out
offline, for a few hundred calls, before you run anything in a loop: four
times now the cheap check has called the cliff in advance.

Scores will not tell you any of this. The same model scored 41 in clear
weather and in fog for opposite reasons, and the model that never erred
scored below the one that jumped the gun. If actions land late, being a
little early is worth more than being exactly right, which is roughly what
nervous systems worked out a long time ago.

---

*Full method, numbers, and prior-art positioning:
[`judge-vs-react.md`](judge-vs-react.md). Code, data, and figures live in
`eval/pit/`. It started as a raycaster with one jumpable pit.*
