# Does a stated delay change when a model jumps?

This exploratory pilot reuses the clear pit at width 2 and speed 0.07.
It is separate from the seven hosted sweeps. All 108 frames are scored
individually, without history, by a local quantized SmolVLM-500M-Instruct.
We keep the two-consecutive rule and use a one-word forced choice so that
a small model's formatting does not determine the action. These shorter
prompts differ from the hosted judge's two-line prompt.

## Design

Actual delay is either 0 or 18 ticks. The same commitment cannot succeed
in both conditions. At 0 the execution rule accepts ticks 91–107. At 18
it accepts 73–89. Execution timing has no effect on the frames before
commitment, so we can replay a deterministic policy with either delay.

| Arm | Task | Delay in the prompt |
|---|---|---|
| A | Act on the visible bottom-edge cue | Omitted |
| B | Act on the visible bottom-edge cue | Actual |
| C | Compensate for the stated delay | Actual |
| D | Same instruction as C | Opposite, 18 for 0 and 0 for 18 |

The primary behavioral contrast is the commit tick at stated 0 minus
the commit tick at stated 18 under C. A positive sign means earlier
action. The same contrast under B tests sensitivity to the number under
a literal cue instruction. C versus B at fixed stated delay also changes
the goal, so it cannot isolate numerical sensitivity. D reuses C's
answers and swaps the actual delay. A also needs just one trajectory.
The eight replay cells therefore use five trajectories, with no independent
repetitions. A missing commitment counts as a failure and gives an undefined
shift. One- and three-answer rules are descriptive sensitivity checks.

## Observations

| Prompt | Positive frames / 108 | First positive | First two in a row | First three in a row |
|---|---:|---:|---:|---:|
| A | 3 | 21 | None | None |
| B, stated 0 | 10 | 20 | 21 | None |
| B, stated 18 | 16 | 16 | 23 | None |
| C, stated 0 | 1 | 106 | None | None |
| C, stated 18 | 1 | 25 | None | None |

Ticks are zero-based. Each column gives the tick that completes the run.
All eight replays failed. The primary C shift is undefined. B committed
two ticks later under the longer stated delay. It was far too early either
way. A could not clear the pit even at zero delay, so these observations
cannot isolate a failure of delay compensation. A follow-up should use a
judge with demonstrated baseline competence and repeat each condition.

[Frame margins](responses.jsonl) · [Replay results](summary.json) · [Prompts](pilot.mjs)

## Reproduce

From the repository root with the analysis environment and simulator built,
score the committed margins and replay the eight decisions in the C simulator.

```bash
python -m eval.pit.realmodel.informed.control --verify
```

To rerun model inference on Linux x86-64, use Node 24, npm and curl.
The following downloads about 500 MB of model files plus dependencies.
It writes a separate file for comparison. The CPU backend uses
onnxruntime-node 1.21.0. The npm option skips the optional GPU download.

```bash
work=$(mktemp -d)
python -m eval.pit.realmodel.informed.control --render "$work/frames"
cp eval/pit/realmodel/informed/pilot.mjs "$work/"
(
  set -e
  cd "$work"
  npm install --ignore-scripts @huggingface/transformers@3.7.6
  mkdir onnx
  base=https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct/resolve/753c1752602b5e739af7a7fa6947a635051897a3
  for f in config.json generation_config.json preprocessor_config.json processor_config.json tokenizer.json tokenizer_config.json onnx/{vision_encoder,embed_tokens,decoder_model_merged}_quantized.onnx; do
    curl -fLsS "$base/$f" -o "$f"
  done
  node pilot.mjs > rerun.jsonl
)
python -m eval.pit.realmodel.informed.control --input "$work/rerun.jsonl" --verify
```

Each row records the frame tick, prompt family, stated delay and next-token
logit for “ jump” minus that for “ wait”. Positive means jump. No other
tokens compete. A zero margin means wait. The processor uses one unsplit
image with longest edge 512. Only the image features are reused across
prompts. Quantization and CPU kernels can change near-zero margins, so
compare actions as well as scores. The experiment tests a policy under
injected delay. It cannot measure real-time throughput or intention.
