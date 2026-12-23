# Transfer protocol

Status — planned hosted experiment. The offline smoke test checks wiring only.
No model responses from these scenes contributed to the published results.

Keep the pit prompt from `manifest.json`, Sonnet 4.6 at high effort, two
consecutive positive answers, the original twelve delays and six repetitions.
Both scenes use width 2, fog 0.25, a brighter floor and half-size checks.
The near scene has its edge at 9 tiles and speed 0.065. The far scene has its
edge at 11 tiles and speed 0.085. These joint changes test transfer across
configurations. They cannot isolate the effect of any one factor.

Run `python -m eval.pit.realmodel.transfer` after building the simulator.
It uses a threshold on the bottom pixel and compares predicted outcomes to
actual execution for each delay. This control never queries a model.

## Hosted phases

The following commands incur API charges. They require the Anthropic SDK,
`ANTHROPIC_API_KEY` and the analysis dependencies. Use a fresh output directory.
Budget for roughly 600 battery requests and up to 14,500 episode requests
before retries. The simulator pauses during requests.

```bash
python -m eval.pit.realmodel.transfer battery --out transfer-run
# Record forecasts.json in version control before collecting any episodes.
python -m eval.pit.realmodel.transfer sweep --out transfer-run
python -m eval.pit.realmodel.transfer score --out transfer-run
```

The battery walks the actual trajectory without jumping, asks each image
three times and retains answers. The oracle supplies the first executable
tick and the final crossing frame supplies the last. The test uses neither
the original width-2 cutoff nor its frame count. The sweep uses fresh calls
in a fixed shuffled order and resumes by scene, delay and replicate. Failed
API requests abort the run after retries. A completed episode with no
commit is a miss. Do not change prompts or sampling after seeing responses.

Report absolute error in success fraction averaged equally over the 24
delay cells as the primary measure, with the rounded mean commit as a
baseline. Report each scene separately as well as pooled, including all
failures. If the full forecast ties or loses, report that outcome. The
question is whether retaining the commit distribution improves prediction
on new scenes. The two scenes cannot establish broad generalization.
