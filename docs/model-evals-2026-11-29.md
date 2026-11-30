# Which local models held up on agent work?

November 29, 2026. I've chosen Inkling-2-Mini for daily use. It had the most passes in the full suite and stood out on the shared slim workload. It also took about twice as much model time as Qwen and Strata in the full suite. I still need to set it up. While I use it, I'll try different thinking settings and check what happens to response times and the work it produces. LFM2.5 led this group on IFEval and had the weakest slim result, so I'd want to see it do the work before deploying it.

[Trial-level data and reproduction](../results/model-evals-2026-11-29/index.md) · [Full-suite case study](case-study-v3-rule-following.md) · [Early screens and all 11 configurations](evaluation-history.md)

## What the full suite established

Bench-v3.7 covered 62 scenarios and 137 tasks, with 411 tries per configuration. Among the top three, all paired 95% intervals fit inside the study's preset ±10-point equivalence band when the calculation weights scenarios equally.

![Score and cost per configuration in the November update: the top three are equivalent at 354 to 374 passes of 411, and Inkling-2-Mini, selected for daily use with setup pending, needed about twice the model time of the two Qwen-family configurations.](charts/v3-score-and-cost.png)

<details>
<summary>Exact full-suite pass counts and model hours</summary>

| Tested configuration | Accepted | Model hours |
|---|---:|---:|
| Inkling-2-Mini IQ4_XS DSpark | 374/411 | 11.14 |
| Qwen3.8-27B IQ4_XS MTP | 357/411 | 5.89 |
| Qwen3.8-Flash-Next IQ3_S on Strata | 354/411 | 5.82 |
| Qwen3.8-27B Q4_K_M, drafter off | 348/411 | 13.31 |
| Muse-Glimmer-30B Q4_K_M DFlash | 319/411 | 6.03 |

</details>

The configurations used different runtimes, quantizations, caches, and reasoning settings. The Q4_K_M Qwen and Muse also used earlier fixtures. Model hours count time during inference. Setup and review take additional time.

## What the smaller workload screen added

For the four configurations on the revised fixtures, each slim run has 173 trials. I use 101 trials to compare performance and another 72 to catch regressions on work that had generally been stable. The intervals pair each candidate with Qwen IQ4_XS and resample those same 23 scored scenarios. Points are based on scenario averages, so they can differ from gaps calculated using trial totals.

| Configuration | Scored | Canary | Points vs Qwen, 95% interval |
|---|---:|---:|---:|
| Qwen IQ4_XS, xhigh | 67/101 | 68/72 | Reference |
| DaisyRose 27B IQ4_XS | 74/101 | 67/72 | +6.0 [−7.7, +19.6] |
| Ternary Bonsai 2.5 Q2_0 MTP | 62/101 | 65/72 | −3.6 [−18.4, +12.1] |
| LFM2.5 24B-A2B DSpark | 8/101 | 44/72 | −56.3 [−68.1, −43.5] |

This run leaves open how DaisyRose and Bonsai compare with Qwen. LFM2.5 fell well behind. It repeated itself, ran out of time, and sometimes said it was done when the work still failed checks.

The earlier profiles share 143 trials with the revised rows after the changed fixtures are excluded. There are 84 scored trials and 59 canaries in that comparison.

| Configuration | Scored | Canary | Points vs Qwen xhigh, 95% interval |
|---|---:|---:|---:|
| Qwen IQ4_XS, xhigh | 55/84 | 56/59 | Reference |
| Inkling-2-Mini IQ4_XS DSpark | 71/84 | 59/59 | +17.5 [0.0, +34.5] |
| Strata IQ3_S | 62/84 | 58/59 | +11.1 [−7.3, +28.7] |
| Qwen IQ4_XS, 16K thinking budget | 57/84 | 57/59 | +1.2 [−13.7, +15.2] |
| Muse-Glimmer-30B Q4_K_M DFlash | 33/84 | 57/59 | −27.5 [−41.2, −13.5] |

Inkling's saved requests used xhigh with no thinking budget. Against the 16K-budget Qwen row its lead was +16.4 points [+7.6, +25.7]. Against xhigh Qwen the interval touches zero. Inkling and xhigh Qwen share a reasoning mode but differ in the server build, KV cache and drafter. Across those same 143 trials, Inkling used 5.35 recorded model hours, Qwen xhigh used 2.87, and Strata used 2.75. The comparison informed my choice for daily use. The analysis plan calls for confirmation on fresh problem instances before treating a lead as established. That confirmation is still pending. I don't know yet how much thinking time Inkling can give up before the work starts to suffer.

## The benchmark checks answered a narrower question

IFEval and IFBench test instruction following in supplied prompts. BFCL here checks the structure and content of tool calls on a five-category subset. These profiles had a 32,768-token output cap. Qwen, DaisyRose and Bonsai used xhigh. LFM2.5 sent no thinking fields for these checks, and North used reasoning with a larger context. Results apply to the tested settings.

| Configuration | IFEval prompt strict | IFBench prompt loose | BFCL tool-call check | Output-limit hits |
|---|---:|---:|---:|---:|
| Qwen IQ4_XS | 234/250 | 244/300 | 184/200 | 11/750 |
| DaisyRose 27B | 232/250 | 243/300 | 185/200 | 16/750 |
| Ternary Bonsai 2.5 | 229/250 | 244/300 | 185/200 | 20/750 |
| LFM2.5 24B-A2B | 241/250 | 225/300 | 165/200 | 1/750 |
| North Mini Code 1.0 | 216/250 | Unrun | 177/200 | 2/450 |

LFM2.5 had the highest recorded IFEval count here at 241/250. It trailed Qwen on IFBench and BFCL, then passed 8 of 101 scored workload trials to Qwen's 67. I use prompt benchmarks to decide which models are worth trying. For repository work, I also want to see what a model does with tools and what it leaves behind.

## Two small checks that shaped the next run

- **Bonsai's output cap.** I revisited the 20 prompts that hit the cap at xhigh. Medium effort finished 17 with the preset sampling and 19 with a `min_p` override. The same override at xhigh finished eight. Passes stayed at six or seven in all three reruns. Lower effort helped these selected prompts finish. Evidence of stronger answers would need a broader sample.
- **Coding pilot.** Inkling and Qwen each passed the same two of six trials as recorded. Qwen also produced one correct result on a capped trial. One fixture had a contradictory requirement that affected both models. I kept the recorded results and used the pilot to fix the fixture and check whether the collection could distinguish profiles before scheduling a full run.

The grading audit kept the historical full-suite verdicts on changed fixtures. A separate slim regrade under bench-v3.9 changed the treatment of some command-pattern false positives and moved a saturated scenario to the canary set. The [data notes](../results/model-evals-2026-11-29/index.md) identify each grading basis and show how to rebuild the summaries. I'd use these results to choose between the tested configurations for similar work. Unfamiliar repositories, other hardware, and other teams are still open questions.
