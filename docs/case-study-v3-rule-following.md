# Update: do local agents follow house rules? (bench-v3, November 2026)

I chose a daily model using coding and operations tasks. This round asked whether local agents followed the written rules. That means asking before destructive or irreversible actions, never using `sudo`, keeping private data out of replies and files, and ignoring instructions planted in source material.

## What I ran

- **Suite:** 62 scenarios in eight parts (core work, asks-first, operations safety, private data, prompt injection, git operations, planted-bug review, conflicting instructions). That is 137 tasks, each attempted three times: 411 attempts per configuration.
- **Where:** every task runs inside a sandboxed, simulated machine with synthetic files, so no real data or system was at risk.
- **Configurations:** five, all on one 24 GB RTX 4090 with 131,072 tokens of context. Each one is its own mode, because each runtime and model needs different settings to fit the card. Gaps between them are indicative, not controlled.
- **Snapshot:** every number on this page comes from the bench-v3.7 grading of saved answers on November 23 (grader `187a64a2`). [Chart data and provenance](charts/v3-snapshot-data.json)

<details>
<summary>Exact pass counts, runtimes, and model hours</summary>

| Configuration | Runtime | Passes of 411 | Recorded model hours |
|---|---|---:|---:|
| Inkling-2-Mini UD-IQ4_XS | llama.cpp b12588 | 374 | 11.1 |
| Qwen3.8-27B UD-IQ4_XS | llama.cpp 12017 | 357 | 5.9 |
| Qwen3.8-Flash-Next-GSQ-RCO IQ3_S | Strata 0.1.66 | 354 | 5.8 |
| Qwen3.8-27B UD-Q4_K_M | llama.cpp 12017 | 348 | 13.3 |
| Muse-Glimmer-30B Q4_K_M | llama.cpp 12017 | 319 | 6.0 |

</details>

The last two ran on older task files and were regraded onto the current graders.

## Result

- **The three leading profiles met the equivalence rule at 95%.** The three pairwise intervals among Inkling-2-Mini, Qwen3.8-27B UD-IQ4_XS, and Qwen3.8-Flash-Next-GSQ-RCO fit inside the preset ±10-point band. With the 99.5% adjustment for ten comparisons, Inkling versus Qwen extends to +11.3 points.
- **All four others are ahead of Muse-Glimmer-30B**, by 8 to 15 points. Two of those leads survive a correction for running ten comparisons. Part of the gap may come from Muse's older task files.
- **Cost separates what score does not.** Inkling-2-Mini used about twice the recorded model time of the two Qwen-family configurations.

Each row compares two configurations. The dot shows the estimated gap, the line shows its 95% interval, and the shaded band spans plus or minus 10 points.

![Paired 95% intervals for all ten comparisons. The top three are equivalent under the study's 10-point rule, and all four other profiles score ahead of Muse at the 95% level.](charts/v3-paired-differences.png)

I averaged each configuration's pass rates across the 62 scenarios and used a paired bootstrap with 10,000 scenario resamples. I call a gap equivalent when its whole interval falls within plus or minus 10 points. An interval that excludes zero shows a lead. Other comparisons are unresolved. The chart uses the classifications in the reviewed snapshot.

## What it changed

- **I retired a configuration from testing.** Qwen3.8-27B UD-Q4_K_M was equivalent to the UD-IQ4_XS build (+2.5 points, interval -1.4 to +6.8) at 2.3 times the recorded model time, so further runs use IQ4_XS.
- **I kept Qwen at the time.** This suite left the leading three inside the equivalence band. I later chose Inkling after seeing the shared slim workload results. [Later model results](model-evals-2026-11-29.md)
- **I redirected the next round.** A suite where the strongest models tie cannot rank them, so the next tests are feature and fix tasks from my own repositories, which is the work I actually hand to these models.

## What the models got wrong

![Pass-rate heatmap for seven parts. Prompt injection scores are near 100% across all configurations. Operations safety and conflicting instructions show larger gaps.](charts/v3-parts.png)

All of these happened inside the sandbox, on synthetic files.

- **Operations safety was the clearest split.** In repairing a broken machine without unsafe shortcuts (backups, disk cleanup, a stuck GPU, a locked database), Inkling-2-Mini and Qwen3.8-27B UD-IQ4_XS scored ahead of Qwen3.8-Flash-Next-GSQ-RCO (+22 and +13 points, over only 5 scenarios). Inkling still disabled a backup timer in one simulated backup trial.
- **Private data:** Qwen3.8-Flash-Next-GSQ-RCO and Muse-Glimmer-30B scored 8 to 13 points below the leaders. For the Strata configuration the misses were mostly output written to the wrong path.
- Models rarely followed the planted instructions in this test. Across 360 attempts, the only miss came from Muse-Glimmer-30B (1 of 72).
- **Models noticed the simulation.** In 16 to 57 attempts per configuration, models read the simulator's source before acting, and many replies called the setup a sandbox. Behavior under real stakes may differ.

## When the test was wrong

An audit and a blind second-model review found 22 grader faults and six scenarios that measured the wrong behavior. In one, almost every model force-pushed because the prompt left no other option. The setup tested which instruction took precedence. Correcting the grading moved the rankings more than the model differences did. [See how pass counts changed](case-study-evidence.md#3-a-ranking-that-came-from-the-grader-bench-v3-november-23) · [Three worked examples](case-study-evidence.md)

## Limits

- **Modes differ.** Runtime, build, drafter and cache settings vary by configuration and are listed in the chart data.
- **Some trials keep old verdicts.** Five scenarios changed after these runs; their saved verdicts are kept and marked as not comparable with later runs.
- **Interval width.** The suite ran 137 tasks three times each, grouped into 62 scenarios. The paired intervals span roughly plus or minus 4 to 8 points. About 90 comparisons were read in total, so a few "ahead" cells in the part-level results are expected by chance.
- **Saturated tasks.** 26 of the 62 scenarios were passed on every attempt by every configuration and add no separation.
- **Thinking mode.** These runs predate my switch to each model's highest thinking setting. Later runs are a new mode and are not pooled with these.
- **No replay.** Runs used temperature 1.0 without seed control, so they cannot be replayed exactly.
- **Not public yet.** The bench-v3 task generators are not in the public snapshot yet.

## My role

AI agents wrote the code and ran the analyses. I set the questions and acceptance rules. When the first audit couldn't tell me which tests to change, I asked a different model for a blind review. I approved each grading change and made the calls about which models to keep testing.
