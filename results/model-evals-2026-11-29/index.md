# Model eval evidence, November 29, 2026

[Research summary](../../docs/model-evals-2026-11-29.md) · [Detailed full-suite case study](../../docs/case-study-v3-rule-following.md)

| File | Contents |
|---|---|
| [workload-trials.jsonl](workload-trials.jsonl) | 3,451 trial records for the five full-suite profiles, eight slim profiles and two coding pilot profiles |
| [benchmark-items.jsonl](benchmark-items.jsonl) | 3,510 item records for IFEval, IFBench and BFCL, including 60 targeted Bonsai reruns |
| [summary.json](summary.json) | Counts, repeat consistency and paired slim comparisons generated from those records |
| [summarize.py](summarize.py) | Standard-library Python to reproduce the summary |

The tables give the fields readers need to check the published counts. I kept prompts, responses, tool arguments, workspace contents, and machine paths private. You can rebuild the summary with the linked files. Repeating inference takes the original environment, fixtures, and models.

## Workload rows

Identify a workload trial by `cohort`, `config`, `task`, and `repeat`. Task and scenario codes stay the same across this release. Several seeded tasks can belong to one scenario. `run_date` is the local run-folder date. `pass` is the verdict used in the study and `recorded_check_pass` is the original saved hard-check verdict. `automated_pass` records the matching regrade, or the saved hard checks for the coding pilot. `length_finishes` counts requests inside the trial that finished at the output limit. A single trial can have multiple limit hits. `stop` is a coarse saved termination category and `model_seconds` is recorded inference time.

- **`full_v37`** has 411 rows for each of five configurations, graded using the bench-v3.7 historical snapshot (`187a64a2`). The exported headline verdicts are the archived reviewed verdicts. A fresh automatic pass with the pinned grader differs on 36 verdicts, 35 in the multifile scenario and one in the deletion scenario. Those prompts or fixtures changed. Both verdicts are retained per row. The 2026-11-17 through 2026-11-23 runs form the historical context for the later screens.
- **`slim_v39`** has 173 rows per configuration, rescored with bench-v3.9 (`6daf62f7`). `tier` marks scored versus canary. `fixture_basis` identifies the shared 143 trials and the 30 that belong to an earlier or revised fixture set. Compare the four revised runs on all 173 trials and compare across fixture versions only on the shared 143. The new Qwen (xhigh) row incorporates the 30 replacement trials from its targeted fixture rerun. Retry selection follows the run records, with the LFM2.5 superseded partial phase excluded.
- **`coding_pilot`** has six rows per configuration. `pass` applies the pilot's output-cap rule. `fixture_fault` marks the known contradictory task. Recorded pilot results preserve that task in the denominator.

Slim comparisons pair the same task and repeat keys. Compute each task's pass rate, average tasks within a scenario and average scenarios with equal weight. The 95% intervals use 10,000 paired scenario bootstrap resamples with random seed 1. `pass_all_three` counts scored tasks that passed all three repeats among tasks with three observations.

## Benchmark rows

Identify a benchmark row by `config`, `suite`, and `item`. Each item ID starts with the suite name and ends with the original benchmark ID. The suite determines what `passed` means. IFEval uses strict prompt pass, IFBench uses loose prompt pass, and BFCL uses the tool-call check. The instruction benchmarks also retain prompt-level `strict` and `loose` verdicts and their per-instruction verdict arrays. `finish`, `completion_tokens` and `request_seconds` are saved observations. A cap is `finish == "length"`. Absence of IFBench for North means it did not run. The three `bonsai_…` rerun rows share the 20 item IDs selected by the cap in the original Bonsai run.

Run from this directory with Python 3.10 or newer.

```sh
python3 summarize.py --check
```

Expected output is `summary.json matches the trial tables`. Run with no option to print the regenerated summary.
