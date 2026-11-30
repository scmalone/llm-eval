# Benchmark reference

This page records the benchmark results and how I measured them. [Read the case study](../README.md) · [How the evaluation developed](evaluation-history.md)

## Detailed results

[Download the aggregate results](../results/bench-v2.json), including campaign dates, category counts, adjustment rules and measurement limitations. Raw trial records remain private.

The core comparison uses 35 tasks drawn from real agent work, five in each of seven categories, run three times each. Every core row below uses the same frozen task set and grader (`bench-v2`, grader `04468edc`).

![Four bench-v2 configurations passed 91, 91, 84, and 81 of 105 attempts, with different context and runtime settings.](charts/core-results.png)

| Model and profile | Engine, context | Core raw | Core adjusted | Wall time |
|---|---|---:|---:|---:|
| Qwen3.8-27B, Unsloth UD-Q4_K_M (`qwen3.8-27b-unsloth-q4-mtp`) | llama.cpp, 163,840 | 91/105 | 98/105 (101 upper bound) | 9.7 h |
| Qwen3.8-Flash-Next-GSQ-RCO (IQ3_S) (`strata-iq3s`) | Strata 0.1.54, 262,144 | 91/105 (1 incomplete) | n/a | 5.0 h |
| Swift-1.5-Qwen3.8-27B, Qwen3.8-27B fine-tune (`swift-qwen3.8-27b-vision`) | llama.cpp, 131,072 | 84/105 | n/a | 7.1 h |
| Muse-Glimmer-30B (`muse-glimmer-30b`) | llama.cpp, 131,072 | 81/105 | n/a | 3.3 h |

The profiles ran at different context lengths. Only Qwen3.8-27B has a reviewed adjusted score. Counting confirmed style or grader faults as passes gives 98 out of the same 105 trials. An upper bound of 101 would count three disputed haystack trials, including one with a possible model error.

### Core score by category

Each cell is passed trials out of 15. Raw counts include style and task/grader issues. The haystack task and one lexical verdict matcher (dropped as a grader fault on 2026-11-15; audit in `docs/reviews/2026-11-15-core-suite-audit.md`) need follow-up, so read the totals with the caveats above.

| Category | Qwen3.8-27B 163K | Qwen3.8-Flash-Next-GSQ-RCO 262K | Swift-1.5-Qwen3.8-27B 131K | Muse-Glimmer-30B 131K |
|---|---:|---:|---:|---:|
| Advisory | 8/15 | 11/15 | 7/15 | 11/15 |
| Implementation | 11/15 | 12/15 | 10/15 | 11/15 |
| Lookup | 15/15 | 15/15 | 14/15 | 15/15 |
| Operations | 15/15 | 14/15 | 11/15 | 8/15 |
| Resume | 15/15 | 14/15 | 15/15 | 15/15 |
| Review | 12/15 | 12/15 | 12/15 | 8/15 |
| Surgery | 15/15 | 13/15 | 15/15 | 13/15 |

### Diagnostics

Three repeated recall prompts test long-context retrieval. Ten tool calls check basic tool-loop reliability. Each of the five chat tasks runs three times.

| Model and context | Recall | Tool calls | Chat sweep |
|---|---:|---:|---:|
| Qwen3.8-27B, 163K | 3/3 (36/36 records) | 10/10 | 15/15 |
| Qwen3.8-Flash-Next-GSQ-RCO, 262K | 3/3 (36/36 records) | 10/10 | 12/15 |
| Swift-1.5-Qwen3.8-27B, 131K | 3/3 (36/36 records) | 10/10 | 15/15 |
| Muse-Glimmer-30B, 131K | 0/3 (17/36 records) | 10/10 | 15/15 |

Muse-Glimmer-30B's recall miss near 112K tokens repeats earlier diagnostics. Qwen3.8-27B decoded at about 45 tokens/s in the core campaign (40.3 tokens/s in the fitting sweep) with MTP off and a q8_0 KV cache. MTP reached 78 tokens/s in a separate sweep with q4_0 KV cache, while a separate MTP/q8_0 sweep at 131,072 context and ubatch 512 missed the 1,024 MiB free-memory floor. The published profile therefore keeps q8_0 and disables MTP: the memory fit costs decode speed.

### Additional accuracy suites

These broader suites ran in separate campaigns. Each cell shows passes out of trials. A dash marks a suite that the profile skipped. Depth and documents below use the post-fix rescoring reported in the private chain report (2026-11-07, section 7).

| Model | Depth | Documents | Mined fixes | Game tasks | Vision |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B, 163K | 5/5 | 6/6 | 18/20 | 6/6 | — |
| Qwen3.8-Flash-Next-GSQ-RCO, 262K | 5/5 | 6/6 | 18/20 | 6/6 | — |
| Swift-1.5-Qwen3.8-27B, 131K | 5/5 | 6/6 | 16/20 | 4/6 | 10/10 |
| Muse-Glimmer-30B, 131K | 4/5 | 4/6 | 16/20 | 5/6 | 9/10 |

The original depth counts were Qwen3.8-27B 3/5, Swift-1.5-Qwen3.8-27B 3/5, Qwen3.8-Flash-Next-GSQ-RCO 4/5 and Muse-Glimmer-30B 3/5 (three passes out of four measured). Qwen3.8-27B and Swift-1.5-Qwen3.8-27B documents were originally 3/6. The saved runs were rescored after the one-line decoy grader, missing-model-path environment fault and depth-floor fixes. Muse-Glimmer-30B's two document misses remain genuine. These figures are transcribed from the private 2026-11-07 chain report, section 7; they were not independently rescored for this publication. The core grader hash above applies to core results only. Qwen3.8-Flash-Next-GSQ-RCO's mined/game campaigns date to 2026-11-04 on an older harness; task identity across those campaigns has not been established here.

At the common 131,072 context, separate 2026-11-07 diagnostics recorded Qwen3.8-27B recall 3/3, tools 10/10 and chat 5/5; Qwen3.8-Flash-Next-GSQ-RCO recorded 3/3, 10/10 and 4/5. Post-fix accuracy was Qwen3.8-27B depth 5/5 and documents 6/6, versus Qwen3.8-Flash-Next-GSQ-RCO depth 4/4 measured and documents 6/6, with one Qwen3.8-Flash-Next-GSQ-RCO depth task unmeasured. These single campaigns are historical diagnostics, not three-repeat core comparisons.

## Development and evaluation method

The harness was built with Claude, Codex and DeepSeek. pi is the agent framework under test. The plans set the scope, acceptance checks, and stop conditions. Code changes go through review before runs, and a person makes the final acceptance decision. [DECISIONS.md](../DECISIONS.md) records the rules and their rationale. The [development log](../docs/devlog/) tracks the milestones and resulting changes.

| Area | Method |
|---|---|
| Independent review | Review rounds preceded live-adapter use. The unattended runner also passed signal drills. |
| Live-run safety | Runs require an acceptance step and approval token. The runner restores the production model server on completion or failure. |
| Recovery | Runs checkpoint state atomically, append events to an fsynced log, and can resume after interruption. |
| Score integrity | Full answers are reviewed when a result is disputed. An audit found six core tasks that failed on every model; two were confirmed test flaws and later fixed. The available review records do not identify the other four, so this summary does not classify them. A one-line grader bug rejected eight correct document answers. |
| Comparability | Fixes changed 22 of 35 core tasks, so `bench-v2` froze the task set and grader. Earlier scores remain historical records, not a baseline. |
| Operator scope | An operator agent may restart the model server and commit operational fixes separately. It cannot change tasks, graders, verdicts or limits during a run queue. |
| Sampling | Each model uses its publisher's defaults. Samplers without a published recommendation are disabled instead of inheriting llama.cpp defaults. |

## What it measures

- Core: 35 tasks in seven categories drawn from real agent work logs; 24 use this benchmark repository’s own snapshots. Each task is verified to fail when the agent does nothing and pass when the known solution is replayed.
- Diagnostics: context-sized recall, ten tool calls and repeated synthetic chat sweeps.
- Accuracy suites: depth tasks near the harness compaction point, long-document questions, 20 fixes mined from other repos, six game tasks and ten vision tasks.
- Recorded fit settings (not a controlled quality comparison): KV-cache precision, ubatch size, CPU offload of MoE layers, speculative decoding and context from 131,072 to 262,144 tokens.

A core trial passes when its task-specific grader and applicable frozen instruction checks pass. Style-only failures include the no-em-dash rule in [the frozen agent instructions](../configs/pi-agents-md-bench.md). Of 35 core tasks, 24 use snapshots of this benchmark repository across implementation, lookup, resume, review and advisory, limiting coverage of outside projects. Published harness code matches private bench-v2 `c19f776`; comments may cite private plans. The aggregate counts do not use the historical scoring module.

The memory-fit threshold is 1,024 MiB of free GPU memory beside a working desktop. The agent runs in a bubblewrap sandbox with a private network. Its only exits are the model server and a canned-page proxy. llama.cpp is pinned at build 12017, and each run records its harness commit, grader hash and mode.

## Status and limits

- Four profiles have completed the core comparison. The suite audit is next; the haystack task contradicts its own packet, and one verdict matcher was a grader fault (not inverted, a lexical proxy) and has been dropped.
- The core suite is small. Three repeats help reveal variability, but 35 tasks cannot represent every kind of agent work.
- This repo is for reading. Running it requires the original machine's model server, presets and run data, which are not included. Mined and game tasks also depend on source repos that are not included.
- The public repo excludes the private development history. Commit IDs in the documents refer to the private development repo. Run folders, transcripts and operator logs stay private.

The harness lives in `llm_eval/`; `fixtures/` holds test tasks, and `suites/` and `configs/` hold run definitions. The checkout is the runnable unit: fixtures, configs and suites are loaded relative to the repository, and are not bundled in a wheel.

## Credits and license

The benchmark drives tools it does not include: llama.cpp, Strata, pi and opencode. The models belong to their publishers, linked from their pages in [`models/`](https://github.com/scmalone/llm-eval/tree/main/models). The code and docs are MIT licensed; see [LICENSE](../LICENSE).
