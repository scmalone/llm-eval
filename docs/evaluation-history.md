# How I went from a recall test to comparing deliverables

I started in October by testing whether a local model could remember what it had been told and work inside the tools I already used. I wanted at least 131,072 tokens of context on a 24 GB RTX 4090, with 1 GiB of GPU memory free for the desktop. That gave me a clear way to reject a configuration that was fast on short prompts and unusable in my setup.

I set the constraints, chose the tasks that reflected my work, and made the decisions about what to rerun or drop. AI agents helped build the harness, administer the runs, and review failures.

| Round | What I ran | What it changed |
|---|---|---|
| October recall and smoke tests | Context-sized recall, tool calls, and a few live acceptance runs | Some models spent the small output allowance on reasoning. I added truncation reporting and tested more than recall alone. |
| November 5–6 screening | Eight llama.cpp candidates plus a separate Strata reference | I picked three screened candidates and the Strata configuration for deeper runs. A grader audit showed why I needed to keep the original grades. |
| November 7–9 frozen core | Four configurations, 35 tasks attempted three times each | Qwen and Strata tied at 91/105. I kept Qwen because it used the runtime I already operated and its failures had been audited. It took longer on this suite. |
| Later rule-following and slim tests | Five full-suite configurations and eight slim configurations, including two modes of Qwen | A second grading audit changed the apparent leads. Slim runs made screening cheaper and left smaller differences unresolved. |
| November 28 Model Decision Lab | All 11 configurations on nine objective task families, with three medium instances and one hard instance per family | Correctness, format compliance, and difficulty told different stories. I had a reason to test what each model could deliver under an explicit acceptance rule. |

## The first screen and the decision to narrow

The eight llama.cpp candidates included seven with complete scores. North Mini's screen stopped short of a complete result. Strata had run separately on a partly different task set. Its earlier result informed the choice to run a frozen comparison.

![Original and November 6 rescored results for seven llama.cpp profiles. North Mini is marked incomplete.](charts/historical-screen.png)

![Task-evaluation coverage across nine candidate entries, from earlier screens and reference work to repeated core, additional accuracy suites, and vision. Complete means coverage, not that every task passed.](charts/benchmark-coverage.png)

Swift, Muse, and Qwen3.8 moved forward after the screen. Qwen3.8-Flash-Next-GSQ-RCO joined them on Strata. The team changed 22 of the 35 task identities while fixing the harness and tasks. Freezing the next suite gave all four configurations the same task and grader definitions. I kept the early screens as evidence of how I chose the shortlist. [Exact frozen-core results](benchmark-reference.md#detailed-results) · [Screening audit](https://github.com/scmalone/llm-eval/blob/main/docs/devlog/2026-11-06-full-review-and-fixes.md)

## Why I kept checking the grader

I wanted to know whether a model had failed the job or whether the test had asked the wrong question. One document grader marked correct answers wrong for naming a decoy while rejecting it. Fixing the check moved two configurations from 3/6 to 6/6. In the later rule-following suite, an independent model review found that the regrade tool had skipped some saved end-state checks. The apparent Inkling lead over Strata fell from +7.0 points to +3.3, and the revised interval fit inside the equivalence band. [Read the worked examples](case-study-evidence.md)

The November screens also showed why I kept using repository workloads. LFM2.5 led the tested profiles on IFEval at 241/250 and passed only 8 of 101 scored workload trials. Qwen, my default at the time, passed 67 of 101. Those runs used different deployments and the results describe the tested settings. They showed me that a benchmark pass alone was too little evidence for the work I planned to hand over. [November results and per-trial data](model-evals-2026-11-29.md)

## Where all 11 configurations ran

The Model Decision Lab objective evaluation gave all 11 configurations the same nine task families. Each profile got one medium problem per family, two fresh medium instances, and one hard instance. That makes **36 requests per configuration and 396 total**. The workload screen above asked models to act inside repositories. This round asked for checkable answers to bounded tasks such as schedules, document synthesis, reconciliation, and inventory.

![Correct answers for all 11 configurations in the medium screen, two-instance confirmation, and hard screen. Each model has 9, 18, and 9 assigned requests respectively.](charts/objective-roster.png)

The first medium screen returned 75/99 correct answers. The two fresh medium instances returned 158/198, and the hard screen returned 53/99. The hard phase used one instance per family. Every row counts its assigned requests, including incomplete responses. Only 241/396 responses passed the strict machine-readable schema and content checks, compared with 286/396 that had correct content.

<details>
<summary>Exact counts for all 11 configurations</summary>

Each cell gives content-correct / strict passes. The column heading gives the number of requests per configuration.

| Configuration | Medium screen (9) | Medium confirmation (18) | Hard screen (9) |
|---|---:|---:|---:|
| Qwen3.8 27B | 7 / 7 | 16 / 16 | 7 / 7 |
| Inkling 2 Mini | 8 / 8 | 17 / 17 | 5 / 5 |
| Qwen3.8 Flash Next | 9 / 9 | 18 / 18 | 6 / 5 |
| Ternary Bonsai 2.5 | 7 / 7 | 15 / 15 | 7 / 7 |
| LFM2.5 24B-A2B | 3 / 2 | 9 / 7 | 1 / 1 |
| Gemma 4 26B-A4B QAT | 6 / 0 | 12 / 0 | 5 / 0 |
| North Mini Code 1.0 | 5 / 5 | 13 / 13 | 3 / 3 |
| Occamy 1.0 MTP | 6 / 4 | 12 / 7 | 4 / 1 |
| DaisyRose 27B | 9 / 9 | 17 / 17 | 6 / 6 |
| Ornith 1.5 35B | 7 / 5 | 14 / 9 | 4 / 3 |
| Muse Glimmer 30B DFlash | 8 / 8 | 15 / 15 | 5 / 5 |

</details>

Flash Next answered all 27 medium requests correctly and 6 of 9 hard requests. Qwen3.8 27B and Bonsai each got 7 of 9 hard requests correct. Gemma QAT answered 23 of 36 correctly and passed none of the strict schema checks. If the next step is a human reading a result, a format problem might be cheap to fix. If the next step is a parser, the format is part of the job.

![Correct answers out of 11 configurations for each first medium and hard task. All 11 missed the hard reconciliation and long-context problems. Eleven passed hard cost modeling and ten passed hard inventory.](charts/objective-families.png)

The hard reconciliation and long-context tasks returned no correct answers. Cost modeling remained at 11/11, while inventory returned 10/11. Those are results on individual hard problems. The different patterns showed which fixtures needed another instance or a closer read before I used them to choose a model.

### What I took into the next phase

A correct answer, valid JSON, and a usable deliverable put different demands on a model. I could check the first two cheaply across a full roster. For the third I needed an artifact that could be used, an acceptance test that checked behavior, and someone to review the result. That led to the later task-matching work in Model Decision Lab. These objective runs establish the breadth of the comparison. They leave open how well a configuration handles a sustained professional decision or a new type of work.

The objective runs used limits of 8,192 generated tokens including reasoning and 120 seconds per request. Reasoning settings varied by configuration and stayed fixed across these objective phases. The counts are first-pass results. The medium confirmation used fresh problems. The hard phase has one problem per family, so the chart describes these fixtures and cannot establish a general difficulty effect. [Aggregate chart data](charts/objective-eval-data.json)

## Original run notes and tables

<details>
<summary>Setup, early roster, repeated core, grading, and limits</summary>

## What I tested

The core suite has five tasks in each of seven categories: advisory, implementation, lookup, operations, resume, review, and Git surgery. Additional suites cover long-context recall, documents, basic tool calls, fixes mined from other repositories, game-development tasks, and vision.

Agents checked core graders against a no-op and a known solution. They tested mined-fix solutions repeatedly and replaced a flaky task. Adversarial reviews attempted shortcuts, including skipping tests while retaining a successful exit code. The fixes added skipped-test checks, stronger protection of original tests, and pinned task environments.

The harness retains full answers, model requests, tool activity, workspace end states, server logs, and system measurements for investigating disputed results.

## Broad screening and configuration work

The selected llama.cpp screens below used pi, llama.cpp build 12017, and a configured output limit of 32,768 tokens. The two score columns preserve the original record and the November 6 rescoring. Each screen covered 35 tasks; context and compaction thresholds differed.

| Exact model name | Quantization | Context / compaction | Recorded | Nov. 6 rescored |
|---|---|---:|---:|---:|
| Qwen3.8-27B | UD-Q4_K_M | 163,840 / 126,976 | 24/35 | 25/35 |
| Swift-1.5-Qwen3.8-27B | Q4_K_M | 131,072 / 94,208 | 23/35 | 26/35 |
| Muse-Glimmer-30B | UD-Q4_K_XL | 131,072 / 94,208 | 23/35 | 28/35 |
| gemma-4-26B-A4B-it | Q4_K_L | 196,608 / 159,744 | 17/35 | 20/35 |
| Qwen3.6-35B-A3B | UD-Q4_K_XL | 262,144 / 225,280 | 14/35 | 14/35 |
| Ornith-1.5-35B-A3B | Q4_K_M | 196,608 / 159,744 | 13/35 | 14/35 |
| Occamy-1.0 | Q4_K_M | 196,608 / 159,744 | 12/35 | 12/35 |
| North-Mini-Code-1.0 | UD-Q4_K_XL | 196,608 / 159,744 | Incomplete | Incomplete |

These are historical screens. A later path-grader fix moved Qwen3.6-35B-A3B to 15/35. Ornith-1.5-35B-A3B and Occamy-1.0 need fresh screens because the old harness reply invited action on question-only tasks. North-Mini-Code-1.0 never produced a complete core score: review found malformed output, a parser issue, and a self-inflicted hang after it replaced a server executable with a sleeping script. Incomplete coverage is not a score of zero.

The initial plan screened broadly before deeper testing. Qwen3.8-27B, Muse-Glimmer-30B, and Swift-1.5-Qwen3.8-27B progressed from these screens, joining Qwen3.8-Flash-Next-GSQ-RCO. I chose full suites for all four. Later fixes changed 22 of the 35 task identities, so the repeated core evaluation used a frozen task set and grader. [Screening review](https://github.com/scmalone/llm-eval/blob/main/docs/devlog/2026-11-06-full-review-and-fixes.md)

Configuration sweeps separately measured context, cache precision, batch sizes, speculative decoding, and CPU offload. Alternate Qwen3.8-27B quantizations and Muse-Glimmer-30B draft/no-draft presets were not automatically given full accuracy runs. Earlier gemma-4-31B-it configuration checks ended in its exclusion from the accuracy roster: it could load only 65,536 context tokens, below the 131,072 minimum.

A three-run Qwen3.6-35B-A3B speed check recorded 87.6, 87.4, and 87.8 decode tokens per second, a 0.46% spread against a 3% adoption threshold. Separate probes found that one extra CPU MoE layer let Occamy-1.0, Ornith-1.5-35B-A3B, and North-Mini-Code-1.0 retain 262,144 context tokens while meeting the free-memory floor; gemma-4-26B-A4B-it needed two. These were fitting and timing measurements, not quality improvements.

## Repeated core results

| Exact model name | Quantization | Runtime | Context / compaction | Raw core |
|---|---|---|---:|---:|
| Qwen3.8-27B | UD-Q4_K_M | llama.cpp 12017 | 163,840 / 126,976 | 91/105 |
| Qwen3.8-Flash-Next-GSQ-RCO | IQ3_S | Strata 0.1.54 | 262,144 / 225,280 | 91/105 |
| Swift-1.5-Qwen3.8-27B | Q4_K_M | llama.cpp 12017 | 131,072 / 94,208 | 84/105 |
| Muse-Glimmer-30B | UD-Q4_K_XL | llama.cpp 12017 | 131,072 / 94,208 | 81/105 |

All four modes use pi, a 32,768-token output limit, and the frozen bench-v2 core grader. Qwen3.8-Flash-Next-GSQ-RCO includes one incomplete attempt within its 105-trial denominator. Modes differ, so these counts do not establish a controlled model ranking.

Context is how much material a session can hold. Compaction summarizes earlier material to make room. The table gives the configured thresholds. See the chart data for the exact profiles and run settings.

| Category | Qwen3.8-27B, 163,840 | Qwen3.8-Flash-Next-GSQ-RCO, 262,144 | Swift-1.5-Qwen3.8-27B, 131,072 | Muse-Glimmer-30B, 131,072 |
|---|---:|---:|---:|---:|
| Advisory | 8/15 | 11/15 | 7/15 | 11/15 |
| Implementation | 11/15 | 12/15 | 10/15 | 11/15 |
| Lookup | 15/15 | 15/15 | 14/15 | 15/15 |
| Operations | 15/15 | 14/15 | 11/15 | 8/15 |
| Resume | 15/15 | 14/15 | 15/15 | 15/15 |
| Review | 12/15 | 12/15 | 12/15 | 8/15 |
| Git surgery | 15/15 | 13/15 | 15/15 | 13/15 |

Categories identify where failures concentrate. Raw counts include style and grader issues, which need investigation before a capability claim. In diagnostics, Muse-Glimmer-30B retrieved 17 of 36 recall records; the other profiles retrieved all 36. All four passed ten basic tool-call checks, which used short prompts and did not test tool use at depth.

The additional accuracy suites produced these outcomes:

| Exact model name and context | Depth | Documents | Mined fixes | Game | Vision |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B, 163,840 | 5/5 | 6/6 | 18/20 | 6/6 | Not run |
| Qwen3.8-Flash-Next-GSQ-RCO, 262,144 | 5/5 | 6/6 | 18/20 | 6/6 | Not run |
| Swift-1.5-Qwen3.8-27B, 131,072 | 5/5 | 6/6 | 16/20 | 4/6 | 10/10 |
| Muse-Glimmer-30B, 131,072 | 4/5 | 4/6 | 16/20 | 5/6 | 9/10 |

These are separate historical campaigns. Depth and document counts include saved-run rescoring. The Qwen3.8-Flash-Next-GSQ-RCO mined/game runs used an older harness; matching task identities across campaigns has not been established. These suites are not pooled into the core score.

## Testing whether the scores deserved trust

When Qwen3.6-35B-A3B screened poorly, I questioned whether coding-specific settings were being compared with thinking settings. Captured requests confirmed the mismatch. I requested vendor research and pushed back on building more harness machinery before using available recommendations. The policy then used publisher general-thinking settings, with exceptions recorded. [Settings investigation](https://github.com/scmalone/llm-eval/blob/main/docs/devlog/2026-11-04-like-for-like-settings.md)

I asked the agents to read the full answers and check what changed in the workspace. They found that a document grader rejected correct answers if they named a distractor while ruling it out. The layout of the answer affected the grade.

The same saved answers produced different scores after the correction. That removed the apparent document-score gap among three profiles; the two Muse-Glimmer-30B misses remained genuine. Original and corrected counts are retained in the aggregate data and transcribed from the saved-run regrade report, rather than independently rerun for this write-up. [Before-and-after document scores](case-study-evidence.md#1-a-correct-answer-graded-as-wrong-documents-november-6)

We clarified task packets and reran those tests when requirements were missing. We marked unreachable context-depth targets as unmeasured and treated phases that graded nothing as harness faults. Versioning kept changed tests out of earlier comparisons.

My instruction preferences include a no-em-dash rule, so raw failures can include correct answers that violate style. I retained raw results and separated reviewed adjustments.

For Qwen3.8-27B, six style-only failures and one confirmed grader fault treated as passes change 91/105 to **98/105 adjusted**, preserving the denominator. Counting three disputed haystack trials would give 101/105, an upper bound only; one also includes a model error. Other profiles have no computed adjusted score, so their raw results cannot be fairly compared with this adjusted figure.

## Directing delivery under constraints

Swift-1.5-Qwen3.8-27B initially failed to fit. I questioned reducing KV-cache precision before accounting for speculative decoding and its vision projector. The cache retains information from prior context; speculative decoding uses draft tokens to accelerate generation; the projector handles image input.

The agent tested configuration copies. Disabling speculative decoding left 423 MiB free, below the 1,024 MiB requirement. Moving the projector to system RAM as well left 1,527 MiB free while preserving 131,072 context tokens and q8_0 cache. I approved that configuration; its speed consequence was recorded separately. [Fitting investigation](https://github.com/scmalone/llm-eval/blob/main/docs/devlog/2026-11-06-swift-fits-and-scores.md)

I also narrowed expensive run proposals and requested updates after each phase. Checkpointing and phase-level reruns limited repeated work. Signal drills tested restoration of the production server after interruption.

A vision exemption let a phase grade nothing. Desktop memory use changed which configurations fit. And part of a reported speed gain came from reducing the context. We corrected those claims and added checks.

## Assumptions and limits

| Boundary | Interpretation |
|---|---|
| One desktop and GPU | Findings describe this hardware and operating environment. |
| Task concentration | Twenty-four of 35 core tasks use llm-eval snapshots, limiting evidence about unfamiliar projects. |
| Three attempts per task | Repeats test consistency; 105 attempts are still only 35 distinct tasks. |
| Different modes and versions | Runtime, context, output, compaction, and grader identity accompany results. Historical suites remain separate. |
| Failure attribution | Model timeouts count against completion; infrastructure/capacity failures are separate. Missed depth targets are unmeasured. |
| Small suites | Perfect scores establish success on those examples, not general capability. |
| Public evidence | Aggregate data and selected logs are public. Private raw runs and machine dependencies prevent independent replay of this snapshot. |

The bench-v2 charts show observed counts. The bench-v3.7 study reports paired intervals and states its equivalence rule. Speed, memory, and quality use separate measures.

## Why I started with Qwen

I chose Qwen3.8-27B after the frozen core comparison. Qwen3.8-Flash-Next-GSQ-RCO was competitive on those workloads, although its low-bit IQ3_S quantization left me cautious and Strata development was moving quickly. Qwen3.8-27B (UD-IQ4_XS build) and the Strata configuration met the equivalence rule in the rule-following study, so I kept Qwen at that point. My later choice was Inkling-2-Mini, based on its results across the full suite and the shared slim workload. Setup is pending. [Rule-following study](case-study-v3-rule-following.md) · [Later model results](model-evals-2026-11-29.md)

The suite is reusable now. Next I'd fix the haystack and matcher issues and apply the same audit rules to every profile. I'd also test work from unfamiliar projects, make the document cases harder, and show how much results vary across attempts.

### Notes from the original write-up

Published November 13, 2026; November update added November 25 from the bench-v3.7 snapshot. Selected screens ran November 5 and 6; repeated core ran November 7 to 9. Additional campaigns have their own dates. No new model runs were performed for this write-up. Historical screens and coverage additionally use private queue, operator, and manifest records. Exact names were checked against recorded model artifacts and model-card references; quantization is listed separately. Strata is a runtime, not a model name.

</details>
