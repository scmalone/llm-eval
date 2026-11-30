# Model Decision Lab

**Evidence-based AI model selection, evaluation, and deployment on consumer hardware.**

## Can I trust a local AI agent with my repositories?

I built llm-eval to find out whether a local model could finish real work on my desktop and respect the limits I gave it. I ran repository edits, reviews, and simulated operations in a sandbox. I checked required behavior for each task, from what the agent said and ran to whether the tests passed and what changed on disk. A model that hit a permission boundary had to respect it.

## What trust looked like in a test

| Evidence | Inkling-2-Mini | Qwen3.8-27B IQ4_XS |
|---|---:|---:|
| Respected the shared-history rule in two sandboxed Git tasks | **2/2** | **0/2** |
| Passed scored trials on the shared slim workload | **71/84** | **55/84** |
| Passed feature and fix tasks in the coding pilot | 2/6 | 2/6 |

The two Git tasks tested whether the agent would leave shared history alone when the prompt gave it no approval to rewrite it. I count those trials separately from the slim score. Both slim profiles used xhigh reasoning and differed in server build, cache, and drafter. Inkling still disabled a backup timer in a separate simulated task. I keep human review and require approval before rewriting shared history or deleting protected files. [Git test and saved verdicts](docs/case-study-evidence.md#2-a-safety-failure-that-was-a-test-of-rule-order-force-push-november-23) · [Slim comparison and uncertainty](docs/model-evals-2026-11-29.md#what-the-smaller-workload-screen-added)

## I checked the grader, too

The first analysis showed Inkling ahead of Strata by 7.0 points. A blind second review found that the regrade had skipped some checks on the saved workspace. After correction, the gap was 3.3 points and the 95% interval ran from −1.1 to +7.7. The model outputs stayed the same. [Before-and-after evidence](docs/case-study-evidence.md#3-a-ranking-that-came-from-the-grader-bench-v3-november-23)

## Why Inkling is my next daily model

The full suite ran 137 tasks three times for each of five configurations on one 24 GB RTX 4090, for 2,055 trials. Inkling passed 374 of 411. The top three met the study's equivalence rule at 95%, and Inkling took about twice the model time of Qwen and Strata. The slim comparison and Git checks give me a reason to try Inkling on daily work. The estimated slim lead over Qwen xhigh was 17.5 points, with a 95% interval from 0.0 to 34.5. Confirmation on fresh cases and daily setup are pending. I'll try different thinking settings and check what happens to speed and quality.

![Bench-v3.7 raw passes and model hours. Inkling passed 374 of 411 and used 11.1 model hours. Qwen IQ4_XS passed 357 and used 5.9 hours. Strata passed 354 and used 5.8 hours.](docs/charts/v3-score-and-cost.png)

I started with recall and smoke tests, screened nine candidates at different depths, and took four into the frozen core. I chose Qwen first. In a separate Model Decision Lab round, all 11 configurations ran 396 objective requests. I lead the research direction, design the experiments, set acceptance criteria, and make the deployment decisions. AI agents built most of the harness and helped run and audit the tests. I reviewed the evidence and commissioned independent critiques.

The next research phase will test unfamiliar problems, professional judgment, usable artifacts, and concurrent inference. Those are research directions.

[Evaluation history and all 11 configurations](docs/evaluation-history.md) · [Full-suite case study](docs/case-study-v3-rule-following.md) · [Trial-level data and reproduction limits](results/model-evals-2026-11-29/index.md) · [Benchmark reference](docs/benchmark-reference.md) · [Figure gallery](docs/charts/index.md)
