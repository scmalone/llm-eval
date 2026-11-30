"""Rebuild published counts and slim comparisons from the two JSONL tables."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean

HERE = Path(__file__).resolve().parent


def read_rows(filename, key):
    with (HERE / filename).open() as source:
        rows = [json.loads(line) for line in source]
    if len(rows) != len({tuple(row[field] for field in key) for row in rows}):
        raise ValueError(f"{filename} contains duplicate rows")
    return rows


def counts(results):
    values = list(results)
    return {"passed": sum(values), "total": len(values)}


def by_config(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["config"]].append(row)
    return grouped


def workload_rollup(rows):
    result = counts(row["pass"] for row in rows)
    result["recorded_check_passes"] = sum(row["recorded_check_pass"] for row in rows)
    result["automated_passes"] = sum(row["automated_pass"] for row in rows)
    times = [row["model_seconds"] for row in rows if row["model_seconds"] is not None]
    result["model_seconds"] = round(sum(times), 3)
    result["model_time_coverage"] = len(times)
    result["recorded_output_limit_hits"] = sum(row["length_finishes"] or 0 for row in rows)
    if rows[0]["cohort"] == "coding_pilot":
        result["trials_with_fixture_fault"] = sum(row["fixture_fault"] for row in rows)
    if rows[0]["cohort"] == "slim_v39":
        for tier in ("scored", "canary"):
            result[tier] = counts(row["pass"] for row in rows if row["tier"] == tier)
        tasks = defaultdict(list)
        for row in rows:
            if row["tier"] == "scored":
                tasks[row["task"]].append(row["pass"])
        result["pass_all_three"] = counts(all(values) for values in tasks.values() if len(values) == 3)
    return result


def scenario_scores(rows):
    tasks = defaultdict(list)
    for row in rows:
        if row["tier"] == "scored":
            tasks[row["scenario"], row["task"]].append(int(row["pass"]))
    scenarios = defaultdict(list)
    for (scenario, _), outcomes in tasks.items():
        scenarios[scenario].append(mean(outcomes) * 100)
    return {scenario: mean(values) for scenario, values in scenarios.items()}


def compare(slim, candidate, anchor, basis):
    selected = {
        name: [row for row in slim[name] if basis == "revised" or row["fixture_basis"] == "shared"]
        for name in (candidate, anchor)
    }
    keys = [{(r["task"], r["repeat"], r["tier"]) for r in rows} for rows in selected.values()]
    if not keys[0] or keys[0] != keys[1]:
        raise ValueError(f"{candidate} and {anchor} have different paired trials")
    candidate_scores = scenario_scores(selected[candidate])
    anchor_scores = scenario_scores(selected[anchor])
    differences = [candidate_scores[k] - anchor_scores[k] for k in sorted(anchor_scores)]
    generator = random.Random(1)
    boot = sorted(mean(generator.choices(differences, k=len(differences))) for _ in range(10_000))
    return {
        "candidate": candidate, "anchor": anchor, "basis": basis, "scenarios": len(differences),
        "candidate_scored": counts(r["pass"] for r in selected[candidate] if r["tier"] == "scored"),
        "anchor_scored": counts(r["pass"] for r in selected[anchor] if r["tier"] == "scored"),
        "points": round(mean(differences), 4),
        "interval_95": [round(boot[250], 4), round(boot[9750], 4)],
    }


def benchmark_rollup(rows):
    result = {"items": len(rows), "output_limit_hits": sum(row["finish"] == "length" for row in rows)}
    for suite in ("ifeval", "ifbench", "bfcl"):
        selected = [row for row in rows if row["suite"] == suite]
        if selected:
            result[suite] = counts(row["passed"] for row in selected)
    return result


def summary():
    workload = read_rows("workload-trials.jsonl", ("cohort", "config", "task", "repeat"))
    benchmark = read_rows("benchmark-items.jsonl", ("config", "suite", "item"))
    cohorts = {
        cohort: by_config(r for r in workload if r["cohort"] == cohort)
        for cohort in ("full_v37", "slim_v39", "coding_pilot")
    }
    slim = cohorts["slim_v39"]
    comparisons = [compare(slim, config, "qwen_xhigh", "revised") for config in ("daisyrose", "bonsai", "lfm")]
    comparisons += [compare(slim, config, "qwen_xhigh", "shared")
                    for config in ("inkling", "strata", "muse", "qwen_16k", "daisyrose", "bonsai", "lfm")]
    comparisons.append(compare(slim, "inkling", "qwen_16k", "shared"))
    benchmarks = {config: benchmark_rollup(rows) for config, rows in by_config(benchmark).items()}
    capped = [r for r in benchmark if r["config"] == "bonsai" and r["finish"] == "length"]
    benchmarks["bonsai_capped_original"] = benchmark_rollup(capped)
    return {"schema_version": 1,
            "workload": {cohort: {config: workload_rollup(rows) for config, rows in configs.items()}
                         for cohort, configs in cohorts.items()},
            "benchmarks": benchmarks, "slim_comparisons": comparisons}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if summary.json differs.")
    args = parser.parse_args()
    rendered = json.dumps(summary(), indent=2, sort_keys=True) + "\n"
    if args.check:
        if (HERE / "summary.json").read_text() != rendered:
            raise SystemExit("summary.json differs from the trial tables")
        print("summary.json matches the trial tables")
    else:
        print(rendered, end="")
