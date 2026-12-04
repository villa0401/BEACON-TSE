"""Recompute the paper's accuracy and cluster tables from the released data."""

from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
from statistics import mean


METHODS = ("zero_shot", "codet", "srank", "b4", "sstar", "expairt", "beacon")
CONSENSUS_COMPARISON = ("codet", "srank", "b4", "beacon")
ABLATIONS = ("llm_tests_only", "srank_hybrid", "code_only", "code_plus_execution_evidence")
ACCURACY_COLUMNS = (
    "experiment", "model", "dataset", "difficulty", "k", "scope", "method", "correct", "total", "pass_at_1",
)


def grouped(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return groups


def discriminative(row):
    return 0 < len(row["correct_candidate_ids"]) < row["k"]


def outcomes(rows, methods):
    counts = Counter()
    for row in rows:
        correct = set(row["correct_candidate_ids"])
        for method in methods:
            passed = bool(correct) if method == "oracle" else row["selected_ids"][method] in correct
            counts[method] += passed
    return [{"method": method, "correct": counts[method], "total": len(rows),
             "pass_at_1": round(100 * counts[method] / len(rows), 2) if rows else None}
            for method in methods]


def with_outcomes(labels, rows, methods):
    return [{**labels, **result} for result in outcomes(rows, methods)]


def accuracy_csv(rows):
    key_fields = ACCURACY_COLUMNS[:5]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=ACCURACY_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for key, group in sorted(grouped(rows, *key_fields).items()):
        labels = dict(zip(key_fields, key))
        methods = tuple(method for method in METHODS if method in group[0]["selected_ids"])
        if key[0] in ("main", "larger_pool"):
            methods += ("oracle",)
        writer.writerows(with_outcomes({**labels, "scope": "all"}, group, methods))
        writer.writerows(with_outcomes({**labels, "scope": "discriminative"},
                                       [row for row in group if discriminative(row)], methods))
    return buffer.getvalue()


def analysis_clusters(row):
    if row.get("cluster_status") == "no_usable_inputs":
        return [set(range(1, row["k"] + 1))]
    return [set(group) for group in row["observed_clusters"]] + [
        {candidate} for candidate in row["unclustered_candidate_ids"]
    ]


def non_dominant(row):
    correct = set(row["correct_candidate_ids"])
    clusters = [set(group) for group in row["observed_clusters"]] if row["k"] == 10 else analysis_clusters(row)
    largest_size = max(map(len, clusters), default=0)
    return (any(correct & group for group in clusters if len(group) < largest_size)
            and all(not (correct & group) for group in clusters if len(group) == largest_size))


def paper_tables(rows):
    main = [r for r in rows if r["experiment"] == "main"]
    larger = [r for r in rows if r["experiment"] == "larger_pool"]
    table_i = []
    for (model, dataset, difficulty), group in sorted(grouped(main, "model", "dataset", "difficulty").items()):
        table_i.extend(with_outcomes(dict(model=model, dataset=dataset, difficulty=difficulty),
                                     group, (*METHODS, "oracle")))

    table_ii = []
    for (model, dataset), group in sorted(grouped(main, "model", "dataset").items()):
        table_ii.extend(with_outcomes(dict(model=model, dataset=dataset),
                                      [r for r in group if discriminative(r)], METHODS[1:]))

    failures = Counter(r["failure_mode"] for r in main if "failure_mode" in r)
    failure_total = sum(failures.values())
    table_iii = [{"failure_mode": label, "cases": count, "share": round(100 * count / failure_total, 1)}
                 for label, count in sorted(failures.items())]

    table_vi = []
    for model in ("gpt-5.2", "claude-sonnet-4-6"):
        for experiment in ("main", *ABLATIONS):
            group = [r for r in rows if r["model"] == model and r["experiment"] == experiment]
            for scope, subset in (("all", group), ("discriminative", [r for r in group if discriminative(r)])):
                method = "srank" if experiment == "srank_hybrid" else "beacon"
                table_vi.extend(with_outcomes(dict(model=model, experiment=experiment, scope=scope), subset, (method,)))

    table_vii = []
    eligible = [r for r in main if non_dominant(r)]
    for (model,), group in sorted(grouped(eligible, "model").items()):
        table_vii.extend(with_outcomes(dict(model=model), group, CONSENSUS_COMPARISON))
    table_vii.extend(with_outcomes(dict(model="overall"), eligible, CONSENSUS_COMPARISON))

    table_viii = []
    gpt = [r for r in main if r["model"] == "gpt-5.2"]
    for (dataset, difficulty, k), group in sorted(grouped(gpt + larger, "dataset", "difficulty", "k").items()):
        counts = [len(analysis_clusters(r)) for r in group]
        table_viii.append(dict(dataset=dataset, difficulty=difficulty, k=k,
                               average_clusters=round(mean(counts), 2),
                               average_cluster_size=round(mean(k / n for n in counts), 2)))

    table_ix = []
    size_comparison = larger + [r for r in gpt if r["difficulty"] in ("hard", "advanced")]
    size_groups = grouped(size_comparison, "dataset", "difficulty", "k")
    for (k,), group in grouped(size_comparison, "k").items():
        size_groups[("overall", "all", k)] = group
    for (dataset, difficulty, k), group in sorted(size_groups.items()):
        for scope, subset in (("all", group), ("non_dominant", [r for r in group if non_dominant(r)])):
            table_ix.extend(with_outcomes(dict(dataset=dataset, difficulty=difficulty, k=k, scope=scope),
                                          subset, CONSENSUS_COMPARISON))
    return {"table_I": table_i, "table_II": table_ii, "table_III": table_iii,
            "table_VI": table_vi, "table_VII": table_vii, "table_VIII": table_viii, "table_IX": table_ix}


def main():
    data = Path(__file__).resolve().parent / "data"
    with (data / "task_results.jsonl").open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    if (data / "accuracy.csv").read_text(encoding="utf-8") != accuracy_csv(rows):
        raise ValueError("accuracy.csv does not match the per-task selections")
    print(json.dumps(paper_tables(rows), indent=2))


if __name__ == "__main__":
    main()
