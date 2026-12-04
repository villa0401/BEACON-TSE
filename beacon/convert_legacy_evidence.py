"""One-time, offline conversion of frozen BEACON short evidence to Stage-3 input.

Exact rendered cache rows are matched to the historical short evidence. Original
testcase indices are retained even when preceding all-error rows were filtered.
No candidates are executed, no clusters are changed, and no LLM is imported.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiment_config import candidate_identity, digest, file_digest, read_json, save_json
from beacon.frozen_evidence import ERROR, SCHEMA, output_options, validate_evidence


def indexed(items, key):
    result = {str(item[key]): item for item in items}
    if len(result) != len(items):
        raise ValueError(f"Duplicate {key}")
    return result


def short_rows(qid, evidence, rows, representatives, candidate_count):
    for index, row in enumerate(rows, 1):
        if row.get("testcase_index") != index or not isinstance(row.get("input"), str):
            raise ValueError(f"{qid}: invalid archived testcase index/input at {index}")
        if not isinstance(row.get("outputs"), list) or len(row["outputs"]) != candidate_count:
            raise ValueError(f"{qid}: wrong execution column count at {index}")
    usable = [row for row in rows if any(value != ERROR for value in row["outputs"])]
    # Preserve the original Stage-2 fallback when *all* rows are all-error.
    pool = usable if usable else rows
    if evidence in ("", "No differing test cases found after deduplication.",
                    "No participating codes (all outputs are errors)."):
        return []
    remaining, recovered = evidence, []
    used = set()
    while remaining:
        number = len(recovered) + 1
        matches = []
        for row in pool:
            if row["testcase_index"] in used:
                continue
            lines = [f"--- Test Case {number} ---", f"Input:\n{row['input'].strip()}"]
            lines.extend(f"Code {cid} output: {str(row['outputs'][cid - 1])}" for cid in representatives)
            block = "\n".join([*lines, ""])
            if remaining.startswith(block) and (len(remaining) == len(block) or
                                                remaining[len(block):].startswith("\n--- Test Case ")):
                matches.append((row, block))
        if not matches:
            raise ValueError(f"{qid}: historical short evidence does not match cache at test {number}")
        # Identical duplicate archive rows are interchangeable; distinct matches
        # are ambiguous, so never guess which execution evidence was selected.
        if len({digest([row["input"].strip(), row["outputs"]]) for row, _ in matches}) != 1:
            raise ValueError(f"{qid}: ambiguous historical short evidence at test {number}")
        row, block = matches[0]
        used.add(row["testcase_index"])
        recovered.append(row)
        remaining = remaining[len(block):]
        if remaining:
            remaining = remaining[1:]  # the separator between rendered blocks
    return recovered


def convert(source, dataset, task_ids=None, seed=42):
    source = Path(source).resolve()
    snapshot = read_json(source / "config_snapshot.json")
    models = snapshot.get("DEBATE_MODELS") or snapshot.get("GENERATION_MODELS")
    if not isinstance(models, list) or len(models) != 1:
        raise ValueError("Expected one historical Judge model")
    identity = candidate_identity(source / "candidates.json", dataset)
    candidates = indexed(read_json(source / "candidates.json")["records"], "question_id")
    clusters = indexed(read_json(source / "clusters.json")["records"], "question_id")
    selected_path = source / "selected_codes.json"
    selections = indexed(read_json(selected_path), "question_id") if selected_path.exists() else {}
    wanted = set(task_ids) if task_ids else set(candidates)
    if not wanted <= set(candidates):
        raise ValueError(f"Unknown task IDs: {sorted(wanted - set(candidates))}")
    if snapshot.get("DEBATE_EVIDENCE_MODE", "mds_only") != "mds_only":
        raise ValueError("Converter expects historical mds_only short evidence")
    names = ["candidates.json", "clusters.json", "config_snapshot.json"]
    if selected_path.exists():
        names.append("selected_codes.json")
    if (source / "candidate_manifest.json").exists():
        names.append("candidate_manifest.json")
    manifest = {"source_dir": str(source), "dataset": dataset, "configuration": snapshot,
                "candidate_identity": identity,
                "files": {name: {"path": str(source / name), "sha256": file_digest(source / name)} for name in names},
                "evidence_policy": "historical_visible_short", "option_seed": seed}
    records = []
    for qid, candidate in candidates.items():
        if qid not in wanted:
            continue
        if qid not in clusters:
            raise ValueError(f"{qid}: missing frozen cluster")
        cluster, codes = clusters[qid], candidate["code_list"]
        if cluster.get("code_list") != codes or cluster.get("prompt") != candidate.get("prompt"):
            raise ValueError(f"{qid}: frozen candidate/cluster source differs")
        ids, groups = cluster["outputs_candidates"], cluster["output_cluster"]
        if not ids or any(type(cid) is not int or not 1 <= cid <= len(codes) for cid in ids):
            raise ValueError(f"{qid}: invalid frozen representatives")
        if ids != [group[0] for group in groups if group]:
            raise ValueError(f"{qid}: frozen representative/group order differs")
        path = source / "testcases" / ("".join(c if c.isalnum() else "_" for c in qid) + "_testcases.json")
        rows = read_json(path)
        recovered = short_rows(qid, cluster.get("input_output_str", ""), rows, ids, len(codes))
        cases = []
        for row in recovered:
            outputs = {str(cid): str(row["outputs"][cid - 1]) for cid in ids}
            test_input = row["input"].strip()
            options, mapping = output_options(qid, candidate["prompt"], test_input, outputs, seed)
            cases.append({"testcase_id": f"{qid}:{row['testcase_index']}",
                          "source_testcase_index": row["testcase_index"], "input": test_input,
                          "representative_outputs": outputs, "output_options": options,
                          "option_mapping": mapping})
        included = {cid for group in groups for cid in group}
        excluded = [{"candidate_id": cid,
                     "reason": "all_execution_outputs_error" if rows and all(row["outputs"][cid - 1] == ERROR for row in rows)
                     else "excluded_by_frozen_stage2"}
                    for cid in range(1, len(codes) + 1) if cid not in included]
        records.append({"question_id": qid, "problem": candidate["prompt"],
                        "representatives": [{"candidate_id": cid, "code": codes[cid - 1],
                                             "cluster_members": group} for cid, group in zip(ids, groups)],
                        "excluded_candidates": excluded, "testcases": cases,
                        "source_manifest": {"cluster_record_digest": digest(cluster),
                                            "testcase_file": str(path), "testcase_sha256": file_digest(path)},
                        "legacy_selection": selections.get(qid)})
    defaults = {"model": models[0], "temperature": snapshot.get("DEBATE_TEMPERATURE", 0.3),
                "max_tokens": 16384, "timeout": 300}
    if snapshot.get("API_BASE_URL"):
        defaults["api_base_url"] = snapshot["API_BASE_URL"]
    data = {"schema": SCHEMA, "dataset": dataset, "source_manifest": manifest,
            "judge_defaults": defaults, "records": records}
    validate_evidence(data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument("--dataset", choices=("lcb", "codecontest"), required=True)
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    source, target = args.source_dir.resolve(), args.output_file.resolve()
    if target.is_relative_to(source):
        parser.error("Converted evidence must be outside the historical source directory")
    data = convert(source, args.dataset, args.task_id, args.seed)
    if not args.check_only:
        if target.exists() and read_json(target) != data:
            parser.error("Output contains different evidence; choose a new output file")
        if not target.exists():
            save_json(target, data)
    print(f"CONVERTED_EVIDENCE_VALID tasks={len(data['records'])} short_tests={sum(len(r['testcases']) for r in data['records'])}")
    print("CHECK_ONLY: no files changed" if args.check_only else str(target))


if __name__ == "__main__":
    main()
