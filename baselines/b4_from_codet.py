"""Generate or replay CodeT tests on a fixed candidate pool, then rank with B4.

Example:
  python b4_from_codet.py --dataset lcb --generate-tests \
    --testcases baselines/testcases/hard_gpt-5.2.json \
    --candidates BEACON/results/hard_gpt-5.2_lcb/candidates.json \
    --output-dir BEACON/baselines/B4/results/hard_gpt-5.2_lcb

With both --generate-tests and --testcases, existing standard-I/O records are
reused. LCB Solution-method records require call-json-v2 cases and are
regenerated when only legacy standard-I/O cases exist.
At most 100 tests per task are used for the passing matrix.
"""

import argparse
import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path

from b4_selector import rank_b4
from lcb_callbased import TEST_FORMAT, call_spec, valid_call_cases

sys.path.append(str(Path(__file__).resolve().parents[1]))
from testcase_dedup import deduplicate_by_input
from experiment_config import candidate_identity, ensure_manifest, file_digest, validate_baseline_test_source

MAX_TESTS = 100
MAX_GENERATION_TASKS = 10


def _read(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def _digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _executor(dataset):
    if dataset in ("lcb", "codecontest"):
        from cluster_codecontest import (execute_multiprocess, livecodebench_compare,
                                         wrap_code_for_execution)

        return (lambda code, inputs, task: execute_multiprocess(
                    wrap_code_for_execution(code, task["fn_name"]) if task.get("fn_name") else code,
                    inputs, timeout=5.0),
                lambda actual, expected, task: livecodebench_compare(actual, expected))
    if dataset == "evalplus":
        from codet_srank_evalplus import (
            _load_evalplus_problems, _safe_parse_expected,
            evalplus_compare, execute_callbased_multiprocess,
        )

        return (
            lambda code, inputs, task: execute_callbased_multiprocess(
                code, task["entry_point"], inputs, timeout=5.0
            ),
            lambda actual, expected, task: evalplus_compare(
                actual, _safe_parse_expected(expected), atol=task.get("atol", 0) or 0
            ),
            _load_evalplus_problems,
        )
    raise ValueError(f"unsupported dataset: {dataset}")


async def _generate_cases(record, dataset, model, rounds, tests_per_round,
                          temperature, call_based=None):
    from openai import AsyncOpenAI

    # The legacy CodeT modules set a local proxy during import. Restore the
    # caller's network settings before constructing the API client.
    proxy_names = ("http_proxy", "https_proxy")
    proxies = {name: os.environ.get(name) for name in proxy_names}
    try:
        if dataset == "lcb":
            from codet_srank import generate_testcases_codet
        elif dataset == "codecontest":
            from codet_srank_codecontest import generate_testcases_codet
        else:
            raise ValueError(f"test generation not supported for {dataset}")
    finally:
        for name, value in proxies.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    api_key = os.getenv("B4_API_KEY") or os.getenv("API_KEY_GEN")
    if not api_key:
        raise ValueError("set B4_API_KEY or API_KEY_GEN for CodeT test generation")
    base_url = os.getenv("B4_API_BASE_URL") or os.getenv("API_BASE_URL")
    client = AsyncOpenAI(api_key=api_key, **({"base_url": base_url} if base_url else {}))
    try:
        cases = []
        # At most two LLM requests per task run together.
        for start in range(0, rounds, 2):
            remaining = MAX_TESTS - len(cases)
            if remaining <= 0:
                break
            generation_args = ((record, model, client, temperature,
                                min(tests_per_round, remaining), 1))
            batches = await asyncio.gather(*(
                generate_testcases_codet(
                    *generation_args, **({"call_based": call_based} if dataset == "lcb" else {})
                ) for _ in range(min(2, rounds - start))
            ))
            for generated in batches:
                cases.extend(generated[:MAX_TESTS - len(cases)])
        return cases
    finally:
        await client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("lcb", "codecontest", "evalplus"), required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--testcases", type=Path, help="saved CodeT tests from the same model")
    parser.add_argument("--generate-tests", action="store_true")
    parser.add_argument("--retry-empty", action="store_true",
                        help="retry zero-test records; nonempty records are never regenerated")
    parser.add_argument("--phase", choices=("all", "tests", "matrices", "selections"), default="all")
    parser.add_argument("--beta", choices=("1e4", "1e5", "1e6"),
                        help="rank one beta value and save it in a separate result directory")
    parser.add_argument("--beta-output-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--evalplus-name", choices=("humaneval", "mbpp"))
    parser.add_argument("--test-model", help="single test generation model; defaults to the candidate pool model")
    parser.add_argument("--pool-model", help="validate the candidate source against this model")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--tests-per-round", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--limit", type=int, help="process at most this many matched tasks")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dataset == "evalplus" and not args.evalplus_name:
        parser.error("--evalplus-name is required for evalplus")
    if not args.generate_tests and not args.testcases:
        parser.error("provide --testcases, --generate-tests, or both")
    if args.retry_empty and not args.generate_tests:
        parser.error("--retry-empty requires --generate-tests")
    if args.phase == "tests" and not args.generate_tests:
        parser.error("--phase tests requires --generate-tests")
    if args.phase in ("matrices", "selections") and args.generate_tests:
        parser.error(f"--phase {args.phase} cannot generate tests")
    if args.phase == "selections" and not args.beta:
        parser.error("--phase selections requires --beta")
    if args.beta_output_dir and not args.beta:
        parser.error("--beta-output-dir requires --beta")
    if args.generate_tests and args.dataset == "evalplus":
        parser.error("EvalPlus test generation is not supported by this BEACON candidate runner")
    if args.rounds < 1 or args.tests_per_round < 1:
        parser.error("--rounds and --tests-per-round must be positive")

    try:
        identity = candidate_identity(args.candidates, args.dataset,
                                      models=[args.pool_model] if args.pool_model else None)
    except ValueError as exc:
        parser.error(str(exc))
    difficulty = identity["difficulty"]
    if len(identity["models"]) != 1:
        parser.error("this run requires a single-model BEACON candidate pool")
    pool_model = identity["models"][0]
    if args.test_model and args.test_model != pool_model:
        parser.error("--test-model must match the candidate pool model")
    if args.testcases:
        expected_stem = (f"{difficulty}_{pool_model}" if args.dataset == "lcb"
                         else f"codecontest_test_{difficulty}_{pool_model}")
        if args.testcases.stem != expected_stem:
            parser.error(f"testcase filename must be {expected_stem}.json")

    records = {str(item["question_id"]): item for item in _read(args.candidates)["records"]
               if not item.get("candidate_generation_incomplete")}
    candidates = {qid: item["code_list"] for qid, item in records.items()}
    call_specs = ({qid: call_spec(item, candidates[qid]) for qid, item in records.items()}
                  if args.dataset == "lcb" else {})
    if args.testcases and not args.testcases.exists():
        parser.error(f"testcase file does not exist: {args.testcases}")
    if args.testcases:
        validate_baseline_test_source(args.testcases, identity, [pool_model])
    source_records = ({str(item["question_id"]): item
                       for item in _read(args.testcases)} if args.testcases else {})
    fallback_ids = {qid for qid, item in source_records.items()
                    if item.get("codet_fallback") == "first_candidate_no_usable_tests"}
    incompatible = [qid for qid, item in source_records.items()
                    if qid not in fallback_ids and call_specs.get(qid) and
                    (item.get("test_format") != TEST_FORMAT or
                     not valid_call_cases(item.get("codet_testcases", [])))]
    if incompatible and not args.generate_tests:
        parser.error(f"{len(incompatible)} Solution-method CodeT records lack {TEST_FORMAT} tests; "
                     "regenerate those CodeT records before running B4")
    source_tests = ({qid: item["codet_testcases"]
                      for qid, item in source_records.items()
                      if qid in fallback_ids or not call_specs.get(str(item["question_id"])) or
                      (item.get("test_format") == TEST_FORMAT and
                       valid_call_cases(item.get("codet_testcases", [])))}
                    )
    tests_path = args.output_dir / "testcases.json"
    cache = ({str(item["question_id"]): item for item in _read(tests_path)}
             if tests_path.exists() else {})
    if any(item.get("test_model") != pool_model for item in cache.values()):
        parser.error("output directory contains testcases from another or unknown model")
    cache = {qid: item for qid, item in cache.items()
             if not call_specs.get(qid) or (item.get("test_format") == TEST_FORMAT
                                             and valid_call_cases(item.get("codet_testcases", [])))}
    tests = {}
    for qid in candidates:
        items = (cache[qid]["codet_testcases"] if qid in cache else
                 source_tests.get(qid, []))
        tests[qid] = deduplicate_by_input([case for case in items if isinstance(case, dict)
                      and isinstance(case.get("input"), str)
                      and isinstance(case.get("output"), str)])[:MAX_TESTS]
    matched = [qid for qid in candidates if candidates[qid]]
    if args.limit is not None:
        matched = matched[:args.limit]
    if args.phase in ("matrices", "selections") and any(qid not in cache and qid not in fallback_ids for qid in matched):
        parser.error(f"--phase {args.phase} requires current-format testcases.json for every selected task; run --phase tests first")
    completed = sum(qid in cache or qid in source_tests for qid in matched)
    empty_existing = sum((qid in cache or qid in source_tests) and not tests[qid] for qid in matched)
    print(f"candidates={len(candidates)}, selected={len(matched)}, "
          f"existing records={completed}, absent records={len(matched) - completed}, "
          f"empty existing={empty_existing}")
    if args.dry_run:
        return

    manifest = {**identity, "test_model": pool_model,
                "test_source": str(args.testcases.resolve()) if args.testcases else None,
                "test_source_digest": file_digest(args.testcases) if args.testcases else None,
                "rounds": args.rounds, "tests_per_round": args.tests_per_round,
                "temperature": args.temperature, "max_tests": MAX_TESTS}
    ensure_manifest(args.output_dir / "run_manifest.json", manifest,
                    [tests_path, args.output_dir / "passing_matrices.json"])

    if args.generate_tests:
        for item in cache.values():
            item["codet_testcases"] = item["codet_testcases"][:MAX_TESTS]
        for qid in matched:
            if qid in cache or qid in source_tests:
                cache[qid] = {"question_id": qid, "test_model": pool_model,
                              "codet_testcases": tests[qid],
                              **({"test_format": TEST_FORMAT} if call_specs.get(qid) else {})}
        _save(tests_path, list(cache.values()))

        pending = [qid for qid in matched
                   if qid not in cache or (args.retry_empty and not tests[qid])]
        if pending:
            async def generate_pending():
                # Ten tasks, with two requests each, cap in-flight LLM calls at 20.
                semaphore = asyncio.Semaphore(MAX_GENERATION_TASKS)

                async def generate_one(qid):
                    async with semaphore:
                        generation_args = (records[qid], args.dataset, pool_model,
                                           args.rounds, args.tests_per_round, args.temperature)
                        cases = await _generate_cases(
                            *generation_args, **({"call_based": call_specs[qid]}
                                                if call_specs.get(qid) else {})
                        )
                        return qid, deduplicate_by_input(cases)[:MAX_TESTS]

                for finished in asyncio.as_completed([generate_one(qid) for qid in pending]):
                    qid, cases = await finished
                    tests[qid] = cases
                    cache[qid] = {"question_id": qid, "test_model": pool_model,
                                  "codet_testcases": cases,
                                  **({"test_format": TEST_FORMAT} if call_specs.get(qid) else {})}
                    _save(tests_path, list(cache.values()))
                    print(f"{qid}: generated {len(cases)} CodeT tests")

            asyncio.run(generate_pending())

    if args.phase == "tests":
        return

    matrix_path = args.output_dir / "passing_matrices.json"
    matrices = {item["question_id"]: item for item in _read(matrix_path)} if matrix_path.exists() else {}
    def source_digest(qid):
        digest_input = {"codes": candidates[qid], "tests": tests[qid]}
        if call_specs.get(qid):
            digest_input["test_format"] = TEST_FORMAT
        return _digest(digest_input)

    if args.phase == "selections":
        stale = [qid for qid in matched if qid in matrices and
                 matrices[qid].get("source_digest") != source_digest(qid)]
        if stale:
            parser.error(f"{len(stale)} passing matrices are stale; run --phase matrices first")
    else:
        runner = _executor(args.dataset)
        execute, compare = runner[:2]
        problems = runner[2](args.evalplus_name) if args.dataset == "evalplus" else {}
        for qid in matched:
            cases = tests[qid]
            if not cases:
                if qid in matrices:
                    del matrices[qid]
                    _save(matrix_path, list(matrices.values()))
                print(f"{qid}: no CodeT tests; " +
                      ("first-candidate fallback" if qid in fallback_ids else "skipped"))
                continue
            digest = source_digest(qid)
            if qid in matrices and matrices[qid].get("source_digest") == digest:
                continue
            task = problems.get(qid, {})
            if call_specs.get(qid):
                task = {"fn_name": call_specs[qid][0]}
            if args.dataset == "evalplus" and not task.get("entry_point"):
                print(f"{qid}: no EvalPlus entry point; skipped")
                continue
            inputs = [case["input"] for case in cases]
            expected = [case["output"] for case in cases]
            matrix = []
            for code in candidates[qid]:
                outputs = execute(code, inputs, task)
                if len(outputs) != len(expected):
                    raise ValueError(f"{qid}: executor returned {len(outputs)} outputs for {len(expected)} tests")
                matrix.append([
                    int(actual != "__error__" and compare(actual, oracle, task))
                    for actual, oracle in zip(outputs, expected)
                ])
            matrices[qid] = {
                "question_id": qid,
                "source_digest": digest,
                "passing_matrix": matrix,
            }
            _save(matrix_path, list(matrices.values()))
            print(f"{qid}: {len(matrix)} candidates x {len(expected)} tests")

    for beta_0 in ((float(args.beta),) if args.beta else (1e4, 1e5, 1e6)):
        results = []
        for qid in matched:
            if qid not in matrices:
                if qid in fallback_ids:
                    results.append({
                        "question_id": qid,
                        "code_list": [candidates[qid][0]],
                        "selected_index": 1,
                        "selected_group": [1],
                        "log_score": None,
                        "groups": [],
                        "fallback": "first_candidate_no_usable_tests",
                    })
                continue
            groups = rank_b4(matrices[qid]["passing_matrix"], beta_0=beta_0)
            winner = groups[0][0][0]
            results.append({
                "question_id": qid,
                "code_list": [candidates[qid][winner]],
                "selected_index": winner + 1,
                "selected_group": [index + 1 for index in groups[0][0]],
                "log_score": groups[0][1],
                "groups": [
                    {"candidate_indices": [index + 1 for index in members], "log_score": score}
                    for members, score in groups
                ],
            })
        if args.beta:
            beta_dir = (args.beta_output_dir or
                        args.output_dir.parent.parent / f"beta_{beta_0:.0e}" /
                        "results" / args.output_dir.name)
            path = beta_dir / "selected_codes.json"
        else:
            path = args.output_dir / f"beta_{int(beta_0):.0e}.json"
        _save(path, results)
        print(f"{path}: {len(results)} selections")
    missing = [qid for qid in matched if qid not in matrices and qid not in fallback_ids]
    _save(args.output_dir / "incomplete_question_ids.json", missing)
    if missing:
        print(f"{len(missing)} tasks have no passing matrix; see incomplete_question_ids.json",
              file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
