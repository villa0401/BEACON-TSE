"""Stage-3 router. V3.1 is default; original Judge remains explicitly available."""
import argparse
import asyncio
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiment_config import digest, read_json, save_json
from beacon.frozen_evidence import validate_evidence


def original(args):
    if not args.source_dir or not args.dataset or args.evidence:
        raise ValueError("original requires --source-dir and --dataset, without --evidence")
    source, output = args.source_dir.resolve(), args.output_dir.resolve()
    if output.is_relative_to(source):
        raise ValueError("Original Judge reruns must be outside the historical source")
    snapshot = read_json(source / "config_snapshot.json")
    clusters = read_json(source / "clusters.json")
    if args.task_id:
        wanted = set(args.task_id)
        records = [r for r in clusters["records"] if str(r["question_id"]) in wanted]
        if len(records) != len(wanted):
            raise ValueError("Some requested original tasks are absent")
        clusters = {"records": records}
    if args.check_only:
        print(f"ORIGINAL_JUDGE_READY tasks={len(clusters['records'])}; no API calls or file changes")
        return
    binding = {"source_dir": str(source), "clusters_digest": digest(clusters),
               "judge_settings": {k: v for k, v in snapshot.items() if k.startswith("DEBATE_")}}
    path = output / "original_run_config.json"
    if path.exists():
        if read_json(path) != binding:
            raise ValueError("Original rerun source/configuration changed; choose another output directory")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("Original rerun requires its own output directory")
    # Invoke the existing implementation only when explicitly running this
    # branch. Neither conversion nor V3.1 imports the old Judge or config.
    if str(ROOT / "beacon") not in sys.path:
        sys.path.insert(0, str(ROOT / "beacon"))
    key = os.getenv("CODE_MUTATION_API_KEY") or os.getenv("API_KEY_DEBATE")
    if not key:
        raise ValueError("Set CODE_MUTATION_API_KEY or API_KEY_DEBATE")
    os.environ.setdefault("API_KEY_GEN", key)
    os.environ.setdefault("API_KEY_DEBATE", key)
    if os.getenv("CODE_MUTATION_API_BASE_URL"):
        os.environ["API_BASE_URL"] = os.environ["CODE_MUTATION_API_BASE_URL"]
    import config
    for name, value in snapshot.items():
        if name.startswith("DEBATE_") or name == "GENERATION_MODELS":
            setattr(config, name, value)
    config.RUN_OUTPUT_DIR = str(output)
    save_json(path, binding)
    save_json(output / "clusters.json", clusters)
    stage2 = source / "stage2_manifest.json"
    if stage2.exists():
        save_json(output / "stage2_manifest.json", read_json(stage2))
    from debate_select import main as old_judge
    asyncio.run(old_judge())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge-version", choices=("original", "v3_1"), default="v3_1")
    parser.add_argument("--judge-mode", choices=("itj", "itj_code_aware"), default="itj")
    parser.add_argument("--judge-input-mode", choices=("test_only", "code_only", "code_plus_testcases"),
                        default="test_only", help="Input ablation; default keeps Full ITJ unchanged")
    parser.add_argument("--source-dir", type=Path, help="Original branch only")
    parser.add_argument("--dataset", choices=("lcb", "codecontest"), help="Original branch only")
    parser.add_argument("--evidence", type=Path, help="V3.1 standardized evidence JSON only")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "run_state/beacon_judge_v3_1/testcase_cache")
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--model")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--api-base-url", help="Explicit V3.1 API endpoint override")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--invalid-prompt-max-attempts", type=int, default=8,
                        help="Maximum per-run attempts only for HTTP 400 invalid_prompt (default: 8)")
    parser.add_argument("--retry-deferred-policy", action="store_true",
                        help="Explicitly retry previously deferred provider invalid_prompt")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    if args.judge_version == "original":
        if args.judge_input_mode != "test_only":
            parser.error("Input ablations require --judge-version v3_1")
        if any(getattr(args, name) is not None for name in ("model", "temperature", "max_tokens", "timeout", "api_base_url")):
            parser.error("Request overrides are V3.1-only; original uses its frozen Judge configuration")
        original(args)
        return
    if not args.evidence or args.source_dir or args.dataset:
        parser.error("v3_1 requires --evidence; it does not read --source-dir/--dataset")
    if args.concurrency < 1 or args.max_retries < 1 or args.invalid_prompt_max_attempts < 1 or (args.max_tokens is not None and args.max_tokens < 1) or (args.timeout is not None and args.timeout <= 0):
        parser.error("Request limits must be positive")
    if args.retry_deferred_policy and args.judge_input_mode != "code_plus_testcases":
        parser.error("--retry-deferred-policy requires code_plus_testcases")
    if args.judge_input_mode != "test_only" and args.judge_mode != "itj":
        parser.error("Input ablations require --judge-mode itj; never combine with posthoc code-aware")
    data = read_json(args.evidence)
    records = validate_evidence(data)
    wanted = set(args.task_id) if args.task_id else {r["question_id"] for r in records}
    if not wanted <= {r["question_id"] for r in records}:
        parser.error("Requested tasks absent from evidence")
    from beacon.judge_itj import run_judge, validate_output_directory
    validate_output_directory(args.output_dir)
    if args.evidence.resolve() in {args.output_dir.resolve() / name for name in
                                   ("run_config.json", "run_log.json", "judge_logs.json", "selected_codes.json", "selected_codes_itj.json")}:
        parser.error("Evidence file overlaps a Judge output file")
    if args.check_only:
        from beacon.judge_itj import resolve_api_base_url
        count = sum(len(r["testcases"]) for r in records if r["question_id"] in wanted)
        address = resolve_api_base_url(data, {"api_base_url": args.api_base_url} if args.api_base_url else {})
        print(f"V3_1_JUDGE_READY tasks={len(wanted)} short_tests={count} mode={args.judge_mode} "
              f"input_mode={args.judge_input_mode} api_base_url={address}")
        return
    names = ("model", "temperature", "max_tokens", "timeout", "api_base_url")
    overrides = {name: getattr(args, name) for name in names if getattr(args, name) is not None}
    if args.judge_input_mode == "test_only":
        summary = asyncio.run(run_judge(data, args.output_dir, args.cache_dir, args.judge_mode, args.task_id,
                                       overrides, concurrency=args.concurrency, retries=args.max_retries,
                                       invalid_prompt_max_attempts=args.invalid_prompt_max_attempts))
    else:
        from beacon.judge_input_modes import run_input_mode_judge
        summary = asyncio.run(run_input_mode_judge(data, args.output_dir, args.cache_dir,
                              args.judge_input_mode, args.task_id, overrides,
                              concurrency=args.concurrency, retries=args.max_retries,
                              invalid_prompt_max_attempts=args.invalid_prompt_max_attempts,
                              retry_deferred_policy=args.retry_deferred_policy))

    if summary["pending_task_ids"]:
        raise SystemExit(2)
    print("ALL_REQUESTED_JUDGE_TASKS_COMPLETE")


if __name__ == "__main__":
    main()
