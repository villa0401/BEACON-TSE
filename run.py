"""Run BEACON and optionally the paper baselines on one shared candidate pool."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
DIFFICULTIES = {"lcb": ("easy", "medium", "hard"), "codecontest": ("basic", "advanced")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DIFFICULTIES, required=True)
    parser.add_argument("--difficulty", required=True)
    parser.add_argument("--model", required=True, help="Model ID accepted by your API provider")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidates", type=int, choices=(10, 50), default=10)
    parser.add_argument("--baselines", action="store_true")
    args = parser.parse_args()
    if args.difficulty not in DIFFICULTIES[args.dataset]:
        parser.error(f"{args.dataset} difficulty must be one of {', '.join(DIFFICULTIES[args.dataset])}")
    key = os.environ.get("API_KEY_GEN")
    if not key:
        parser.error("Set API_KEY_GEN to your model API key")

    output = args.output_dir.resolve()
    pool = output / "pool"
    evidence = output / "evidence.json"
    env = os.environ.copy()
    env.update(
        API_KEY_DEBATE=key,
        CODE_MUTATION_API_KEY=key,
        CODE_MUTATION_API_BASE_URL=env.get("API_BASE_URL", ""),
        BEACON_MODEL=args.model,
        BEACON_CANDIDATE_COUNT=str(args.candidates),
        BEACON_STATE_DIR=str(pool),
        CODECONTEST_OUTPUT_DIR=str(pool),
        LCB_DIFFICULTY=args.difficulty,
        CODECONTEST_DIFFICULTY=args.difficulty,
        BEACON_TESTCASE_SELECTION_STRATEGY="length_first",
        BEACON_DEDUP_TESTCASE_MULTIPLIER="2",
        BASELINE_TESTCASE_MODELS=args.model,
        BASELINE_CANDIDATES_DIR=str(pool),
        BASELINE_DIFFICULTY=args.difficulty,
        BASELINE_STATE_DIR=str(output / "baselines"),
    )

    def run(script, *flags):
        subprocess.run([sys.executable, str(ROOT / script), *map(str, flags)],
                       cwd=ROOT, env=env, check=True)

    lcb = args.dataset == "lcb"
    suffix = "" if lcb else "_codecontest"
    dataset_flag = ("--dataset", args.dataset)
    run(f"beacon/code_generate{suffix}.py")
    run(f"beacon/test_cluster{suffix}.py")
    run("beacon/convert_legacy_evidence.py", *dataset_flag, "--source-dir", pool,
        "--output-file", evidence)
    run("beacon/run_judge.py", "--evidence", evidence, "--output-dir", output / "beacon",
        "--cache-dir", output / "judge_cache")

    if args.baselines:
        run(f"baselines/codet_srank{suffix}.py")
        model_tag = args.model.replace(":", "-").replace("/", "-")
        prefix = "" if lcb else "codecontest_test_"
        tests = output / "baselines" / "testcases" / f"{prefix}{args.difficulty}_{model_tag}.json"
        candidates = pool / "candidates.json"
        run("baselines/b4_from_codet.py", *dataset_flag, "--candidates", candidates,
            "--testcases", tests, "--beta", "1e4", "--output-dir", output / "b4",
            "--beta-output-dir", output / "b4")
        if args.candidates == 50:
            return
        run("baselines/S/run.py", *dataset_flag, "--candidate-dir", pool,
            "--codet-testcases", tests, "--output-dir", output / "sstar")
        run("baselines/ExPairT/run.py", *dataset_flag, "--difficulty", args.difficulty,
            "--model", args.model, "--candidates", candidates, "--expected-k", args.candidates,
            "--output-dir", output / "expairt")


if __name__ == "__main__":
    main()
