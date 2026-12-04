"""
Stage 2 (CodeContests): testcase generation + clustering

 candidates.json ，、、，
 clusters.json。

 LCB  cluster_and_dedup.py  EvalPlus ：
  1.  CodeContest  io-based（stdin/stdout），fn_name  None
  2.  io-based ：
       - generate_testcases_llm_direct（fn_name=None → io-based prompt）
       - generate_testcases_io_generator（io-based generator）
      generate_testcases_llm_direct_evalplus（call-based）
      generate_testcases_generator（call-based generator）
  3.  build_task_for_clustering （ entry_point / fn_name）
  4. Stage 2  task dict  candidates.json ，

cluster_codecontest.py （cluster_outputs、generate_testcases_*
）， task 。
"""

import os
import asyncio
import sys
import time
import json
import math
import nest_asyncio
from tqdm import tqdm
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from experiment_config import beacon_test_manifest

from clustering_core import (
    cluster_outputs,
    livecodebench_compare,
    generate_testcases_llm_direct,
)
from random_generator import generate_random_supplement
import config
from utils import safe_replace, TokenCounter, RunLogger

# Rerun mode: when True, only rerun these question_ids and overwrite records.
RERUN_BY_LIST = False
RERUN_OUTPUT_DIR = ""
RERUN_QUESTION_IDS = []

nest_asyncio.apply()
if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


async def generate_test_input(task: dict, testcase_id: str, code_list: list = None):
    """
    （io-based ）：
      Step 1: LLM （generate_testcases_llm_direct，fn_name=None）
      Step 2: Generator （generate_testcases_io_generator）

    CodeContest  stdin/stdout，fn_name  None，
    generate_testcases_llm_direct  fn_name=None  io-based prompt。
    """
    fn_name = None  # CodeContest  entry_point， io-based

    strategy = getattr(config, "TESTCASE_GENERATION_STRATEGY", "generator_script")
    target_total = getattr(config, "GENERATOR_SCRIPT_TOTAL_TESTS", 50)
    max_input_length = getattr(config, "TESTCASE_INPUT_MAX_LENGTH", 150)
    generator_model = ""
    generator_script = ""

    # ===== Step 1: LLM  =====
    print("Step 1: LLM generating boundary testcases (io-based)...")
    llm_testcases = []
    seen_inputs = set()

    llm_tasks = []
    models = list(config.GENERATION_MODELS)
    max_tests = getattr(config, "TESTCASE_MAX_TESTS", 10)
    total_requests = getattr(config, "TESTCASE_STEP1_TOTAL_REQUESTS", None)

    if isinstance(total_requests, int) and total_requests > 0:
        total_calls = max(1, math.ceil(total_requests / max_tests))
        base = total_calls // len(models)
        rem = total_calls % len(models)
        calls_per_model = [base + (1 if i < rem else 0) for i in range(len(models))]
    else:
        calls_per_model = [getattr(config, "TESTCASE_REPEAT_PER_MODEL", 2)] * len(
            models
        )

    for i, m in enumerate(models):
        for _ in range(calls_per_model[i]):
            llm_tasks.append(
                generate_testcases_llm_direct(
                    task=task,
                    fn_name=None,  #  io-based prompt
                    model=m,
                    client=config.client_gen,
                    temperature=config.GENERATION_TEMPERATURE,
                    max_tests=max_tests,
                )
            )
    llm_batches = await asyncio.gather(*llm_tasks)
    for batch in llm_batches:
        for tc in batch:
            inp = tc["input"]
            if inp not in seen_inputs and len(inp) <= max_input_length:
                seen_inputs.add(inp)
                llm_testcases.append({"input": inp, "output": "__DUMMY__"})

    print(f"Step 1: Got {len(llm_testcases)} unique boundary testcases")

    # Step 2: fixed random draw budget, regardless of Step 1's yield.
    if strategy == "generator_script":
        try:
            gen_cases, generator_model, generator_script = await generate_random_supplement(
                task, None, testcase_id, list(config.GENERATION_MODELS),
                config.client_gen, seen_inputs, config.get_codecontest_output_dir(),
                draws=target_total, max_length=max_input_length,
                seed=getattr(config, "GENERATOR_RANDOM_SEED", 42),
            )
            llm_testcases.extend(gen_cases)
            print(f"Step 2: {len(gen_cases)} valid unique inputs from {target_total} random draws")
        except Exception as e:
            print(f"Random generator or validator failed: {e}")

    print(f"Total testcases: {len(llm_testcases)}")
    return llm_testcases, generator_model, generator_script


async def main():
    print(
        "================== Stage 2 (CodeContest): Clustering & Dedup =================="
    )
    print(f"Split      : {config.CODECONTEST_SPLIT}")
    print(f"Difficulty : {config.CODECONTEST_DIFFICULTY or 'all'}")

    # （ RERUN_OUTPUT_DIR）
    output_dir = config.get_codecontest_output_dir()
    if RERUN_BY_LIST and RERUN_OUTPUT_DIR:
        output_dir = RERUN_OUTPUT_DIR
        os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")
    if RERUN_BY_LIST:
        print(f"Mode: RERUN_BY_LIST=True ({len(RERUN_QUESTION_IDS)} task ids)")

    #  candidates.json
    candidates_file = os.path.join(output_dir, "candidates.json")
    if not os.path.exists(candidates_file):
        print(
            f"ERROR: {candidates_file} not found. "
            "Please run Stage 1 (code_generate_codecontest.py) first."
        )
        return

    with open(candidates_file, "r", encoding="utf-8") as f:
        candidates_data = json.load(f)
    candidate_records = candidates_data.get("records", [])
    print(f"Loaded {len(candidate_records)} candidate records from {candidates_file}")
    frozen_testcase_dir = beacon_test_manifest(output_dir, "codecontest", config)

    #  question_id -> candidate record
    candidates_map = {str(r.get("question_id", "")): r for r in candidate_records
                      if not r.get("candidate_generation_incomplete")}

    # clusters.json
    clusters_file = os.path.join(output_dir, "clusters.json")

    #
    records = []
    if os.path.exists(clusters_file):
        with open(clusters_file, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
                records = data.get("records", [])
            except json.JSONDecodeError:
                pass
    completed_ids = {str(r.get("question_id", "")) for r in records}

    #
    # candidates_map ， lower_bound / max_test_num
    lower_bound = getattr(config, "DATASET_LOWER_BOUND", 0)
    max_test_num = getattr(config, "DATASET_MAX_TEST_NUM", float("inf"))

    #  name ， Stage 1
    all_candidate_ids = sorted(candidates_map.keys())
    in_scope_ids = set()
    for idx, tid in enumerate(all_candidate_ids):
        if idx < lower_bound:
            continue
        if len(in_scope_ids) >= max_test_num:
            break
        in_scope_ids.add(tid)

    if RERUN_BY_LIST:
        todo_tasks = [
            tid
            for tid in RERUN_QUESTION_IDS
            if tid in candidates_map and tid in in_scope_ids
        ]
    else:
        todo_tasks = [tid for tid in sorted(in_scope_ids) if tid not in completed_ids]

    print(f"Candidate records  : {len(candidate_records)}")
    print(f"Already clustered  : {len(completed_ids)}")
    print(f"Tasks to cluster   : {len(todo_tasks)}")

    logger = RunLogger(output_dir)

    for task_id in tqdm(todo_tasks):
        candidate_rec = candidates_map[task_id]
        code_list = candidate_rec["code_list"]
        code_description = candidate_rec.get("prompt", "")

        #  candidates.json  task dict（）
        # fn_name  None（ metadata），cluster_outputs  io-based
        task = {
            "question_id": task_id,
            "question_content": code_description,  # generate_testcases_*
            "public_tests": candidate_rec.get("public_tests", {}),
        }

        print(f"\n{'=' * 80}")
        print(f"# Task ID: {task_id}")
        print(f"{'=' * 80}\n")

        t0 = time.time()
        tok_snap = TokenCounter.snapshot()

        testcase_zero_retries = 0
        if frozen_testcase_dir:
            safe_id = "".join(c if c.isalnum() else "_" for c in task_id)
            frozen_path = os.path.join(
                frozen_testcase_dir, f"{safe_id}_testcases.json"
            )
            if not os.path.exists(frozen_path):
                raise FileNotFoundError(
                    f"Frozen BEACON testcase file missing: {frozen_path}"
                )
            with open(frozen_path, "r", encoding="utf-8") as f:
                frozen_records = json.load(f)
            cluster_testcases = [
                {"input": item["input"], "output": "__DUMMY__"}
                for item in frozen_records
                if isinstance(item, dict) and isinstance(item.get("input"), str)
            ]
            generator_model = "__FROZEN_K10__"
            generator_script = ""
            print(
                f"Reusing {len(cluster_testcases)} frozen BEACON test inputs "
                f"from {frozen_path}; old candidate outputs are ignored"
            )
        else:
            print("Generating test inputs...")
            (
                cluster_testcases,
                generator_model,
                generator_script,
            ) = await generate_test_input(task, task_id, code_list=code_list)
            max_retries = max(0, int(getattr(config, "TESTCASE_ZERO_RETRY_MAX", 2)))
            while not cluster_testcases and testcase_zero_retries < max_retries:
                testcase_zero_retries += 1
                print(
                    f"{task_id}: no usable tests; retrying full generation "
                    f"({testcase_zero_retries}/{max_retries})"
                )
                (
                    cluster_testcases,
                    generator_model,
                    generator_script,
                ) = await generate_test_input(task, task_id, code_list=code_list)
            print(
                f"Generated {len(cluster_testcases)} test inputs "
                f"(zero-test retries: {testcase_zero_retries})"
            )

        testcases_dir = os.path.join(output_dir, "testcases")
        if cluster_testcases:
            print("Clustering...")
            extracted_groups_outputs, dedup_result_dict, code_outputs_matrix = cluster_outputs(
                code_list,
                cluster_testcases,
                task=task,
                testcases_output_dir=testcases_dir,
                compare_fn=livecodebench_compare,
            )
            extracted_codes_outputs = [item[0] for item in extracted_groups_outputs]
        else:
            print(f"{task_id}: BEACON has 0 usable tests; selected first candidate")
            os.makedirs(testcases_dir, exist_ok=True)
            safe_id = "".join(c if c.isalnum() else "_" for c in task_id)
            with open(os.path.join(testcases_dir, f"{safe_id}_testcases.json"), "w", encoding="utf-8") as f:
                json.dump([], f)
            extracted_groups_outputs = [[1]] if code_list else []
            extracted_codes_outputs = [1] if code_list else []
            dedup_result_dict = {}

        print("Outputs clustering:", extracted_groups_outputs)
        print("Outputs candidates:", extracted_codes_outputs)

        record = {
            "question_id": task_id,
            "prompt": code_description,
            "code_list": code_list,
            "output_cluster": extracted_groups_outputs,
            "outputs_candidates": extracted_codes_outputs,
            "input_output_str": dedup_result_dict.get("input_output_str", ""),
            "long_input_output_str": dedup_result_dict.get("long_input_output_str", ""),
            "all_input_output_str": dedup_result_dict.get("all_input_output_str", ""),
            "ambiguous_groups": dedup_result_dict.get("ambiguous_groups", []),
            "is_all_errors": dedup_result_dict.get("is_all_errors", False),
            "is_no_short_diff": dedup_result_dict.get("is_no_short_diff", False),
            "generator_model": generator_model,
            "generator_script": generator_script,
            "testcase_count": len(cluster_testcases),
            "testcase_zero_retries": testcase_zero_retries,
            "testcase_selection_strategy": config.DEDUP_TESTCASE_SELECTION_STRATEGY,
            "testcase_selection_rounds": config.DEDUP_TESTCASE_MULTIPLIER,
            **({"testcase_fallback": "first_candidate_no_usable_tests"} if not cluster_testcases else {}),
        }

        # upsert
        updated = False
        for i, r in enumerate(records):
            if r.get("question_id") == task_id:
                records[i] = record
                updated = True
                break
        if not updated:
            records.append(record)

        #
        temp_file = clusters_file + ".tmp"
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump({"records": records}, f, ensure_ascii=False, indent=2)
        safe_replace(temp_file, clusters_file)

        logger.log_question(
            task_id,
            "stage2_testcase",
            time.time() - t0,
            TokenCounter.delta(tok_snap),
        )
        print(f"Saved cluster for {task_id}. Total records: {len(records)}")

    print(f"\nStage 2 (CodeContest) complete. Clusters saved to {clusters_file}")


if __name__ == "__main__":
    asyncio.run(main())
