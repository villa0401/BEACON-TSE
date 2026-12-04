"""Stage 2: testcase generation + clustering.

Read candidate codes from candidates.json, generate testcases,
execute candidates, cluster behavior, and write clusters.json.
"""

import os
import asyncio
import sys
import time
import math
import nest_asyncio
from tqdm import tqdm
import json
from pathlib import Path
from datasets import load_dataset
from clustering_core import (
    cluster_outputs,
    generate_testcases_llm_direct,
)
from random_generator import generate_random_supplement
import config
from utils import safe_replace, TokenCounter, RunLogger

sys.path.append(str(Path(__file__).resolve().parents[1]))
from testcase_dedup import deduplicate_by_input
from experiment_config import beacon_test_manifest

# Rerun mode: when True, only rerun these question_ids and overwrite records.
RERUN_BY_LIST = False
RERUN_QUESTION_IDS = []

nest_asyncio.apply()
if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


async def generate_test_input(task, testcase_id, code_list=None):
    """
    Hybrid testcase generation:
      Step 1: LLM generates boundary testcases directly (targeted, short)
      Step 2: Independently sample and validate random inputs.
    All testcases are capped at TESTCASE_INPUT_MAX_LENGTH characters.
    """
    fn_name = None
    if "metadata" in task and task["metadata"]:
        try:
            meta = json.loads(task["metadata"])
            fn_name = meta.get("func_name")
        except:
            pass

    strategy = getattr(config, "TESTCASE_GENERATION_STRATEGY", "ast_extract")
    target_total = getattr(config, "GENERATOR_SCRIPT_TOTAL_TESTS", 50)
    max_input_length = getattr(config, "TESTCASE_INPUT_MAX_LENGTH", 150)
    generator_model = ""
    generator_script = ""

    # ===== Step 1: LLM generates boundary testcases =====
    print("Step 1: LLM generating boundary testcases...")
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
        calls_per_model = [getattr(config, "TESTCASE_REPEAT_PER_MODEL", 5)] * len(
            models
        )

    for i, m in enumerate(models):
        for _ in range(calls_per_model[i]):
            llm_tasks.append(
                generate_testcases_llm_direct(
                    task=task,
                    fn_name=fn_name,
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

    # The random sample budget is independent of Step 1's boundary-case budget.
    if strategy == "generator_script":
        try:
            gen_cases, generator_model, generator_script = await generate_random_supplement(
                task, fn_name, testcase_id, list(config.GENERATION_MODELS),
                config.client_gen, seen_inputs, config.get_output_dir(),
                draws=target_total, max_length=max_input_length,
                seed=getattr(config, "GENERATOR_RANDOM_SEED", 42),
            )
            llm_testcases.extend(gen_cases)
            print(f"Step 2: {len(gen_cases)} valid unique inputs from {target_total} random draws")
        except Exception as e:
            print(f"Random generator or validator failed: {e}")

    llm_testcases = deduplicate_by_input(llm_testcases)
    print(f"Total testcases: {len(llm_testcases)}")
    return llm_testcases, generator_model, generator_script


async def main():
    print("================== Stage 2: Clustering & Dedup ==================")

    output_dir = config.get_output_dir()
    print(f"Output directory: {output_dir}")

    # Load candidates
    candidates_file = os.path.join(output_dir, "candidates.json")
    if not os.path.exists(candidates_file):
        print(
            f"ERROR: {candidates_file} not found. Please run Stage 1 (code_generate.py) first."
        )
        return

    with open(candidates_file, "r", encoding="utf-8") as f:
        candidates_data = json.load(f)
    candidate_records = candidates_data.get("records", [])
    print(f"Loaded {len(candidate_records)} candidate records from {candidates_file}")
    frozen_testcase_dir = beacon_test_manifest(output_dir, "lcb", config)

    # Build question_id -> candidate record mapping
    candidates_map = {}
    for rec in candidate_records:
        if rec.get("candidate_generation_incomplete"):
            continue
        qid = str(rec.get("question_id", ""))
        candidates_map[qid] = rec

    # Load dataset (task metadata is needed for fn_name and execution mode).
    dataset = load_dataset(
        "livecodebench/code_generation_lite",
        name="release_latest",
        version_tag="release_v4",
        trust_remote_code=True,
    )

    # clusters.json path
    clusters_file = os.path.join(output_dir, "clusters.json")

    # Resume from existing clusters if present.
    records = []
    if os.path.exists(clusters_file):
        with open(clusters_file, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
                records = data.get("records", [])
            except json.JSONDecodeError:
                pass

    completed_ids = set()
    for record in records:
        completed_ids.add(str(record.get("question_id", "")))

    # Build todo list: process candidates not yet clustered and within dataset filter
    # Need task metadata (fn_name etc.) from the dataset
    lower_bound = config.DATASET_LOWER_BOUND
    max_test_num = config.DATASET_MAX_TEST_NUM
    target_difficulty = getattr(config, "TARGET_DIFFICULTY", None)

    dataset_task_map = {}
    count = 0
    for task in dataset["test"]:
        count += 1
        if count <= lower_bound:
            continue
        if target_difficulty is not None:
            task_difficulty = task.get("difficulty", "")
            if (
                isinstance(task_difficulty, str)
                and task_difficulty.lower() != target_difficulty.lower()
            ):
                continue
        if len(dataset_task_map) >= max_test_num:
            break
        testcase_id = str(task.get("question_id", task.get("id", f"question_{count}")))
        dataset_task_map[testcase_id] = (testcase_id, count, task)

    # Build todo task list.
    if RERUN_BY_LIST:
        todo_tasks = [
            dataset_task_map[qid]
            for qid in RERUN_QUESTION_IDS
            if qid in dataset_task_map and qid in candidates_map
        ]
        print("Mode: RERUN_BY_LIST=True (overwrite selected question_ids)")
    else:
        # Default: in candidates, not yet clustered, and within dataset filters.
        todo_tasks = []
        for qid in candidates_map:
            if qid not in completed_ids and qid in dataset_task_map:
                todo_tasks.append(dataset_task_map[qid])

    print(f"Candidate records: {len(candidate_records)}")
    print(f"Already clustered: {len(completed_ids)}")
    print(f"Tasks to cluster: {len(todo_tasks)}")

    logger = RunLogger(output_dir)

    for testcase_id, count, task in tqdm(todo_tasks):
        candidate_rec = candidates_map[testcase_id]
        code_list = candidate_rec["code_list"]
        code_description = candidate_rec.get("prompt", "")

        print(f"\n{'=' * 80}")
        print(f"# Question ID: {testcase_id}  Count: {count}")
        print(f"{'=' * 80}\n")

        t0 = time.time()
        tok_snap = TokenCounter.snapshot()

        testcase_zero_retries = 0
        if frozen_testcase_dir:
            safe_id = "".join(c if c.isalnum() else "_" for c in testcase_id)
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
            ) = await generate_test_input(task, testcase_id, code_list=code_list)
            max_retries = max(0, int(getattr(config, "TESTCASE_ZERO_RETRY_MAX", 2)))
            while not cluster_testcases and testcase_zero_retries < max_retries:
                testcase_zero_retries += 1
                print(
                    f"{testcase_id}: no usable tests; retrying full generation "
                    f"({testcase_zero_retries}/{max_retries})"
                )
                (
                    cluster_testcases,
                    generator_model,
                    generator_script,
                ) = await generate_test_input(task, testcase_id, code_list=code_list)
            print(
                f"Generated {len(cluster_testcases)} test inputs "
                f"(zero-test retries: {testcase_zero_retries})"
            )

        lcb_testcases_dir = os.path.join(output_dir, "testcases")
        if cluster_testcases:
            print("Clustering...")
            extracted_groups_outputs, dedup_result_dict, code_outputs_matrix = cluster_outputs(
                code_list,
                cluster_testcases,
                task=task,
                testcases_output_dir=lcb_testcases_dir,
            )
            extracted_codes_outputs = [item[0] for item in extracted_groups_outputs]
        else:
            print(f"{testcase_id}: BEACON has 0 usable tests; selected first candidate")
            os.makedirs(lcb_testcases_dir, exist_ok=True)
            safe_id = "".join(c if c.isalnum() else "_" for c in testcase_id)
            with open(os.path.join(lcb_testcases_dir, f"{safe_id}_testcases.json"), "w", encoding="utf-8") as f:
                json.dump([], f)
            extracted_groups_outputs = [[1]] if code_list else []
            extracted_codes_outputs = [1] if code_list else []
            dedup_result_dict = {}

        print("Outputs clustering:", extracted_groups_outputs)
        print("Outputs candidates:", extracted_codes_outputs)

        record = {
            "question_id": testcase_id,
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

        # upsert record
        updated = False
        for i, r in enumerate(records):
            if r.get("question_id") == testcase_id:
                records[i] = record
                updated = True
                break
        if not updated:
            records.append(record)

        # Atomic save.
        temp_file = clusters_file + ".tmp"
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump({"records": records}, f, ensure_ascii=False, indent=2)
        safe_replace(temp_file, clusters_file)

        logger.log_question(
            testcase_id,
            "stage2_testcase",
            time.time() - t0,
            TokenCounter.delta(tok_snap),
        )
        print(f"Saved cluster for {testcase_id}. Total: {len(records)}")

    print(f"\nStage 2 complete. Clusters saved to {clusters_file}")


if __name__ == "__main__":
    asyncio.run(main())
