"""
Stage 1 (CodeContests): candidate code generation

Generate N candidate solutions per problem for deepmind/code_contests
and save them to candidates.json in the same format as the LCB pipeline.

All tasks are io-based (stdin/stdout), so this stage always follows the
solve()-style branch used by LCB tasks without starter code.

Outputs are written under config.get_codecontest_output_dir().
"""

import os
import asyncio
import sys
import nest_asyncio
from tqdm import tqdm
import json
import time

from datasets import load_dataset

import config
from utils import safe_replace, llm_call, TokenCounter, RunLogger
from experiment_config import candidate_identity, ensure_manifest
from code_generate import (
    split_code_and_description_clean,
    remove_comments_and_docstrings,
)

# Rerun mode: when True, only rerun these question_ids and overwrite records.
RERUN_BY_LIST = False
RERUN_OUTPUT_DIR = ""
RERUN_QUESTION_IDS = []

nest_asyncio.apply()
if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Unified difficulty mapping for deepmind/code_contests.
#
# difficulty mixes two systems:
#   0-6   : generic labels (UNKNOWN/EASY/MEDIUM/HARD/HARDER/HARDEST/EXTERNAL)
#   7-28  : Codeforces letter levels (A=7, B=8, ..., V=28)
#
# Mapping policy:
#   previous easy/medium -> basic
#   previous hard        -> advanced
#
# UNKNOWN (0) and EXTERNAL (6) are merged into basic.
_UNIFIED_DIFFICULTY = {
    0: "basic",  # UNKNOWN
    1: "basic",  # EASY
    2: "basic",  # MEDIUM
    3: "basic",  # HARD (previously normalized to medium)
    4: "advanced",  # HARDER
    5: "advanced",  # HARDEST
    6: "basic",  # EXTERNAL
    7: "basic",  # CF A: ~800–1200
    8: "basic",  # CF B: ~1000–1600
    9: "basic",  # CF C: ~1300–2000
    10: "basic",  # CF D: ~1700–2500
    **{i: "advanced" for i in range(11, 29)},  # CF E–V: 2000+
}


def _cf_rating_to_level(rating: int) -> str:
    """
    Map numeric Codeforces rating to unified basic/advanced levels.
    Thresholds are aligned with A/B, C/D, and E+ style bands.
    """
    if rating <= 1300:
        return "basic"
    elif rating <= 2000:
        return "basic"
    else:
        return "advanced"


def normalize_to_unified_difficulty(datapoint: dict) -> str:
    """
    Normalize a CodeContests datapoint into basic / advanced.
    Priority:
        1. For Codeforces tasks (source==2), prefer cf_rating.
        2. Otherwise use _UNIFIED_DIFFICULTY.
        3. UNKNOWN / EXTERNAL are treated as basic.
    """
    CODEFORCES_SOURCE = 2

    if datapoint.get("source") == CODEFORCES_SOURCE:
        cf_rating = datapoint.get("cf_rating") or 0
        if cf_rating > 0:
            return _cf_rating_to_level(cf_rating)

    raw = datapoint.get("difficulty", 0)
    diff_int = int(raw) if not isinstance(raw, int) else raw
    return _UNIFIED_DIFFICULTY.get(diff_int, "basic")


def load_codecontest_problems():
    """
    Load deepmind/code_contests and return ordered tuples:
    [(name, task_dict), ...].

    task_dict fields:
        name, description, difficulty, source, public_tests

    Problems are sorted by name so lower_bound/max_test_num slicing is reproducible.
    """
    split = config.CODECONTEST_SPLIT
    difficulty_filter = config.CODECONTEST_DIFFICULTY  # None or "basic"/"advanced"

    print(f"Loading deepmind/code_contests (split={split})...", flush=True)
    # In offline experiments, read the already-prepared test Arrow directly.
    # load_dataset() can perform Hub metadata resolution and loads all splits,
    # including the ~19 GB training split, even when only test is needed.
    if split == "test" and os.getenv("HF_DATASETS_OFFLINE") == "1":
        from pathlib import Path
        from datasets import Dataset
        cache_root = Path(os.getenv("HF_DATASETS_CACHE") or
                          Path.home() / ".cache" / "huggingface" / "datasets")
        matches = sorted(cache_root.glob(
            "deepmind___code_contests/default/*/*/code_contests-test.arrow"))
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected exactly one cached CodeContests test Arrow under {cache_root}; "
                f"found {len(matches)}. Check HF_DATASETS_CACHE; do not silently switch dataset versions.")
        print(f"Reading offline test Arrow: {matches[0]}", flush=True)
        ds_split = Dataset.from_file(str(matches[0]))
    else:
        ds_split = load_dataset("deepmind/code_contests", split=split)

    problems = {}
    for item in ds_split:
        diff_str = normalize_to_unified_difficulty(item)
        if difficulty_filter is not None and diff_str != difficulty_filter.lower():
            continue
        name = item["name"]
        problems[name] = {
            "name": name,
            "description": item["description"],
            "difficulty": diff_str,
            "source": item.get("source", ""),
            "public_tests": item.get("public_tests", {"input": [], "output": []}),
        }

    # Sort by name for reproducible slicing.
    ordered = sorted(problems.items(), key=lambda x: x[0])
    print(
        f"Loaded {len(ordered)} problems from CodeContest "
        f"(split={split}, difficulty={difficulty_filter or 'all'})"
    )
    return ordered  # list of (name, task_dict)


async def codecontest_code_generate(task, model, client, temperature):
    """
    Generate one candidate code solution for a CodeContests task.
    Retry policy is centralized in llm_call: at most three request attempts.
    """
    description = task["description"]

    system_prompt = """You are a competitive programming assistant. Your task is to solve the following problem in Python.
Requirements:
1. Write a complete, executable Python solution
2. Implement a `solve()` function that reads from stdin and writes to stdout
3. Include `if __name__ == "__main__": solve()` at the end
4. Return your code wrapped in a markdown code block:
```python
# your code here
```
"""
    user_prompt = description

    answer = await llm_call(
        client=client,
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        timeout=int(os.getenv("BEACON_CODECONTEST_GENERATION_TIMEOUT", "1200")),
        max_retries=int(os.getenv("BEACON_CODEGEN_MAX_ATTEMPTS", "3")),
        rate_limit_wait=60.0,
        label=f"codecontest_code_generate({model})",
    )
    if answer:
        print(f"Generated successfully using {model}")
        return answer

    print(f"Warning: {model} returned empty content; skipping this candidate.")
    return None


async def N_codecontest_code_generate(N, task, model, client, temperature):
    """Generate N candidate solutions concurrently and return cleaned code."""
    tasks = [
        codecontest_code_generate(task, model, client, temperature) for _ in range(N)
    ]
    # Keep successful candidates if another parallel request exhausts its retries.
    # Missing candidates are recorded in the task checkpoint and can be filled on resume.
    answers_list = await asyncio.gather(*tasks, return_exceptions=True)

    clean_answers_list = []
    for candidate_index, ans in enumerate(answers_list, start=1):
        if isinstance(ans, BaseException):
            print(
                f"[candidate_failed] model={model} candidate={candidate_index}/{N} "
                f"error={type(ans).__name__}: {ans}",
                flush=True,
            )
            continue
        if ans:
            ans = split_code_and_description_clean(ans)
            ans = remove_comments_and_docstrings(ans)
            if ans and ans.strip():
                clean_answers_list.append(ans)

    return clean_answers_list


def _even_split(total: int, n_parts: int):
    if n_parts <= 0:
        return []
    base = total // n_parts
    rem = total % n_parts
    return [base + (1 if i < rem else 0) for i in range(n_parts)]


async def main():
    print(
        "================== Stage 1 (CodeContest): Code Generation =================="
    )
    print(f"Split      : {config.CODECONTEST_SPLIT}")
    print(f"Difficulty : {config.CODECONTEST_DIFFICULTY or 'all'}")
    print(f"Models     : {config.GENERATION_MODELS}")
    print(f"N samples  : {config.GENERATION_N_SAMPLES}")
    print(
        f"Total budget (optional): {getattr(config, 'GENERATION_TOTAL_SAMPLES', None)}"
    )
    print(f"Temperature: {config.GENERATION_TEMPERATURE}")
    print(
        "=============================================================================\n"
    )

    # Resolve output directory.
    if RERUN_BY_LIST and RERUN_OUTPUT_DIR:
        output_dir = RERUN_OUTPUT_DIR
        os.makedirs(output_dir, exist_ok=True)
    else:
        output_dir = config.get_codecontest_output_dir()
    print(f"Output directory: {output_dir}")
    if RERUN_BY_LIST:
        print(f"Rerun mode    : True ({len(RERUN_QUESTION_IDS)} task ids)")
    else:
        print("Rerun mode    : False")

    # Check the experiment configuration before reusing saved candidates.
    existing_source = os.path.join(output_dir, "candidates.json")
    if os.path.exists(existing_source):
        candidate_identity(existing_source, "codecontest", config.CODECONTEST_DIFFICULTY or "all",
                           config.GENERATION_MODELS)
    snapshot = {
        k: getattr(config, k)
        for k in dir(config)
        if k.isupper() and not k.startswith("_") and not k.startswith("API_KEY")
    }
    serializable_snapshot = {}
    for k, v in snapshot.items():
        try:
            json.dumps(v)
            serializable_snapshot[k] = v
        except (TypeError, ValueError):
            serializable_snapshot[k] = str(v)
    snapshot_path = os.path.join(output_dir, "config_snapshot.json")
    if os.path.exists(snapshot_path):
        with open(snapshot_path, "r", encoding="utf-8") as f:
            previous_snapshot = json.load(f)
        # Test generation knobs do not change the frozen candidate pool.
        unrelated_keys = {"TARGET_DIFFICULTY", "RUN_OUTPUT_DIR", "CODECONTEST_OUTPUT_DIR",
                          "API_MAX_CONCURRENCY", "GENERATION_TASK_CONCURRENCY",
                          "DATASET_MAX_TEST_NUM", "DATASET_LOWER_BOUND",
                          "TESTCASE_INPUT_MAX_LENGTH", "TESTCASE_ZERO_RETRY_MAX"}
        current_run = {k: v for k, v in serializable_snapshot.items() if k not in unrelated_keys}
        previous_run = {k: v for k, v in previous_snapshot.items() if k not in unrelated_keys}
        if previous_run != current_run:
            raise RuntimeError(
                "Run configuration changed; use a different CODECONTEST_OUTPUT_DIR instead of resuming"
            )
    else:
        with open(snapshot_path, "w", encoding="utf-8") as f:
            json.dump(serializable_snapshot, f, ensure_ascii=False, indent=2)
    print(f"Config snapshot saved to {snapshot_path}")
    ensure_manifest(os.path.join(output_dir, "candidate_manifest.json"), {
        "dataset": "codecontest", "difficulty": config.CODECONTEST_DIFFICULTY or "all",
        "models": list(config.GENERATION_MODELS), "split": config.CODECONTEST_SPLIT,
    })

    # Load dataset (ordered by task name).
    ordered_problems = load_codecontest_problems()

    # Slice by DATASET_LOWER_BOUND + DATASET_MAX_TEST_NUM.
    lower_bound = getattr(config, "DATASET_LOWER_BOUND", 0)
    max_test_num = getattr(config, "DATASET_MAX_TEST_NUM", float("inf"))

    target_tasks = []
    for idx, (name, task_dict) in enumerate(ordered_problems):
        if idx < lower_bound:
            continue
        if len(target_tasks) >= max_test_num:
            break
        target_tasks.append((name, task_dict))

    # candidates.json path
    candidates_file = os.path.join(output_dir, "candidates.json")

    # Resume from existing candidates if present.
    records = []
    if os.path.exists(candidates_file):
        with open(candidates_file, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
                records = data.get("records", [])
            except json.JSONDecodeError:
                pass
    existing_by_id = {str(r.get("question_id", "")): r for r in records}
    print(f"Loaded {len(records)} existing candidate records (checkpoint)")

    # Build todo task list.
    models = list(config.GENERATION_MODELS)
    if not models:
        raise ValueError("GENERATION_MODELS must not be empty")
    total_samples = getattr(config, "GENERATION_TOTAL_SAMPLES", None)
    target_samples = (total_samples if isinstance(total_samples, int) and total_samples > 0
                      else getattr(config, "GENERATION_N_SAMPLES", 10) * len(models))
    if RERUN_BY_LIST:
        rerun_set = {str(tid) for tid in RERUN_QUESTION_IDS}
        if not rerun_set:
            print("RERUN_BY_LIST=True but RERUN_QUESTION_IDS is empty. Nothing to do.")
            return
        todo_tasks = [(n, t) for n, t in target_tasks if n in rerun_set]
    else:
        todo_tasks = [(n, t) for n, t in target_tasks
                      if len(existing_by_id.get(n, {}).get("code_list", [])) < target_samples]

    print(f"Total target tasks : {len(target_tasks)}")
    print(f"Already completed  : {len(target_tasks) - len(todo_tasks)}")
    print(f"Tasks to generate  : {len(todo_tasks)}")

    logger = RunLogger(output_dir)

    async def generate_one(task_name, task_dict):
        description = task_dict["description"]

        print(f"\n{'=' * 80}")
        print(
            f"# Task: {task_name}  (difficulty={task_dict['difficulty']}, source={task_dict['source']})"
        )
        print(f"{'=' * 80}\n")

        t0 = time.time()
        tok_snap = TokenCounter.snapshot()

        print("Generating candidate codes...")
        existing_codes = ([] if RERUN_BY_LIST else
                          existing_by_id.get(task_name, {}).get("code_list", []))
        per_model = _even_split(target_samples - len(existing_codes), len(models))

        generation_tasks = [
            N_codecontest_code_generate(
                per_model[i],
                task_dict,
                m,
                config.client_gen,
                config.GENERATION_TEMPERATURE,
            )
            for i, m in enumerate(models)
            if per_model[i] > 0
        ]
        N_generated_results = await asyncio.gather(*generation_tasks)
        generated_results = [
            item for sublist in N_generated_results for item in sublist
        ]

        code_list = list(existing_codes)
        code_list.extend(c for c in generated_results if c and c.strip())
        print(f"Generated {len(code_list)} candidate codes")

        record = {
            "question_id": task_name,
            "prompt": description,
            "difficulty": task_dict["difficulty"],
            "source": task_dict.get("source", ""),
            "code_list": code_list,
            "public_tests": task_dict.get("public_tests", {"input": [], "output": []}),
        }

        return task_name, record, time.time() - t0, TokenCounter.delta(tok_snap)

    async def guarded_generate(task_name, task_dict):
        try:
            return await generate_one(task_name, task_dict), None
        except Exception as exc:
            return None, (task_name, exc)

    task_limit = getattr(config, "GENERATION_TASK_CONCURRENCY", 5)
    if task_limit < 1:
        raise ValueError("GENERATION_TASK_CONCURRENCY must be at least 1")
    print(f"Generating up to {task_limit} tasks concurrently")
    order = {name: idx for idx, (name, _) in enumerate(target_tasks)}
    for start in tqdm(range(0, len(todo_tasks), task_limit)):
        batch = todo_tasks[start : start + task_limit]
        for finished in asyncio.as_completed(
            [guarded_generate(name, task) for name, task in batch]
        ):
            result, error = await finished
            if error:
                print(f"Failed {error[0]}: {type(error[1]).__name__}: {error[1]}")
                continue
            task_name, record, duration, tokens = result
            existing_by_id[task_name] = record
            records = sorted(existing_by_id.values(),
                             key=lambda item: order.get(str(item.get("question_id")), len(order)))
            temp_file = candidates_file + ".tmp"
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump({"records": records}, f, ensure_ascii=False, indent=2)
            safe_replace(temp_file, candidates_file)
            previous = logger._data["questions"].get(task_name, {}).get("stage1_codegen", {})
            logger.log_question(
                task_name, "stage1_codegen",
                previous.get("wall_time_sec", 0.0) + duration,
                {
                    "prompt_tokens": previous.get("prompt_tokens", 0) + tokens["prompt_tokens"],
                    "completion_tokens": previous.get("completion_tokens", 0) + tokens["completion_tokens"],
                },
            )
            print(f"Saved candidates for {task_name}. Total records: {len(records)}")

    incomplete = []
    changed = False
    for task_name, _ in target_tasks:
        record = existing_by_id.get(task_name)
        count = len(record.get("code_list", [])) if record else 0
        if count < target_samples:
            incomplete.append({"question_id": task_name, "candidate_count": count,
                               "target_count": target_samples})
            if record and not record.get("candidate_generation_incomplete"):
                record["candidate_generation_incomplete"] = True
                changed = True
        elif record and record.pop("candidate_generation_incomplete", None) is not None:
            changed = True
    if changed:
        records = sorted(existing_by_id.values(),
                         key=lambda item: order.get(str(item.get("question_id")), len(order)))
        temp_file = candidates_file + ".tmp"
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump({"records": records}, f, ensure_ascii=False, indent=2)
        safe_replace(temp_file, candidates_file)
    with open(os.path.join(output_dir, "incomplete_candidates.json"), "w", encoding="utf-8") as f:
        json.dump(incomplete, f, ensure_ascii=False, indent=2)
    if incomplete:
        print(f"Stage 1: {len(incomplete)} task(s) have fewer than {target_samples} candidates; "
              f"later stages will skip them: {[item['question_id'] for item in incomplete]}")

    print(f"\nStage 1 (CodeContest) complete. Candidates saved to {candidates_file}")


if __name__ == "__main__":
    asyncio.run(main())
