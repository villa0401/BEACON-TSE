"""Stage 1: candidate code generation.

Generate N candidate solutions per problem and save to candidates.json.
Output files are written under config.get_output_dir().
"""

import os
import asyncio
import sys
import nest_asyncio
from tqdm import tqdm
import json
from datasets import load_dataset
import time
import config
from utils import safe_replace, llm_call, TokenCounter, RunLogger
from experiment_config import candidate_identity, ensure_manifest

nest_asyncio.apply()
if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def split_code_and_description_clean(text: str):
    """
    Extract a clean code string from an LLM response.

    Priority:
      1. ```python ... ``` fenced block
      2. ``` ... ``` generic fenced block
      3. <code>...</code> legacy XML tag
      4. Raw text (html.unescape applied as fallback)

    html.unescape() is applied to fix &lt; &gt; &amp; escaping that some
    models inject when generating code inside XML-style tags.
    """
    import re
    import html

    # 1. Prefer ```python ... ```
    m = re.search(
        r"```(?:python|py)\s*\n?(.*?)```", text, flags=re.DOTALL | re.IGNORECASE
    )
    if m:
        return html.unescape(m.group(1).strip())

    # 2. Generic ``` ... ```
    m = re.search(r"```\s*\n?(.*?)```", text, flags=re.DOTALL)
    if m:
        return html.unescape(m.group(1).strip())

    # 3. Legacy <code>...</code>
    m = re.search(r"<code>(.*?)</code>", text, flags=re.DOTALL)
    if m:
        return html.unescape(m.group(1).strip())

    # 4. No marker found — return as-is with unescape
    return html.unescape(text)


def remove_comments_and_docstrings(code_str: str) -> str:
    """
    Parse Python code with ast, remove all # comments and module/class/function
    docstrings, then unparse. Returns the original string on syntax errors.
    """
    import ast

    try:
        tree = ast.parse(code_str)
        for node in ast.walk(tree):
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)
            ):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    node.body = node.body[1:]
        return ast.unparse(tree)
    except Exception:
        return code_str


async def code_generate(task, model, client, temperature):
    text = task.get("question_content", task.get("prompt", ""))
    starter_code = task.get("starter_code", "")

    if starter_code:
        system_prompt = """You are an expert Python programmer. Your task is to complete the given Python code to solve the problem.
Requirements:
1. Write a complete, executable Python solution that extends the provided starter code.
2. DO NOT write code that reads from stdin or writes to stdout unless explicitly requested. Just implement the required class/function.
3. Return your code wrapped in a markdown code block:
```python
# your code here
```
"""
        user_prompt = f"""Problem Description:\n{text}\n\nStarter Code:\n{starter_code}\n\nPlease complete the code."""
    else:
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
        user_prompt = f"""{text}"""
    outer_attempts = 1 if os.getenv('BEACON_CODEGEN_MAX_ATTEMPTS') else 3
    for attempt in range(outer_attempts):
        try:
            answer = await llm_call(
                client=client,
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                timeout=int(os.getenv('BEACON_LCB_GENERATION_TIMEOUT', '300')),
                max_retries=int(os.getenv('BEACON_CODEGEN_MAX_ATTEMPTS', '5')),
                rate_limit_wait=60.0,
                label=f"code_generate({model})",
            )
            if answer:
                print(f"Generated successfully using {model}")
                return answer

        except Exception as e:
            if attempt == outer_attempts - 1:
                print(f"Failed generating with {model} after configured request attempts.")
                raise e
            await asyncio.sleep(2)

    print(f"Warning: {model} returned empty content after 3 attempts, skipping.")
    return None


async def N_code_generate(N, task, model, client, temperature):
    tasks = [code_generate(task, model, client, temperature) for _ in range(N)]
    answers_list = await asyncio.gather(*tasks, return_exceptions=True)

    clean_answers_list = []
    for ans in answers_list:
        if isinstance(ans, asyncio.CancelledError):
            raise ans
        if isinstance(ans, Exception):
            print(f"Candidate generation failed: {type(ans).__name__}: {ans}")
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
    print("================== Stage 1: Code Generation ==================")
    for key in dir(config):
        if key.isupper() and not key.startswith("API_KEY"):
            print(f"{key}: {getattr(config, key)}")
    print("==============================================================\n")

    # Resolve output directory and save config snapshot.
    output_dir = config.get_output_dir()
    print(f"Output directory: {output_dir}")
    existing_source = os.path.join(output_dir, "candidates.json")
    if os.path.exists(existing_source):
        candidate_identity(existing_source, "lcb", config.TARGET_DIFFICULTY or "all",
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
        # These settings affect only downstream testcase generation, not
        # the candidate pool. Allow stage-1 resume without rewriting its
        # original configuration snapshot.
        operational_keys = {"RUN_OUTPUT_DIR", "API_MAX_CONCURRENCY",
                            "GENERATION_TASK_CONCURRENCY", "DATASET_MAX_TEST_NUM",
                            "DATASET_LOWER_BOUND", "TESTCASE_INPUT_MAX_LENGTH",
                            "TESTCASE_ZERO_RETRY_MAX"}
        lcb_snapshot = {k: v for k, v in serializable_snapshot.items()
                        if not k.startswith("CODECONTEST_") and k not in operational_keys}
        previous_lcb_snapshot = {k: v for k, v in previous_snapshot.items()
                                 if not k.startswith("CODECONTEST_") and k not in operational_keys}
        if previous_lcb_snapshot != lcb_snapshot:
            raise RuntimeError(
                "Run configuration changed; use a different RUN_OUTPUT_DIR instead of resuming"
            )
    else:
        with open(snapshot_path, "w", encoding="utf-8") as f:
            json.dump(serializable_snapshot, f, ensure_ascii=False, indent=2)
    print(f"Config snapshot saved to {snapshot_path}")
    ensure_manifest(os.path.join(output_dir, "candidate_manifest.json"), {
        "dataset": "lcb", "difficulty": config.TARGET_DIFFICULTY or "all",
        "models": list(config.GENERATION_MODELS), "dataset_version": "release_v4",
    })

    # Load dataset.
    dataset = load_dataset(
        "livecodebench/code_generation_lite",
        name="release_latest",
        version_tag="release_v4",
        trust_remote_code=True,
    )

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

    print(f"Loaded {len(records)} existing candidate records")
    print(f"Dataset size: {len(dataset)}")

    # Build filtered task slice.
    lower_bound = config.DATASET_LOWER_BOUND
    max_test_num = config.DATASET_MAX_TEST_NUM
    target_difficulty = getattr(config, "TARGET_DIFFICULTY", None)

    target_tasks = []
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

        if len(target_tasks) >= max_test_num:
            break

        testcase_id = str(task.get("question_id", task.get("id", f"question_{count}")))
        target_tasks.append((testcase_id, count, task))

    models = list(config.GENERATION_MODELS)
    if not models:
        raise ValueError("GENERATION_MODELS must not be empty")
    total_samples = getattr(config, "GENERATION_TOTAL_SAMPLES", None)
    target_samples = (total_samples if isinstance(total_samples, int) and total_samples > 0
                      else getattr(config, "GENERATION_N_SAMPLES", 10) * len(models))
    existing_by_id = {str(record.get("question_id")): record for record in records}
    todo_tasks = [
        (tid, c, t) for tid, c, t in target_tasks
        if len(existing_by_id.get(tid, {}).get("code_list", [])) < target_samples
    ]

    print(f"Total target tasks: {len(target_tasks)}")
    print(f"Already completed: {len(target_tasks) - len(todo_tasks)}")
    print(f"Tasks to generate: {len(todo_tasks)}")

    logger = RunLogger(output_dir)

    async def generate_one(testcase_id, count, task):
        code_description = task.get("question_content", task.get("prompt", ""))

        print(f"\n{'=' * 80}")
        print(f"# Question ID: {testcase_id}  Count: {count}")
        print(f"{'=' * 80}\n")

        t0 = time.time()
        tok_snap = TokenCounter.snapshot()

        print("Generating candidate codes...")
        existing_codes = existing_by_id.get(testcase_id, {}).get("code_list", [])
        per_model = _even_split(target_samples - len(existing_codes), len(models))

        generation_tasks = [
            N_code_generate(
                per_model[i],
                task,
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

        # Build code_list
        code_list = list(existing_codes)
        for code in generated_results:
            if code and code.strip():
                code_list.append(code)

        print(f"Generated {len(code_list)} candidate codes")

        record = {
            "question_id": testcase_id,
            "prompt": code_description,
            "code_list": code_list,
        }

        return testcase_id, record, time.time() - t0, TokenCounter.delta(tok_snap)

    async def guarded_generate(testcase_id, count, task):
        try:
            return await generate_one(testcase_id, count, task), None
        except Exception as exc:
            return None, (testcase_id, exc)

    task_limit = getattr(config, "GENERATION_TASK_CONCURRENCY", 5)
    if task_limit < 1:
        raise ValueError("GENERATION_TASK_CONCURRENCY must be at least 1")
    print(f"Generating up to {task_limit} tasks concurrently")
    order = {tid: i for i, (tid, _, _) in enumerate(target_tasks)}
    for start in tqdm(range(0, len(todo_tasks), task_limit)):
        batch = todo_tasks[start : start + task_limit]
        for finished in asyncio.as_completed(
            [guarded_generate(tid, count, task) for tid, count, task in batch]
        ):
            result, error = await finished
            if error:
                print(f"Failed {error[0]}: {type(error[1]).__name__}: {error[1]}")
                continue
            testcase_id, record, duration, tokens = result
            existing_by_id[testcase_id] = record
            records = list(existing_by_id.values())
            records.sort(key=lambda rec: order.get(str(rec.get("question_id")), len(order)))
            temp_file = candidates_file + ".tmp"
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump({"records": records}, f, ensure_ascii=False, indent=2)
            safe_replace(temp_file, candidates_file)
            previous = logger._data["questions"].get(testcase_id, {}).get("stage1_codegen", {})
            logger.log_question(
                testcase_id, "stage1_codegen",
                previous.get("wall_time_sec", 0) + duration,
                {
                    "prompt_tokens": previous.get("prompt_tokens", 0) + tokens["prompt_tokens"],
                    "completion_tokens": previous.get("completion_tokens", 0) + tokens["completion_tokens"],
                },
            )
            print(f"Saved candidates for {testcase_id}. Total: {len(records)}")

    incomplete = []
    changed = False
    for testcase_id, _, _ in target_tasks:
        record = existing_by_id.get(testcase_id)
        count = len(record.get("code_list", [])) if record else 0
        if count < target_samples:
            incomplete.append({"question_id": testcase_id, "candidate_count": count,
                               "target_count": target_samples})
            if record and not record.get("candidate_generation_incomplete"):
                record["candidate_generation_incomplete"] = True
                changed = True
        elif record and record.pop("candidate_generation_incomplete", None) is not None:
            changed = True
    if changed:
        records = sorted(existing_by_id.values(),
                         key=lambda rec: order.get(str(rec.get("question_id")), len(order)))
        temp_file = candidates_file + ".tmp"
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump({"records": records}, f, ensure_ascii=False, indent=2)
        safe_replace(temp_file, candidates_file)
    with open(os.path.join(output_dir, "incomplete_candidates.json"), "w", encoding="utf-8") as f:
        json.dump(incomplete, f, ensure_ascii=False, indent=2)
    if incomplete:
        print(f"Stage 1: {len(incomplete)} task(s) have fewer than {target_samples} candidates; "
              f"later stages will skip them: {[item['question_id'] for item in incomplete]}")

    print(f"\nStage 1 complete. Candidates saved to {candidates_file}")


if __name__ == "__main__":
    asyncio.run(main())
