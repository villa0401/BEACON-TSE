import os
import re
import ast
import asyncio
import sys
import time
import nest_asyncio
import json
from pathlib import Path
import numpy as np
from tqdm import tqdm
from collections import defaultdict
from codet_assert_parser import parse_complete_assert_prefix

from cluster_codecontest import (
    execute_multiprocess,
    livecodebench_compare,
    strip_examples_from_description,
)
from utils import llm_call, RunLogger, TokenCounter, safe_replace

sys.path.append(str(Path(__file__).resolve().parents[1]))
from testcase_dedup import deduplicate_by_input
from experiment_config import baseline_manifest, candidate_run_log, digest, read_json, validate_baseline_checkpoint

nest_asyncio.apply()
if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


import config_baseline as bl_config  # 唯一配置来源，不再 import config.py

# ==============================================================


def _strip_markdown_fences(text: str) -> str:
    """去除 LLM 返回中的 Markdown 代码块围栏 (```python ... ```)"""
    stripped = re.sub(r"```python\s*\n?", "", text)
    stripped = re.sub(r"```\s*", "", stripped)
    return stripped.strip()


def _extract_assert_lines(text: str) -> str:
    """
    从 LLM 返回的混合文本中提取 assert 语句行（支持跨行续写）。
    过滤掉推理分析、函数定义等非 assert 内容，避免 ast.parse 报 SyntaxError。
    """
    lines = text.split("\n")
    assert_lines = []
    in_assert = False
    triple_quote = None
    for line in lines:
        stripped = line.strip()
        if in_assert and triple_quote:
            assert_lines.append(line)
        elif stripped.startswith("assert "):
            in_assert = True
            assert_lines.append(line)
        elif in_assert and stripped:
            # 只有当行以缩进开头（续行）或以 Python 续行字符开头时才认为是 assert 的一部分
            if line[0] in (" ", "\t") or stripped[0] in ('"', "'", ")", "]", "}"):
                assert_lines.append(line)
            else:
                in_assert = False
        else:
            in_assert = False
        if in_assert:
            if triple_quote:
                if line.count(triple_quote) % 2:
                    triple_quote = None
            else:
                for delimiter in ('"""', "'''"):
                    if line.count(delimiter) % 2:
                        triple_quote = delimiter
                        break
    return "\n".join(assert_lines)


def extract_testcases_from_asserts_codet(raw_text: str):
    """
    从 LLM 返回的文本中提取 CodeT 测试用例 (input + expected output)。
    支持多行字符串参数 (三引号)，并保留末尾截断前的完整断言。
    """
    code_text = _strip_markdown_fences(raw_text)
    code_text = _extract_assert_lines(code_text)

    testcases = []
    tree = parse_complete_assert_prefix(code_text)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert):
            continue
        test = node.test
        if not isinstance(test, ast.Compare):
            continue
        left = test.left
        ops = test.ops
        comparators = test.comparators
        if not (
            isinstance(left, ast.Call) and getattr(left.func, "id", "") == "solution"
        ):
            continue
        if not (left.args and comparators and isinstance(ops[0], ast.Eq)):
            continue

        arg_val = left.args[0]
        comp_val = comparators[0]

        # 放宽类型约束：只要是 ast.Constant 就用 str() 转换
        if isinstance(arg_val, ast.Constant) and isinstance(comp_val, ast.Constant):
            input_str = str(arg_val.value)
            output_str = str(comp_val.value)
            testcases.append({"input": input_str, "output": output_str})

    return testcases


def extract_inputs_from_asserts_srank(raw_text: str):
    """
    从 LLM 返回的文本中提取 sRank 测试用例 (仅 input)。
    支持多行字符串参数 (三引号)，并保留末尾截断前的完整断言。
    """
    code_text = _strip_markdown_fences(raw_text)
    code_text = _extract_assert_lines(code_text)

    inputs = []
    tree = parse_complete_assert_prefix(code_text)

    for node in ast.walk(tree):
        # 情况 1: assert solution(...) == ...
        if isinstance(node, ast.Assert):
            test = node.test
            if isinstance(test, ast.Compare):
                left = test.left
                if (
                    isinstance(left, ast.Call)
                    and getattr(left.func, "id", "") == "solution"
                    and left.args
                ):
                    arg_val = left.args[0]
                    if isinstance(arg_val, ast.Constant):
                        inputs.append(str(arg_val.value))
            continue

        # 情况 2: 裸 solution(...) 调用 (无 assert 包裹)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if getattr(call.func, "id", "") == "solution" and call.args:
                arg_val = call.args[0]
                if isinstance(arg_val, ast.Constant):
                    inputs.append(str(arg_val.value))

    return inputs


def codet_best_cluster(code_outputs, expected_outputs, comp_func):
    """
    CodeT implementation using Virtual Oracle:
    - passed = (res != "__error__" and comp_func(res, exp))
    - Cluster by pass/fail pattern
    - Score = cluster_size * number_of_passed_tests
    """
    cluster_map = defaultdict(list)

    for idx, outputs in enumerate(code_outputs):
        pass_pattern = []
        for res, exp in zip(outputs, expected_outputs):
            passed = res != "__error__" and comp_func(res, exp)
            pass_pattern.append(passed)
        cluster_map[tuple(pass_pattern)].append(idx + 1)

    clusters = list(cluster_map.values())
    patterns = list(cluster_map.keys())

    scores = []
    for cluster, pattern in zip(clusters, patterns):
        cluster_size = len(cluster)
        num_passed_tests = sum(pattern)
        scores.append(cluster_size * num_passed_tests)

    if not scores:
        return [[1]], [1]

    best_idx = int(np.argmax(scores))
    return clusters, clusters[best_idx]


def srank_best_cluster(code_outputs, comp_func):
    """
    SRank-style best cluster selection.
    """
    cluster_map = defaultdict(list)

    for idx, outputs in enumerate(code_outputs):
        key = tuple((res != "__error__", res) for res in outputs)
        cluster_map[key].append(idx + 1)

    clusters = list(cluster_map.values())
    cluster_execution_outputs = list(cluster_map.keys())

    def pair_overlap(o1, o2):
        overlap = 0
        for (p1, r1), (p2, r2) in zip(o1, o2):
            overlap += p1 and p2 and comp_func(r1, r2)
        return overlap / len(o1) if len(o1) > 0 else 0.0

    n = len(clusters)
    M = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            M[i, j] = (
                1.0
                if i == j
                else pair_overlap(
                    cluster_execution_outputs[i], cluster_execution_outputs[j]
                )
            )

    num_solutions = [len(c) for c in clusters]
    total = sum(num_solutions)

    norm_sizes = [c / total if total > 0 else 0 for c in num_solutions]

    pass_rates = []
    for outputs in cluster_execution_outputs:
        passed = sum(p for p, _ in outputs)
        pass_rates.append(passed / len(outputs) if outputs else 0)

    V = np.array([ns * pr for ns, pr in zip(norm_sizes, pass_rates)])

    scores = M @ V
    if len(scores) == 0:
        return [[1]], [1]

    best_idx = int(np.argmax(scores))
    return clusters, clusters[best_idx]


async def code_generate_testcases(prompt, model, client, temperature):
    # Specialized generator for testcases to allow more tokens
    try:
        answer = await llm_call(
            client=client,
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=16384,
            timeout=120,
            max_retries=5,
            rate_limit_wait=60.0,
            label=f"testcase_gen({model})",
        )
        return answer if answer else ""
    except Exception as e:
        print(f"Testcase generation failed: {e}")
        return ""


async def generate_testcases_codet(task, model, client, temperature, t, n):
    problem_desc = strip_examples_from_description(
        task.get("prompt", task.get("question_content", ""))
    )
    prompt = f"""# {problem_desc}

def solution(stdin: str) -> str:
    pass

# check the correctness of solution
# Please generate {t} diverse test cases below:
# Each test case is in the form of assertion statement, for example: assert solution(...) == ...
# Each assert should test ONE simple case with short input, not multiple test cases combined
# Each test case is in a single line
assert solution("""

    tasks = [
        code_generate_testcases(prompt, model, client, temperature) for _ in range(n)
    ]
    responses = await asyncio.gather(*tasks)

    all_testcases = []
    seen_inputs = set()
    for resp in responses:
        if not resp:
            continue
        if "assert" in resp:
            full_text = resp
        else:
            full_text = "assert solution(" + resp
        tcs = extract_testcases_from_asserts_codet(full_text)
        for tc in tcs[:t]:
            if tc["input"] not in seen_inputs:
                seen_inputs.add(tc["input"])
                all_testcases.append(tc)

    print(
        f"  [CodeT] Extracted {len(all_testcases)} testcases from {len(responses)} LLM responses"
    )
    return all_testcases


async def generate_testcases_srank(task, model, client, temperature, t, n):
    problem_desc = strip_examples_from_description(
        task.get("prompt", task.get("question_content", ""))
    )
    input_stub = f"# {problem_desc}\ndef solution(stdin: str) -> str:\n"

    prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
    I have this function stub, please generate {t} test cases for this function. The function stub is as follow:
    ```python
    {input_stub}    pass
    ```
    - Each test case is in the form of assertion statement, for example: assert solution(...) == ...
    - Each assert should test ONE simple case with short input, not multiple test cases combined
    - Each test case is in a single line
    - The length of each test case should not be too long, ideally less than or equal to 150 letters
    - The test input should not be too long
    - The inputs of test cases should be diverse and cover corner cases of the function
    - Test cases should not be repeated

### Response:Here are {t} test cases for function `solution`:
assert solution("""

    tasks = [
        code_generate_testcases(prompt, model, client, temperature) for _ in range(n)
    ]
    responses = await asyncio.gather(*tasks)

    all_inputs = []
    seen_inputs = set()
    for resp in responses:
        if not resp:
            continue
        if "assert" in resp or "solution(" in resp:
            full_text = resp
        else:
            full_text = "assert solution(" + resp
        inputs = extract_inputs_from_asserts_srank(full_text)
        for inp in inputs[:t]:
            if inp not in seen_inputs:
                seen_inputs.add(inp)
                all_inputs.append(inp)

    print(
        f"  [sRank] Extracted {len(all_inputs)} inputs from {len(responses)} LLM responses"
    )
    return all_inputs


async def main():
    method = os.getenv("BASELINE_METHOD", "both").lower()
    if method not in {"both", "codet", "srank"}:
        raise ValueError("BASELINE_METHOD must be both, codet, or srank")
    run_codet = method in {"both", "codet"}
    run_srank = method in {"both", "srank"}
    print(
        "================== Baseline Evaluation (CodeT / sRank / Zero-Shot) [CodeContest] =================="
    )

    # 改动 3：candidates 目录路径（由 config_baseline 统一管理）
    candidates_dir = bl_config.get_candidates_dir()
    candidates_file = os.path.join(candidates_dir, "candidates.json")
    if not os.path.exists(candidates_file):
        print(
            f"ERROR: {candidates_file} not found. Please run Stage 1 (generate_codes.py) first."
        )
        return

    with open(candidates_file, "r", encoding="utf-8") as f:
        try:
            candidates_data = json.load(f)
        except json.JSONDecodeError:
            print(f"ERROR: {candidates_file} contains invalid JSON.")
            return
    candidate_records = candidates_data.get("records", [])
    print(f"Loaded {len(candidate_records)} candidate records from {candidates_file}")

    client = bl_config.client

    # 构建 question_id -> candidate record 映射
    candidates_map = {}
    for rec in candidate_records:
        if rec.get("candidate_generation_incomplete"):
            continue
        qid = str(rec.get("question_id", ""))
        candidates_map[qid] = rec

    # 改动 2：直接从 candidates records 构建 task dict（prompt 已保存在 record 中）
    # 无需重新加载 deepmind/code_contests 数据集
    dataset_task_map = {}
    for rec in candidate_records:
        qid = str(rec.get("question_id", ""))
        dataset_task_map[qid] = {
            "question_id": qid,
            "question_content": rec.get("prompt", ""),
        }

    # 改动 4：难度筛选（直接对 candidates_map 按 difficulty 过滤）
    difficulty_filter = bl_config.CODECONTEST_DIFFICULTY
    if difficulty_filter:
        candidates_map = {
            qid: rec
            for qid, rec in candidates_map.items()
            if rec.get("difficulty", "") == difficulty_filter
        }
        print(
            f"Filtered by difficulty='{difficulty_filter}': {len(candidates_map)} candidates remaining"
        )

    # 改动 5：输出路径和文件名
    model_tag = "_".join(
        m.replace(":", "-").replace("/", "-") for m in bl_config.BASELINE_TESTCASE_MODELS
    )
    split = bl_config.CODECONTEST_SPLIT
    difficulty = bl_config.CODECONTEST_DIFFICULTY or "all"
    baseline_filename = f"codecontest_{split}_{difficulty}_{model_tag}.json"
    log_filename = f"run_log_codecontest_{split}_{difficulty}_{model_tag}.json"

    state_dir = os.getenv("BASELINE_STATE_DIR") or os.path.join(
        candidates_dir, "baseline_state", "codecontest", difficulty, model_tag)
    zeroshot_path = os.path.join(state_dir, "zero-shot", baseline_filename)
    codet_path = os.path.join(state_dir, "codet", baseline_filename)
    srank_path = os.path.join(state_dir, "srank", baseline_filename)
    testcases_path = os.path.join(state_dir, "testcases", baseline_filename)
    provenance = baseline_manifest(candidates_file, "codecontest", difficulty, bl_config,
                                   testcases_path, [zeroshot_path, codet_path, srank_path])

    for p in [zeroshot_path, codet_path, srank_path, testcases_path]:
        os.makedirs(os.path.dirname(p), exist_ok=True)

    # 改动 6：RunLogger 路径
    codet_logger = RunLogger(
        os.path.join(state_dir, "codet"), log_filename=log_filename
    )
    srank_logger = RunLogger(
        os.path.join(state_dir, "srank"), log_filename=log_filename
    )

    # 读取 C3I stage1 日志，用于复制到 baseline 日志中
    c3i_stage1_data = {}
    c3i_log_path = candidate_run_log(candidates_dir, "codecontest")
    if os.path.exists(c3i_log_path):
        try:
            with open(c3i_log_path, "r", encoding="utf-8") as f:
                c3i_log = json.load(f)
            for qid, qdata in c3i_log.get("questions", {}).items():
                if "stage1_codegen" in qdata:
                    c3i_stage1_data[qid] = qdata["stage1_codegen"]
            print(
                f"Loaded C3I stage1 log: {len(c3i_stage1_data)} entries from {c3i_log_path}"
            )
        except Exception as e:
            print(f"Warning: failed to load C3I run_log: {e}")
    else:
        print(
            f"Warning: C3I run_log not found at {c3i_log_path}, stage1 data will be zeros"
        )

    _ZERO_STAGE = {"wall_time_sec": 0.0, "prompt_tokens": 0, "completion_tokens": 0}

    # 测试用例保存（用于后续分析）
    testcases_results = {}
    frozen_records = ({str(item["question_id"]): item for item in read_json(provenance["test_source"])}
                      if provenance["test_policy"] == "frozen" else {})
    rebound_tests = False
    if os.path.exists(testcases_path):
        with open(testcases_path, "r", encoding="utf-8") as f:
            for item in json.load(f):
                expected_provenance = validate_baseline_checkpoint(item, provenance, frozen_records)
                rebound_tests |= item.get("provenance") != expected_provenance
                item["provenance"] = expected_provenance
                testcases_results[str(item["question_id"])] = item

    def save_json(path, values):
        temp_path = path + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(values, f, ensure_ascii=False, indent=2)
        safe_replace(temp_path, path)

    def checkpoint_tests(task_id, codet_cases, srank_cases, state):
        state.update({
            "question_id": task_id,
            "codet_testcases": codet_cases,
            "codet_count": len(codet_cases),
            "srank_inputs": srank_cases,
            "srank_count": len(srank_cases),
            "provenance": {"experiment_digest": digest(provenance),
                           "tests_digest": digest([codet_cases, srank_cases])},
        })
        testcases_results[task_id] = state
        save_json(testcases_path, list(testcases_results.values()))

    if rebound_tests:
        save_json(testcases_path, list(testcases_results.values()))

    # 结果字典
    zeroshot_results = {}
    codet_results = {}
    srank_results = {}

    # 断点续传
    zeroshot_ids = set()
    codet_ids = set()
    srank_ids = set()

    for path, res_dict, id_set in [
        (zeroshot_path, zeroshot_results, zeroshot_ids),
        (codet_path, codet_results, codet_ids),
        (srank_path, srank_results, srank_ids),
    ]:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                try:
                    data = json.load(f)
                    for item in data:
                        qid = item["question_id"]
                        id_set.add(qid)
                        res_dict[qid] = item
                except json.JSONDecodeError:
                    pass

    valid_codet_ids = {qid for qid in codet_ids
                       if (testcases_results.get(qid, {}).get("codet_testcases") or
                           testcases_results.get(qid, {}).get("codet_fallback") == "first_candidate_no_usable_tests")}
    valid_srank_ids = {qid for qid in srank_ids
                       if (testcases_results.get(qid, {}).get("srank_inputs") or
                           testcases_results.get(qid, {}).get("srank_fallback") == "first_candidate_no_usable_inputs")}
    tested_ids = (valid_codet_ids & valid_srank_ids if method == "both" else
                  valid_codet_ids if run_codet else valid_srank_ids)
    print(f"Checkpoint: {len(tested_ids)} tasks completed for {method}")

    t = bl_config.TESTCASE_MAX_TESTS
    n = bl_config.TESTCASE_TOTAL_ROUNDS
    codet_t = bl_config.CODET_TESTCASE_MAX_TESTS
    codet_n = bl_config.CODET_TESTCASE_TOTAL_ROUNDS
    temperature = bl_config.BASELINE_TESTCASE_TEMPERATURE

    # 构建待处理任务：在 candidates 中存在 且 在 dataset_task_map 中 且 未完成
    # 按 name 字典序排序，支持 LOWER_BOUND / MAX_TEST_NUM 切片（与 Stage 1 保持一致）
    lower_bound = getattr(bl_config, "DATASET_LOWER_BOUND", 0)
    max_test_num = getattr(bl_config, "DATASET_MAX_TEST_NUM", float("inf"))
    all_qids = sorted(candidates_map.keys())
    in_scope_ids = set()
    for idx, qid in enumerate(all_qids):
        if idx < lower_bound:
            continue
        if len(in_scope_ids) >= max_test_num:
            break
        in_scope_ids.add(qid)

    todo_tasks = []
    for qid in all_qids:
        if qid in in_scope_ids and qid not in tested_ids and qid in dataset_task_map:
            todo_tasks.append((qid, candidates_map[qid], dataset_task_map[qid]))

    print(f"Tasks to evaluate: {len(todo_tasks)}")

    for task_id, candidate_rec, task in tqdm(todo_tasks):
        code_list = candidate_rec.get("code_list", [])

        if not code_list:
            print(f"No candidate codes for {task_id}. Skipping.")
            continue

        print(f"\n{'=' * 80}")
        print(f"# Task id: {task_id}")
        print(f"{'=' * 80}\n")

        # 写入 stage1（从 C3I 日志复制）
        stage1_data = c3i_stage1_data.get(task_id, _ZERO_STAGE)
        if run_codet:
            codet_logger.log_question_raw(task_id, "stage1_codegen", stage1_data)
        if run_srank:
            srank_logger.log_question_raw(task_id, "stage1_codegen", stage1_data)

        # Pipeline 1: Zero-Shot
        if run_codet:
            zeroshot_results[task_id] = {
                "question_id": task_id,
                "code_list": [code_list[0]],
            }

        previous_cases = testcases_results.get(task_id, {})
        if provenance["test_policy"] == "frozen":
            if not previous_cases:
                raise ValueError(f"Frozen baseline tests missing for {task_id}")
            previous_cases.update(codet_generated=True, srank_generated=True)
        codet_testcases = previous_cases.get("codet_testcases", [])
        srank_inputs = previous_cases.get("srank_inputs", [])

        # Pipeline 2: CodeT
        if run_codet:
            print("Running CodeT Pipeline...")
            if not previous_cases.get("codet_generated", bool(codet_testcases)):
                t0 = time.time()
                tok_snap = TokenCounter.snapshot()
                responses = await asyncio.gather(*[
                    generate_testcases_codet(
                        task,
                        bl_config.BASELINE_TESTCASE_MODELS[i % len(bl_config.BASELINE_TESTCASE_MODELS)],
                        client, temperature, codet_t, 1,
                    ) for i in range(codet_n)
                ])
                codet_testcases = deduplicate_by_input(
                    [case for cases in responses for case in cases[:codet_t]]
                )
                codet_logger.log_question(
                    task_id, "stage2_testcase", time.time() - t0, TokenCounter.delta(tok_snap)
                )
                previous_cases["codet_generated"] = True
                previous_cases["codet_sampling"] = {
                    "rounds": codet_n, "tests_per_round": codet_t,
                    "max_tokens_per_round": 16384,
                }
                if codet_testcases:
                    previous_cases.pop("codet_error", None)
                    previous_cases.pop("codet_fallback", None)
                else:
                    previous_cases["codet_error"] = "no_usable_tests"
                checkpoint_tests(task_id, codet_testcases, srank_inputs, previous_cases)
            else:
                print(f"Reusing {len(codet_testcases)} saved CodeT tests")

            if codet_testcases:
                c_inputs = [tc["input"] for tc in codet_testcases]
                c_expecteds = [tc["output"] for tc in codet_testcases]
                c_outputs = [execute_multiprocess(code, c_inputs, timeout=5.0)
                             for code in code_list]
                _, codet_best = codet_best_cluster(
                    c_outputs, c_expecteds, livecodebench_compare
                )
                c_best_idx = codet_best[0] - 1
                if c_best_idx < 0 or c_best_idx >= len(code_list):
                    c_best_idx = 0
                print(f"CodeT selected index: {c_best_idx + 1}")
            else:
                previous_cases["codet_error"] = "no_usable_tests"
                previous_cases["codet_fallback"] = "first_candidate_no_usable_tests"
                c_best_idx = 0
                print(f"{task_id}: CodeT has 0 usable tests; selected first candidate")
            codet_results[task_id] = {
                "question_id": task_id,
                "code_list": [code_list[c_best_idx]],
            }

        # Pipeline 3: sRank
        if run_srank:
            print("Running sRank Pipeline...")
            if not previous_cases.get("srank_generated", bool(srank_inputs)):
                t0 = time.time()
                tok_snap = TokenCounter.snapshot()
                srank_inputs = []
                for i in range(n):
                    model_name = bl_config.BASELINE_TESTCASE_MODELS[
                        i % len(bl_config.BASELINE_TESTCASE_MODELS)
                    ]
                    inputs = await generate_testcases_srank(
                        task, model_name, client, temperature, t, 1
                    )
                    srank_inputs.extend(inputs)
                srank_inputs = deduplicate_by_input(srank_inputs)[:100]
                srank_logger.log_question(
                    task_id, "stage2_testcase", time.time() - t0, TokenCounter.delta(tok_snap)
                )
                previous_cases["srank_generated"] = True
                if srank_inputs:
                    previous_cases.pop("srank_error", None)
                    previous_cases.pop("srank_fallback", None)
                else:
                    previous_cases["srank_error"] = "no_usable_inputs"
                checkpoint_tests(task_id, codet_testcases, srank_inputs, previous_cases)
            else:
                print(f"Reusing {len(srank_inputs)} saved sRank inputs")

            if srank_inputs:
                s_outputs = [execute_multiprocess(code, srank_inputs, timeout=5.0)
                             for code in code_list]
                _, srank_best = srank_best_cluster(s_outputs, livecodebench_compare)
                s_best_idx = srank_best[0] - 1
                if s_best_idx < 0 or s_best_idx >= len(code_list):
                    s_best_idx = 0
                print(f"sRank selected index: {s_best_idx + 1}")
            else:
                previous_cases["srank_error"] = "no_usable_inputs"
                previous_cases["srank_fallback"] = "first_candidate_no_usable_inputs"
                s_best_idx = 0
                print(f"{task_id}: sRank has 0 usable inputs; selected first candidate")
            srank_results[task_id] = {
                "question_id": task_id,
                "code_list": [code_list[s_best_idx]],
            }

        # 保存本题生成的测试用例（用于后续分析）
        checkpoint_tests(task_id, codet_testcases, srank_inputs, previous_cases)

        # Save state（断点续传）
        if run_codet:
            save_json(zeroshot_path, list(zeroshot_results.values()))
            save_json(codet_path, list(codet_results.values()))
        if run_srank:
            save_json(srank_path, list(srank_results.values()))

    print("\n" + "=" * 80)
    print(f"{method} evaluations completed!")
    print(
        f"Results saved to:\n - {zeroshot_path}\n - {codet_path}\n - {srank_path}\n - {testcases_path}"
    )
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(main())
