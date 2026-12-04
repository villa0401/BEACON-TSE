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
from datasets import load_dataset
from codet_assert_parser import parse_complete_assert_prefix
from lcb_callbased import TEST_FORMAT, call_spec, extract_call_cases

from cluster_codecontest import (
    execute_multiprocess,
    livecodebench_compare,
    strip_examples_from_description,
    wrap_code_for_execution,
)
from utils import llm_call, RunLogger, TokenCounter, safe_replace

sys.path.append(str(Path(__file__).resolve().parents[1]))
from testcase_dedup import deduplicate_by_input
from experiment_config import baseline_manifest, candidate_run_log, digest, read_json, validate_baseline_checkpoint

nest_asyncio.apply()
if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


import config_baseline as bl_config

# ==============================================================


def _save_json(path, value):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=4)
    safe_replace(temporary, path)


def _log_testcase_attempt(logger, task_id, elapsed, tokens):
    previous = logger._data.get("questions", {}).get(task_id, {}).get("stage2_testcase", {})
    logger.log_question(
        task_id, "stage2_testcase", elapsed + previous.get("wall_time_sec", 0.0),
        {key: tokens.get(key, 0) + previous.get(key, 0)
         for key in ("prompt_tokens", "completion_tokens")},
    )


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


def _numeric_value(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _numeric_value(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        left, right = _numeric_value(node.left), _numeric_value(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        return left / right
    raise ValueError("expected a numeric literal expression")


def _float_tolerance_case(test):
    # LCB floating-point tasks often use: assert abs(float(solution(input)) - expected) <= tolerance
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1
            and isinstance(test.ops[0], (ast.Lt, ast.LtE))
            and isinstance(test.left, ast.Call) and isinstance(test.left.func, ast.Name)
            and test.left.func.id == "abs" and len(test.left.args) == 1):
        return None
    difference = test.left.args[0]
    if not isinstance(difference, ast.BinOp) or not isinstance(difference.op, ast.Sub):
        return None
    wrapped = difference.left
    if not (isinstance(wrapped, ast.Call) and isinstance(wrapped.func, ast.Name)
            and wrapped.func.id == "float" and len(wrapped.args) == 1):
        return None
    call = wrapped.args[0]
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and call.func.id == "solution" and len(call.args) == 1
            and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str)):
        return None
    try:
        if _numeric_value(test.comparators[0]) <= 0:
            return None
        expected = _numeric_value(difference.right)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    return {"input": call.args[0].value, "output": str(expected)}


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
        float_case = _float_tolerance_case(test)
        if float_case is not None:
            testcases.append(float_case)
            continue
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
    raw_code = _strip_markdown_fences(raw_text)
    code_text = _extract_assert_lines(raw_code)

    def collect(tree):
        found = []
        for statement in tree.body:
            for node in ast.walk(statement):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                        and node.func.id == "solution" and node.args
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)):
                    found.append(node.args[0].value)
        return found

    inputs = collect(parse_complete_assert_prefix(code_text))
    if not inputs:
        for line in raw_code.splitlines():
            if "solution(" not in line:
                continue
            try:
                inputs.extend(collect(ast.parse(line.strip())))
            except SyntaxError:
                continue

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


async def code_generate_testcases(prompt, model, client, temperature, max_tokens=16384):
    # Specialized generator for testcases to allow more tokens
    try:
        answer = await llm_call(
            client=client,
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=120,
            max_retries=5,
            rate_limit_wait=60.0,
            label=f"testcase_gen({model})",
        )
        return answer if answer else ""
    except Exception as e:
        print(f"Testcase generation failed: {e}")
        return ""


async def generate_testcases_codet(task, model, client, temperature, t, n,
                                   call_based=None):
    problem_desc = strip_examples_from_description(
        task.get("prompt", task.get("question_content", ""))
    )
    if call_based:
        method_name, signature = call_based
        arg_count = len(ast.parse(signature + ": pass").body[0].args.args)
        prompt = f"""# {problem_desc}

# The submitted code defines class Solution with this method:
# {signature}
# Generate {t} diverse short test cases for the method.
# Write one complete Python assertion per line, using positional Python literal arguments and return values.
# Every input must satisfy the problem constraints, and each expected return value must be checked.
# Do not use standard input, print statements, or prose.
assert {method_name}(
"""
        responses = await asyncio.gather(*[
            code_generate_testcases(
                prompt, model, client, temperature,
                max_tokens=bl_config.CODET_TESTCASE_MAX_TOKENS,
            ) for _ in range(n)
        ])
        cases = []
        seen = set()
        for response in responses:
            if not response:
                continue
            source = response if "assert " in response else f"assert {method_name}(" + response
            for case in extract_call_cases(source, method_name, expected_args=arg_count):
                if case["input"] not in seen:
                    seen.add(case["input"])
                    cases.append(case)
        print(f"  [CodeT] Extracted {len(cases)} call-based testcases from {len(responses)} LLM responses")
        return cases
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
        code_generate_testcases(
            prompt, model, client, temperature,
            max_tokens=bl_config.CODET_TESTCASE_MAX_TOKENS,
        ) for _ in range(n)
    ]
    responses = await asyncio.gather(*tasks)

    all_testcases = []
    seen_inputs = set()
    for resp in responses:
        if not resp:
            continue
        # LLM 可能返回完整的 markdown 代码块，也可能直接续写参数
        # 如果返回内容中已包含 "assert"，直接使用；否则补全前缀
        if "assert" in resp:
            full_text = resp
        else:
            full_text = "assert solution(" + resp
        tcs = extract_testcases_from_asserts_codet(full_text)
        for tc in tcs:
            if tc["input"] not in seen_inputs:
                seen_inputs.add(tc["input"])
                all_testcases.append(tc)

    print(
        f"  [CodeT] Extracted {len(all_testcases)} testcases from {len(responses)} LLM responses"
    )
    return all_testcases


async def generate_testcases_srank(task, model, client, temperature, t, n,
                                   call_based=None):
    problem_desc = strip_examples_from_description(
        task.get("prompt", task.get("question_content", ""))
    )
    if call_based:
        method_name, signature = call_based
        arg_count = len(ast.parse(signature + ": pass").body[0].args.args)
        prompt = f"""# {problem_desc}

# The submitted code defines class Solution with this method:
# {signature}
# Generate {t} diverse short inputs for the method.
# Write one complete call per line using positional Python literal arguments.
# Every input must satisfy the problem constraints.
# Do not use standard input, print statements, expected answers, or prose.
{method_name}(
"""
        responses = await asyncio.gather(*[
            code_generate_testcases(prompt, model, client, temperature) for _ in range(n)
        ])
        inputs = []
        seen = set()
        for response in responses:
            if not response:
                continue
            source = response if method_name + "(" in response else method_name + "(" + response
            for inp in extract_call_cases(source, method_name, with_outputs=False,
                                          expected_args=arg_count):
                if inp not in seen:
                    seen.add(inp)
                    inputs.append(inp)
        print(f"  [sRank] Extracted {len(inputs)} call-based inputs from {len(responses)} LLM responses")
        if not inputs:
            for response in responses:
                print(f"  [sRank] Unparsed response prefix: {response[:500]!r}")
        return inputs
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
        # LLM 可能返回完整的 markdown 代码块，也可能直接续写参数
        if "assert" in resp or "solution(" in resp:
            full_text = resp
        else:
            full_text = "assert solution(" + resp
        inputs = extract_inputs_from_asserts_srank(full_text)
        for inp in inputs:
            if inp not in seen_inputs:
                seen_inputs.add(inp)
                all_inputs.append(inp)

    print(
        f"  [sRank] Extracted {len(all_inputs)} inputs from {len(responses)} LLM responses"
    )
    if not all_inputs:
        for response in responses:
            print(f"  [sRank] Unparsed response prefix: {response[:500]!r}")
    return all_inputs


async def main():
    method = os.getenv("BASELINE_METHOD", "both").lower()
    if method not in {"both", "codet", "srank"}:
        raise ValueError("BASELINE_METHOD must be both, codet, or srank")
    run_codet = method in {"both", "codet"}
    run_srank = method in {"both", "srank"}
    print(
        "================== Baseline Evaluation (CodeT / sRank / Zero-Shot) =================="
    )

    # 读取 candidates.json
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

    # 加载数据集（需要 task 信息来生成测试用例）
    print("Loading dataset...")
    dataset = load_dataset(
        "livecodebench/code_generation_lite",
        name="release_latest",  # ✅ 加这一行
        version_tag="release_v4",
        trust_remote_code=True,
    )

    client = bl_config.client

    # 构建 question_id -> candidate record 和 task 的映射
    candidates_map = {}
    for rec in candidate_records:
        if rec.get("candidate_generation_incomplete"):
            continue
        qid = str(rec.get("question_id", ""))
        candidates_map[qid] = rec

    lower_bound = bl_config.DATASET_LOWER_BOUND
    max_test_num = bl_config.DATASET_MAX_TEST_NUM
    target_difficulty = bl_config.LCB_TARGET_DIFFICULTY

    dataset_task_map = {}
    ds_count = 0
    for task in dataset["test"]:
        ds_count += 1
        if ds_count <= lower_bound:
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
        testcase_id = str(
            task.get("question_id", task.get("id", f"question_{ds_count}"))
        )
        dataset_task_map[testcase_id] = task

    # 结果字典
    zeroshot_results = {}
    codet_results = {}
    srank_results = {}

    # 输出路径: baselines/{method}/{difficulty}_{model}.json
    # 这里 model 用 baseline 的测试用例生成模型标识
    model_tag = "_".join(
        m.replace(":", "-").replace("/", "-")
        for m in bl_config.BASELINE_TESTCASE_MODELS
    )
    difficulty = bl_config.LCB_TARGET_DIFFICULTY or "all"
    baseline_filename = f"{difficulty}_{model_tag}.json"
    log_filename = f"run_log_{difficulty}_{model_tag}.json"

    state_dir = os.getenv("BASELINE_STATE_DIR") or os.path.join(
        candidates_dir, "baseline_state", "lcb", difficulty, model_tag)
    zeroshot_path = os.path.join(state_dir, "zero-shot", baseline_filename)
    codet_path = os.path.join(state_dir, "codet", baseline_filename)
    srank_path = os.path.join(state_dir, "srank", baseline_filename)
    testcases_path = os.path.join(state_dir, "testcases", baseline_filename)
    provenance = baseline_manifest(candidates_file, "lcb", difficulty, bl_config,
                                   testcases_path, [zeroshot_path, codet_path, srank_path])

    for p in [zeroshot_path, codet_path, srank_path, testcases_path]:
        os.makedirs(os.path.dirname(p), exist_ok=True)

    # 初始化 RunLogger（codet 和 srank 各自一份）
    codet_logger = RunLogger(
        os.path.join(state_dir, "codet"), log_filename=log_filename
    )
    srank_logger = RunLogger(
        os.path.join(state_dir, "srank"), log_filename=log_filename
    )

    # 读取 C3I stage1 日志，用于复制到 baseline 日志中
    c3i_stage1_data = {}
    c3i_log_path = candidate_run_log(candidates_dir, "lcb")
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
    if rebound_tests:
        _save_json(testcases_path, list(testcases_results.values()))

    def checkpoint_tests(task_id, codet_cases, srank_cases, call_based, state):
        testcases_results[task_id] = {
            "question_id": task_id,
            "codet_testcases": codet_cases,
            "codet_count": len(codet_cases),
            "srank_inputs": srank_cases,
            "srank_count": len(srank_cases),
            "provenance": {"experiment_digest": digest(provenance),
                           "tests_digest": digest([codet_cases, srank_cases])},
            "codet_generated": state.get("codet_generated", bool(codet_cases)),
            "srank_generated": state.get("srank_generated", bool(srank_cases)),
            **({"codet_sampling": state["codet_sampling"]} if state.get("codet_sampling") else {}),
            **({"codet_error": state["codet_error"]} if state.get("codet_error") else {}),
            **({"codet_fallback": state["codet_fallback"]} if state.get("codet_fallback") else {}),
            **({"srank_error": state["srank_error"]} if state.get("srank_error") else {}),
            **({"srank_fallback": state["srank_fallback"]} if state.get("srank_fallback") else {}),
            **({"test_format": TEST_FORMAT} if call_based else {}),
        }
        _save_json(testcases_path, list(testcases_results.values()))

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
    incomplete_ids = []

    # 构建待处理任务：在 candidates 中存在 且 在数据集范围内 且 未完成
    todo_tasks = []
    for qid, rec in candidates_map.items():
        if qid not in tested_ids and qid in dataset_task_map:
            todo_tasks.append((qid, rec, dataset_task_map[qid]))

    print(f"Tasks to evaluate: {len(todo_tasks)}")

    for task_id, candidate_rec, task in tqdm(todo_tasks):
        code_list = candidate_rec.get("code_list", [])

        if not code_list:
            print(f"No candidate codes for {task_id}. Skipping.")
            continue
        call_based = call_spec(task, code_list)

        print(f"\n{'=' * 80}")
        print(f"# Task id: {task_id}")
        print(f"{'=' * 80}\n")

        # 写入 stage1（从 C3I 日志复制，两个 baseline 共享相同的代码生成开销）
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

        if run_codet:
            # Pipeline 2: CodeT
            print("Running CodeT Pipeline...")
            if not previous_cases.get("codet_generated", bool(codet_testcases)):
                t0 = time.time()
                tok_snap = TokenCounter.snapshot()
                codet_testcases = []
                responses = await asyncio.gather(*[
                    generate_testcases_codet(
                        task,
                        bl_config.BASELINE_TESTCASE_MODELS[i % len(bl_config.BASELINE_TESTCASE_MODELS)],
                        client, temperature, codet_t, 1, call_based=call_based,
                    ) for i in range(codet_n)
                ])
                collected_cases = []
                for cases in responses:
                    collected_cases.extend(cases[:codet_t])
                codet_testcases = deduplicate_by_input(collected_cases)
                _log_testcase_attempt(
                    codet_logger, task_id, time.time() - t0, TokenCounter.delta(tok_snap),
                )
                previous_cases["codet_generated"] = True
                previous_cases["codet_sampling"] = {
                    "rounds": codet_n, "tests_per_round": codet_t,
                    "max_tokens_per_round": bl_config.CODET_TESTCASE_MAX_TOKENS,
                }
                if codet_testcases:
                    previous_cases.pop("codet_error", None)
                    previous_cases.pop("codet_fallback", None)
                else:
                    previous_cases["codet_error"] = "no_usable_tests"
                checkpoint_tests(task_id, codet_testcases, srank_inputs, call_based, previous_cases)
            else:
                print(f"Reusing {len(codet_testcases)} saved CodeT tests")

            if not codet_testcases:
                previous_cases["codet_error"] = "no_usable_tests"
                previous_cases["codet_fallback"] = "first_candidate_no_usable_tests"

            if codet_testcases:
                c_inputs = [tc["input"] for tc in codet_testcases]
                c_expecteds = [tc["output"] for tc in codet_testcases]

                c_outputs = []
                for code in code_list:
                    executable = wrap_code_for_execution(code, call_based[0]) if call_based else code
                    res = execute_multiprocess(executable, c_inputs, timeout=5.0)
                    c_outputs.append(res)

                _, codet_best = codet_best_cluster(
                    c_outputs, c_expecteds, livecodebench_compare
                )
                c_best_idx = codet_best[0] - 1
                if c_best_idx < 0 or c_best_idx >= len(code_list):
                    c_best_idx = 0

                codet_best_code = code_list[c_best_idx]
                codet_results[task_id] = {
                    "question_id": task_id,
                    "code_list": [codet_best_code],
                }
                print(f"CodeT selected index: {c_best_idx + 1}")
            else:
                print(f"{task_id}: CodeT has 0 usable tests; selected first candidate")
                codet_results[task_id] = {
                    "question_id": task_id,
                    "code_list": [code_list[0]],
                }

        if run_srank:
            # Pipeline 3: sRank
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
                        task, model_name, client, temperature, t, 1,
                        call_based=call_based,
                    )
                    if inputs:
                        srank_inputs.extend(inputs)
                srank_inputs = deduplicate_by_input(srank_inputs)[:100]
                _log_testcase_attempt(
                    srank_logger, task_id, time.time() - t0, TokenCounter.delta(tok_snap),
                )
                previous_cases["srank_generated"] = True
                if srank_inputs:
                    previous_cases.pop("srank_error", None)
                    previous_cases.pop("srank_fallback", None)
                else:
                    previous_cases["srank_error"] = "no_usable_inputs"
                checkpoint_tests(task_id, codet_testcases, srank_inputs, call_based, previous_cases)
            else:
                print(f"Reusing {len(srank_inputs)} saved sRank inputs")

            if not srank_inputs:
                previous_cases["srank_error"] = "no_usable_inputs"
                previous_cases["srank_fallback"] = "first_candidate_no_usable_inputs"

            if srank_inputs:
                s_outputs = []
                for code in code_list:
                    executable = wrap_code_for_execution(code, call_based[0]) if call_based else code
                    res = execute_multiprocess(executable, srank_inputs, timeout=5.0)
                    s_outputs.append(res)

                _, srank_best = srank_best_cluster(s_outputs, livecodebench_compare)
                s_best_idx = srank_best[0] - 1
                if s_best_idx < 0 or s_best_idx >= len(code_list):
                    s_best_idx = 0

                srank_best_code = code_list[s_best_idx]
                srank_results[task_id] = {
                    "question_id": task_id,
                    "code_list": [srank_best_code],
                }
                print(f"sRank selected index: {s_best_idx + 1}")
            else:
                print(f"{task_id}: sRank has 0 usable inputs; selected first candidate")
                srank_results[task_id] = {
                    "question_id": task_id,
                    "code_list": [code_list[0]],
                }

        # 保存本题生成的测试用例（用于后续分析）
        checkpoint_tests(task_id, codet_testcases, srank_inputs, call_based, previous_cases)

        # Save state
        _save_json(zeroshot_path, list(zeroshot_results.values()))
        _save_json(codet_path, list(codet_results.values()))
        _save_json(srank_path, list(srank_results.values()))

    if run_codet and not run_srank:
        incomplete_path = os.path.join(state_dir, "codet", f"incomplete_{baseline_filename}")
    elif run_srank and not run_codet:
        incomplete_path = os.path.join(state_dir, "srank", f"incomplete_{baseline_filename}")
    else:
        incomplete_path = os.path.join(state_dir, "testcases", f"incomplete_{baseline_filename}")
    _save_json(incomplete_path, incomplete_ids)
    if incomplete_ids:
        raise RuntimeError(
            f"{method}: {len(incomplete_ids)} tasks have no usable tests: "
            f"{', '.join(incomplete_ids)}. Completed tasks are saved; rerun to retry."
        )

    print("\n" + "=" * 80)
    print(f"{method} evaluations completed!")
    print(
        f"Results saved to:\n - {zeroshot_path}\n - {codet_path}\n - {srank_path}\n - {testcases_path}"
    )
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(main())
