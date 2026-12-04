from typing import Dict, List, Optional, Tuple, Any, Union, Set

import sys
import os
import uuid
import re
import asyncio
import nest_asyncio
from tqdm import *
from datasets import load_dataset
from openai import AsyncOpenAI
import subprocess
import tempfile
from func_timeout import func_timeout, FunctionTimedOut
import types
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import BoundedSemaphore
import time
import json
import numpy as np
from utils import llm_call, llm_call_raw

start = time.perf_counter()
EXECUTION_LIMIT = BoundedSemaphore(16)
def _run_limited(*args, **kwargs):
    """Run child processes without PIPE reader-thread churn on Windows.

    If stdout/stderr are requested as PIPE, redirect them to temporary files
    during execution and read them back in full after the child exits. This
    preserves the previous observable stdout/stderr semantics while avoiding
    two short-lived _readerthread threads per subprocess on Windows.
    """
    with EXECUTION_LIMIT:
        capture_both = (
            kwargs.get("stdout") == subprocess.PIPE
            and kwargs.get("stderr") == subprocess.PIPE
        )
        if not capture_both:
            return subprocess.run(*args, **kwargs)

        patched = dict(kwargs)
        with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
            patched["stdout"] = stdout_file
            patched["stderr"] = stderr_file
            completed = subprocess.run(*args, **patched)

            stdout_file.seek(0)
            stderr_file.seek(0)
            stdout = stdout_file.read()
            stderr = stderr_file.read()

        return subprocess.CompletedProcess(
            completed.args,
            completed.returncode,
            stdout=stdout,
            stderr=stderr,
        )
nest_asyncio.apply()
if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import config

import re
import ast


def strip_examples_from_description(text: str) -> str:
    """
    从题目描述中去除 example/sample 部分，保留问题描述、I/O 格式说明、约束条件。
    支持三种平台格式：
      - LeetCode:    "Example 1:" 前有空行分隔
      - AtCoder:     "Sample Input 1" (无冒号) 前有换行分隔
      - Codeforces:  "Sample Input 1:" (有冒号) 可能粘连在前文末尾
    去除理由：避免 LLM 在生成测试用例时直接复制样例（参见 CodeT 论文 Section 2.1）。
    """
    # 按优先级查找最早出现的截断点
    patterns = [
        r"\n[ \t]*\n\s*Example\s+\d+\s*:",  # LeetCode: 空行后 Example N:
        r"\nSample\s+Input\s+\d+\s*:?",  # AtCoder/Codeforces: 换行后 Sample Input N
        r"Sample\s+Input\s+\d+\s*:",  # Codeforces glued: 无换行的 Sample Input N:
    ]

    earliest_pos = len(text)
    for pattern in patterns:
        m = re.search(pattern, text)
        if m and m.start() < earliest_pos:
            earliest_pos = m.start()

    if earliest_pos < len(text):
        description = text[:earliest_pos].rstrip()
        # LeetCode places constraints after its examples. Keep that section
        # while excluding the examples themselves.
        constraints = re.search(r"(?im)^[ \t]*Constraints?\s*:", text[earliest_pos:])
        if constraints:
            return description + "\n\n" + text[earliest_pos + constraints.start():].strip()
        return description

    # 未找到任何标记（如交互题），返回原文
    return text


def _extract_assert_lines(text: str) -> str:
    """
    从 LLM 返回的混合文本中提取 assert 语句行（支持跨行续写）。
    过滤掉推理分析、函数定义等非 assert 内容，避免 ast.parse 报 SyntaxError。
    """
    lines = text.split("\n")
    assert_lines = []
    in_assert = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("assert "):
            in_assert = True
            assert_lines.append(line)
        elif in_assert and stripped:
            if line[0] in (" ", "\t") or stripped[0] in ('"', "'", ")", "]", "}"):
                assert_lines.append(line)
            else:
                in_assert = False
        else:
            in_assert = False
    return "\n".join(assert_lines)


def finalize_with_fallback(raw_str):
    """
    处理输入输出内容的终极方案
    """
    raw_str = raw_str.strip()
    if not raw_str:
        return ""

    # --- 策略 1: 尝试 ast 解析 ---
    try:
        # literal_eval 可以处理 '"a\\nb"' -> 'a\n b'
        # 也可以处理 '[1, 2]' -> [1, 2]
        parsed = ast.literal_eval(raw_str)
        return str(parsed)
    except (ValueError, SyntaxError):
        # 如果解析失败，说明 raw_str 可能不是纯粹的字面量（比如带了注释或格式错误）
        pass

    # --- 策略 2: 正则清洗 + 手动还原转义 ---
    # 去除两端可能的引号
    content = re.sub(r'^["\']+|["\']+$', "", raw_str)

    try:
        # 手动还原转义字符（处理 \\n -> \n, \\t -> \t 等）
        # 使用 unicode_escape 模拟 Python 的转义还原逻辑
        return content.encode("utf-8").decode("unicode_escape")
    except Exception:
        # 万一报错，返回去引号后的原始文本
        return content


def normalize_testcase_string(text: str) -> str:
    """
    将测试用例格式化为最通用的格式，消除多余的空格和空行，
    以适应各种脆弱的 stdin 读取方式 (如 split(' ') 或 split('\\n'))。
    """
    if not isinstance(text, str):
        return text

    lines = text.splitlines()
    cleaned_lines = []

    for line in lines:
        line = line.strip()
        if line:
            # 将行内连续的多个空白字符（空格、制表符等）压缩为单个空格
            line = re.sub(r"\s+", " ", line)
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def extract_standard_cases(text):
    """
    稳健提取函数：尝试 ast 提取，失败则正则兜底
    """
    # 匹配模式：assert solution( <input> ) == <output>
    # 使用非贪婪匹配以防一行内有多个 assert（虽然不常见）
    pattern = re.compile(r"assert\s+solution\(\s*(.*?)\s*\)\s*==\s*([^#\n\r]+)")

    results = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("assert"):
            continue

        match = pattern.search(line)
        if match:
            raw_input = match.group(1).strip()
            raw_output = match.group(2).strip()

            # 对输入输出分别进行“降级提取”并执行严格的空格和格式标准化
            extracted_input = finalize_with_fallback(raw_input)
            extracted_output = finalize_with_fallback(raw_output)

            results.append(
                {
                    "input": normalize_testcase_string(extracted_input),
                    "output": normalize_testcase_string(extracted_output),
                }
            )

    return results


def compare(stdout_text: str, expected_output: str) -> bool:
    key = stdout_text == expected_output
    return key


def flexible_compare(stdout_text: str, expected_output) -> bool:
    """
    100% 字节级复刻 APPS/testing_util.py 的 standard_input 比较逻辑
    """
    import numpy as np

    def normalize_newlines(s):
        if not isinstance(s, str):
            return s
        return s.replace("\r\n", "\n").replace("\r", "\n")

    # 初始化
    output = normalize_newlines(str(stdout_text)).splitlines()

    if isinstance(expected_output, list):
        ground_truth = [
            normalize_newlines(x) if isinstance(x, str) else x for x in expected_output
        ]
    else:
        ground_truth = normalize_newlines(str(expected_output))

    # ==========================================
    # Step 1: custom_compare_
    # ==========================================
    if isinstance(output, list):
        output_1 = "\n".join(output)
        if isinstance(ground_truth, str) and output_1.strip() == ground_truth.strip():
            return True

        output_2 = [o.strip() for o in output]
        output_2 = "\n".join(output_2)
        if isinstance(ground_truth, str) and output_2.strip() == ground_truth.strip():
            return True

    # ==========================================
    # Step 2: 第一次列表比较
    # ==========================================
    if isinstance(output, tuple):
        output = list(output)

    tmp_result = False  # ✅ 唯一一次初始化
    try:
        tmp_result = output == [ground_truth]
        if isinstance(ground_truth, list):
            tmp_result = tmp_result or (output == ground_truth)
            if output and isinstance(output[0], str):
                tmp_result = tmp_result or ([e.strip() for e in output] == ground_truth)
    except:
        pass

    if tmp_result:
        return True

    # ==========================================
    # Step 3: 分割 Ground Truth
    # ==========================================
    if isinstance(ground_truth, list):
        for tmp_index, i in enumerate(ground_truth):
            if isinstance(i, str):
                ground_truth[tmp_index] = i.split("\n")
                ground_truth[tmp_index] = [
                    x.strip() for x in ground_truth[tmp_index] if x
                ]
    else:
        ground_truth = ground_truth.split("\n")
        ground_truth = list(filter(len, ground_truth))
        ground_truth = list(map(lambda x: x.strip(), ground_truth))

    # ✅ 不重置，直接重新赋值
    try:
        tmp_result = output == [ground_truth]
        if isinstance(ground_truth, list):
            tmp_result = tmp_result or (output == ground_truth)
    except:
        pass

    if tmp_result:
        return True

    # ==========================================
    # Step 4: 过滤 Output 空行
    # ==========================================
    if isinstance(output, list):
        output = list(filter(len, output))

    # ✅ 不重置，直接重新赋值
    try:
        tmp_result = output == [ground_truth]
        if isinstance(ground_truth, list):
            tmp_result = tmp_result or (output == ground_truth)
    except:
        pass

    if tmp_result:
        return True

    # ==========================================
    # Step 5: 浮点数比较
    # ==========================================
    # ✅ 不重置，使用 or 累积（虽然这里 tmp_result 一定是 False）
    try:
        output_float = [float(e) for e in output]
        gt_float = [float(e) for e in ground_truth]
        tmp_result = tmp_result or (
            len(output_float) == len(gt_float) and np.allclose(output_float, gt_float)
        )
    except:
        pass

    try:
        if isinstance(output[0], list):
            output_float = [float(e) for e in output[0]]
            gt_float = [float(e) for e in ground_truth[0]]
            tmp_result = tmp_result or (
                len(output_float) == len(gt_float)
                and np.allclose(output_float, gt_float)
            )
    except:
        pass

    if tmp_result:
        return True

    # ==========================================
    # Step 6: 集合比较
    # ==========================================
    if isinstance(ground_truth, list):
        new_ground_truth = []
        for i in ground_truth:
            if isinstance(i, str):
                new_ground_truth.append(set(i.split()))
            else:
                new_ground_truth.append(i)
        ground_truth = new_ground_truth
    else:
        if isinstance(ground_truth, str):
            ground_truth = set(ground_truth.split())

    # ✅ 不重置，直接重新赋值
    try:
        tmp_result = output == ground_truth
    except:
        pass

    if tmp_result:
        return True

    if isinstance(output, list):
        new_output = []
        for i in output:
            if isinstance(i, str):
                new_output.append(i.split())
            else:
                new_output.append(i)

        filtered_output = list(filter(len, new_output))

        final_output = []
        for i in filtered_output:
            final_output.append(set(i))
        output = final_output
    else:
        if isinstance(output, str):
            output = set(output.split())

    # ==========================================
    # Step 7 & 8: frozenset 比较
    # ==========================================
    # ✅ 不重置！Step 7 和 Step 8 之间没有提前返回
    try:
        tmp_result = set(frozenset(s) for s in output) == set(
            frozenset(s) for s in ground_truth
        )
    except:
        pass

    # ✅ 使用 or 累积 Step 7 的结果
    try:
        tmp_result = tmp_result or (
            set(frozenset(round(float(t), 3) for t in s) for s in output)
            == set(frozenset(round(float(t), 3) for t in s) for s in ground_truth)
        )
    except:
        pass

    return tmp_result


def livecodebench_compare(stdout_text: str, expected_output) -> bool:
    """
    LiveCodeBench专用比较函数

    针对LiveCodeBench特点：
    - 顺序敏感（LeetCode/AtCoder/Codeforces都严格）
    - 空格敏感
    - 数值题需要浮点数容差

    Steps保留策略（参考flexible_compare）：
    - Step 1-4: 保留（换行符、列表、空行处理）
    - Step 5: 条件保留（仅在数值题启用）
    - Step 6-8: 删除（顺序无关匹配误判风险高）

    ========== 新增部分开始 ==========
    """
    import numpy as np

    def normalize_newlines(s):
        if not isinstance(s, str):
            return s
        return s.replace("\r\n", "\n").replace("\r", "\n")

    # 初始化
    output = normalize_newlines(str(stdout_text)).splitlines()

    if isinstance(expected_output, list):
        ground_truth = [
            normalize_newlines(x) if isinstance(x, str) else x for x in expected_output
        ]
    else:
        ground_truth = normalize_newlines(str(expected_output))

    # ==========================================
    # Step 1: custom_compare_ (两种strip方式）
    # ==========================================
    if isinstance(output, list):
        output_1 = "\n".join(output)
        if isinstance(ground_truth, str) and output_1.strip() == ground_truth.strip():
            return True

        output_2 = [o.strip() for o in output]
        output_2 = "\n".join(output_2)
        if isinstance(ground_truth, str) and output_2.strip() == ground_truth.strip():
            return True

    # ==========================================
    # Step 2: 第一次列表比较
    # ==========================================
    if isinstance(output, tuple):
        output = list(output)

    tmp_result = False
    try:
        tmp_result = output == [ground_truth]
        if isinstance(ground_truth, list):
            tmp_result = tmp_result or (output == ground_truth)
            if output and isinstance(output[0], str):
                tmp_result = tmp_result or ([e.strip() for e in output] == ground_truth)
    except:
        pass

    if tmp_result:
        return True

    # ==========================================
    # Step 3: 分割Ground Truth
    # ==========================================
    if isinstance(ground_truth, list):
        for tmp_index, i in enumerate(ground_truth):
            if isinstance(i, str):
                ground_truth[tmp_index] = i.split("\n")
                ground_truth[tmp_index] = [
                    x.strip() for x in ground_truth[tmp_index] if x
                ]
    else:
        ground_truth = ground_truth.split("\n")
        ground_truth = list(filter(len, ground_truth))
        ground_truth = list(map(lambda x: x.strip(), ground_truth))

    try:
        tmp_result = output == [ground_truth]
        if isinstance(ground_truth, list):
            tmp_result = tmp_result or (output == ground_truth)
    except:
        pass

    if tmp_result:
        return True

    # ==========================================
    # Step 4: 过滤Output空行
    # ==========================================
    if isinstance(output, list):
        output = list(filter(len, output))

    try:
        tmp_result = output == [ground_truth]
        if isinstance(ground_truth, list):
            tmp_result = tmp_result or (output == ground_truth)
    except:
        pass

    if tmp_result:
        return True

    # ==========================================
    # Step 5: 浮点数比较（无条件尝试，像flexible_compare一样）
    # ==========================================
    try:
        output_float = [float(e) for e in output]
        gt_float = [float(e) for e in ground_truth]
        tmp_result = tmp_result or (
            len(output_float) == len(gt_float) and np.allclose(output_float, gt_float)
        )
    except:
        pass

    if tmp_result:
        return True

    # ==========================================
    # 关键差异：不执行Step 6-8（顺序无关的步骤）
    # ==========================================
    # 原因：
    # - Step 6: 集合比较 - 顺序无关，LiveCodeBench严格顺序，误判风险高
    # - Step 7: frozenset比较 - 顺序无关，LiveCodeBench严格顺序，误判风险极高
    # - Step 8: round+frozenset - 顺序无关+放宽精度，误判风险最高

    return False
    # ========== 新增部分结束 ==========


def run_single_testcase_exec(
    python_exe, script_path, case, idx, timeout, return_stderr=False
):
    """
    单个 test case 的执行逻辑：只执行并返回输出结果。
    当 return_stderr=True 时，额外在返回字典中包含 "stderr" 字段（用于 probe-execute 错误诊断）。
    """
    if isinstance(case, dict):
        test_input = case["input"]
    else:
        test_input = case

    try:
        p = _run_limited(
            [python_exe, script_path],
            input=test_input.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )

        stdout_text = (
            p.stdout.decode("utf-8", errors="ignore")
            .strip()
            .replace("\r\n", "\n")
            .replace("\r", "\n")
        )

        stderr_text = p.stderr.decode("utf-8", errors="ignore").strip()

        # 关键修改点：只在 returncode != 0 时视为 error
        if p.returncode != 0:
            result = {
                "testcase": idx,
                "output": "__error__",
            }
            if return_stderr:
                result["stderr"] = stderr_text
            return result

        # stderr 中的 warning 直接忽略
        return {"testcase": idx, "output": stdout_text}

    except subprocess.TimeoutExpired:
        result = {
            "testcase": idx,
            "output": "__error__",
        }
        if return_stderr:
            result["stderr"] = "TimeoutExpired"
        return result

    except Exception as e:
        result = {
            "testcase": idx,
            "output": "__error__",
        }
        if return_stderr:
            result["stderr"] = str(e)
        return result


def run_single_testcase(python_exe, script_path, case, idx, timeout):
    test_input = case["input"]
    expected_output = case["output"].strip().replace("\r\n", "\n").replace("\r", "\n")

    try:
        p = _run_limited(
            [python_exe, script_path],
            input=test_input.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )

        stdout_text = (
            p.stdout.decode("utf-8", errors="ignore")
            .strip()
            .replace("\r\n", "\n")
            .replace("\r", "\n")
        )
        stderr_text = p.stderr.decode("utf-8", errors="ignore").strip()

        # 1. 程序级错误优先
        if p.returncode != 0:
            return {
                "testcase": idx,
                "result": False,
                "error": "runtime_error",
                "stdout": stdout_text,
                "stderr": stderr_text,
            }

        # 2. 再做正确性比较
        if flexible_compare(stdout_text, expected_output):
            return {
                "testcase": idx,
                "result": True,
                "error": None,
                "stdout": stdout_text,
            }
        else:
            return {
                "testcase": idx,
                "result": False,
                "error": "wrong_answer",
                "expected": expected_output,
                "stdout": stdout_text,
            }

    except subprocess.TimeoutExpired:
        return {
            "testcase": idx,
            "result": False,
            "error": "timeout",
            "stdout": "",
            "stderr": "",
        }

    except Exception as e:
        return {
            "testcase": idx,
            "result": False,
            "error": "runtime_error",
            "stdout": "",
            "stderr": str(e),
        }


from typing import Optional

import_string = """
import sys
import math
import collections
import itertools
import bisect
import heapq
import re
from typing import *
"""


def wrap_code_for_execution(code_str: str, fn_name: Optional[str]) -> str:
    if not fn_name:
        return import_string + "\n\n" + code_str

    wrapper = f"""{import_string}

{code_str}

if __name__ == '__main__':
    import json
    input_str = sys.stdin.read().strip()
    if not input_str:
        sys.exit(0)

    try:
        args = [json.loads(line) for line in input_str.split('\\n') if line.strip()]
    except Exception as e:
        print("JSON Parse Error:", e, file=sys.stderr)
        sys.exit(1)

    if "Solution" in globals() or "Solution" in locals():
        sol = Solution()
        if hasattr(sol, "{fn_name}"):
            method = getattr(sol, "{fn_name}")
        else:
            print("Method not found in Solution", file=sys.stderr)
            sys.exit(1)
    else:
        if "{fn_name}" in globals():
            method = globals()["{fn_name}"]
        elif "{fn_name}" in locals():
            method = locals()["{fn_name}"]
        else:
            print("Method not found", file=sys.stderr)
            sys.exit(1)

    try:
        res = method(*args)
        if isinstance(res, tuple):
            res = list(res)
        print(json.dumps(res))
    except Exception as e:
        print("Execution Error:", e, file=sys.stderr)
        sys.exit(1)
"""
    return wrapper


def execute_multiprocess(
    code_str: str,
    testcases: list,
    timeout: float = 5.0,
    max_workers: int = 16,
    return_stderr: bool = False,
):
    """
    并发执行代码，对每个 test case 返回执行输出。
    当 return_stderr=True 时，返回包含 output 和 stderr 的 dict 列表（用于 probe-execute）；
    否则只返回 output 字符串列表（向后兼容）。
    """

    unique_name = f"solution_{uuid.uuid4().hex[:8]}.py"
    script_path = os.path.join(os.getcwd(), unique_name)

    # 写入临时脚本
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(code_str)

    python_exe = sys.executable
    results = []

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    run_single_testcase_exec,
                    python_exe,
                    script_path,
                    case,
                    idx,
                    timeout,
                    return_stderr,
                ): idx
                for idx, case in enumerate(testcases)
            }

            for future in as_completed(futures):
                results.append(future.result())

    finally:
        # 清理临时脚本，增加重试机制，保证删除
        for _ in range(3):
            try:
                if os.path.exists(script_path):
                    os.remove(script_path)
                break
            except Exception as e:
                time.sleep(0.1)
        else:
            print(f"Warning: failed to delete temporary script {script_path}")

    # 保证顺序与 testcases 一致
    results = sorted(results, key=lambda x: x["testcase"])

    if return_stderr:
        # 返回完整的 dict 列表，包含 output 和可能的 stderr 字段
        return results

    # 只返回 output list（CodeT / 聚类直接可用）
    outputs = [r["output"] for r in results]

    return outputs


def probe_execute(code_list, testcases, task):
    """
    Probe-execute 检查：在所有候选代码上执行一组 probe 测试用例。
    如果所有代码在所有测试用例上都输出 "__error__"，则认为测试用例格式有误。

    参数:
        code_list: List[str] — 候选代码列表（纯代码，未 wrap）
        testcases: List[dict] — probe 测试用例（{"input": ..., "output": ...}）
        task: Dict — 题目信息（用于提取 fn_name）

    返回:
        (is_all_error: bool, unique_errors: set) —
        is_all_error=True 表示全部报错，unique_errors 包含去重的 stderr 信息（每条截断到 200 字符）
    """
    if not code_list or not testcases:
        return False, set()

    # 从 task 中提取 fn_name（与 cluster_outputs 中的逻辑一致）
    fn_name = None
    if task is not None:
        if "metadata" in task and task["metadata"]:
            try:
                meta = json.loads(task["metadata"])
                fn_name = meta.get("func_name")
            except:
                pass
        elif "input_output" in task:
            try:
                in_outs = json.loads(task["input_output"])
                fn_name = in_outs.get("fn_name")
            except:
                pass

    all_error = True
    unique_errors = set()

    for code in code_list:
        wrapped_code = wrap_code_for_execution(code, fn_name)
        results = execute_multiprocess(
            wrapped_code, testcases, max_workers=8, return_stderr=True
        )

        for r in results:
            if r["output"] != "__error__":
                # 至少有一个非错误输出，probe 通过
                return False, set()
            # 收集 stderr
            stderr = r.get("stderr", "")
            if stderr:
                # 截断到 200 字符
                truncated = stderr[:200]
                unique_errors.add(truncated)

    return all_error, unique_errors


def evaluate_multiprocess(
    code_str: str, testcases: list, timeout: float = 5.0, max_workers: int = 8
):
    """
    并发 APPS evaluate，测试完自动删除临时脚本
    """

    unique_name = f"solution_{uuid.uuid4().hex[:8]}.py"
    script_path = os.path.join(os.getcwd(), unique_name)

    # 写入代码
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(code_str)

    python_exe = sys.executable
    details = []

    # 并发执行
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                run_single_testcase, python_exe, script_path, case, idx, timeout
            ): idx
            for idx, case in enumerate(testcases)
        }

        for future in as_completed(futures):
            details.append(future.result())

    # 最终结果
    all_pass = all(d["result"] for d in details)

    # -------------------------------
    # 测试完成后删除脚本
    # -------------------------------
    # 删除临时脚本，增加重试机制
    for _ in range(3):
        try:
            if os.path.exists(script_path):
                os.remove(script_path)
            break
        except Exception as e:
            time.sleep(0.1)
    else:
        print(f"Warning: failed to delete temporary script {script_path}")

    return {
        "success": all_pass,
        "error_type": None if all_pass else "some_failed",
        "details": sorted(details, key=lambda x: x["testcase"]),
    }


def group_compare(out_a, out_b, compare_fn=None):
    """
    out_a, out_b: 两组输出（等长 list）
    使用 compare_fn 比较每一个对应位置的输出。
    compare_fn 默认为 livecodebench_compare。
    """
    if compare_fn is None:
        compare_fn = livecodebench_compare
    assert len(out_a) == len(out_b)

    for x, y in zip(out_a, out_b):
        if not compare_fn(x, y):
            return False
    return True


def _cluster_outputs(outputs, compare_fn=None):
    clusters = []
    for idx, out in enumerate(outputs, start=1):
        placed = False

        for cluster in clusters:
            # 只与代表输出做"组级比较"
            if group_compare(out, cluster["rep"], compare_fn):
                cluster["members"].append(idx)
                placed = True
                break

        if not placed:
            clusters.append({"rep": out, "members": [idx]})

    return [cluster["members"] for cluster in clusters]


def cluster_outputs(
    code_list, testcases, task=None, testcases_output_dir=None, compare_fn=None
):
    outputs = []
    fn_name = None
    if task is not None:
        if "metadata" in task and task["metadata"]:
            try:
                meta = json.loads(task["metadata"])
                fn_name = meta.get("func_name")
            except:
                pass
        elif "input_output" in task:
            try:
                in_outs = json.loads(task["input_output"])
                fn_name = in_outs.get("fn_name")
            except:
                pass

    # === 原有的执行逻辑保持不变 ===
    for code in code_list:
        wrapped_code = wrap_code_for_execution(code, fn_name)
        outputs.append(execute_multiprocess(wrapped_code, testcases, max_workers=8))
    # === 保存输出到文件而不打印 ===
    question_id = "unknown"
    if task is not None:
        question_id = str(task.get("question_id", task.get("id", "unknown")))

    import config as _cfg

    if testcases_output_dir is None:
        testcases_dir = os.path.join(_cfg.get_output_dir(), "testcases")
    else:
        testcases_dir = testcases_output_dir
    os.makedirs(testcases_dir, exist_ok=True)
    safe_id = "".join(c if c.isalnum() else "_" for c in question_id)
    testcases_save_path = os.path.join(testcases_dir, f"{safe_id}_testcases.json")

    testcase_records = []
    for j, tc in enumerate(testcases):
        record = {
            "testcase_index": j + 1,
            "input": tc.get("input", ""),
            "outputs": [code_output[j] for code_output in outputs],
        }
        testcase_records.append(record)

    try:
        with open(testcases_save_path, "w", encoding="utf-8") as f:
            json.dump(testcase_records, f, ensure_ascii=False, indent=2)
    except Exception as e:
        pass

    # P2: 过滤"所有代码都输出 __error__"的测试用例（很可能是违规输入）
    valid_tc_indices = []
    for j in range(len(testcases)):
        if not all(outputs[i][j] == "__error__" for i in range(len(code_list))):
            valid_tc_indices.append(j)

    if valid_tc_indices and len(valid_tc_indices) < len(testcases):
        filtered_count = len(testcases) - len(valid_tc_indices)
        print(
            f"  Filtered {filtered_count} all-error testcases (likely invalid inputs)"
        )
        # 重建 testcases 和 outputs，只保留有效的
        testcases = [testcases[j] for j in valid_tc_indices]
        outputs = [
            [outputs[i][j] for j in valid_tc_indices] for i in range(len(code_list))
        ]

    result = _cluster_outputs(outputs, compare_fn)

    # 过滤掉全为 error 的簇，避免无意义代码进入辩论
    valid_clusters = []
    for cluster in result:
        rep_idx = cluster[0] - 1  # 簇的第一个代码作为代表 (1-based index)
        rep_outputs = outputs[rep_idx]

        # 如果代表在所有用例上都不全是 "__error__"，才保留
        if not all(o == "__error__" for o in rep_outputs):
            valid_clusters.append(cluster)

    # 兜底：如果所有簇都全错，就只能原样返回，防止后续空列表报错
    if not valid_clusters:
        valid_clusters = result

    # ===== 新增：调用去重函数 =====
    dedup_result = deduplicate(outputs, testcases, valid_clusters)

    return valid_clusters, dedup_result, outputs


# ==================== 修改开始 ====================


def truncate_string(s, max_len=1000):
    s_str = str(s)
    if len(s_str) > max_len:
        half = max_len // 2
        return (
            s_str[:half]
            + f"\n... [System Notice: Element truncated to prevent context overflow. Total length was {len(s_str)} characters. This is a massive STRESS TEST. Do not attempt to manually simulate the entire input. Instead, you MUST evaluate the visible outputs strictly against the problem's logical rules and objective. Do not judge the correctness based on visual patterns, naturalness, or variance of the outputs.] ...\n"
            + s_str[-half:]
        )
    return s_str


def deduplicate(outputs, testcases, valid_clusters):
    """
    - 仅提取有效簇的第一个代表代码作为候选。
    - 按测试用例总长（输入 + 所有候选代码输出之和）从短到长排序。
    - 贪心选取最少的测试用例来区分所有代表代码（不跳过长测试用例）。
    - 将选出的测试用例分为短组和长组（阈值 x = TESTCASE_LENGTH_THRESHOLD）。
    - 在贪心过程中遇到第一个长测试用例时，快照当前大小 > 1 的等价类为 ambiguous_groups。
    - 短组完整输入输出用于 Stage 1 辩论；长组截断输入输出用于 Stage 2 辩论。
    - 截断阈值 y = x // (候选代码数 + 1)，对每个 input/output 单独判断是否需要截断。
    """
    import config

    length_threshold = getattr(config, "TESTCASE_LENGTH_THRESHOLD", 8000)

    n_cases = len(testcases)

    # 构造原始数据
    raw_input = [testcases[j]["input"].strip() for j in range(n_cases)]
    raw_output = {}
    for i in range(len(outputs)):
        raw_output[f"Code {i + 1}"] = [outputs[i][j] for j in range(n_cases)]

    error_ret = {
        "input_output_str": "",
        "long_input_output_str": "",
        "all_input_output_str": "",
        "raw_input": raw_input,
        "raw_output": raw_output,
        "dedup_input": [],
        "dedup_output": {},
        "ambiguous_groups": [],
        "is_all_errors": False,
        "is_no_short_diff": False,
    }

    # 1. 提取所有簇代表代码 (0-based indices)
    rep_indices = [cluster[0] - 1 for cluster in valid_clusters]

    if not rep_indices:
        error_ret["input_output_str"] = (
            "No participating codes (all outputs are errors)."
        )
        error_ret["is_all_errors"] = True
        return error_ret

    # 全量测试用例展示（用于 all_tests_* 模式）
    all_lines = []
    for tc_num, idx in enumerate(range(n_cases), 1):
        all_lines.append(f"--- Test Case {tc_num} ---")
        all_lines.append(f"Input:\n{raw_input[idx]}")
        for r_idx in rep_indices:
            code_name = f"Code {r_idx + 1}"
            all_lines.append(f"{code_name} output: {str(outputs[r_idx][idx])}")
        all_lines.append("")
    error_ret["all_input_output_str"] = "\n".join(all_lines)

    # 2. 按测试用例总长排序：len(input) + sum(len(output_i) for 所有候选代码)
    x = length_threshold
    n_candidates = len(rep_indices)
    y = x // (n_candidates + 1)  # 每个 input/output 的截断阈值

    total_lengths = []

    def output_cost(out):
        return 0 if str(out) == "__error__" else len(str(out))

    for j in range(n_cases):
        input_len = len(str(raw_input[j]))
        output_sum = sum(output_cost(outputs[r_idx][j]) for r_idx in rep_indices)
        total_lengths.append(input_len + output_sum)

    sorted_indices = sorted(range(n_cases), key=lambda k: total_lengths[k])
    multiplier = max(1, int(getattr(config, "DEDUP_TESTCASE_MULTIPLIER", 1)))

    # 3. 进行 n 轮贪心选取：每轮选出一组区分用例后从候选池剔除，再继续下一轮
    selected_indices = []
    short_selected = []
    long_selected = []
    ambiguous_groups = []
    remaining_pool = list(sorted_indices)

    def has_error_on_representatives(idx):
        """检查测试用例 idx 在候选代表代码上是否有 __error__ 输出。"""
        return any(str(outputs[r_idx][idx]) == "__error__" for r_idx in rep_indices)

    def error_count_on_representatives(idx):
        """Count representative codes that produce __error__ on testcase idx."""
        return sum(str(outputs[r_idx][idx]) == "__error__" for r_idx in rep_indices)

    def run_one_round(pool_indices, snapshot_ambiguous=False):
        """在当前测试池上执行一轮区分集贪心。"""
        equivalence_classes = [set(rep_indices)]
        round_selected = []
        round_short = []
        round_long = []
        skipped_error_indices = []
        local_ambiguous = []
        first_long_hit = False

        def try_select(idx):
            nonlocal equivalence_classes, first_long_hit, local_ambiguous
            is_long = total_lengths[idx] > x

            if is_long and not first_long_hit:
                first_long_hit = True
                if snapshot_ambiguous:
                    local_ambiguous.extend(
                        list(eq_class)
                        for eq_class in equivalence_classes
                        if len(eq_class) > 1
                    )

            class_broken = False
            new_classes = []
            for eq_class in equivalence_classes:
                output_groups = {}
                for r_idx in eq_class:
                    out_val = str(outputs[r_idx][idx])
                    output_groups.setdefault(out_val, set()).add(r_idx)
                if len(output_groups) > 1:
                    class_broken = True
                new_classes.extend(output_groups.values())

            if class_broken:
                equivalence_classes = new_classes
                round_selected.append(idx)
                if is_long:
                    round_long.append(idx)
                else:
                    round_short.append(idx)
                return True
            return False

        # 第 1 轮：优先无 error
        for idx in pool_indices:
            if all(len(c) == 1 for c in equivalence_classes):
                break
            if has_error_on_representatives(idx):
                skipped_error_indices.append(idx)
                continue
            try_select(idx)

        # 第 2 轮：error 兜底
        if not all(len(c) == 1 for c in equivalence_classes):
            sorted_error_indices = sorted(
                skipped_error_indices,
                key=lambda k: (error_count_on_representatives(k), total_lengths[k], k),
            )
            for idx in sorted_error_indices:
                if all(len(c) == 1 for c in equivalence_classes):
                    break
                try_select(idx)

        if snapshot_ambiguous and not first_long_hit:
            remaining = [list(c) for c in equivalence_classes if len(c) > 1]
            if remaining:
                local_ambiguous = remaining

        return round_selected, round_short, round_long, local_ambiguous

    for round_id in range(multiplier):
        if not remaining_pool:
            break
        snapshot_ambiguous = round_id == 0
        r_selected, r_short, r_long, r_ambiguous = run_one_round(
            remaining_pool, snapshot_ambiguous=snapshot_ambiguous
        )
        if not r_selected:
            break

        selected_indices.extend(r_selected)
        short_selected.extend(r_short)
        long_selected.extend(r_long)
        if snapshot_ambiguous:
            ambiguous_groups = r_ambiguous

        used = set(r_selected)
        remaining_pool = [idx for idx in remaining_pool if idx not in used]

    error_ret["ambiguous_groups"] = ambiguous_groups

    # 4. 处理没有选出任何短测试用例的情况
    if not selected_indices:
        error_ret["input_output_str"] = (
            "No differing test cases found after deduplication."
        )
        error_ret["is_no_short_diff"] = True
        return error_ret

    if len(short_selected) == 0:
        error_ret["is_no_short_diff"] = True

    # 5. 拼装 input_output_str（短组完整，用于 Stage 1）
    dedup_input = [raw_input[idx] for idx in selected_indices]
    dedup_output = {}

    if short_selected:
        lines = []
        for tc_num, idx in enumerate(short_selected, 1):
            lines.append(f"--- Test Case {tc_num} ---")
            lines.append(f"Input:\n{raw_input[idx]}")
            for r_idx in rep_indices:
                code_name = f"Code {r_idx + 1}"
                lines.append(f"{code_name} output: {str(outputs[r_idx][idx])}")
            lines.append("")  # 空行分隔不同测试用例

        input_output_str = "\n".join(lines)
    else:
        input_output_str = ""

    # 6. 拼装 long_input_output_str（长组截断，用于 Stage 2）
    if long_selected:
        long_lines = []
        for tc_num, idx in enumerate(long_selected, 1):
            inp = raw_input[idx]
            truncated_inp = truncate_string(inp, max_len=y) if len(inp) > y else inp
            long_lines.append(f"Test Case {tc_num} Input: {truncated_inp}")

            for r_idx in rep_indices:
                code_name = f"Code {r_idx + 1}"
                out = str(outputs[r_idx][idx])
                truncated_out = truncate_string(out, max_len=y) if len(out) > y else out
                long_lines.append(f"{code_name} output: {truncated_out}")
            long_lines.append("")  # 空行分隔不同测试用例

        long_input_output_str = "\n".join(long_lines)
    else:
        long_input_output_str = ""

    # 7. 填充 dedup_output（包含所有选出的测试用例）
    for r_idx in rep_indices:
        code_name = f"Code {r_idx + 1}"
        dedup_output[code_name] = [outputs[r_idx][idx] for idx in selected_indices]

    error_ret["input_output_str"] = input_output_str
    error_ret["long_input_output_str"] = long_input_output_str
    error_ret["dedup_input"] = dedup_input
    error_ret["dedup_output"] = dedup_output

    return error_ret


# ==================== 修改结束 ====================


from collections import defaultdict


def extract_ast_cases(text: str, fn_name: str) -> list:
    """从 LLM 生成的 assert 语句中，使用 AST 精确提取参数并序列化为多行 JSON。"""
    results = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("assert"):
            continue
        try:
            tree = ast.parse(line)
            # 找到 assert 节点
            assert_node = tree.body[0]
            if not isinstance(assert_node, ast.Assert):
                continue

            # 我们期望的格式是 assert fn_name(arg1, arg2) == expected
            # assert_node.test 应该是一个 Compare 节点
            if not isinstance(assert_node.test, ast.Compare):
                continue

            call_node = assert_node.test.left
            if not isinstance(call_node, ast.Call):
                continue

            # 确保调用的函数名是对的
            if getattr(call_node.func, "id", "") != fn_name:
                continue

            # 提取所有参数
            args_list = []
            for arg_node in call_node.args:
                val = ast.literal_eval(arg_node)
                args_list.append(json.dumps(val))

            # 提取期望的输出
            expected_node = assert_node.test.comparators[0]
            expected_val = ast.literal_eval(expected_node)

            # 组装为多行 JSON
            input_str = "\n".join(args_list)

            results.append({"input": input_str, "output": str(expected_val)})
        except Exception as e:
            # 某一行解析失败就跳过
            pass

    return results


def _restore_typed_value(v):
    """
    EvalPlus 专用：将显式类型标签对象还原为 Python 值。
    支持递归处理嵌套结构。
    格式：{"type": T, "value": V}
    T 可为: "int","float","str","bool","none",
            "list","tuple","set","dict"
    """
    if not isinstance(v, dict) or "type" not in v:
        # 不是类型标签对象，直接返回（容错）
        return v

    t = v.get("type", "").lower()
    val = v.get("value")

    if t == "int":
        return int(val)
    if t == "float":
        return float(val)
    if t == "str":
        return str(val)
    if t == "bool":
        return bool(val)
    if t == "none":
        return None
    if t == "list":
        return [_restore_typed_value(e) for e in (val or [])]
    if t == "tuple":
        return tuple(_restore_typed_value(e) for e in (val or []))
    if t == "set":
        return set(_restore_typed_value(e) for e in (val or []))
    if t == "dict":
        result = {}
        for pair in val or []:
            k = _restore_typed_value(pair.get("key"))
            vv = _restore_typed_value(pair.get("val"))
            result[k] = vv
        return result

    # 未知类型，原样返回
    return val


def _extract_json_testcases_evalplus(text: str) -> list:
    """
    从模型输出中提取 JSON testcase 列表。
    每条 testcase 格式：{"args":[...], "expected":{...}}
    所有 args/expected 均使用显式类型标签 {"type":T,"value":V}。
    返回：[{"args": [Python值...], "expected": Python值}, ...]
    """
    results = []

    # 尝试从 ```json ... ``` 或 ``` ... ``` 代码块中提取
    code_block = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if code_block:
        candidate = code_block.group(1).strip()
    else:
        # 尝试直接找 JSON 数组
        bracket_start = text.find("[")
        bracket_end = text.rfind("]")
        if bracket_start != -1 and bracket_end > bracket_start:
            candidate = text[bracket_start : bracket_end + 1]
        else:
            return results

    try:
        raw_list = json.loads(candidate)
    except Exception:
        return results

    if not isinstance(raw_list, list):
        return results

    for item in raw_list:
        if not isinstance(item, dict):
            continue
        raw_args = item.get("args", [])
        raw_expected = item.get("expected")
        if not isinstance(raw_args, list):
            continue
        try:
            args = [_restore_typed_value(a) for a in raw_args]
            expected = _restore_typed_value(raw_expected)
            results.append({"args": args, "expected": expected})
        except Exception:
            continue

    return results


def _safe_eval_expected_evalplus(node: ast.AST):
    try:
        return ast.literal_eval(node)
    except Exception:
        pass

    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"set", "sorted", "list", "tuple", "dict", "len"}
        and len(node.keywords) == 0
    ):
        compiled = compile(ast.Expression(node), "<evalplus_expected>", "eval")
        safe_env = {
            "__builtins__": {},
            "set": set,
            "sorted": sorted,
            "list": list,
            "tuple": tuple,
            "dict": dict,
            "len": len,
        }
        return eval(compiled, safe_env, {})

    raise ValueError("unsupported expected expression")


def _unwrap_target_call_evalplus(node: ast.AST, fn_name: str):
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == fn_name:
        return node, None

    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"set", "sorted", "list", "tuple"}
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Call)
        and getattr(node.args[0].func, "id", "") == fn_name
    ):
        return node.args[0], node.func.id

    return None, None


def extract_ast_cases_evalplus(text: str, fn_name: str) -> list:
    """
    EvalPlus 专用 assert 提取器，支持：
      1) assert fn(...) == expected
      2) assert set(fn(...)) == set(...)
      3) assert sorted(fn(...)) == sorted(...)
      4) assert math.isclose(fn(...), expected, rel_tol=...)
    返回格式与 extract_ast_cases 一致：[{"input": str, "output": str}]
    """
    results = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("assert"):
            continue

        try:
            tree = ast.parse(line)
            if not tree.body or not isinstance(tree.body[0], ast.Assert):
                continue

            assert_node = tree.body[0]
            test = assert_node.test

            target_call = None
            wrapper_name = None
            expected_node = None
            is_isclose = False

            if isinstance(test, ast.Compare) and test.comparators and test.ops:
                if not isinstance(test.ops[0], ast.Eq):
                    continue
                target_call, wrapper_name = _unwrap_target_call_evalplus(
                    test.left, fn_name
                )
                if target_call is None:
                    continue
                expected_node = test.comparators[0]

            elif (
                isinstance(test, ast.Call)
                and isinstance(test.func, ast.Attribute)
                and isinstance(test.func.value, ast.Name)
                and test.func.value.id == "math"
                and test.func.attr == "isclose"
                and len(test.args) >= 2
            ):
                target_call, wrapper_name = _unwrap_target_call_evalplus(
                    test.args[0], fn_name
                )
                if target_call is None:
                    continue
                expected_node = test.args[1]
                is_isclose = True

            else:
                continue

            args_list = []
            ok = True
            for arg_node in target_call.args:
                try:
                    val = ast.literal_eval(arg_node)
                    if isinstance(val, str) and "\\n" in val:
                        val = val.replace("\\n", "\n")
                    if isinstance(val, str):
                        normalized = (
                            val.replace("\\r\\n", "\n")
                            .replace("\\n", "\n")
                            .replace("\\r", "\n")
                        )
                        if "\n" in normalized:
                            parts = [p for p in normalized.split("\n") if p.strip()]
                            for p in parts:
                                parsed = None
                                try:
                                    parsed = json.loads(p)
                                except Exception:
                                    try:
                                        parsed = ast.literal_eval(p)
                                    except Exception:
                                        parsed = p
                                args_list.append(json.dumps(parsed))
                            continue
                    args_list.append(json.dumps(val))
                except Exception:
                    ok = False
                    break
            if not ok:
                continue

            expected_val = _safe_eval_expected_evalplus(expected_node)

            input_str = "\n".join(args_list)
            if is_isclose:
                out_payload = {"__isclose__": True, "expected": expected_val}
                output_str = repr(out_payload)
            elif wrapper_name is not None:
                out_payload = {"__wrapper__": wrapper_name, "expected": expected_val}
                output_str = repr(out_payload)
            else:
                output_str = repr(expected_val)

            results.append({"input": input_str, "output": output_str})
        except Exception:
            pass

    return results


async def generate_testcases_llm_direct_evalplus(
    task: Dict,
    fn_name: str,
    model: str = "gpt-5.2",
    client=None,
    temperature: float = 1.0,
    max_tests: int = 10,
    max_tokens: int = 4096,
) -> List[dict]:
    """
    EvalPlus 专用：让模型输出显式类型标签 JSON testcase 列表。
    返回格式：[{"input": str (newline-joined JSON args), "output": repr(expected)}]
    （保持与 cluster_codecontest.py 其余流程一致的内部接口）
    """
    import config as _config

    if client is None:
        client = _config.client_yunwu_gen

    raw_description = strip_examples_from_description(
        task.get("prompt", task.get("question_content", ""))
    )
    max_input_length = getattr(_config, "TESTCASE_INPUT_MAX_LENGTH", 150)

    prompt = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n"
        f"Generate {max_tests} test cases for this function in JSON array format.\n\n"
        f"Function:\n# {raw_description}\ndef {fn_name}(...): pass\n\n"
        'Each test case must be: {"args": [...], "expected": ...}\n\n'
        'Every value MUST use explicit type tag: {"type": T, "value": V}\n'
        'Allowed types for T: "int", "float", "str", "bool", "none", '
        '"list", "tuple", "set", "dict"\n'
        '- "list" / "tuple" / "set": value is an array of typed elements (recursive)\n'
        '- "dict": value is an array of {"key": {...}, "val": {...}}\n'
        '- "none": value is null\n\n'
        "Example:\n"
        "[\n"
        "  {\n"
        '    "args": [\n'
        '      {"type": "list", "value": [{"type": "int", "value": 1}, {"type": "int", "value": 2}]},\n'
        '      {"type": "tuple", "value": [{"type": "str", "value": "a"}, {"type": "int", "value": 3}]}\n'
        "    ],\n"
        '    "expected": {"type": "bool", "value": true}\n'
        "  },\n"
        "  {\n"
        '    "args": [\n'
        '      {"type": "dict", "value": [{"key": {"type": "str", "value": "x"}, "val": {"type": "int", "value": 1}}]},\n'
        '      {"type": "none", "value": null}\n'
        "    ],\n"
        '    "expected": {"type": "float", "value": 3.14}\n'
        "  }\n"
        "]\n\n"
        "Rules:\n"
        "- Diverse inputs covering corner cases.\n"
        f"- Keep each test case short (ideally <= {max_input_length} characters).\n"
        "- All inputs must satisfy the problem constraints.\n"
        "- By default, use only ASCII characters in string values (English letters, digits, common punctuation/symbols).\n"
        "- Do NOT generate non-ASCII letters such as accented characters (e.g., é, ü, ñ) unless the problem explicitly requires Unicode or multilingual text.\n"
        "- Output ONLY the JSON array, no explanation.\n\n"
        "### Response:\n"
    )

    # prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.
    #
    # ### Instruction:
    # Generate {max_tests} test cases for this function in JSON array format.
    #
    # Function:
    # # {raw_description}
    # def {fn_name}(...): pass
    #
    # Each test case must be: {{"args": [...], "expected": ...}}
    #
    # Every value MUST use explicit type tag: {{"type": T, "value": V}}
    # Allowed types for T: "int", "float", "str", "bool", "none", "list", "tuple", "set", "dict"
    # - "list" / "tuple" / "set": value is an array of typed elements (recursive)
    # - "dict": value is an array of {{"key": {{}}, "val": {{}}}}
    # - "none": value is null
    #
    # Example:
    # [
    #   {{
    #     "args": [
    #       {{"type": "list", "value": [{{"type": "int", "value": 1}}, {{"type": "int", "value": 2}}]}},
    #       {{"type": "tuple", "value": [{{"type": "str", "value": "a"}}, {{"type": "int", "value": 3}}]}}
    #     ],
    #     "expected": {{"type": "bool", "value": true}}
    #   }},
    #   {{
    #     "args": [
    #       {{"type": "dict", "value": [{{"key": {{"type": "str", "value": "x"}}, "val": {{"type": "int", "value": 1}}}}]}},
    #       {{"type": "none", "value": null}}
    #     ],
    #     "expected": {{"type": "float", "value": 3.14}}
    #   }}
    # ]
    #
    # Rules:
    # - Diverse inputs covering corner cases.
    # - Keep each test case short (ideally <= {max_input_length} characters).
    # - All inputs must satisfy the problem constraints.
    # - Output ONLY the JSON array, no explanation.
    #
    # ### Response:
    # """

    for attempt in range(3):
        try:
            generated_text = await llm_call_raw(
                client=client,
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=120,
                rate_limit_wait=60.0,
                label="llm_direct_evalplus",
            )
            if not generated_text:
                continue

            json_testcases = _extract_json_testcases_evalplus(generated_text)
            if not json_testcases:
                continue

            # 转换为内部 {"input": str, "output": str} 格式
            results = []
            for tc in json_testcases[:max_tests]:
                args = tc.get("args", [])
                expected = tc.get("expected")
                input_str = "\n".join(json.dumps(a, ensure_ascii=False) for a in args)
                output_str = repr(expected)
                results.append({"input": input_str, "output": output_str})
            if results:
                return results

        except Exception as e:
            if attempt == 2:
                print(
                    f"EvalPlus direct testcase generation failed after 3 attempts: {e}"
                )
                return []
            await asyncio.sleep(2)

    return []


async def generate_testcases_llm_direct(
    task: Dict,
    fn_name: str = None,
    model: str = "gpt-5.2",
    client=None,
    temperature: float = 1.0,
    max_tests: int = 10,
    max_tokens: int = 4096,
) -> List[dict]:
    """
    LLM 直接生成 assert 风格的边界测试用例（参考 sRank prompt 设计）。
    根据 fn_name 是否存在自动选择 call-based 或 io-based prompt。
    返回 List[{"input": str, "output": str}]
    """
    import config as _config

    if client is None:
        client = _config.client_yunwu_gen

    raw_description = strip_examples_from_description(
        task.get("question_content", task.get("prompt", ""))
    )
    max_input_length = getattr(_config, "TESTCASE_INPUT_MAX_LENGTH", 150)

    if fn_name:
        # Call-based prompt（sRank 约束 + fn_name 签名）
        prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
I have this function stub, please generate {max_tests} test cases for this function. The function stub is as follow:
```python
# {raw_description}
def {fn_name}(...):
    pass
```
- Each test case is in the form of assertion statement, for example: assert {fn_name}(...) == ...
- Each assert should test ONE simple case with short input, not multiple test cases combined
- Each test case is in a single line
- The length of each test case should not be too long, ideally less than or equal to {max_input_length} letters
- The test input should not be too long
- The inputs of test cases should be diverse and cover corner cases of the function
- Test cases should not be repeated
- All test inputs must strictly satisfy the input constraints described in the problem
- By default, use only ASCII characters in string values (English letters, digits, common punctuation/symbols)
- Do NOT generate non-ASCII letters such as accented characters (e.g., é, ü, ñ) unless the problem explicitly requires Unicode or multilingual text

### Response:Here are {max_tests} test cases for function `{fn_name}`:
assert {fn_name}("""
    else:
        # Non-call-based prompt（直接复用 sRank prompt）
        prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
I have this function stub, please generate {max_tests} test cases for this function. The function stub is as follow:
```python
# {raw_description}
def solution(stdin: str) -> str:
    pass
```
- Each test case is in the form of assertion statement, for example: assert solution(...) == ...
- Each assert should test ONE simple case with short input, not multiple test cases combined
- Each test case is in a single line
- The length of each test case should not be too long, ideally less than or equal to {max_input_length} letters
- The test input should not be too long
- The inputs of test cases should be diverse and cover corner cases of the function
- Test cases should not be repeated
- All test inputs must strictly satisfy the input constraints described in the problem
- By default, use only ASCII characters in string values (English letters, digits, common punctuation/symbols)
- Do NOT generate non-ASCII letters such as accented characters (e.g., é, ü, ñ) unless the problem explicitly requires Unicode or multilingual text

### Response:Here are {max_tests} test cases for function `solution`:
assert solution("""

    # 调用 LLM
    for attempt in range(3):
        try:
            generated_text = await llm_call_raw(
                client=client,
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=120,
                rate_limit_wait=60.0,
                label="llm_direct",
            )
            if not generated_text:
                continue

            # 补全前缀（LLM 可能续写或返回完整 assert）
            if "assert" in generated_text:
                full_text = generated_text
            elif fn_name:
                full_text = f"assert {fn_name}(" + generated_text
            else:
                full_text = "assert solution(" + generated_text

            # 提取（复用现有逻辑）
            full_text = _extract_assert_lines(full_text)
            if fn_name:
                full_text = full_text.replace("```python", "").replace("```", "")
                testcases = extract_ast_cases(full_text, fn_name)
            else:
                testcases = extract_standard_cases(full_text)

            return testcases[:max_tests]

        except Exception as e:
            if attempt == 2:
                print(f"LLM direct testcase generation failed after 3 attempts: {e}")
                return []
            await asyncio.sleep(2)

    return []


async def generate_testcases_generator(
    task: Dict,
    fn_name: str,
    question_id: str,
    model: str = "gpt-5.2",
    client=None,
    temperature: float = 1.0,
    total_tests: int = 40,
    max_tokens: int = 4096,
    code_list: list = None,
    seen_inputs: set = None,
) -> Tuple[List[dict], str]:
    import config as _config

    if client is None:
        client = _config.client_yunwu_gen
    raw_description = strip_examples_from_description(
        task.get("question_content", task.get("prompt", ""))
    )

    sys_prompt = f"""You are a professional software testing engineer.
The function signature is `{fn_name}`.

Please write a Python input generator to generate test inputs for this function.
The generator MUST be a single Python function named `sample_one()` that returns a LIST of input parameters for the function `{fn_name}`.
Each parameter must adhere to the type and format required by the problem.
DO NOT generate outputs/expected results, just generate the parameters list.

IMPORTANT: The generated inputs should be SHORT and SIMPLE:
- Use SMALL parameter values (e.g., array length <= 10, numbers <= 100)
- Each generated input should be at most {getattr(_config, "TESTCASE_INPUT_MAX_LENGTH", 150)} characters when serialized
- Focus on diverse boundary values and corner cases, NOT large stress tests
- All generated inputs MUST strictly satisfy the input constraints in the problem description. Do NOT generate values outside the valid range (e.g., if 1 <= k <= 26, never use k=0).

Before sampling, FIRST infer the valid value ranges/types/structures from the problem description.
Then sample by a mixed strategy to avoid degeneration:
- ~60% random valid in-range values
- ~20% boundary-near values
- ~10% structured patterns (e.g., repeated/sorted/special structure)
- ~10% adversarial corner cases
Do NOT rely mainly on a tiny fixed choices list for core parameters.

You can use the built-in `random`, `string`, `math` libraries.

Example of your reply:
```python
import random
import string
import math

def sample_one():
    n = random.randint(0, 10)
    arr = [random.randint(-100, 100) for _ in range(n)]
    k = random.randint(0, max(n, 1))
    # Return a list of all parameters needed for the function
    return [arr, k]
```

Please reply with ONLY the code of the input generator wrapped in ```python ... ``` without any other text.
"""

    user_prompt = f"Problem Description:\n{raw_description}\n"

    import json as _json

    max_retries = getattr(_config, "GENERATOR_PROBE_RETRY_MAX", 5)
    probe_num = getattr(_config, "GENERATOR_PROBE_NUM", 10)
    max_input_len = getattr(_config, "TESTCASE_INPUT_MAX_LENGTH", 150)

    results = []
    seen_gen = (
        set(seen_inputs) if seen_inputs else set()
    )  # 预填充 Step1 已有输入，跨阶段去重
    final_script = ""
    env = {}

    for attempt in range(max_retries):
        if len(results) >= total_tests:
            break  # 已凑够，无需继续

        generated_text = await llm_call_raw(
            client=client,
            model=model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            rate_limit_wait=60.0,
            label="generator",
        )

        if not generated_text:
            user_prompt += (
                "\nError: You generated an empty response. Please provide the code.\n"
            )
            continue

        code_match = re.search(r"```(?:python)?\n(.*?)```", generated_text, re.DOTALL)
        if code_match:
            script_code = code_match.group(1).strip()
        else:
            script_code = generated_text.strip()

        # Step A: Test the execution (内部 probe: exec + sample_one 调用)
        env = {}
        test_success = False
        error_msg = ""
        try:
            exec(script_code, env)
            if "sample_one" not in env:
                error_msg = "Function `sample_one` not found in the generated code."
            else:
                sample_one = env["sample_one"]
                # Test a quick sample
                try:
                    func_timeout(10.0, sample_one)
                    test_success = True
                except FunctionTimedOut:
                    error_msg = "Function `sample_one` timed out after 10 seconds. The generator may be too slow or have infinite loops."
                except ImportError as ie:
                    error_msg = f"Missing required library: {ie}. Make sure all dependencies are installed."
        except Exception as e:
            import traceback

            error_msg = traceback.format_exc()

        if not test_success:
            print(
                f"Generator failed on attempt {attempt + 1}/{max_retries} for {question_id} using {model}\n{error_msg}"
            )
            user_prompt += f"\nYour previous code failed with the following error:\n{error_msg}\nPlease fix the code and try again.\n"
            continue

        # exec 成功立即记录脚本（Bug1 修复：不等凑够才赋值）
        final_script = script_code

        # Step B: 全量生成测试用例 + 长度过滤 + 去重（results 和 seen_gen 跨轮次累积）
        sample_one = env["sample_one"]

        prev_count = len(results)
        max_generate_attempts = total_tests * 10
        generate_count = 0
        while len(results) < total_tests and generate_count < max_generate_attempts:
            generate_count += 1
            try:
                params = func_timeout(2.0, sample_one)
                if isinstance(params, list):
                    input_str = "\n".join(_json.dumps(p) for p in params)
                    if len(input_str) <= max_input_len and input_str not in seen_gen:
                        seen_gen.add(input_str)
                        results.append({"input": input_str, "output": "__DUMMY__"})
            except BaseException:
                pass

        new_count = len(results) - prev_count

        if len(results) == 0:
            print(
                f"  [Generator] Attempt {attempt + 1}/{max_retries}: generated {generate_count}, +0 new (total 0) — no valid cases, retrying..."
            )
            user_prompt += "\nYour previous code failed: Generator produced 0 valid test cases within length limit.\nPlease fix the code and try again.\n"
            continue

        # Step B2: 不够目标就重试（保留已有结果），反馈给 LLM 让它生成参数更小的新脚本
        if len(results) < total_tests:
            discard_rate = round((1 - new_count / max(generate_count, 1)) * 100, 1)
            print(
                f"  [Generator] Attempt {attempt + 1}/{max_retries}: generated {generate_count}, +{new_count} new (total {len(results)}/{total_tests}, {discard_rate}% discarded) — not enough, retrying with new script..."
            )
            length_msg = (
                f"Your generator produced inputs that are too long or too repetitive. "
                f"Only {new_count} new valid inputs were generated from {generate_count} attempts (total accumulated: {len(results)}/{total_tests}). "
                f"Please use SMALLER parameter values (e.g., N <= 10, array length <= 10) to generate shorter, more diverse inputs."
            )
            user_prompt += f"\n{length_msg}\n"
            continue

        # 凑够了
        discard_rate = round((1 - new_count / max(generate_count, 1)) * 100, 1)
        print(
            f"  [Generator] Attempt {attempt + 1}/{max_retries}: generated {generate_count}, +{new_count} new (total {len(results)}/{total_tests}, {discard_rate}% discarded) — accepted"
        )

        # Step C: Probe-execute 检查
        if code_list and getattr(_config, "GENERATOR_PROBE_ENABLED", True):
            probe_set = results[:probe_num]
            is_all_error, unique_errors = probe_execute(code_list, probe_set, task)
            if is_all_error:
                error_summary = "\n".join(f"  - {e}" for e in list(unique_errors)[:10])
                probe_msg = (
                    f"Your generated test inputs caused ALL {len(code_list)} candidate solutions to crash with errors.\n"
                    f"This typically means the test inputs don't match the expected input format.\n"
                    f"Unique error messages from executing the solutions:\n{error_summary}\n"
                    f"Please regenerate the input generator to produce valid test inputs that match the problem's input format."
                )
                print(
                    f"Probe-execute failed on attempt {attempt + 1}/{max_retries} for {question_id} using {model}\n{probe_msg}"
                )
                user_prompt += f"\n{probe_msg}\n"
                results = []  # probe 失败说明输入格式有误，清空重来
                seen_gen = set(seen_inputs) if seen_inputs else set()
                continue

        # 所有检查通过，凑够了，退出循环
        break

    # Bug1 修复：无论数量是否达标，只要有结果就返回（不再丢弃已积累的结果）
    if not final_script:
        return results, ""

    # Save the script to disk
    import os

    _base = getattr(_config, "RUN_OUTPUT_DIR", None) or _config.get_output_dir()
    generators_dir = os.path.join(_base, "generators")
    os.makedirs(generators_dir, exist_ok=True)
    # clean testcase id for filename
    safe_id = "".join(c if c.isalnum() else "_" for c in question_id)
    script_path = os.path.join(generators_dir, f"{safe_id}_generator.py")
    try:
        with open(script_path, "w", encoding="utf-8") as f:
            f.write("import random\nimport string\nimport math\n\n" + final_script)
    except Exception as e:
        print(f"Failed to save generator script: {e}")

    return results, final_script


async def generate_testcases_io_generator(
    task: Dict,
    question_id: str,
    model: str = "gpt-5.2",
    client=None,
    temperature: float = 1.0,
    total_tests: int = 40,
    max_tokens: int = 4096,
    code_list: list = None,
    seen_inputs: set = None,
) -> Tuple[List[dict], str]:
    import config as _config

    if client is None:
        client = _config.client_yunwu_gen
    raw_description = strip_examples_from_description(
        task.get("question_content", task.get("prompt", ""))
    )

    sys_prompt = f"""You are an expert algorithm competition setter.

Please write a Python input generator to generate test inputs for this problem.
The generator MUST be a single Python function named `generate_io_inputs(num_tests: int)` that returns a LIST of STRINGS. Each string in the list represents a complete valid standard input (stdin) for one test case.

Requirements:
1. The returned list must contain exactly `num_tests` elements.
2. Each string must strictly follow the input format and constraints described in the problem.
3. Use '\\n' properly to separate lines within a single test case.
4. You can use standard Python libraries. If complex structures like Graphs, Trees, or Vectors are needed, you are ENCOURAGED to use the `cyaron` library.

IMPORTANT: Each generated input should be SHORT (at most {getattr(_config, "TESTCASE_INPUT_MAX_LENGTH", 150)} characters total).
Use small parameter values (e.g., N <= 10, string length <= 20).
Focus on diverse boundary values and corner cases, NOT large inputs.
All generated inputs MUST strictly satisfy the input constraints in the problem description. Do NOT generate values outside the valid range.

Before sampling, FIRST infer all input constraints (ranges, counts, formats) from the description.
Then generate by a mixed strategy to avoid degeneration:
- ~70% random valid in-range cases
- ~10% boundary-near cases
- ~10% structured-pattern cases
- ~10% adversarial corner cases
Do NOT mainly use a tiny hardcoded candidate list for key parameters.

Example using cyaron:
```python
import random
import string
import math
import io
from cyaron import *

def generate_io_inputs(num_tests: int):
    inputs = []
    for _ in range(num_tests):
        # generate a random testcase with SMALL parameters
        buf = io.StringIO()
        test_io = IO(input_file=buf, disable_output=True)
        N = randint(1, 10)
        test_io.input_writeln(N)
        test_io.input_writeln(Vector.random(N, [(1, 100)]))

        # get the string content from IO buffer
        inputs.append(buf.getvalue())
    return inputs
```

Please reply with ONLY the code of the input generator wrapped in ```python ... ``` without any other text.
"""

    user_prompt = f"Problem Description:\n{raw_description}\n"

    max_retries = getattr(_config, "GENERATOR_PROBE_RETRY_MAX", 5)
    probe_num = getattr(_config, "GENERATOR_PROBE_NUM", 10)
    max_input_len = getattr(_config, "TESTCASE_INPUT_MAX_LENGTH", 150)

    results = []
    seen_gen = (
        set(seen_inputs) if seen_inputs else set()
    )  # 预填充 Step1 已有输入，跨阶段去重
    final_script = ""
    env = {}

    for attempt in range(max_retries):
        if len(results) >= total_tests:
            break  # 已凑够，无需继续

        generated_text = await llm_call_raw(
            client=client,
            model=model,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            rate_limit_wait=60.0,
            label="io_generator",
        )

        if not generated_text:
            user_prompt += (
                "\nError: You generated an empty response. Please provide the code.\n"
            )
            continue

        code_match = re.search(r"```(?:python)?\n(.*?)```", generated_text, re.DOTALL)
        if code_match:
            script_code = code_match.group(1).strip()
        else:
            script_code = generated_text.strip()

        # Step A: Test the execution (内部 probe: exec + generate_io_inputs 调用)
        env = {}
        test_success = False
        error_msg = ""
        try:
            # We must be careful that cyaron is actually available in the environment
            exec(script_code, env)
            if "generate_io_inputs" not in env:
                error_msg = (
                    "Function `generate_io_inputs` not found in the generated code."
                )
            else:
                generate_io_inputs = env["generate_io_inputs"]
                # Test generating 2 samples to see if it crashes
                try:
                    test_outputs = func_timeout(
                        10.0, generate_io_inputs, kwargs={"num_tests": 2}
                    )
                    if not isinstance(test_outputs, list) or len(test_outputs) != 2:
                        error_msg = "generate_io_inputs did not return a list of exactly length num_tests."
                    else:
                        test_success = True
                except FunctionTimedOut:
                    error_msg = "Function `generate_io_inputs` timed out after 10 seconds. The generator may be too slow or have infinite loops."
                except ImportError as ie:
                    error_msg = f"Missing required library: {ie}. Make sure all dependencies are installed."
        except Exception as e:
            import traceback

            error_msg = traceback.format_exc()

        if not test_success:
            print(
                f"IO Generator failed on attempt {attempt + 1}/{max_retries} for {question_id} using {model}\n{error_msg}"
            )
            user_prompt += f"\nYour previous code failed with the following error:\n{error_msg}\nPlease fix the code and try again.\n"
            continue

        # exec 成功立即记录脚本（Bug1 修复：不等凑够才赋值）
        final_script = script_code

        # Step B: 全量生成测试用例 + 长度过滤 + 去重（results 和 seen_gen 跨轮次累积）
        generate_io_inputs = env["generate_io_inputs"]

        prev_count = len(results)
        total_generated = 0

        # 尝试多轮生成，过滤超长+去重，直到凑够 total_tests 条或耗尽重试
        max_generate_rounds = 5
        for gen_round in range(max_generate_rounds):
            remaining = total_tests - len(results)
            if remaining <= 0:
                break
            # 多请求一些来补偿去重和长度过滤损耗
            request_count = max(remaining * 2, total_tests)
            try:
                generated_strings = func_timeout(
                    20.0, generate_io_inputs, kwargs={"num_tests": request_count}
                )
                if isinstance(generated_strings, list):
                    total_generated += len(generated_strings)
                    for input_str in generated_strings:
                        if len(results) >= total_tests:
                            break
                        s = str(input_str)
                        if len(s) <= max_input_len and s not in seen_gen:
                            seen_gen.add(s)
                            results.append({"input": s, "output": "__DUMMY__"})
            except BaseException as e:
                print(f"IO generation round {gen_round + 1} failed: {e}")
                break

        new_count = len(results) - prev_count

        if len(results) == 0:
            print(
                f"  [IO Generator] Attempt {attempt + 1}/{max_retries}: generated {total_generated}, +0 new (total 0) — no valid cases, retrying..."
            )
            user_prompt += "\nYour previous code failed: Generator produced 0 valid test cases within length limit.\nPlease fix the code and try again.\n"
            continue

        # Step B2: 不够目标就重试（保留已有结果），反馈给 LLM 让它生成参数更小的新脚本
        if len(results) < total_tests:
            discard_rate = round((1 - new_count / max(total_generated, 1)) * 100, 1)
            print(
                f"  [IO Generator] Attempt {attempt + 1}/{max_retries}: generated {total_generated}, +{new_count} new (total {len(results)}/{total_tests}, {discard_rate}% discarded) — not enough, retrying with new script..."
            )
            length_msg = (
                f"Your generator produced inputs that are too long or too repetitive. "
                f"Only {new_count} new valid inputs were generated from {total_generated} attempts (total accumulated: {len(results)}/{total_tests}). "
                f"Please use SMALLER parameter values (e.g., N <= 10, string length <= 20) to generate shorter, more diverse inputs."
            )
            user_prompt += f"\n{length_msg}\n"
            continue

        # 凑够了
        discard_rate = round((1 - new_count / max(total_generated, 1)) * 100, 1)
        print(
            f"  [IO Generator] Attempt {attempt + 1}/{max_retries}: generated {total_generated}, +{new_count} new (total {len(results)}/{total_tests}, {discard_rate}% discarded) — accepted"
        )

        # Step C: Probe-execute 检查
        if code_list and getattr(_config, "GENERATOR_PROBE_ENABLED", True):
            probe_set = results[:probe_num]
            is_all_error, unique_errors = probe_execute(code_list, probe_set, task)
            if is_all_error:
                error_summary = "\n".join(f"  - {e}" for e in list(unique_errors)[:10])
                probe_msg = (
                    f"Your generated test inputs caused ALL {len(code_list)} candidate solutions to crash with errors.\n"
                    f"This typically means the test inputs don't match the expected input format.\n"
                    f"Unique error messages from executing the solutions:\n{error_summary}\n"
                    f"Please regenerate the input generator to produce valid test inputs that match the problem's input format."
                )
                print(
                    f"Probe-execute failed on attempt {attempt + 1}/{max_retries} for {question_id} using {model}\n{probe_msg}"
                )
                user_prompt += f"\n{probe_msg}\n"
                results = []  # probe 失败说明输入格式有误，清空重来
                seen_gen = set(seen_inputs) if seen_inputs else set()
                continue

        # 所有检查通过，凑够了，退出循环
        break

    # Bug1 修复：无论数量是否达标，只要有结果就返回（不再丢弃已积累的结果）
    if not final_script:
        return results, ""

    # Save the script to disk
    import os

    _base = getattr(_config, "RUN_OUTPUT_DIR", None) or _config.get_output_dir()
    generators_dir = os.path.join(_base, "generators")
    os.makedirs(generators_dir, exist_ok=True)
    # clean testcase id for filename
    safe_id = "".join(c if c.isalnum() else "_" for c in question_id)
    script_path = os.path.join(generators_dir, f"{safe_id}_io_generator.py")
    try:
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(
                "import random\nimport string\nimport math\nimport io\ntry:\n    from cyaron import *\nexcept ImportError:\n    pass\n\n"
                + final_script
            )
    except Exception as e:
        print(f"Failed to save IO generator script: {e}")

    return results, final_script
