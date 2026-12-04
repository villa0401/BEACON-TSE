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
    Remove example/sample sections while keeping core problem specification.
    Supported markers include LeetCode/AtCoder/Codeforces sample headings.
    """
    # Find the earliest marker by priority.
    patterns = [
        r"\n[ \t]*\n\s*Example\s+\d+\s*:",  # LeetCode marker
        r"\nSample\s+Input\s+\d+\s*:?",  # AtCoder/Codeforces marker
        r"Sample\s+Input\s+\d+\s*:",  # Glued Codeforces marker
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

    # Keep original text when no marker is found.
    return text


def _extract_assert_lines(text: str) -> str:
    """
    Extract assert statements from mixed LLM output and drop non-assert text.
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
    Final fallback normalization for literal-like input/output strings.
    """
    raw_str = raw_str.strip()
    if not raw_str:
        return ""

    # Strategy 1: parse as a Python literal.
    try:
        # literal_eval supports both quoted strings and list literals.
        parsed = ast.literal_eval(raw_str)
        return str(parsed)
    except (ValueError, SyntaxError):
        # Parsing failed; fall back to lightweight cleanup.
        pass

    # Strategy 2: regex cleanup + unescape.
    # Remove optional surrounding quotes.
    content = re.sub(r'^["\']+|["\']+$', "", raw_str)

    try:
        # Restore escaped sequences such as \\n and \\t.
        return content.encode("utf-8").decode("unicode_escape")
    except Exception:
        # Final fallback: return de-quoted raw content.
        return content


def normalize_testcase_string(text: str) -> str:
    """
    Normalize testcase strings by collapsing extra spaces and blank lines.
    """
    if not isinstance(text, str):
        return text

    lines = text.splitlines()
    cleaned_lines = []

    for line in lines:
        line = line.strip()
        if line:
            # Collapse consecutive whitespace inside a line.
            line = re.sub(r"\s+", " ", line)
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def extract_standard_cases(text):
    """
    Robust testcase extraction with regex fallback.
    """
    # Pattern: assert solution(<input>) == <output>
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

            # Normalize input and output separately.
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
    Comparison logic aligned with APPS/testing_util.py standard_input behavior.
    """
    import numpy as np

    def normalize_newlines(s):
        if not isinstance(s, str):
            return s
        return s.replace("\r\n", "\n").replace("\r", "\n")

    # Initialize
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
    # Step 2: first list comparison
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
    # Step 3: split ground truth lines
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

    # Re-evaluate without resetting state.
    try:
        tmp_result = output == [ground_truth]
        if isinstance(ground_truth, list):
            tmp_result = tmp_result or (output == ground_truth)
    except:
        pass

    if tmp_result:
        return True

    # ==========================================
    # Step 4: remove empty output lines
    # ==========================================
    if isinstance(output, list):
        output = list(filter(len, output))

    # Re-evaluate without resetting state.
    try:
        tmp_result = output == [ground_truth]
        if isinstance(ground_truth, list):
            tmp_result = tmp_result or (output == ground_truth)
    except:
        pass

    if tmp_result:
        return True

    # ==========================================
    # Step 5: floating-point tolerant comparison
    # ==========================================
    # Keep accumulating result via OR.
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
    # Step 6: set-based comparison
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

    # Re-evaluate without resetting state.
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
    # Step 7 & 8: frozenset-based comparison
    # ==========================================
    # Keep state between Step 7 and Step 8.
    try:
        tmp_result = set(frozenset(s) for s in output) == set(
            frozenset(s) for s in ground_truth
        )
    except:
        pass

    # Accumulate Step 7 result with OR.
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
    LiveCodeBench-specific comparator.
    Keep order-sensitive checks and skip relaxed set-based matching.
    """
    import numpy as np

    def normalize_newlines(s):
        if not isinstance(s, str):
            return s
        return s.replace("\r\n", "\n").replace("\r", "\n")

    # Initialize
    output = normalize_newlines(str(stdout_text)).splitlines()

    if isinstance(expected_output, list):
        ground_truth = [
            normalize_newlines(x) if isinstance(x, str) else x for x in expected_output
        ]
    else:
        ground_truth = normalize_newlines(str(expected_output))

    # ==========================================
    # Step 1: custom compare with two strip modes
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
    # Step 2: first list comparison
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
    # Step 3: split ground truth lines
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
    # Step 4: remove empty output lines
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
    # Step 5: floating-point tolerant comparison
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
    # Key difference: skip Step 6-8 (order-insensitive checks).

    return False


def run_single_testcase_exec(
    python_exe, script_path, case, idx, timeout, return_stderr=False
):
    """
    Execute one testcase and return output.
    If return_stderr=True, include stderr for probe diagnostics.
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

        # Treat only non-zero return code as execution error.
        if p.returncode != 0:
            result = {
                "testcase": idx,
                "output": "__error__",
            }
            if return_stderr:
                result["stderr"] = stderr_text
            return result

        # Ignore warning-only stderr when return code is zero.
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

        # 1) Runtime errors first.
        if p.returncode != 0:
            return {
                "testcase": idx,
                "result": False,
                "error": "runtime_error",
                "stdout": stdout_text,
                "stderr": stderr_text,
            }

        # 2) Then compare correctness.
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
    Execute code concurrently and return testcase outputs.
    If return_stderr=True, return dict items with output/stderr.
    Otherwise return output strings for backward compatibility.
    """

    unique_name = f"solution_{uuid.uuid4().hex[:8]}.py"
    script_path = os.path.join(os.getcwd(), unique_name)

    # Write temporary script.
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
        # Clean temporary script with retry.
        for _ in range(3):
            try:
                if os.path.exists(script_path):
                    os.remove(script_path)
                break
            except Exception as e:
                time.sleep(0.1)
        else:
            print(f"Warning: failed to delete temporary script {script_path}")

    # Keep the same order as input testcases.
    results = sorted(results, key=lambda x: x["testcase"])

    if return_stderr:
        # Return full dict entries (including optional stderr).
        return results

    # Return output list only (for clustering/CodeT compatibility).
    outputs = [r["output"] for r in results]

    return outputs


def probe_execute(code_list, testcases, task):
    """
    Probe execution over all candidate codes on a small testcase set.
    If every candidate returns "__error__" for all probe cases,
    treat testcase format as invalid.

    Returns:
        (is_all_error: bool, unique_errors: set)
    """
    if not code_list or not testcases:
        return False, set()

    # Extract fn_name from task metadata (same convention as cluster_outputs).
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
            wrapped_code, testcases, max_workers=16, return_stderr=True
        )

        for r in results:
            if r["output"] != "__error__":
                # At least one non-error output means probe passed.
                return False, set()
            # Collect stderr.
            stderr = r.get("stderr", "")
            if stderr:
                # Truncate to 200 chars.
                truncated = stderr[:200]
                unique_errors.add(truncated)

    return all_error, unique_errors


def evaluate_multiprocess(
    code_str: str, testcases: list, timeout: float = 5.0, max_workers: int = 8
):
    """
    Run APPS-style evaluation concurrently and auto-delete temp script.
    """

    unique_name = f"solution_{uuid.uuid4().hex[:8]}.py"
    script_path = os.path.join(os.getcwd(), unique_name)

    # Write wrapped code.
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(code_str)

    python_exe = sys.executable
    details = []

    # Execute in parallel.
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                run_single_testcase, python_exe, script_path, case, idx, timeout
            ): idx
            for idx, case in enumerate(testcases)
        }

        for future in as_completed(futures):
            details.append(future.result())

    # Final result.
    all_pass = all(d["result"] for d in details)

    # Delete temporary script with retry.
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
    Compare two equal-length output lists element-wise.
    Default comparator is livecodebench_compare.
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
            # Compare with representative output only.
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

    # Keep original execution flow.
    for code in code_list:
        wrapped_code = wrap_code_for_execution(code, fn_name)
        outputs.append(execute_multiprocess(wrapped_code, testcases, max_workers=16))
    # Save outputs to file without printing.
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

    # P2: filter testcases where all codes output "__error__".
    valid_tc_indices = []
    for j in range(len(testcases)):
        if not all(outputs[i][j] == "__error__" for i in range(len(code_list))):
            valid_tc_indices.append(j)

    if valid_tc_indices and len(valid_tc_indices) < len(testcases):
        filtered_count = len(testcases) - len(valid_tc_indices)
        print(
            f"  Filtered {filtered_count} all-error testcases (likely invalid inputs)"
        )
        # Rebuild testcases and outputs with valid indices only.
        testcases = [testcases[j] for j in valid_tc_indices]
        outputs = [
            [outputs[i][j] for j in valid_tc_indices] for i in range(len(code_list))
        ]

    result = _cluster_outputs(outputs, compare_fn)

    # Drop all-error clusters to avoid meaningless debate inputs.
    valid_clusters = []
    for cluster in result:
        rep_idx = cluster[0] - 1  # first code in cluster as representative (1-based)
        rep_outputs = outputs[rep_idx]

        # Keep cluster only if representative is not all-error.
        if not all(o == "__error__" for o in rep_outputs):
            valid_clusters.append(cluster)

    # Fallback: if all clusters are all-error, keep original result.
    if not valid_clusters:
        valid_clusters = result

    # Call deduplication helper.
    dedup_result = deduplicate(outputs, testcases, valid_clusters)

    return valid_clusters, dedup_result, outputs


# ==================== Patch Start ====================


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
    - Use first representative from each valid cluster as candidate.
    - Select distinguishing tests by the configured strategy:
      * length_first: exact original shortest-first greedy policy.
      * gain_first: maximize new pairwise distinctions, then minimize length.
    - Repeat the greedy round according to DEDUP_TESTCASE_MULTIPLIER.
    - Split selected testcases into short/long groups by threshold x.
    - Snapshot unresolved classes at first long testcase.
    - Stage 1 uses full short cases; Stage 2 uses truncated long cases.
    - Truncation threshold: y = x // (num_candidates + 1).
    """
    import config

    length_threshold = getattr(config, "TESTCASE_LENGTH_THRESHOLD", 8000)

    n_cases = len(testcases)

    # Build raw data views.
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

    # 1) Extract representative code indices (0-based).
    rep_indices = [cluster[0] - 1 for cluster in valid_clusters]

    if not rep_indices:
        error_ret["input_output_str"] = (
            "No participating codes (all outputs are errors)."
        )
        error_ret["is_all_errors"] = True
        return error_ret

    # Full testcase view (used by all_tests_* modes).
    all_lines = []
    for tc_num, idx in enumerate(range(n_cases), 1):
        all_lines.append(f"--- Test Case {tc_num} ---")
        all_lines.append(f"Input:\n{raw_input[idx]}")
        for r_idx in rep_indices:
            code_name = f"Code {r_idx + 1}"
            all_lines.append(f"{code_name} output: {str(outputs[r_idx][idx])}")
        all_lines.append("")
    error_ret["all_input_output_str"] = "\n".join(all_lines)

    # 2) Sort by testcase total length.
    x = length_threshold
    n_candidates = len(rep_indices)
    y = x // (n_candidates + 1)  # truncation threshold per input/output

    total_lengths = []

    def output_cost(out):
        return 0 if str(out) == "__error__" else len(str(out))

    for j in range(n_cases):
        input_len = len(str(raw_input[j]))
        output_sum = sum(output_cost(outputs[r_idx][j]) for r_idx in rep_indices)
        total_lengths.append(input_len + output_sum)

    sorted_indices = sorted(range(n_cases), key=lambda k: total_lengths[k])
    multiplier = max(1, int(getattr(config, "DEDUP_TESTCASE_MULTIPLIER", 1)))
    strategy = getattr(config, "DEDUP_TESTCASE_SELECTION_STRATEGY", "length_first")
    if strategy not in ("length_first", "gain_first"):
        raise ValueError(f"Unknown testcase selection strategy: {strategy}")

    # 3) Run multi-round greedy selection.
    selected_indices = []
    short_selected = []
    long_selected = []
    ambiguous_groups = []
    remaining_pool = list(sorted_indices)

    def has_error_on_representatives(idx):
        """Return True if testcase idx has __error__ on any representative code."""
        return any(str(outputs[r_idx][idx]) == "__error__" for r_idx in rep_indices)

    def error_count_on_representatives(idx):
        """Count representative codes that produce __error__ on testcase idx."""
        return sum(str(outputs[r_idx][idx]) == "__error__" for r_idx in rep_indices)

    def run_one_round(pool_indices, snapshot_ambiguous=False):
        """Run one greedy distinguishing round on current testcase pool."""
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

        if strategy == "length_first":
            # Legacy behavior: keep this branch unchanged for reproducibility.
            # Pass 1: prioritize non-error testcases.
            for idx in pool_indices:
                if all(len(c) == 1 for c in equivalence_classes):
                    break
                if has_error_on_representatives(idx):
                    skipped_error_indices.append(idx)
                    continue
                try_select(idx)

            # Pass 2: fallback with error cases.
            if not all(len(c) == 1 for c in equivalence_classes):
                sorted_error_indices = sorted(
                    skipped_error_indices,
                    key=lambda k: (error_count_on_representatives(k), total_lengths[k], k),
                )
                for idx in sorted_error_indices:
                    if all(len(c) == 1 for c in equivalence_classes):
                        break
                    try_select(idx)
        else:
            # Count currently indistinguishable candidate pairs separated by a
            # test. Recompute after every pick because equivalence classes change.
            def distinction_gain(idx):
                gain = 0
                for eq_class in equivalence_classes:
                    size = len(eq_class)
                    if size < 2:
                        continue
                    group_sizes = {}
                    for r_idx in eq_class:
                        out_val = str(outputs[r_idx][idx])
                        group_sizes[out_val] = group_sizes.get(out_val, 0) + 1
                    gain += (size * (size - 1) -
                             sum(v * (v - 1) for v in group_sizes.values())) // 2
                return gain

            clean_pool = [idx for idx in pool_indices if not has_error_on_representatives(idx)]
            error_pool = [idx for idx in pool_indices if has_error_on_representatives(idx)]

            # Keep short tests before long/stress tests within each error tier:
            # 'mds_only' only submits short evidence to the judge.
            # Within a tier, maximize gain and use evidence length as tie-break.
            tiers = (
                ([i for i in clean_pool if total_lengths[i] <= x], False),
                ([i for i in clean_pool if total_lengths[i] > x], False),
                ([i for i in error_pool if total_lengths[i] <= x], True),
                ([i for i in error_pool if total_lengths[i] > x], True),
            )
            for candidate_pool, is_error_pass in tiers:
                remaining = list(candidate_pool)
                while remaining and not all(len(c) == 1 for c in equivalence_classes):
                    gain_map = {idx: distinction_gain(idx) for idx in remaining}
                    useful = [idx for idx in remaining if gain_map[idx] > 0]
                    if not useful:
                        break
                    if is_error_pass:
                        best = min(useful, key=lambda idx: (
                            error_count_on_representatives(idx),
                            -gain_map[idx], total_lengths[idx], idx,
                        ))
                    else:
                        best = min(useful, key=lambda idx: (
                            -gain_map[idx], total_lengths[idx], idx,
                        ))
                    try_select(best)
                    remaining.remove(best)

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

    # 4) Handle empty selection.
    if not selected_indices:
        error_ret["input_output_str"] = (
            "No differing test cases found after deduplication."
        )
        error_ret["is_no_short_diff"] = True
        return error_ret

    if len(short_selected) == 0:
        error_ret["is_no_short_diff"] = True

    # 5) Build input_output_str for short cases (Stage 1).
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
            lines.append("")  # blank line separator

        input_output_str = "\n".join(lines)
    else:
        input_output_str = ""

    # 6) Build long_input_output_str for long cases (Stage 2).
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
            long_lines.append("")  # blank line separator

        long_input_output_str = "\n".join(long_lines)
    else:
        long_input_output_str = ""

    # 7) Fill dedup_output for all selected testcases.
    for r_idx in rep_indices:
        code_name = f"Code {r_idx + 1}"
        dedup_output[code_name] = [outputs[r_idx][idx] for idx in selected_indices]

    error_ret["input_output_str"] = input_output_str
    error_ret["long_input_output_str"] = long_input_output_str
    error_ret["dedup_input"] = dedup_input
    error_ret["dedup_output"] = dedup_output

    return error_ret


# ==================== Patch End ====================


from collections import defaultdict


def extract_ast_cases(text: str, fn_name: str) -> list:
    """Extract assert cases via AST and serialize args as multiline JSON input."""
    results = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("assert"):
            continue
        try:
            tree = ast.parse(line)
            # Locate assert node.
            assert_node = tree.body[0]
            if not isinstance(assert_node, ast.Assert):
                continue

            # Expected format: assert fn_name(arg1, arg2) == expected.
            if not isinstance(assert_node.test, ast.Compare):
                continue

            call_node = assert_node.test.left
            if not isinstance(call_node, ast.Call):
                continue

            # Ensure function name matches fn_name.
            if getattr(call_node.func, "id", "") != fn_name:
                continue

            # Extract all call arguments.
            args_list = []
            for arg_node in call_node.args:
                val = ast.literal_eval(arg_node)
                args_list.append(json.dumps(val))

            # Extract expected output.
            expected_node = assert_node.test.comparators[0]
            expected_val = ast.literal_eval(expected_node)

            # Build multiline JSON input.
            input_str = "\n".join(args_list)

            results.append({"input": input_str, "output": str(expected_val)})
        except Exception as e:
            # Skip malformed lines.
            pass

    return results


def _restore_typed_value(v):
    """
    EvalPlus helper: restore explicit typed-tag objects to Python values.
    Format: {"type": T, "value": V}
    """
    if not isinstance(v, dict) or "type" not in v:
        # Not a typed-tag object; return as-is.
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

    # ，
    return val


def _extract_json_testcases_evalplus(text: str) -> list:
    """
     JSON testcase 。
     testcase ：{"args":[...], "expected":{...}}
     args/expected  {"type":T,"value":V}。
    ：[{"args": [Python...], "expected": Python}, ...]
    """
    results = []

    #  ```json ... ```  ``` ... ```
    code_block = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if code_block:
        candidate = code_block.group(1).strip()
    else:
        #  JSON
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
    EvalPlus  assert ，：
      1) assert fn(...) == expected
      2) assert set(fn(...)) == set(...)
      3) assert sorted(fn(...)) == sorted(...)
      4) assert math.isclose(fn(...), expected, rel_tol=...)
     extract_ast_cases ：[{"input": str, "output": str}]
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
    max_tokens: int = None,
) -> List[dict]:
    """
    EvalPlus ： JSON testcase 。
    ：[{"input": str (newline-joined JSON args), "output": repr(expected)}]
    （）
    """
    import config as _config

    if client is None:
        client = _config.client_gen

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
                timeout=300,
                rate_limit_wait=60.0,
                label="llm_direct_evalplus",
            )
            if not generated_text:
                continue

            json_testcases = _extract_json_testcases_evalplus(generated_text)
            if not json_testcases:
                continue

            #  {"input": str, "output": str}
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
    max_tokens: int = None,
) -> List[dict]:
    """
    LLM  assert （ sRank prompt ）。
     fn_name  call-based  io-based prompt。
     List[{"input": str, "output": str}]
    """
    import config as _config

    if client is None:
        client = _config.client_gen

    raw_description = strip_examples_from_description(
        task.get("question_content", task.get("prompt", ""))
    )
    max_input_length = getattr(_config, "TESTCASE_INPUT_MAX_LENGTH", 150)

    if fn_name:
        # Call-based prompt（sRank  + fn_name ）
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
        # Non-call-based prompt（ sRank prompt）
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

    #  LLM
    for attempt in range(3):
        try:
            generated_text = await llm_call_raw(
                client=client,
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=300,
                rate_limit_wait=60.0,
                label="llm_direct",
            )
            if not generated_text:
                continue

            # （LLM  assert）
            if "assert" in generated_text:
                full_text = generated_text
            elif fn_name:
                full_text = f"assert {fn_name}(" + generated_text
            else:
                full_text = "assert solution(" + generated_text

            # （）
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
