"""Identify and encode LiveCodeBench Solution-method test cases."""

import ast
import json
from collections import Counter

from codet_assert_parser import parse_complete_assert_prefix


TEST_FORMAT = "call-json-v2"


def _literal(node):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        return json.loads(ast.unparse(node))


def call_spec(record, code_list):
    """Return (method name, signature) for a Solution-method task, if any."""
    metadata = record.get("metadata")
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            metadata = None
    expected_name = metadata.get("func_name") if isinstance(metadata, dict) else None
    if not expected_name and not str(record.get("question_id", "")).isdigit():
        return None
    methods = []
    for code in code_list:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        for cls in tree.body:
            if not isinstance(cls, ast.ClassDef) or cls.name != "Solution":
                continue
            for method in cls.body:
                if isinstance(method, ast.FunctionDef) and not method.name.startswith("_"):
                    if expected_name and method.name != expected_name:
                        continue
                    args = method.args.args[1:]
                    parameters = ", ".join(ast.unparse(arg) for arg in args)
                    result = (" -> " + ast.unparse(method.returns)) if method.returns else ""
                    methods.append((method.name, f"def {method.name}({parameters}){result}"))
                    break
            break
    if not methods:
        return None
    name = Counter(name for name, _ in methods).most_common(1)[0][0]
    return next(spec for spec in methods if spec[0] == name)


def extract_call_cases(raw_text, method_name, with_outputs=True, expected_args=None):
    """Read complete literal calls; discard a truncated final assertion."""
    lines = [line.strip() for line in raw_text.replace("```python", "").replace("```", "").splitlines()]
    lines = [line for line in lines if line.startswith("assert ") or
             line.startswith(method_name + "(") or
             line.startswith("Solution()." + method_name + "(")]
    if not lines:
        return []
    try:
        tree = parse_complete_assert_prefix("\n".join(lines))
    except IndexError:
        return []
    cases = []
    seen = set()
    for node in tree.body:
        if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare):
            comparison = node.test
            if len(comparison.ops) != 1 or not isinstance(comparison.ops[0], ast.Eq):
                continue
            call = comparison.left
            expected = comparison.comparators[0]
        elif not with_outputs and isinstance(node, ast.Expr):
            call = node.value
            expected = None
        else:
            continue
        if not isinstance(call, ast.Call):
            continue
        direct = isinstance(call.func, ast.Name) and call.func.id == method_name
        qualified = (isinstance(call.func, ast.Attribute) and
                     call.func.attr == method_name and
                     isinstance(call.func.value, ast.Call) and
                     isinstance(call.func.value.func, ast.Name) and
                     call.func.value.func.id == "Solution")
        if not (direct or qualified) or call.keywords:
            continue
        if expected_args is not None and len(call.args) != expected_args:
            continue
        try:
            values = [_literal(arg) for arg in call.args]
            input_text = "\n".join(json.dumps(value, ensure_ascii=False) for value in values)
            output_text = (json.dumps(_literal(expected), ensure_ascii=False)
                           if with_outputs else None)
        except (ValueError, TypeError, SyntaxError, RecursionError):
            continue
        if not input_text or input_text in seen:
            continue
        seen.add(input_text)
        cases.append({"input": input_text, "output": output_text} if with_outputs else input_text)
    return cases


def valid_call_cases(cases):
    """Accept only cases encoded for wrap_code_for_execution."""
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("input"), str):
            return False
        if not isinstance(case.get("output"), str):
            return False
        try:
            for line in case["input"].splitlines():
                json.loads(line)
            json.loads(case["output"])
        except json.JSONDecodeError:
            return False
    return True
