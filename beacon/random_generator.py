"""Random input sampling with an independent, problem-specific validator.

Generated scripts are executed with the same trust assumptions as the original
BEACON generator. Only run this pipeline with a trusted model endpoint.
"""

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from func_timeout import func_timeout

from utils import llm_call_raw


def _code(reply):
    match = re.search(r"```(?:python)?\s*\n(.*?)```", reply or "", re.DOTALL)
    return (match.group(1) if match else reply or "").strip()


def _public_inputs(task, fn_name):
    public = task.get("public_tests") or {}
    inputs = public.get("input", []) if isinstance(public, dict) else []
    if fn_name:
        return [item for item in inputs[:3] if isinstance(item, list)]
    return [item for item in inputs[:3] if isinstance(item, str)]


def _check(validator, value):
    try:
        result = func_timeout(1.0, validator, args=(value,))
        if isinstance(result, tuple) and len(result) == 2:
            valid, reason = result
            return bool(valid), str(reason)
        if isinstance(result, bool):
            return result, "" if result else "violates a problem constraint"
        return False, "validator must return bool or (bool, reason)"
    except BaseException as exc:
        return False, f"validator error: {type(exc).__name__}: {exc}"


async def build_validator(task, fn_name, model, client, retries=3):
    """Ask the LLM for constraint checks, separate from input generation."""
    kind = "a list of function arguments" if fn_name else "one complete stdin string"
    examples = _public_inputs(task, fn_name)
    prompt = (
        f"Problem statement:\n{task.get('question_content', task.get('prompt', ''))}\n\n"
        f"Input kind: {kind}. Public positive examples: {json.dumps(examples, ensure_ascii=False)}.\n"
        "Write Python code defining validate(value). Check types, input format, "
        "value ranges, lengths, and relationships between parameters from the statement. "
        "Return (True, '') or (False, a brief specific reason). "
        "Do not execute a candidate solution or compute an expected output. "
        "Return only a Python code block."
    )
    error = ""
    for _ in range(retries):
        reply = await llm_call_raw(
            client=client, model=model,
            messages=[
                {"role": "system", "content": "You write independent input validators for programming problems."},
                {"role": "user", "content": prompt + error},
            ],
            temperature=0, timeout=300, rate_limit_wait=60.0,
            label="input_validator",
        )
        script = _code(reply)
        try:
            scope = {}
            exec(script, scope)
            validator = scope["validate"]
            if not callable(validator):
                raise TypeError("validate is not callable")
            failed = []
            for example in examples:
                valid, reason = _check(validator, example)
                if not valid:
                    failed.append(reason)
            if failed:
                raise ValueError(f"Rejected public positive examples: {failed}")
            return validator, script
        except Exception as exc:
            error = f"\nYour previous validator failed: {type(exc).__name__}: {exc}. Fix it."
    raise RuntimeError(f"Could not build a validator: {error}")


def _serialize(value, fn_name):
    if fn_name:
        if not isinstance(value, list):
            raise TypeError("sample_one must return a list of function arguments")
        return "\n".join(json.dumps(item, ensure_ascii=False) for item in value)
    if not isinstance(value, str):
        raise TypeError("sample_one must return a complete stdin string")
    return value


async def sample_random_cases(task, fn_name, question_id, model, client,
                              validator, draws=100, seen_inputs=None,
                              max_length=150, seed=42, retries=3,
                              output_dir=None):
    """Draw exactly `draws` samples per script attempt; never fill a quota."""
    kind = "a list of function arguments" if fn_name else "one complete stdin string"
    prompt = (
        f"Problem statement:\n{task.get('question_content', task.get('prompt', ''))}\n\n"
        f"Write a Python function sample_one(rng) returning {kind}. "
        "Use only rng for all random choices; do not seed it. "
        "Sample diverse, ordinary, valid in-range inputs and vary feasible sizes. "
        "The direct LLM stage already targets boundary and adversarial cases. "
        "Keep each serialized input short, but respect every stated minimum, "
        "format, and cross-parameter constraint. Do not compute expected outputs. "
        "Return only a Python code block."
    )
    best_cases, best_script, best_stats = [], "", {}
    attempts = []
    feedback = ""
    base_seed = int.from_bytes(hashlib.sha256(
        f"{seed}:{question_id}:{model}".encode("utf-8")
    ).digest()[:8], "big")
    for attempt in range(retries):
        reply = await llm_call_raw(
            client=client, model=model,
            messages=[
                {"role": "system", "content": "You write randomized valid input generators for programming problems."},
                {"role": "user", "content": prompt + feedback},
            ],
            temperature=1, timeout=300, rate_limit_wait=60.0,
            label="random_generator",
        )
        script = _code(reply)
        try:
            scope = {}
            exec(script, scope)
            sampler = scope["sample_one"]
            if not callable(sampler):
                raise TypeError("sample_one is not callable")
        except Exception as exc:
            attempts.append({"attempt": attempt + 1, "script_error": f"{type(exc).__name__}: {exc}"})
            feedback = f"\nPrevious script failed: {type(exc).__name__}: {exc}. Fix it."
            continue

        rng = random.Random(base_seed + attempt)
        cases, seen, rejected = [], set(seen_inputs or ()), Counter()
        for _ in range(draws):
            try:
                value = func_timeout(2.0, sampler, args=(rng,))
                input_str = _serialize(value, fn_name)
                if len(input_str) > max_length:
                    rejected["serialized input exceeds length limit"] += 1
                    continue
                valid, reason = _check(validator, value)
                if not valid:
                    rejected[reason] += 1
                    continue
                if input_str in seen:
                    rejected["duplicate or overlaps direct LLM cases"] += 1
                    continue
                seen.add(input_str)
                cases.append({"input": input_str, "output": "__DUMMY__"})
            except BaseException as exc:
                rejected[f"sample error: {type(exc).__name__}: {exc}"] += 1

        stats = {"draws": draws, "accepted": len(cases),
                 "rejected": dict(rejected), "attempt": attempt + 1,
                 "seed": base_seed + attempt}
        attempts.append(stats)
        if not best_script or len(cases) > len(best_cases):
            best_cases, best_script = cases, script
            best_stats = stats
        if len(cases) >= int(draws * 0.9):
            break
        failures = rejected.most_common(5)
        feedback = (f"\nYour previous script yielded {len(cases)}/{draws} accepted samples. "
                    f"Fix these rejection causes: {failures}. Do not hardcode examples.")

    if output_dir:
        dest = Path(output_dir) / "generators"
        dest.mkdir(parents=True, exist_ok=True)
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(question_id))
        if best_script:
            (dest / f"{safe_id}_random_generator.py").write_text(best_script, encoding="utf-8")
        (dest / f"{safe_id}_sampling.json").write_text(
            json.dumps({**best_stats, "attempts": attempts},
                       ensure_ascii=False, indent=2), encoding="utf-8")
    return best_cases, best_script


async def generate_random_supplement(task, fn_name, question_id, models, client,
                                     seen_inputs, output_dir, draws=100,
                                     max_length=150, seed=42):
    if not models:
        return [], "", ""
    validator, validator_script = await build_validator(task, fn_name, models[0], client)
    dest = Path(output_dir) / "validators"
    dest.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(question_id))
    (dest / f"{safe_id}_validator.py").write_text(validator_script, encoding="utf-8")
    for model in models:
        cases, script = await sample_random_cases(
            task, fn_name, question_id, model, client, validator,
            draws=draws, seen_inputs=seen_inputs, max_length=max_length,
            seed=seed, output_dir=output_dir,
        )
        if cases:
            return cases, model, script
    return [], "", ""
