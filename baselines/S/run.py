"""S* selection stage on a fixed BEACON candidate pool.

This deliberately omits S*'s public-test debugging and public-test filtering.
Only the final selected program is evaluated by the benchmark, outside this file.
"""

import argparse
import ast
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import IncompleteRead
from contextlib import nullcontext
from pathlib import Path
from threading import BoundedSemaphore
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

sys.path.append(str(Path(__file__).resolve().parents[2]))
from testcase_dedup import deduplicate_by_input
from model_api import chat_completion_request_kwargs
from experiment_config import candidate_identity, file_digest, validate_baseline_test_source


BEACON_DIR = Path(__file__).resolve().parents[2] / "beacon"
ERROR = "__error__"
EXECUTION_LIMIT = BoundedSemaphore(16)
MAX_JUDGE_EVIDENCE_CHARS = 100_000
MAX_JUDGE_FIELD_CHARS = 2_000


def beacon_settings():
    """Read the relevant literal defaults without importing API-dependent config."""
    tree = ast.parse((BEACON_DIR / "config.py").read_text(encoding="utf-8"))
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                try:
                    values[target.id] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    if isinstance(node.value, ast.Name):
                        values[target.id] = values.get(node.value.id)
    if os.getenv("BEACON_MODEL"):
        values["GENERATION_MODELS"] = [os.environ["BEACON_MODEL"]]
        values["DEBATE_MODELS"] = values["GENERATION_MODELS"]
    return values


class ChatClient:
    def __init__(self, base_url, api_key, timeout=180, limits=None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.timeout = timeout
        self.limits = limits or {}
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def ask(self, model, prompt, temperature):
        kwargs = chat_completion_request_kwargs(
            model, [{"role": "user", "content": prompt}], temperature, 16384, self.timeout
        )
        kwargs.pop("timeout")  # urllib applies the timeout to urlopen, not the JSON body.
        body = json.dumps(kwargs).encode("utf-8")
        request = Request(self.url, data=body, headers={
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
        })
        for attempt in range(5):
            try:
                with self.limits.get(model) or nullcontext():
                    with urlopen(request, timeout=self.timeout) as response:
                        payload = json.load(response)
                break
            except HTTPError as exc:
                if exc.code != 429 and exc.code < 500:
                    response = exc.read(300).decode("utf-8", errors="replace")
                    raise RuntimeError(
                        f"HTTP {exc.code}: {exc.reason}; request_bytes={len(body)}; "
                        f"response={response!r}"
                    ) from exc
                error = exc
            except (URLError, TimeoutError, ConnectionError, OSError, IncompleteRead) as exc:
                error = exc
            if attempt == 4:
                raise error
            delay = 60 if isinstance(error, HTTPError) and error.code == 429 else 2 ** attempt
            print(f"S* API {model}: {error}; retrying in {delay}s "
                  f"({attempt + 1}/5)", flush=True)
            time.sleep(delay)
        self.calls += 1
        usage = payload.get("usage") or {}
        self.prompt_tokens += usage.get("prompt_tokens") or 0
        self.completion_tokens += usage.get("completion_tokens") or 0
        content = payload["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        return content or ""


def parse_json_response(text):
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.I)
    if match:
        text = match.group(1)
    else:
        start = text.find("[")
        end = text.rfind("]")
        if start < 0:
            start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < start:
            raise ValueError("No JSON tests in model response")
        text = text[start:end + 1]
    data = json.loads(text)
    return data if isinstance(data, list) else [data]


def test_inputs(response, function_name):
    """Keep only generated inputs; model-proposed outputs are never oracles."""
    cases = []
    for item in parse_json_response(response):
        if not isinstance(item, dict) or "input" not in item:
            continue
        value = item["input"]
        if function_name:
            if not isinstance(value, list):
                continue
            inp = "\n".join(json.dumps(arg, ensure_ascii=False) for arg in value)
        else:
            if not isinstance(value, str):
                continue
            inp = value
        cases.append(inp)
    return deduplicate_by_input(cases)


def generate_inputs(client, model, prompt, temperature, function_name):
    for _ in range(3):
        try:
            inputs = test_inputs(client.ask(model, prompt, temperature), function_name)
            if inputs:
                return inputs
        except (ValueError, json.JSONDecodeError):
            pass
    return []


def test_prompt(problem, function_name, code_a=None, code_b=None):
    pair = code_a is not None and code_b is not None
    if function_name:
        shape = ('Return a JSON array of objects, each with "input": a JSON array of '
                 f'arguments for {function_name}.')
    else:
        shape = 'Return a JSON array of objects, each with "input": one complete stdin string.'
    if pair:
        instruction = (
            "Generate valid test inputs that distinguish these two solutions. Include cases "
            "where one may fail and the other succeeds, boundary cases, and difficult cases. "
            "Keep inputs short. " + shape + " Do not include explanations."
        )
        return (f"{instruction}\n\nProblem:\n{problem}\n\n"
                f"Solution A:\n```python\n{code_a}\n```\n\n"
                f"Solution B:\n```python\n{code_b}\n```")
    instruction = (
        "Generate diverse valid test inputs for this coding problem: edge cases, "
        "challenging cases, and inputs likely to catch bugs. Keep inputs short. "
        + shape + " Do not include explanations."
    )
    return f"{instruction}\n\nProblem:\n{problem}"


def wrapped_code(code, function_name):
    imports = "import sys, json, math, collections, itertools, bisect, heapq, re\nfrom typing import *\n"
    if not function_name:
        return imports + code
    runner = f'''
if __name__ == "__main__":
    args = [json.loads(line) for line in sys.stdin.read().splitlines() if line.strip()]
    target = Solution() if "Solution" in globals() else sys.modules["__main__"]
    result = getattr(target, {function_name!r})(*args)
    if isinstance(result, tuple):
        result = list(result)
    print(json.dumps(result))
'''
    return imports + code + "\n" + runner


def execute(code, input_text, function_name, timeout):
    with tempfile.TemporaryDirectory(prefix="sstar_select_") as directory:
        script = Path(directory) / "candidate.py"
        script.write_text(wrapped_code(code, function_name), encoding="utf-8")
        try:
            with EXECUTION_LIMIT:
                result = subprocess.run(
                    [sys.executable, str(script)], input=input_text, text=True,
                    capture_output=True, timeout=timeout, encoding="utf-8", errors="replace",
                )
        except (subprocess.TimeoutExpired, OSError):
            return ERROR
    if result.returncode:
        return ERROR
    return result.stdout.strip().replace("\r\n", "\n").replace("\r", "\n")


def cluster_candidates(codes, inputs, function_name, timeout):
    matrix = [[execute(code, inp, function_name, timeout) for inp in inputs] for code in codes]
    usable = [i for i in range(len(inputs)) if any(row[i] != ERROR for row in matrix)]
    groups = []
    signatures = {}
    for index, row in enumerate(matrix):
        signature = tuple(row[i] for i in usable)
        if usable and all(output == ERROR for output in signature):
            continue
        if signature not in signatures:
            signatures[signature] = len(groups)
            groups.append([])
        groups[signatures[signature]].append(index)
    return groups, matrix, usable


def judge_prompt(problem, code_a, code_b, inputs, outputs_a, outputs_b):
    def excerpt(value):
        if len(value) <= MAX_JUDGE_FIELD_CHARS:
            return repr(value)
        return (repr(value[:MAX_JUDGE_FIELD_CHARS]) +
                f" [omitted {len(value) - MAX_JUDGE_FIELD_CHARS} characters]")

    evidence_parts = []
    evidence_chars = 0
    for index, (inp, out_a, out_b) in enumerate(zip(inputs, outputs_a, outputs_b)):
        part = (f"Input: {excerpt(inp)}\nSample 0 output: {excerpt(out_a)}\n"
                f"Sample 1 output: {excerpt(out_b)}")
        if evidence_chars + len(part) > MAX_JUDGE_EVIDENCE_CHARS:
            evidence_parts.append(f"[{len(inputs) - index} additional test cases omitted]")
            break
        evidence_parts.append(part)
        evidence_chars += len(part)
    evidence = "\n".join(evidence_parts)
    return (
        "Given the coding problem, two candidate programs, and their actual execution "
        "outputs on the same inputs, choose the better solution. First reason from the "
        "specification. Return JSON only: {\"best_sample_idx\": 0}, "
        "{\"best_sample_idx\": 1}, or {\"best_sample_idx\": 2} for equally good/bad.\n\n"
        f"Problem:\n{problem}\n\nSample 0:\n```python\n{code_a}\n```\n\n"
        f"Sample 1:\n```python\n{code_b}\n```\n\n{evidence}"
    )


def code_only_prompt(problem, code_a, code_b):
    return (
        "Given this coding problem and two candidate programs, choose the better "
        "solution by analyzing their code. Return JSON only: "
        "{\"best_sample_idx\": 0}, {\"best_sample_idx\": 1}, or "
        "{\"best_sample_idx\": 2} for equally good/bad.\n\n"
        f"Problem:\n{problem}\n\nSample 0:\n```python\n{code_a}\n```\n\n"
        f"Sample 1:\n```python\n{code_b}\n```"
    )


def parse_judgment(text):
    try:
        obj = parse_json_response(text)[0]
        value = obj.get("best_sample_idx")
        if type(value) is int and value in (0, 1, 2):
            return value
    except (ValueError, json.JSONDecodeError, AttributeError, IndexError):
        pass
    return None


def compare_pair(client, model, temperature, problem, code_a, code_b,
                 inputs, outputs_a, outputs_b):
    choices = []
    for a, b, out_a, out_b in ((code_a, code_b, outputs_a, outputs_b),
                               (code_b, code_a, outputs_b, outputs_a)):
        prompt = (judge_prompt(problem, a, b, inputs, out_a, out_b) if inputs
                  else code_only_prompt(problem, a, b))
        answer = client.ask(model, prompt, temperature)
        choices.append(parse_judgment(answer))
    if choices == [0, 1]:
        return 1.0, 0.0, choices
    if choices == [1, 0]:
        return 0.0, 1.0, choices
    if choices == [2, 2]:
        return 0.5, 0.5, choices
    return 0.0, 0.0, choices


def choose(record, function_name, client, initial_model, judge_model,
           initial_temperature, judge_temperature, timeout, seed,
           fallback_mode="paper", max_initial_tests=None,
           cached_initial_inputs=None):
    codes = record["code_list"]
    if not codes:
        raise ValueError("Candidate pool is empty")
    rng = random.Random(f"{seed}:{record['question_id']}")
    started = time.monotonic()
    calls_before = client.calls
    tokens_before = (client.prompt_tokens, client.completion_tokens)
    problem = record["prompt"]
    initial_inputs = (list(cached_initial_inputs) if cached_initial_inputs is not None
                      else generate_inputs(
                          client, initial_model, test_prompt(problem, function_name),
                          initial_temperature, function_name,
                      ))
    initial_inputs = deduplicate_by_input(initial_inputs)
    if max_initial_tests is not None:
        initial_inputs = initial_inputs[:max_initial_tests]
    groups, matrix, usable = cluster_candidates(codes, initial_inputs, function_name, timeout)
    if not groups:
        groups = [list(range(len(codes)))]
    scores = [0.0] * len(groups)
    comparisons = []
    for left in range(len(groups)):
        for right in range(left + 1, len(groups)):
            a, b = rng.choice(groups[left]), rng.choice(groups[right])
            inputs = generate_inputs(
                client, judge_model, test_prompt(problem, function_name, codes[a], codes[b]),
                initial_temperature, function_name,
            )
            if inputs:
                outputs_a = [execute(codes[a], inp, function_name, timeout) for inp in inputs]
                outputs_b = [execute(codes[b], inp, function_name, timeout) for inp in inputs]
                points_a, points_b, judgments = compare_pair(
                    client, judge_model, judge_temperature, problem,
                    codes[a], codes[b], inputs, outputs_a, outputs_b,
                )
            else:
                outputs_a, outputs_b = [], []
                points_a, points_b, judgments = 0.0, 0.0, []
            scores[left] += points_a
            scores[right] += points_b
            comparisons.append({
                "clusters": [left, right], "candidates": [a + 1, b + 1],
                "inputs": inputs, "outputs": [outputs_a, outputs_b],
                "judgments": judgments, "points": [points_a, points_b],
            })
    fallback = False
    if max(scores) == 0 and len(codes) > 1 and fallback_mode == "source-code-only":
        # Optional SkyThought source-code fallback, absent from paper Algorithm 1.
        fallback = True
        candidate_scores = [0.0] * len(codes)
        for a in range(len(codes)):
            for b in range(a + 1, len(codes)):
                points_a, points_b, _ = compare_pair(
                    client, judge_model, judge_temperature, problem,
                    codes[a], codes[b], [], [], [],
                )
                candidate_scores[a] += points_a
                candidate_scores[b] += points_b
        selected = max(range(len(codes)), key=lambda i: candidate_scores[i])
    else:
        winning_cluster = max(range(len(groups)), key=lambda i: scores[i])
        selected = rng.choice(groups[winning_cluster])
    return {
        "question_id": str(record["question_id"]), "selected_idx": selected + 1,
        "initial_inputs": initial_inputs, "usable_initial_indices": usable,
        "initial_inputs_reused": cached_initial_inputs is not None,
        "clusters": [[i + 1 for i in group] for group in groups],
        "initial_outputs": matrix, "cluster_scores": scores,
        "comparisons": comparisons, "code_only_fallback": fallback,
        "api_calls": client.calls - calls_before,
        "prompt_tokens": client.prompt_tokens - tokens_before[0],
        "completion_tokens": client.completion_tokens - tokens_before[1],
        "runtime_seconds": round(time.monotonic() - started, 3),
    }


def lcb_function_names():
    path = Path(__file__).with_name("lcb_function_names_v6.json")
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def main():
    global EXECUTION_LIMIT
    defaults = beacon_settings()
    parser = argparse.ArgumentParser(description="S* selector on BEACON candidates")
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dataset", choices=("lcb", "codecontest"), required=True)
    parser.add_argument("--initial-model")
    parser.add_argument("--judge-model")
    parser.add_argument("--difficulty", help="validate candidate source difficulty")
    task_selection = parser.add_mutually_exclusive_group()
    task_selection.add_argument("--task-id", action="append")
    task_selection.add_argument("--rerun-task-id", action="append",
                                help="Recompute selected legacy tasks under the current evidence cap")
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--api-timeout", type=float, default=180.0)
    parser.add_argument("--max-initial-tests", type=int,
                        default=defaults["GENERATOR_SCRIPT_TOTAL_TESTS"])
    initial_source = parser.add_mutually_exclusive_group()
    initial_source.add_argument("--initial-inputs-from", type=Path,
                                help="Reuse initial inputs from a prior S* selection_details.json")
    initial_source.add_argument("--codet-testcases", type=Path,
                                help="Use inputs from saved CodeT testcases for initial clustering")
    parser.add_argument("--per-model-concurrency", type=int, default=10)
    parser.add_argument("--execution-workers", type=int, default=16)
    parser.add_argument("--fallback-mode", choices=("paper", "source-code-only"),
                        default="paper")
    parser.add_argument("--function-name", help="Override function name for a single LCB task")
    args = parser.parse_args()
    if args.per_model_concurrency < 1:
        parser.error("--per-model-concurrency must be at least 1")
    if args.execution_workers < 1:
        parser.error("--execution-workers must be at least 1")
    if args.max_initial_tests < 1:
        parser.error("--max-initial-tests must be at least 1")
    if args.api_timeout <= 0:
        parser.error("--api-timeout must be positive")
    EXECUTION_LIMIT = BoundedSemaphore(args.execution_workers)
    base = os.getenv("CODE_MUTATION_API_BASE_URL") or os.getenv("API_BASE_URL") or "https://api.openai.com/v1"
    key = os.getenv("CODE_MUTATION_API_KEY") or os.getenv("API_KEY_DEBATE")
    if not key:
        parser.error("Set CODE_MUTATION_API_KEY or API_KEY_DEBATE")
    source = args.candidate_dir / "candidates.json"
    identity = candidate_identity(source, args.dataset, args.difficulty)
    if args.initial_model is None:
        if len(identity["models"]) != 1:
            parser.error("Mixed candidate pools require --initial-model")
        args.initial_model = identity["models"][0]
    if args.judge_model is None:
        args.judge_model = args.initial_model
    all_records = json.loads(source.read_text(encoding="utf-8"))["records"]
    by_id = {str(record["question_id"]): record for record in all_records}
    records = [record for record in all_records
               if not record.get("candidate_generation_incomplete")]
    requested_ids = args.task_id or args.rerun_task_id
    if requested_ids:
        wanted = set(requested_ids)
        records = [record for record in records if str(record["question_id"]) in wanted]
        if len(records) != len(wanted):
            parser.error("Some requested task IDs are absent from candidates.json")
    if args.max_tasks is not None:
        records = records[:args.max_tasks]
    names = {}
    if args.dataset == "lcb":
        if args.function_name:
            if len(records) != 1:
                parser.error("--function-name requires exactly one selected task")
            names[str(records[0]["question_id"])] = args.function_name
        else:
            names = lcb_function_names()
            missing = [str(record["question_id"]) for record in records
                       if str(record["question_id"]) not in names]
            if missing:
                parser.error(f"LCB v6 function metadata missing for {len(missing)} task(s)")
    initial_inputs_cache = {}
    if args.initial_inputs_from:
        cache_path = args.initial_inputs_from
        cache_config = json.loads(cache_path.with_name("run_config.json").read_text(encoding="utf-8"))
        if (cache_config.get("dataset") != args.dataset or
                cache_config.get("initial_model") != args.initial_model or
                cache_config.get("max_initial_tests") != args.max_initial_tests or
                cache_config.get("initial_temperature") != defaults["GENERATION_TEMPERATURE"]):
            parser.error("Initial-input cache has a different dataset, model, temperature, or test cap")
        cached_records = json.loads(Path(cache_config["source"]).read_text(encoding="utf-8"))["records"]
        cached_prompts = {str(record["question_id"]): record["prompt"]
                          for record in cached_records}
        for item in json.loads(cache_path.read_text(encoding="utf-8")):
            task_id = str(item["question_id"])
            if task_id not in by_id or "initial_inputs" not in item:
                continue
            if cached_prompts.get(task_id) != by_id[task_id]["prompt"]:
                parser.error(f"Initial-input cache has a different prompt for {task_id}")
            initial_inputs_cache[task_id] = item["initial_inputs"]
        print(f"S* initial-input cache: {sum(str(r['question_id']) in initial_inputs_cache for r in records)}"
              f"/{len(records)} tasks available", flush=True)
    elif args.codet_testcases:
        validate_baseline_test_source(args.codet_testcases, identity, [args.initial_model])
        codet_records = {str(item["question_id"]): item for item in
                         json.loads(args.codet_testcases.read_text(encoding="utf-8"))}
        missing = [str(record["question_id"]) for record in records
                   if str(record["question_id"]) not in codet_records]
        if missing:
            parser.error(f"CodeT testcases are missing {len(missing)} selected task(s)")
        for record in records:
            task_id = str(record["question_id"])
            source_item = codet_records[task_id]
            if names.get(task_id) and source_item.get("test_format") != "call-json-v2":
                parser.error(f"{task_id}: CodeT Solution tests lack call-json-v2 format")
            cases = source_item.get("codet_testcases")
            if not isinstance(cases, list):
                parser.error(f"{task_id}: CodeT testcases are not a list")
            inputs = []
            for case in cases:
                if not isinstance(case, dict) or not isinstance(case.get("input"), str):
                    parser.error(f"{task_id}: invalid CodeT testcase input")
                inp = case["input"]
                if names.get(task_id):
                    try:
                        for line in inp.splitlines():
                            json.loads(line)
                    except json.JSONDecodeError:
                        parser.error(f"{task_id}: invalid CodeT Solution input")
                inputs.append(inp)
            initial_inputs_cache[task_id] = deduplicate_by_input(inputs)[:args.max_initial_tests]
        print(f"S* CodeT initial inputs: {len(initial_inputs_cache)}/{len(records)} tasks loaded",
              flush=True)
    output = args.output_dir or (Path(__file__).resolve().parent / "results" / args.dataset /
                                 identity["difficulty"] / args.initial_model / args.candidate_dir.name)
    output.mkdir(parents=True, exist_ok=True)
    current_config = {
        "source": str(source.resolve()), "dataset": args.dataset,
        "difficulty": identity["difficulty"],
        "candidate_pool_digest": identity["candidate_pool_digest"],
        "initial_model": args.initial_model, "judge_model": args.judge_model,
        "seed": args.seed, "public_test_execution": False,
        "initial_temperature": defaults["GENERATION_TEMPERATURE"],
        "judge_temperature": defaults["DEBATE_TEMPERATURE"],
        "fallback_mode": args.fallback_mode,
        "max_initial_tests": args.max_initial_tests,
        "execution_workers": args.execution_workers,
    }
    if args.initial_inputs_from:
        current_config["initial_inputs_source"] = str(args.initial_inputs_from.resolve())
        current_config["initial_inputs_digest"] = file_digest(args.initial_inputs_from)
    if args.codet_testcases:
        current_config["codet_testcases_source"] = str(args.codet_testcases.resolve())
        current_config["codet_testcases_digest"] = file_digest(args.codet_testcases)
    config_path = output / "run_config.json"
    details_path = output / "selection_details.json"
    details = json.loads(details_path.read_text(encoding="utf-8")) if details_path.exists() else []
    if config_path.exists():
        previous_config = json.loads(config_path.read_text(encoding="utf-8"))
        comparable_config = {key: value for key, value in current_config.items()
                             if key != "execution_workers"}
        comparable_previous = {key: value for key, value in previous_config.items()
                               if key != "execution_workers"}
        legacy_config = {key: value for key, value in comparable_config.items()
                         if key != "max_initial_tests"}
        legacy_compatible = (comparable_previous == legacy_config and
                             all(len(item.get("initial_inputs", [])) <= args.max_initial_tests
                                 for item in details))
        if os.getenv("EXPERIMENT_ALLOW_LEGACY_CACHE") == "1":
            provenance_keys = {"difficulty", "candidate_pool_digest", "initial_inputs_digest",
                               "codet_testcases_digest"}
            legacy_current = {k: v for k, v in comparable_config.items() if k not in provenance_keys}
            legacy_compatible = comparable_previous == legacy_current
        if comparable_previous != comparable_config and not legacy_compatible:
            parser.error("Output directory already contains results from another configuration")
        if comparable_previous != comparable_config:
            save_json(config_path, current_config)
    else:
        if details:
            parser.error("Selection cache lacks run_config.json; use a new output directory")
        save_json(config_path, current_config)
    evidence_limit = {"total_chars": MAX_JUDGE_EVIDENCE_CHARS,
                      "field_chars": MAX_JUDGE_FIELD_CHARS}
    completed = {str(item["question_id"]) for item in details
                 if not args.rerun_task_id or item.get("judge_evidence_limit") == evidence_limit}
    order = {task_id: index for index, task_id in enumerate(by_id)}

    def save_results():
        details.sort(key=lambda item: order.get(str(item["question_id"]), len(order)))
        save_json(details_path, details)
        selected = [{
            "question_id": item["question_id"],
            "code_list": [by_id[item["question_id"]]["code_list"][item["selected_idx"] - 1]],
        } for item in details if item["question_id"] in by_id]
        save_json(output / "selected_codes.json", selected)

    models = {args.initial_model, args.judge_model}
    limits = {model: BoundedSemaphore(args.per_model_concurrency) for model in models}

    def run_record(record):
        task_id = str(record["question_id"])
        if args.codet_testcases and codet_records[task_id].get("codet_fallback") == "first_candidate_no_usable_tests":
            return {
                "question_id": task_id, "selected_idx": 1,
                "initial_inputs": [], "usable_initial_indices": [],
                "initial_inputs_reused": True,
                "clusters": [], "initial_outputs": [], "cluster_scores": [],
                "comparisons": [], "code_only_fallback": False,
                "fallback": "first_candidate_no_usable_tests",
                "api_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                "runtime_seconds": 0.0,
            }
        client = ChatClient(base, key, timeout=args.api_timeout, limits=limits)
        return choose(
            record, names.get(task_id), client, args.initial_model, args.judge_model,
            defaults["GENERATION_TEMPERATURE"], defaults["DEBATE_TEMPERATURE"],
            args.timeout, args.seed, args.fallback_mode, args.max_initial_tests,
            initial_inputs_cache.get(task_id),
        )

    pending = [record for record in records if str(record["question_id"]) not in completed]
    done = len(records) - len(pending)
    failures = []
    print(f"S* selection: {done}/{len(records)} complete; "
          f"{args.per_model_concurrency} concurrent API calls per model", flush=True)
    with ThreadPoolExecutor(max_workers=args.per_model_concurrency * len(models)) as pool:
        futures = {pool.submit(run_record, record): str(record["question_id"])
                   for record in pending}
        for future in as_completed(futures):
            task_id = futures[future]
            try:
                detail = future.result()
            except Exception as exc:
                failures.append(task_id)
                print(f"{task_id}: FAILED ({exc})", flush=True)
                continue
            detail["judge_evidence_limit"] = evidence_limit
            details[:] = [item for item in details if str(item["question_id"]) != task_id]
            details.append(detail)
            save_results()
            done += 1
            print(f"[{done}/{len(records)}] {task_id}: selected Code {detail['selected_idx']} "
                  f"from {len(detail['clusters'])} clusters; API calls {detail['api_calls']}", flush=True)
    if not pending:
        save_results()
    if failures:
        raise SystemExit(f"{len(failures)} task(s) failed; rerun the same command to resume")


if __name__ == "__main__":
    main()
