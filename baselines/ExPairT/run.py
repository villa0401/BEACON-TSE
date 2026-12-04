"""Run ExPairT-LLM selection on an existing candidate pool; never generate code."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import sys
from threading import BoundedSemaphore
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from baselines.ExPairT.core import Incomplete, PROTOCOL, parse_inputs, select
from experiment_config import candidate_identity, digest, ensure_manifest, file_digest, read_json, save_json
from model_api import chat_completion_request_kwargs


FUNCTION_MAP = ROOT / "baselines" / "S" / "lcb_function_names_v6.json"


def api_settings():
    base = os.getenv("CODE_MUTATION_API_BASE_URL") or os.getenv("API_BASE_URL")
    key = (os.getenv("CODE_MUTATION_API_KEY") or os.getenv("API_KEY_GEN")
           or os.getenv("OPENAI_API_KEY"))
    return base or "https://api.openai.com/v1", key


def function_names():
    return read_json(FUNCTION_MAP)


def execution(code, inputs, function_name, timeout=5.0):
    # S*'s isolated child-process executor has no import-time API dependencies.
    from baselines.S.run import execute
    return [execute(code, inp, function_name, timeout) for inp in inputs]


def known_usage(attempts):
    """Unknown response/failed-transport usage is not silently counted as zero."""
    received = [a for a in attempts if "response" in a]
    usages = [a["response"].get("usage") or {} for a in received]
    result = {"transport_attempts": len(attempts), "responses": len(received),
              "failed_transport_attempts": len(attempts) - len(received),
              "usage_missing_responses": sum(not u for u in usages)}
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        values = [u.get(field) for u in usages]
        result["known_" + field] = sum(v for v in values if isinstance(v, int))
        result[field] = (sum(values) if attempts and len(received) == len(attempts)
                         and all(isinstance(v, int) for v in values) else None)
    result["request_seconds"] = round(sum(a["elapsed_seconds"] for a in attempts), 3)
    return result


class ChatClient:
    """One explicit transport retry layer, with request-level response checkpoints."""

    def __init__(self, directory, model, base_url, api_key, function_name=None,
                 timeout=180.0, limits=None):
        self.directory, self.model = Path(directory), model
        self.base_url, self.api_key = base_url.rstrip("/"), api_key
        self.function_name, self.timeout = function_name, timeout
        self.limits = limits
        self.cache_hits = 0

    def response_content(self, stage, payload):
        content = payload["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if not isinstance(content, str) or not content.strip():
            raise Incomplete("empty_api_response")
        if stage == "initial":
            try:
                usable = parse_inputs(content, self.function_name)
            except (TypeError, ValueError) as exc:
                raise Incomplete("unparseable_initial_inputs") from exc
            if not usable:
                raise Incomplete("no_usable_initial_inputs")
        return content

    def ask(self, stage, key, prompt, temperature):
        kwargs = chat_completion_request_kwargs(
            self.model, [{"role": "user", "content": prompt}],
            temperature, 16384, self.timeout,
        )
        kwargs.pop("timeout")
        if temperature is None:
            kwargs.pop("temperature", None)
        request_digest = digest(kwargs)
        cache = self.directory / "requests" / (key + ".json")
        if cache.exists():
            entry = read_json(cache)
            if entry["request_digest"] != request_digest:
                raise ValueError("Cached request changed; use a new state directory")
            payload = read_json(self.directory / "attempts" / entry["attempt_file"])
            self.cache_hits += 1
            if entry.get("terminal_reason"):
                raise Incomplete(entry["terminal_reason"])
            return payload["content"]
        if not self.api_key:
            raise Incomplete("missing_api_key")
        request = Request(self.base_url + "/chat/completions",
                          data=json.dumps(kwargs).encode("utf-8"),
                          headers={"Authorization": "Bearer " + self.api_key,
                                   "Content-Type": "application/json"})
        for attempt in range(5):
            started = time.monotonic()
            entry = {"stage": stage, "key": key, "request": kwargs,
                     "request_digest": request_digest, "started_at": time.time()}
            retry = False
            try:
                with self.limits if self.limits is not None else nullcontext():
                    with urlopen(request, timeout=self.timeout) as response:
                        payload = json.load(response)
                entry["response"] = payload
                entry["output_truncated"] = payload["choices"][0].get("finish_reason") == "length"
                entry["content"] = self.response_content(stage, payload)
            except HTTPError as exc:
                # Bounded, credential-redacted diagnostics; never save request headers.
                body = exc.read(16385)
                detail = body[:16384].decode("utf-8", errors="replace")
                detail = detail.replace(self.api_key, "[REDACTED]")
                detail = re.sub(r"(?i)Bearer\s+[^\s\"'<>]+", "Bearer [REDACTED]", detail)
                entry["error"] = {"type": type(exc).__name__, "status": exc.code,
                                  "body": detail, "body_truncated": len(body) > 16384,
                                  "request_bytes": len(request.data)}
                if exc.headers:
                    entry["error"]["request_id"] = (exc.headers.get("x-request-id")
                                                    or exc.headers.get("request-id"))
                retry = exc.code == 429 or exc.code >= 500
            except (URLError, TimeoutError, ConnectionError, OSError) as exc:
                entry["error"] = {"type": type(exc).__name__}
                retry = True
            except (Incomplete, KeyError, TypeError, ValueError) as exc:
                entry["error"] = {"type": type(exc).__name__,
                                  "reason": str(exc) if isinstance(exc, Incomplete) else "invalid_response"}
            entry["elapsed_seconds"] = round(time.monotonic() - started, 6)
            attempt_file = f"{key}_{uuid.uuid4().hex}.json"
            save_json(self.directory / "attempts" / attempt_file, entry)
            if "error" not in entry:
                save_json(cache, {"request_digest": request_digest, "attempt_file": attempt_file})
                return entry["content"]
            if not retry or attempt == 4:
                reason = entry["error"].get("reason", "api_request_failed")
                raise Incomplete(reason)
            time.sleep(60 if entry["error"].get("status") == 429 else 2 ** attempt)

    def usage(self):
        attempts = [read_json(p) for p in sorted((self.directory / "attempts").glob("*.json"))]
        result = known_usage(attempts)
        result["cache_hits_this_run"] = self.cache_hits
        result["by_stage"] = {s: known_usage([a for a in attempts if a["stage"] == s])
                              for s in ("initial", "membership", "equivalence")}
        return result


def task_directory(output, question_id):
    return Path(output) / "tasks" / digest(str(question_id))[:24]


def run_task(record, fn_name, output, model, base, key, api_timeout, timeout, limits):
    directory = task_directory(output, record["question_id"])
    result_path = directory / "result.json"
    if result_path.exists() and read_json(result_path).get("status") == "complete":
        return read_json(result_path)
    client = ChatClient(directory, model, base, key, fn_name, api_timeout, limits)
    trace = {"question_id": str(record["question_id"]), "function_name": fn_name,
             "candidate_digest": digest(record["code_list"]), "status": "incomplete"}
    started = time.monotonic()
    try:
        selected = select(record, fn_name, client.ask,
                          lambda code, inputs, fn: execution(code, inputs, fn, timeout), trace)
        trace["selected_code"] = record["code_list"][selected]
    except Incomplete as exc:
        trace.update(status="incomplete", reason=str(exc))
    trace["runtime_seconds_this_run"] = round(time.monotonic() - started, 3)
    trace["usage"] = client.usage()
    save_json(result_path, trace)
    return trace


def prepare(candidates, dataset, difficulty, model, output, task_ids=None,
            expected_k=None, timeout=5.0, api_timeout=180.0, base_url=None):
    identity = candidate_identity(candidates, dataset, difficulty, [model])
    records = read_json(candidates)["records"]
    ids = [str(r["question_id"]) for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate candidate task IDs")
    if task_ids is not None:
        if not task_ids or len(task_ids) != len(set(task_ids)) or set(task_ids) - set(ids):
            raise ValueError("Task list must be unique, nonempty and belong to the pool")
        records = [r for r in records if str(r["question_id"]) in set(task_ids)]
    if not records:
        raise ValueError("No tasks selected")
    names = function_names() if dataset == "lcb" else {}
    for record in records:
        qid, codes = str(record["question_id"]), record["code_list"]
        if dataset == "lcb" and qid not in names:
            raise ValueError(f"Unknown LCB I/O type: {qid}")
        if not isinstance(record["prompt"], str) or not codes or not all(isinstance(c, str) for c in codes):
            raise ValueError(f"Invalid candidate record: {qid}")
        if expected_k is not None and len(codes) != expected_k:
            raise ValueError(f"Expected K={expected_k} for {qid}, got {len(codes)}")
    base_url = base_url or api_settings()[0]
    config = {"protocol": PROTOCOL, "candidate_source": identity,
              "task_ids": [str(r["question_id"]) for r in records], "model": model,
              "candidate_counts": {str(r["question_id"]): len(r["code_list"]) for r in records},
              "initial_inputs": 5, "initial_temperature": 1.0, "membership_temperature": 0.3, "equivalence_temperature": None,
              "membership_prompt_limit_characters": 20000,
              "long_membership_policy": "return_Program_2_without_request",
              "max_tokens": 16384, "execution_timeout": timeout,
              "api_timeout": api_timeout, "max_transport_attempts": 5,
              "base_url": base_url.rstrip("/"),
              "implementation": {p.name: file_digest(p) for p in (
                  Path(__file__), Path(__file__).with_name("core.py"), ROOT / "model_api.py",
                  ROOT / "baselines" / "S" / "run.py")},
              "function_map_digest": file_digest(FUNCTION_MAP) if dataset == "lcb" else None}
    ensure_manifest(Path(output) / "run_config.json", config,
                    [Path(output) / "tasks", Path(output) / "selected_codes.json"])
    return records, names


def run_pool(candidates, dataset, difficulty, model, output, task_ids=None, expected_k=None,
             workers=2, api_concurrency=2, timeout=5.0, api_timeout=180.0,
             base_url=None, check_only=False):
    if min(workers, api_concurrency, timeout, api_timeout) <= 0:
        raise ValueError("Concurrency and timeouts must be positive")
    base, key = api_settings()
    base = base_url or base
    records, names = prepare(candidates, dataset, difficulty, model, output, task_ids,
                             expected_k, timeout, api_timeout, base)
    if check_only:
        print(f"EXPAIRT_READY {dataset}/{difficulty}/{model}: {len(records)} tasks", flush=True)
        return None
    limits = BoundedSemaphore(api_concurrency)
    results = {}
    def write_results():
        ordered = [results[str(r["question_id"])] for r in records if str(r["question_id"]) in results]
        selected = [{"question_id": r["question_id"], "code_list": [r["selected_code"]]}
                    for r in ordered if r["status"] == "complete"]
        save_json(Path(output) / "selected_codes.json", selected)
        summary = {"expected_tasks": len(records), "completed_tasks": len(selected),
                   "incomplete_tasks": [{"question_id": r["question_id"], "reason": r["reason"]}
                                        for r in ordered if r["status"] != "complete"],
                   "results_received": len(ordered), "costs": [
                       {"question_id": r["question_id"], **r["usage"]} for r in ordered]}
        save_json(Path(output) / "summary.json", summary)
        return summary
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_task, r, names.get(str(r["question_id"])), output,
                                   model, base, key, api_timeout, timeout, limits): r for r in records}
        for future in as_completed(futures):
            result = future.result()
            results[result["question_id"]] = result
            summary = write_results()
            print(f"EXPAIRT {dataset}/{difficulty}/{model} {result['question_id']}: "
                  f"{result['status']} ({summary['completed_tasks']}/{len(records)})", flush=True)
    return write_results()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--dataset", choices=("lcb", "codecontest"), required=True)
    parser.add_argument("--difficulty", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-ids", type=Path, help="JSON list of task IDs; omitted means full pool")
    parser.add_argument("--expected-k", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--api-concurrency", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--api-timeout", type=float, default=180.0)
    parser.add_argument("--base-url")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    values = vars(args)
    values["output"] = values.pop("output_dir")
    values["task_ids"] = read_json(args.task_ids) if args.task_ids else None
    summary = run_pool(**values)
    return 0 if summary is None or summary["completed_tasks"] == summary["expected_tasks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
