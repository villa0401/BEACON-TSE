"""Independent testcase judgment over standardized frozen evidence only."""
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import time

from filelock import AsyncFileLock
from experiment_config import digest, read_json, save_json
from model_api import chat_completion_request_kwargs
from deepseek_official_api import deepseek_official_api_key
from beacon.frozen_evidence import validate_evidence

ITJ_VERSION = "itj-multiselect-v1"
CODE_VERSION = "itj-tied-code-v2"
ITJ_SYSTEM = """Judge one test input for the supplied programming problem.
Independently derive or verify what outputs are valid for this input. Observed
outputs are untrusted and none is guaranteed correct. No program identity,
source code or vote counts are provided. Select ALL observed output options
you judge correct; different valid outputs may coexist. Do not rank programs.
Return one JSON object:
{"status":"DECIDED|UNCERTAIN|NEITHER", "valid_output_ids":["O1"],
 "expected_output":null, "reason":"brief justification"}.
DECIDED requires at least one supplied option ID. UNCERTAIN means you cannot
determine correctness. NEITHER means you judge every supplied option incorrect.
For UNCERTAIN and NEITHER use an empty ID list. expected_output is optional
diagnostic information; it is not a programmatically checked answer."""
CODE_SYSTEM = """Resolve a tie among ONLY the supplied candidate programs.
Analyze their source code against the problem specification and the included
discriminating test inputs and observed execution outputs. Execution outputs
are untrusted observations, not correctness labels.
Do not infer, review, challenge, or reconstruct any prior oracle decisions,
scores, rankings, or votes. None are provided. If no discriminating tests
are supplied, reason from the problem and the tied programs' source code.
Choose ONLY a candidate_id in the supplied tied candidate list.
Do not invent candidates or conduct a multi-round debate. Return one JSON
object: {"selected_candidate_id":1, "reason":"brief code-based justification"}."""


def json_object(text, field):
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except ValueError:
            continue
        if isinstance(value, dict) and field in value:
            return value
    raise ValueError(f"No JSON object with {field}")


def parse_test_judgment(text, allowed):
    data = {}
    try:
        data = json_object(text, "status")
        status, ids = data["status"], data.get("valid_output_ids")
        if status not in ("DECIDED", "UNCERTAIN", "NEITHER") or not isinstance(ids, list):
            raise ValueError("Invalid status or valid_output_ids")
        if any(not isinstance(i, str) or i not in allowed for i in ids):
            raise ValueError("Unknown output option")
        if (status == "DECIDED") != bool(ids):
            raise ValueError("Status contradicts selected options")
        return {"status": status, "valid_output_ids": list(dict.fromkeys(ids)),
                "expected_output": data.get("expected_output"), "reason": data.get("reason", ""),
                "parse_error": None}
    except ValueError as exc:
        return {"status": "UNCERTAIN", "valid_output_ids": [],
                "expected_output": data.get("expected_output"), "reason": data.get("reason", ""),
                "parse_error": str(exc)}


def parse_code_judgment(text, tied_ids):
    try:
        data = json_object(text, "selected_candidate_id")
        selected = data["selected_candidate_id"]
        if type(selected) is not int or selected not in tied_ids:
            raise ValueError("Code-Aware selection is outside the tied candidates")
        return {"selected_candidate_id": selected, "reason": data.get("reason", ""), "parse_error": None}
    except ValueError as exc:
        return {"selected_candidate_id": tied_ids[0], "reason": "first_tied_representative",
                "parse_error": str(exc)}


def testcase_messages(record, case):
    # Explicit fields prevent legacy_selection, candidate IDs and cluster sizes
    # from leaking into an independent testcase judgment.
    payload = {"problem": record["problem"], "test_input": case["input"],
               "output_options": case["output_options"]}
    return [{"role": "system", "content": ITJ_SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def code_messages(record, tied_ids):
    # Stage 2 is isolated from stage-1 judgments, scores, and non-tied programs.
    tied_set = set(tied_ids)
    candidates = [{"candidate_id": rep["candidate_id"], "code": rep["code"]}
                  for rep in record["representatives"] if rep["candidate_id"] in tied_set]
    tests = []
    for case in record["testcases"]:
        tied_outputs = {str(i): case["representative_outputs"][str(i)] for i in tied_ids}
        # Only tests that distinguish at least two tied candidates are relevant.
        if len(set(tied_outputs.values())) < 2:
            continue
        tests.append({
            "testcase_id": case["testcase_id"],
            "input": case["input"],
            "tied_candidate_outputs": tied_outputs,
        })
    payload = {"problem": record["problem"], "tied_candidates": candidates, "testcases": tests}
    return [{"role": "system", "content": CODE_SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def score_and_select(record, results):
    ids = [rep["candidate_id"] for rep in record["representatives"]]
    scores = dict.fromkeys(ids, 0)
    for case, result in zip(record["testcases"], results):
        judgment = result["judgment"]
        if judgment["status"] != "DECIDED":
            continue
        matched = {cid for option in judgment["valid_output_ids"] for cid in case["option_mapping"][option]}
        for cid in matched:
            scores[cid] += 1
    top = max(scores.values())
    tied = [cid for cid in ids if scores[cid] == top]
    if top == 0:
        return scores, ids[0], [], "zero_score_fallback"
    return scores, tied[0], tied if len(tied) > 1 else [], "positive_tie" if len(tied) > 1 else "unique_top_score"


def now():
    return datetime.now(timezone.utc).isoformat()


class JudgeConfigurationError(ValueError):
    pass


def resolve_api_base_url(data, overrides=None):
    """CLI override > runtime environment > frozen Judge defaults > original snapshot > SDK default."""
    override = (overrides or {}).get("api_base_url")
    if override:
        return override
    environment = os.getenv("CODE_MUTATION_API_BASE_URL") or os.getenv("API_BASE_URL")
    if environment:
        return environment
    defaults = data.get("judge_defaults") or {}
    frozen = defaults.get("api_base_url")
    if frozen:
        return frozen
    original = (data.get("source_manifest") or {}).get("configuration") or {}
    return original.get("API_BASE_URL") or "https://api.openai.com/v1"


def is_account_quota_exhausted(exc):
    """Distinguish account/token-credit exhaustion from temporary rate limits."""
    status = getattr(exc, "status_code", None)
    raw = str(exc).lower()
    code = str(getattr(exc, "code", "") or "").lower()
    definite = (
        "insufficient_quota", "billing_hard_limit", "out of credits",
        "credit balance", "insufficient balance", "balance insufficient",
        "余额不足", "账户余额", "充值", "quota_exhausted",
        "tokens quota exhausted", "token quota exhausted", "token quota is not enough",
        "token remain quota", "token balance", "no available credits",
    )
    if any(x in raw or x in code for x in definite):
        return True
    if status == 402:
        return True
    if status in (403, 429) and ("quota" in raw or "billing" in raw) and "rate limit" not in raw:
        return True
    return False


class JudgeQuotaExhausted(RuntimeError):
    """Account or purchased-token quota exhausted: abort all groups immediately."""


class JudgeTokenBudgetExhausted(RuntimeError):
    """Single request reached the completion token budget; skip this testcase."""


class JudgePromptRejected(RuntimeError):
    """A previously rejected prompt remains terminal unless retry is explicit."""


def is_invalid_prompt_error(exc):
    """Only intermittent 400 invalid_prompt deserves the extended retry budget."""
    if getattr(exc, "status_code", None) != 400:
        return False
    raw = str(exc).lower()
    return "invalid_prompt" in raw or "flagged as potentially violating" in raw


class RequestCache:
    """Persist each returned attempt; only saved nonempty replies are complete."""
    def __init__(self, directory, settings, requester=None, concurrency=16, retries=5,
                 invalid_prompt_max_attempts=8, stop_on_length=False, fail_fast_quota=False,
                 retry_terminal_rejections=False, defer_policy_rejections=False):
        self.directory, self.settings = Path(directory), settings
        self.requester, self.client = requester, None
        self.limit, self.retries = asyncio.Semaphore(concurrency), retries
        self.invalid_prompt_max_attempts = invalid_prompt_max_attempts
        self.stop_on_length = stop_on_length
        self.fail_fast_quota = fail_fast_quota
        self.retry_terminal_rejections = retry_terminal_rejections
        self.defer_policy_rejections = defer_policy_rejections
        self.quota_seen = False
        self.inflight = {}
        self.stats = {"api_attempts": 0, "nonempty_responses": 0, "cache_hits": 0,
                      "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
                      "responses_without_usage": 0}

    async def request(self, kwargs):
        if self.requester is not None:
            return await self.requester(**kwargs)
        if self.client is None:
            from openai import AsyncOpenAI
            key = (deepseek_official_api_key(self.settings["api_base_url"])
                   or os.getenv("CODE_MUTATION_API_KEY") or os.getenv("API_KEY_DEBATE"))
            if not key:
                raise JudgeConfigurationError("Set DEEPSEEK_API_KEY for official DeepSeek, otherwise CODE_MUTATION_API_KEY or API_KEY_DEBATE")
            self.client = AsyncOpenAI(api_key=key, base_url=self.settings["api_base_url"], max_retries=0)
        response = await self.client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        usage = response.usage
        usage_info = None
        if usage:
            usage_info = {"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens}
            details = getattr(usage, "completion_tokens_details", None)
            reasoning_tokens = getattr(details, "reasoning_tokens", None)
            if reasoning_tokens is not None:
                usage_info["reasoning_tokens"] = reasoning_tokens
        return {"raw_response": content or "", "finish_reason": response.choices[0].finish_reason,
                "usage": usage_info}

    async def ask(self, stage, messages, parser):
        kwargs = chat_completion_request_kwargs(
            self.settings["model"], messages, self.settings["temperature"],
            self.settings["max_tokens"], self.settings["timeout"],
        )
        request = {"stage": stage, "api_base_url": self.settings["api_base_url"], "kwargs": kwargs}
        key = digest(request)
        if key in self.inflight:
            result = await self.inflight[key]
            self.stats["cache_hits"] += 1
            return {**result, "cache_hit": True}
        task = asyncio.create_task(self._ask(stage, key, request, parser))
        self.inflight[key] = task
        return await task

    async def _ask(self, stage, key, request, parser):
        path = self.directory / stage / f"{key}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        # OS-backed lock: concurrent independent processes cannot both call
        # the paid API for the same key. The lock is released on process death.
        async with AsyncFileLock(str(path) + ".lock", timeout=3600):
            return await self._ask_locked(stage, key, request, parser, path)

    async def _ask_locked(self, stage, key, request, parser, path):
        cached = read_json(path) if path.exists() else {"request": request, "attempts": [], "completed": False}
        if cached.get("request") != request:
            raise ValueError(f"Cache request differs: {path}")

        def result(cache_hit):
            usage = {name: sum((a.get("usage") or {}).get(name, 0) or 0 for a in cached["attempts"])
                     for name in ("prompt_tokens", "completion_tokens")}
            return {"cache_key": key, "cache_file": str(path.resolve()), "cache_hit": cache_hit,
                    "judgment": cached["judgment"], "raw_response": cached["raw_response"],
                    "recorded_usage": usage, "recorded_attempts": len(cached["attempts"]),
                    "recorded_request_seconds": sum(a["elapsed_seconds"] for a in cached["attempts"])}

        if cached.get("completed"):
            self.stats["cache_hits"] += 1
            return result(True)
        # In Code+Testcases ablation, a provider-invalid_prompt is deferred until an
        # explicitly requested policy retry. Historical failed cache attempts are
        # respected without paying for eight more identical requests.
        if self.defer_policy_rejections:
            previous_reject = (cached.get("terminal_failure") == "400_invalid_prompt"
                               or bool(cached.get("attempts") and
                                       cached["attempts"][-1].get("retry_class") == "400_invalid_prompt"))
            if previous_reject and not self.retry_terminal_rejections:
                if cached.get("terminal_failure") != "400_invalid_prompt":
                    cached["terminal_failure"] = "400_invalid_prompt"
                    save_json(path, cached)
                raise JudgePromptRejected(f"Deferred provider 400_invalid_prompt; cache={key}")
            if previous_reject and self.retry_terminal_rejections:
                cached.pop("terminal_failure", None)
        # Never resend a permanently truncated/rejected request on a restart.
        # The frozen request key prevents accidental cross-prompt suppression.
        terminal = cached.get("terminal_failure")
        if self.stop_on_length and terminal == "length":
            raise JudgeTokenBudgetExhausted(
                f"Previously exhausted completion token budget; cache={key}")
        if self.stop_on_length and terminal == "400_invalid_prompt":
            if not self.retry_terminal_rejections:
                raise JudgePromptRejected(
                    f"Previously rejected by provider (400 invalid_prompt); cache={key}")
            # Only a deliberate --retry-pending may clear the terminal marker.
            # Preserve all previous failed attempts for audit and cost accounting.
            cached.pop("terminal_failure", None)
        for attempt_number in range(max(self.retries, self.invalid_prompt_max_attempts)):
            started = time.monotonic()
            attempt = {"started_at": now()}
            retry_delay = 0
            max_attempts = self.retries
            terminal_error = None
            try:
                async with self.limit:
                    if self.fail_fast_quota and self.quota_seen:
                        raise JudgeQuotaExhausted("Account quota exhausted in a parallel Judge request")
                    self.stats["api_attempts"] += 1
                    response = await self.request(request["kwargs"])
                raw = response.get("raw_response") or ""
                attempt.update(response)
                usage = response.get("usage")
                if usage is None:
                    self.stats["responses_without_usage"] += 1
                else:
                    for name in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
                        self.stats[name] += usage.get(name, 0) or 0
                if self.stop_on_length and response.get("finish_reason") == "length":
                    # Even a nonempty partial JSON must not be treated as a
                    # complete judgment; otherwise it can silently bias scores.
                    attempt["error"] = "completion_token_budget_exhausted"
                    cached["terminal_failure"] = "length"
                    terminal_error = JudgeTokenBudgetExhausted(
                        f"Completion token limit {self.settings['max_tokens']} reached; cache={key}")
                    print(f"ITJ_TEST_BUDGET_EXHAUSTED key={key} "
                          f"completion_tokens={(usage or {}).get('completion_tokens')}",
                          flush=True)
                elif isinstance(raw, str) and raw.strip():
                    self.stats["nonempty_responses"] += 1
                    cached.update(completed=True, raw_response=raw, judgment=parser(raw))
                else:
                    attempt["error"] = "empty_response"
            except JudgeConfigurationError:
                raise
            except JudgeQuotaExhausted:
                raise
            except Exception as exc:
                if self.fail_fast_quota and is_account_quota_exhausted(exc):
                    self.quota_seen = True
                    attempt.update(error_type=type(exc).__name__, error=str(exc)[:1500],
                                   retry_class="account_quota_exhausted")
                    terminal_error = JudgeQuotaExhausted(
                        f"Provider quota/credit balance exhausted; cache={key}: {str(exc)[:400]}")
                    print(f"ITJ_QUOTA_EXHAUSTED key={key} aborting experiment",flush=True)
                    policy_reject = False
                else:
                    policy_reject = is_invalid_prompt_error(exc)
                attempt.update(error_type=type(exc).__name__, error=str(exc))
                if terminal_error is not None:
                    max_attempts = 1
                elif policy_reject:
                    attempt["retry_class"] = "400_invalid_prompt"
                    if self.defer_policy_rejections:
                        # Permanent for this pass; no automatic attempts after a policy refusal.
                        cached["terminal_failure"] = "400_invalid_prompt"
                        terminal_error = JudgePromptRejected(
                            f"Deferred provider 400_invalid_prompt; cache={key}")
                        max_attempts = 1
                        print(f"ITJ_POLICY_DEFERRED key={key} attempted_once", flush=True)
                    else:
                        max_attempts = self.invalid_prompt_max_attempts
                        # Preserve the existing Full ITJ retry policy.
                        retry_delay = min(2 ** (attempt_number + 1), 30) + random.uniform(0, 1)
                elif getattr(exc, "status_code", None) == 400:
                    attempt["retry_class"] = "400_non_retryable"
                    max_attempts = 1
                else:
                    retry_delay = 60 if getattr(exc, "status_code", None) == 429 else min(2 ** attempt_number, 30)
            attempt["elapsed_seconds"] = round(time.monotonic() - started, 4)
            cached["attempts"].append(attempt)
            # A returned nonempty reply and its completion marker are atomic.
            if terminal_error is not None:
                save_json(path, cached)
                raise terminal_error
            if (self.stop_on_length and attempt.get("retry_class") == "400_invalid_prompt"
                    and attempt_number + 1 >= max_attempts):
                cached["terminal_failure"] = "400_invalid_prompt"
            save_json(path, cached)
            if cached["completed"]:
                return result(False)
            if attempt_number + 1 >= max_attempts:
                break
            if retry_delay:
                await asyncio.sleep(retry_delay)
        raise RuntimeError(f"Request incomplete after {len(cached['attempts'])} recorded attempts; cache={key}")

    async def close(self):
        if self.client is not None:
            await self.client.close()


def validate_output_directory(output):
    output = Path(output)
    if any((output / name).exists() for name in ("candidates.json", "clusters.json", "config_snapshot.json")):
        raise ValueError("Judge outputs must not be written into a BEACON source directory")


async def run_judge(data, output, cache_dir, mode="itj", task_ids=None, overrides=None,
                    requester=None, concurrency=16, retries=5, invalid_prompt_max_attempts=8,
                    stop_on_length=False, fail_fast_quota=False,
                    retry_terminal_rejections=False):
    records = validate_evidence(data)
    if mode not in ("itj", "itj_code_aware"):
        raise ValueError("judge-mode must be itj or itj_code_aware")
    wanted = set(task_ids) if task_ids else {r["question_id"] for r in records}
    if not wanted <= {r["question_id"] for r in records}:
        raise ValueError("Requested tasks absent from frozen evidence")
    output = Path(output)
    validate_output_directory(output)
    settings = {"model": None, "temperature": 0.3, "max_tokens": 16384, "timeout": 300,
                **data.get("judge_defaults", {}), **(overrides or {})}
    settings["api_base_url"] = resolve_api_base_url(data, overrides)
    if (not settings["model"] or settings["max_tokens"] <= 0 or settings["timeout"] <= 0
            or concurrency < 1 or retries < 1 or invalid_prompt_max_attempts < 1):
        raise ValueError("Invalid Judge model or request limits")
    binding = {"schema": "beacon-itj-run-v1", "evidence_digest": digest(data), "judge_mode": mode,
               "request_settings": settings, "itj_prompt_version": ITJ_VERSION, "code_prompt_version": CODE_VERSION}
    config_path, logs_path = output / "run_config.json", output / "judge_logs.json"
    if config_path.exists():
        if read_json(config_path) != binding:
            raise ValueError("Judge sources/configuration changed; use another output directory")
    else:
        if any((output / name).exists() for name in ("selected_codes.json", "selected_codes_itj.json", "judge_logs.json")):
            raise ValueError("Existing results lack a Judge run configuration")
        save_json(config_path, binding)
    frozen_copy = output / "frozen_evidence.json"
    if frozen_copy.exists():
        if read_json(frozen_copy) != data:
            raise ValueError("Saved frozen evidence differs from this run")
    else:
        save_json(frozen_copy, data)
    saved = read_json(logs_path) if logs_path.exists() else []
    details = {r["question_id"]: r for r in saved}
    if len(details) != len(saved):
        raise ValueError("Duplicate Judge logs")
    by_id = {r["question_id"]: r for r in records}

    def publish():
        ordered = [details[qid] for qid in by_id if qid in details]
        save_json(logs_path, ordered)
        for name, field in (("selected_codes.json", "selected_candidate_id"),
                            ("selected_codes_itj.json", "itj_selected_candidate_id")):
            selected = []
            for detail in ordered:
                if not detail.get("completed"):
                    continue
                rep = next(rep for rep in by_id[detail["question_id"]]["representatives"]
                           if rep["candidate_id"] == detail[field])
                selected.append({"question_id": detail["question_id"], "code_list": [rep["code"]]})
            save_json(output / name, selected)

    store = RequestCache(cache_dir, settings, requester, concurrency, retries,
                         invalid_prompt_max_attempts=invalid_prompt_max_attempts,
                         stop_on_length=stop_on_length, fail_fast_quota=fail_fast_quota,
                         retry_terminal_rejections=retry_terminal_rejections)
    failures, skipped = [], 0
    started_at = now()
    try:
        for record in records:
            qid = record["question_id"]
            if qid not in wanted:
                continue
            if details.get(qid, {}).get("completed"):
                skipped += 1
                continue
            ids = [rep["candidate_id"] for rep in record["representatives"]]
            detail = {"question_id": qid, "completed": False, "testcase_judgments": [], "code_aware": None}
            details[qid] = detail
            if len(ids) == 1:
                detail.update(completed=True, selected_candidate_id=ids[0], itj_selected_candidate_id=ids[0],
                              scores={str(ids[0]): 0}, selection_reason="single_representative", tied_ids=[])
                publish()
                continue

            async def judge_case(case):
                if not case["output_options"]:
                    return {"testcase_id": case["testcase_id"], "cache_hit": False, "raw_response": None,
                            "judgment": {"status": "NO_NORMAL_OUTPUTS", "valid_output_ids": [],
                                         "expected_output": None, "reason": "no_normal_output_options", "parse_error": None}}
                allowed = {option["id"] for option in case["output_options"]}
                result = await store.ask(ITJ_VERSION, testcase_messages(record, case),
                                         lambda raw: parse_test_judgment(raw, allowed))
                return {"testcase_id": case["testcase_id"], **result}

            results = await asyncio.gather(*(judge_case(case) for case in record["testcases"]), return_exceptions=True)
            for result in results:
                if isinstance(result, (JudgeConfigurationError, JudgeQuotaExhausted)):
                    # Quota exhaustion is a fatal provider/account failure,
                    # never a task-level fallback.
                    raise result
            detail["testcase_judgments"] = [
                {"testcase_id": case["testcase_id"], "judgment": {"status": "PENDING", "valid_output_ids": []},
                 "error": str(result)} if isinstance(result, Exception) else result
                for case, result in zip(record["testcases"], results)]
            if any(isinstance(result, Exception) for result in results):
                failures.append(qid)
                publish()
                continue
            scores, base, tied, reason = score_and_select(record, results)
            detail.update(scores={str(i): value for i, value in scores.items()}, itj_selected_candidate_id=base,
                          selected_candidate_id=base, tied_ids=tied, selection_reason=reason)
            publish()  # retain the score-only decision before a possible interruption
            if mode == "itj_code_aware" and tied:
                try:
                    result = await store.ask(CODE_VERSION, code_messages(record, tied),
                                             lambda raw: parse_code_judgment(raw, tied))
                    detail["code_aware"] = result
                    detail["selected_candidate_id"] = result["judgment"]["selected_candidate_id"]
                    detail["selection_reason"] = "code_aware_fallback" if result["judgment"]["parse_error"] else "code_aware_selection"
                except JudgeConfigurationError:
                    raise
                except Exception as exc:
                    detail["code_aware"] = {"status": "PENDING", "error": str(exc)}
                    failures.append(qid)
                    publish()
                    continue
            detail["completed"] = True
            publish()
            print(f"JUDGE_COMPLETE {qid}: selected={detail['selected_candidate_id']} reason={detail['selection_reason']}", flush=True)
    finally:
        await store.close()
        # Rebuild exports from saved complete decisions, including when a prior
        # process stopped after saving logs but before saving selected_codes.
        publish()
        history_path = output / "run_log.json"
        history = read_json(history_path) if history_path.exists() else []
        pending = [qid for qid in by_id if qid in wanted and not details.get(qid, {}).get("completed")]
        history.append({"started_at": started_at, "finished_at": now(), "concurrency": concurrency,
                        "invalid_prompt_max_attempts": invalid_prompt_max_attempts,
                        **store.stats, "already_complete": skipped, "pending_task_ids": pending})
        save_json(history_path, history)
    summary = {**store.stats, "requested_tasks": len(wanted), "already_complete": skipped,
               "complete_tasks": sum(bool(details.get(qid, {}).get("completed")) for qid in wanted),
               "pending_task_ids": failures}
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary
