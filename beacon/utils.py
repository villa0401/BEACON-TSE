"""
General utility functions

- safe_replace(): atomic file replacement with retry (Windows-safe)
- llm_call(): async LLM wrapper with rate-limit / empty-response retry
- llm_call_raw(): lightweight wrapper that only handles rate limits
- TokenCounter: process-global token accumulator (singleton)
- RunLogger: per-question × per-stage timing and token logger (run_log.json)
"""

import os
import time
import asyncio
import json
from contextvars import ContextVar
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from model_api import chat_completion_request_kwargs

API_LIMIT = asyncio.Semaphore(int(os.getenv("API_MAX_CONCURRENCY", "50")))


def trace_generation_usage(model, label, response, elapsed):
    """Log provider-reported usage without saving reasoning text or changing billing counters."""
    if os.getenv("BEACON_GENERATION_TRACE_USAGE") != "1":
        return
    usage = getattr(response, "usage", None)
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = getattr(details, "reasoning_tokens", None)
    content = getattr(response.choices[0].message, "content", None)
    reasoning_content = getattr(response.choices[0].message, "reasoning_content", None)
    print(
        f"[generation_usage] model={model} label={label} "
        f"seconds={elapsed:.2f} prompt={getattr(usage, 'prompt_tokens', None)} "
        f"completion={getattr(usage, 'completion_tokens', None)} "
        f"reasoning={reasoning} reasoning_content_present={bool(reasoning_content)} "
        f"visible_chars={len(content or '')} "
        f"finish={response.choices[0].finish_reason}",
        flush=True,
    )


def safe_replace(src: str, dst: str, max_retries: int = 5, base_delay: float = 0.5):
    """
    Drop-in replacement for os.replace() with exponential-backoff retry
    on PermissionError (common on Windows when another process holds the file).
    """
    for attempt in range(max_retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == max_retries - 1:
                raise
            delay = base_delay * (2**attempt)
            print(
                f"[safe_replace] PermissionError, retrying in {delay:.1f}s... ({attempt + 1}/{max_retries})"
            )
            time.sleep(delay)


class TokenCounter:
    """
    Process-global singleton that accumulates token usage across all LLM calls.
    Uses a snapshot/delta pattern to measure per-question token increments.
    """

    _prompt: int = 0
    _completion: int = 0
    _current = ContextVar("beacon_token_counter", default=None)

    @classmethod
    def add(cls, prompt: int, completion: int):
        cls._prompt += prompt
        cls._completion += completion
        current = cls._current.get()
        if current is not None:
            current["prompt_tokens"] += prompt
            current["completion_tokens"] += completion

    @classmethod
    def snapshot(cls) -> dict:
        current = {"prompt_tokens": 0, "completion_tokens": 0}
        cls._current.set(current)
        return current

    @classmethod
    def delta(cls, snap: dict) -> dict:
        return dict(snap)


class JudgeOutputBudgetExhausted(RuntimeError):
    """The API consumed its completion budget without a usable Judge message."""


async def llm_call(
    client,
    model: str,
    messages: list,
    temperature: float = 0.7,
    max_tokens: int = None,
    timeout: int = 120,
    max_retries: int = 5,
    rate_limit_wait: float = 60.0,
    label: str = "",
):
    """
    Async LLM call with automatic retry handling:
    - 429 RateLimitError: wait rate_limit_wait seconds then retry
    - Empty response: retry immediately
    - Other exceptions: short exponential backoff
    Accumulates token usage into TokenCounter on success.
    """
    kwargs = chat_completion_request_kwargs(
        model, messages, temperature, max_tokens, timeout,
    )

    last_exc = None
    for attempt in range(max_retries):
        try:
            started = time.monotonic()
            if os.getenv("BEACON_JUDGE_TRACE_ATTEMPTS") == "1":
                print(
                    f"[judge_request_start] {label} attempt={attempt + 1}/{max_retries} "
                    f"max_tokens={max_tokens} timeout={timeout}", flush=True
                )
            async with API_LIMIT:
                response = await client.chat.completions.create(**kwargs)
            trace_generation_usage(model, label, response, time.monotonic() - started)
            content = response.choices[0].message.content
            if os.getenv("BEACON_JUDGE_TRACE_ATTEMPTS") == "1":
                usage = getattr(response, "usage", None)
                print(
                    f"[judge_request_done] {label} attempt={attempt + 1}/{max_retries} "
                    f"seconds={time.monotonic()-started:.1f} "
                    f"finish_reason={getattr(response.choices[0], 'finish_reason', None)} "
                    f"output_chars={len(content or '')} "
                    f"prompt_tokens={getattr(usage, 'prompt_tokens', None)} "
                    f"completion_tokens={getattr(usage, 'completion_tokens', None)}", flush=True
                )
            # Accumulate token usage (even for empty responses — cost was incurred)
            if response.usage:
                TokenCounter.add(
                    response.usage.prompt_tokens,
                    response.usage.completion_tokens,
                )
            finish_reason = getattr(response.choices[0], "finish_reason", None)
            completion_tokens = response.usage.completion_tokens if response.usage else None
            # Abort this question on any truncated generation, including a
            # nonempty partial body; no additional paid attempts are justified.
            if finish_reason == "length" and os.getenv("BEACON_JUDGE_STOP_ON_LENGTH") == "1":
                print(
                    f"[judge_budget_exhausted] {label} max_tokens={max_tokens} "
                    f"completion_tokens={completion_tokens} "
                    f"response_chars={len(content or '')}; skipping this Judge",
                    flush=True,
                )
                raise JudgeOutputBudgetExhausted(
                    f"{label}: completion budget exhausted "
                    f"(max_tokens={max_tokens}, completion_tokens={completion_tokens})"
                )
            if content is not None and content.strip():
                return content
            # Empty response — retry without extra delay
            reasoning_content = getattr(response.choices[0].message, "reasoning_content", None)
            print(
                f"[llm_call]{' ' + label if label else ''} empty response, retrying ({attempt + 1}/{max_retries}); "
                f"finish_reason={finish_reason}, completion_tokens={completion_tokens}, "
                f"reasoning_content_present={bool(reasoning_content)}"
            )
            continue

        except JudgeOutputBudgetExhausted:
            raise
        except Exception as e:
            last_exc = e
            err_str = str(e).lower()
            if (os.getenv("BEACON_JUDGE_QUOTA_FAIL_FAST") == "1"
                    and ("insufficient_quota" in err_str or "user quota is not enough" in err_str)):
                raise RuntimeError(f"OpenLux insufficient quota; abort without retry: {e}") from e
            is_rate_limit = (
                "rate" in err_str
                or "429" in err_str
                or "rate_limit" in type(e).__name__.lower()
                or "ratelimit" in type(e).__name__.lower()
            )

            if is_rate_limit:
                print(
                    f"[llm_call]{' ' + label if label else ''} rate limited, waiting {rate_limit_wait}s... ({attempt + 1}/{max_retries})"
                )
                await asyncio.sleep(rate_limit_wait)
            else:
                delay = min(2**attempt, 30)
                print(
                    f"[llm_call]{' ' + label if label else ''} error: {e}, retrying in {delay}s ({attempt + 1}/{max_retries})"
                )
                await asyncio.sleep(delay)

    # All retries exhausted
    if last_exc:
        raise last_exc
    return None


async def llm_call_raw(
    client,
    model: str,
    messages: list,
    temperature: float = 0.7,
    max_tokens: int = None,
    timeout: int = 120,
    rate_limit_retries: int = 3,
    rate_limit_wait: float = 60.0,
    label: str = "",
):
    """
    Lightweight LLM call wrapper: handles only 429 RateLimitError.
    Intended for callers that have their own retry / feedback logic.
    Non-rate-limit exceptions are re-raised immediately.
    """
    kwargs = chat_completion_request_kwargs(
        model, messages, temperature, max_tokens, timeout
    )

    for attempt in range(rate_limit_retries + 1):
        try:
            started = time.monotonic()
            async with API_LIMIT:
                response = await client.chat.completions.create(**kwargs)
            trace_generation_usage(model, label, response, time.monotonic() - started)
            if response.usage:
                TokenCounter.add(
                    response.usage.prompt_tokens,
                    response.usage.completion_tokens,
                )
            return response.choices[0].message.content
        except Exception as e:
            err_str = str(e).lower()
            is_rate_limit = (
                "rate" in err_str
                or "429" in err_str
                or "rate_limit" in type(e).__name__.lower()
                or "ratelimit" in type(e).__name__.lower()
            )
            if is_rate_limit and attempt < rate_limit_retries:
                print(
                    f"[llm_call_raw]{' ' + label if label else ''} rate limited, waiting {rate_limit_wait}s... ({attempt + 1}/{rate_limit_retries})"
                )
                await asyncio.sleep(rate_limit_wait)
            else:
                raise


# ──────────────────────────────────────────────
#  RunLogger:  + token
# ──────────────────────────────────────────────

_STAGES = ("stage1_codegen", "stage2_testcase", "stage3_debate")


class RunLogger:
    """
     ×  token ， runs/{exp}/run_log.json。

    （upsert ，）。

    （ main() ）：
        logger = RunLogger(output_dir)

        snap_t = time.time()
        snap_tok = TokenCounter.snapshot()
        # ...  ...
        logger.log_question(qid, "stage1_codegen", time.time() - snap_t, TokenCounter.delta(snap_tok))

    ：
    {
      "summary": {
        "total_questions": 50,
        "stage1_codegen":  {"wall_time_sec": ..., "prompt_tokens": ..., "completion_tokens": ...},
        "stage2_testcase": {...},
        "stage3_debate":   {...},
        "total":           {"wall_time_sec": ..., "prompt_tokens": ..., "completion_tokens": ...}
      },
      "questions": {
        "abc319_e": {
          "stage1_codegen":  {"wall_time_sec": ..., "prompt_tokens": ..., "completion_tokens": ...},
          "stage2_testcase": {...},
          "stage3_debate":   {...},
          "total":           {"wall_time_sec": ..., "prompt_tokens": ..., "completion_tokens": ...}
        }
      }
    }
    """

    def __init__(self, output_dir: str, log_filename: str = "run_log.json"):
        if os.getenv("EXPERIMENT_LOG_DIR"):
            output_dir = os.path.join(os.environ["EXPERIMENT_LOG_DIR"], "metrics", "beacon")
            os.makedirs(output_dir, exist_ok=True)
        self.log_path = os.path.join(output_dir, log_filename)
        self._data = self._load()

    def _load(self) -> dict:
        if os.path.exists(self.log_path):
            try:
                with open(self.log_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                pass
        return {"summary": {}, "questions": {}}

    def _save(self):
        tmp = self.log_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)
        safe_replace(tmp, self.log_path)

    def _recompute_summary(self):
        """ questions  summary，。"""
        questions = self._data["questions"]
        agg = {
            s: {"wall_time_sec": 0.0, "prompt_tokens": 0, "completion_tokens": 0}
            for s in _STAGES
        }

        for qdata in questions.values():
            for stage in _STAGES:
                if stage in qdata:
                    agg[stage]["wall_time_sec"] += qdata[stage].get(
                        "wall_time_sec", 0.0
                    )
                    agg[stage]["prompt_tokens"] += qdata[stage].get("prompt_tokens", 0)
                    agg[stage]["completion_tokens"] += qdata[stage].get(
                        "completion_tokens", 0
                    )

        total = {
            "wall_time_sec": sum(agg[s]["wall_time_sec"] for s in _STAGES),
            "prompt_tokens": sum(agg[s]["prompt_tokens"] for s in _STAGES),
            "completion_tokens": sum(agg[s]["completion_tokens"] for s in _STAGES),
        }

        # （）
        stage_counts = {
            s: sum(1 for q in questions.values() if s in q) for s in _STAGES
        }
        total_questions = max(stage_counts.values()) if stage_counts else 0

        self._data["summary"] = {
            "total_questions": total_questions,
            **{s: agg[s] for s in _STAGES},
            "total": total,
        }

    def log_question(
        self,
        question_id: str,
        stage: str,
        wall_time_sec: float,
        token_delta: dict,
    ):
        """
         token，upsert 。

        :
            question_id:  ID
            stage: "stage1_codegen" | "stage2_testcase" | "stage3_debate"
            wall_time_sec: （）
            token_delta: TokenCounter.delta(snap)
                         {"prompt_tokens": N, "completion_tokens": M}
        """
        questions = self._data["questions"]
        if question_id not in questions:
            questions[question_id] = {}

        questions[question_id][stage] = {
            "wall_time_sec": round(wall_time_sec, 3),
            "prompt_tokens": token_delta.get("prompt_tokens", 0),
            "completion_tokens": token_delta.get("completion_tokens", 0),
        }

        #  total
        q = questions[question_id]
        q["total"] = {
            "wall_time_sec": round(
                sum(q[s]["wall_time_sec"] for s in _STAGES if s in q), 3
            ),
            "prompt_tokens": sum(q[s]["prompt_tokens"] for s in _STAGES if s in q),
            "completion_tokens": sum(
                q[s]["completion_tokens"] for s in _STAGES if s in q
            ),
        }

        self._recompute_summary()
        self._save()
        print(
            f"[RunLogger] {question_id} | {stage} | "
            f"{wall_time_sec:.1f}s | "
            f"prompt={token_delta.get('prompt_tokens', 0)} "
            f"completion={token_delta.get('completion_tokens', 0)}"
        )

    def log_question_raw(
        self,
        question_id: str,
        stage: str,
        data: dict,
    ):
        """
         stage ， TokenCounter。
        Used to copy stage1 logs into another run log structure.

        :
            question_id:  ID
            stage: "stage1_codegen" | "stage2_testcase" | "stage3_debate"
            data: {"wall_time_sec": ..., "prompt_tokens": ..., "completion_tokens": ...}
        """
        questions = self._data["questions"]
        if question_id not in questions:
            questions[question_id] = {}

        questions[question_id][stage] = {
            "wall_time_sec": round(float(data.get("wall_time_sec", 0.0)), 3),
            "prompt_tokens": int(data.get("prompt_tokens", 0)),
            "completion_tokens": int(data.get("completion_tokens", 0)),
        }

        #  total
        q = questions[question_id]
        q["total"] = {
            "wall_time_sec": round(
                sum(q[s]["wall_time_sec"] for s in _STAGES if s in q), 3
            ),
            "prompt_tokens": sum(q[s]["prompt_tokens"] for s in _STAGES if s in q),
            "completion_tokens": sum(
                q[s]["completion_tokens"] for s in _STAGES if s in q
            ),
        }

        self._recompute_summary()
        self._save()
