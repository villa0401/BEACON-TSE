"""
C3I 通用工具函数

- safe_replace(): Windows 安全的文件替换（带重试）
- llm_call(): 通用 LLM API 调用包装器（429 RateLimitError 长等待重试）
- llm_call_raw(): 轻量包装，只处理 rate limit
- TokenCounter: 进程内全局 token 累加器（单例）
- RunLogger: 每题 × 每阶段的运行时间和 token 日志，写入 run_log.json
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


# ──────────────────────────────────────────────
#  safe_replace: Windows 安全的 os.replace 替代
# ──────────────────────────────────────────────


def safe_replace(src: str, dst: str, max_retries: int = 5, base_delay: float = 0.5):
    """
    替代 os.replace()，在 Windows 上遇到 PermissionError 时自动重试。
    使用指数退避策略：0.5s, 1s, 2s, 4s, 8s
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


# ──────────────────────────────────────────────
#  TokenCounter: 进程内全局 token 累加器（单例）
# ──────────────────────────────────────────────


class TokenCounter:
    """
    进程内全局单例，自动累加所有 llm_call / llm_call_raw 的 token 消耗。
    使用快照（snapshot）/ 差值（delta）模式，支持每题统计增量。

    用法：
        snap = TokenCounter.snapshot()          # 题目开始前记录快照
        ...（LLM 调用自动累加）...
        delta = TokenCounter.delta(snap)        # 题目结束后取增量
        # delta = {"prompt_tokens": N, "completion_tokens": M}
    """

    _prompt: int = 0
    _completion: int = 0
    _current = ContextVar("baseline_token_counter", default=None)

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


# ──────────────────────────────────────────────
#  llm_call: 通用异步 LLM API 调用包装器
# ──────────────────────────────────────────────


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
    通用 LLM API 调用，自动处理：
    - 429 RateLimitError: 等待 rate_limit_wait 秒后重试
    - 空响应: 直接重试
    - 其他异常: 短暂等待后重试

    成功调用后自动向 TokenCounter 累加 token。
    返回 response.choices[0].message.content (str)，
    所有重试耗尽后抛出最后一个异常。
    """
    kwargs = chat_completion_request_kwargs(
        model, messages, temperature, max_tokens, timeout
    )

    last_exc = None
    for attempt in range(max_retries):
        try:
            async with API_LIMIT:
                response = await client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content
            # 累加 token（无论内容是否为空都累加，已产生消耗）
            if response.usage:
                TokenCounter.add(
                    response.usage.prompt_tokens,
                    response.usage.completion_tokens,
                )
            if content is not None and content.strip():
                return content
            # 空响应，直接重试
            print(
                f"[llm_call]{' ' + label if label else ''} empty response, retrying ({attempt + 1}/{max_retries})"
            )
            continue

        except Exception as e:
            last_exc = e
            err_str = str(e).lower()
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

    # 所有重试耗尽
    if last_exc:
        raise last_exc
    return None


# ──────────────────────────────────────────────
#  llm_call_raw: 轻量包装，只处理 rate limit
# ──────────────────────────────────────────────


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
    轻量 LLM 调用包装器：只处理 429 RateLimitError，不处理空响应。
    适用于外层已有自己的重试/反馈逻辑的场景（如 generator 脚本生成）。

    成功调用后自动向 TokenCounter 累加 token。
    返回 response.choices[0].message.content (str | None)。
    非 rate-limit 异常直接抛出。
    """
    kwargs = chat_completion_request_kwargs(
        model, messages, temperature, max_tokens, timeout
    )

    for attempt in range(rate_limit_retries + 1):
        try:
            async with API_LIMIT:
                response = await client.chat.completions.create(**kwargs)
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
#  RunLogger: 运行时间 + token 日志
# ──────────────────────────────────────────────

_STAGES = ("stage1_codegen", "stage2_testcase", "stage3_debate")


class RunLogger:
    """
    每题 × 每阶段的运行时间和 token 日志，写入 runs/{exp}/run_log.json。

    支持三个阶段独立运行（upsert 合并，不覆盖）。

    用法（在每个阶段的 main() 中）：
        logger = RunLogger(output_dir)

        snap_t = time.time()
        snap_tok = TokenCounter.snapshot()
        # ... 处理一道题 ...
        logger.log_question(qid, "stage1_codegen", time.time() - snap_t, TokenCounter.delta(snap_tok))

    日志结构：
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
            output_dir = os.path.join(os.environ["EXPERIMENT_LOG_DIR"], "metrics",
                                      os.path.basename(os.path.normpath(output_dir)))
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
        """从 questions 重新聚合计算 summary，保证始终准确。"""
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

        # 统计每个阶段实际覆盖的题目数（取三个阶段中最多的）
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
        记录一道题某阶段的耗时和 token，upsert 写入日志文件。

        参数:
            question_id: 题目 ID
            stage: "stage1_codegen" | "stage2_testcase" | "stage3_debate"
            wall_time_sec: 该题该阶段的耗时（秒）
            token_delta: TokenCounter.delta(snap) 的返回值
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

        # 重新计算该题 total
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
        直接写入已知的 stage 数据，不经过 TokenCounter。
        用于将 C3I stage1 的日志复制到 baseline 日志中。

        参数:
            question_id: 题目 ID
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

        # 重新计算该题 total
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
