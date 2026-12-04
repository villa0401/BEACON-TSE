"""
Baseline 方法（CodeT / sRank / Zero-Shot）独立配置

与 C3I 主 pipeline 的 config.py 完全分离。
codet_srank.py / codet_srank_evalplus.py / codet_srank_codecontest.py
均只从此文件读取配置，不再 import config.py。
"""

import os
from openai import AsyncOpenAI

# ============================================================================
#                               API 配置
# ============================================================================
YUNWU_URL = os.getenv("CODE_MUTATION_API_BASE_URL") or os.getenv("API_BASE_URL") or "https://api.openai.com/v1"
YUNWU_KEY = os.getenv("CODE_MUTATION_API_KEY") or os.getenv("API_KEY_GEN")
if not YUNWU_KEY:
    raise RuntimeError("Set CODE_MUTATION_API_KEY or API_KEY_GEN before running CodeT/sRank")
client = AsyncOpenAI(api_key=YUNWU_KEY, base_url=YUNWU_URL,
                     max_retries=int(os.getenv("BASELINE_SDK_MAX_RETRIES", "2")))


# ============================================================================
#                        一、公共参数
# ============================================================================
# 选择当前运行的数据集: "lcb" / "evalplus" / "codecontest"
BASELINE_DATASET = os.getenv("BASELINE_DATASET", "lcb")

# Baseline 测试用例生成模型列表
# 多个模型按 round-robin 交替，总调用轮数由 TESTCASE_TOTAL_ROUNDS 控制
BASELINE_TESTCASE_MODELS = [m.strip() for m in (
    os.getenv("BASELINE_TESTCASE_MODELS") or os.getenv("BEACON_MODEL") or ""
).split(",") if m.strip()]

# 测试用例生成温度
BASELINE_TESTCASE_TEMPERATURE = 1.0

# 每轮让模型生成的最大测试用例数
TESTCASE_MAX_TESTS = 50

# 总生成轮数（不论模型数量，总共调用 LLM 的轮数）
# 若 BASELINE_TESTCASE_MODELS = ["A", "B"]，TESTCASE_TOTAL_ROUNDS = 4，
# 则调用顺序为 A / B / A / B，共 4 轮
TESTCASE_TOTAL_ROUNDS = 2

# LCB CodeT: 20 independent responses, at most 5 assertions from each response.
CODET_TESTCASE_MAX_TESTS = 5
CODET_TESTCASE_TOTAL_ROUNDS = 20
CODET_TESTCASE_MAX_TOKENS = 16384

# 运行切片（断点续传 / 局部测试）
DATASET_MAX_TEST_NUM = float("inf")  # 最大处理题数，float("inf") = 全部
DATASET_LOWER_BOUND = 0  # 跳过前 N 题

# 必须明确指定候选来源，不能从测试生成模型推断候选模型。
CANDIDATES_SOURCE_DIR = os.getenv("BASELINE_CANDIDATES_DIR")


# ============================================================================
#                        二、LCB 专属配置
# ============================================================================
# 筛选题目难度: "easy" / "medium" / "hard" / None（全集）
LCB_TARGET_DIFFICULTY = os.getenv("BASELINE_DIFFICULTY", "hard")


# ============================================================================
#                        三、EvalPlus 专属配置
# ============================================================================
# 数据集选择: "humaneval" / "mbpp"
EVALPLUS_DATASET = "mbpp"

# 仅加载 mini 子集（调试用）
EVALPLUS_MINI = False


# ============================================================================
#                        四、CodeContest 专属配置
# ============================================================================
# 数据集 split: "test" / "train" / "valid"
CODECONTEST_SPLIT = "test"

# 筛选题目难度: "basic" / "advanced" / None（全集）
CODECONTEST_DIFFICULTY = os.getenv("BASELINE_DIFFICULTY", "advanced")


# ============================================================================
#                        工具函数
# ============================================================================
def get_candidates_dir() -> str:
    """Return an explicit, existing candidate source without creating it."""
    if not BASELINE_TESTCASE_MODELS:
        raise ValueError("Set BASELINE_TESTCASE_MODELS or BEACON_MODEL for this experiment")
    if not CANDIDATES_SOURCE_DIR:
        raise ValueError("Set BASELINE_CANDIDATES_DIR to the intended candidate pool")
    if not os.path.isfile(os.path.join(CANDIDATES_SOURCE_DIR, "candidates.json")):
        raise FileNotFoundError(f"Candidate pool missing: {CANDIDATES_SOURCE_DIR}")
    return CANDIDATES_SOURCE_DIR
