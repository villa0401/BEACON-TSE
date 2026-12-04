import os
from openai import AsyncOpenAI

# ============================================================================
#                               API 配置
# ============================================================================
# API Keys (建议通过环境变量读取，提高安全性)
YUNWU_URL = os.getenv("CODE_MUTATION_API_BASE_URL") or os.getenv("API_BASE_URL") or "https://api.openai.com/v1"
YUNWU_KEY_GEN = os.getenv("CODE_MUTATION_API_KEY") or os.getenv("API_KEY_GEN")
YUNWU_KEY_DEBATE = os.getenv("API_KEY_DEBATE") or YUNWU_KEY_GEN
if not YUNWU_KEY_GEN:
    raise RuntimeError("Set CODE_MUTATION_API_KEY or API_KEY_GEN before running baselines")

# Global Async clients
client_yunwu_gen = AsyncOpenAI(api_key=YUNWU_KEY_GEN, base_url=YUNWU_URL)
client_yunwu_debate = AsyncOpenAI(api_key=YUNWU_KEY_DEBATE, base_url=YUNWU_URL)


# ============================================================================
#                        一、 C3I 公共配置 (全局生效)
# ============================================================================
# 1. 阶段 1：代码生成参数
# GENERATION_MODELS = ["gpt-5.2", "claude-sonnet-4-6", "gemini-3.1-pro-preview"]
GENERATION_MODELS = ["gpt-5.2", "claude-sonnet-4-6"]
GENERATION_TEMPERATURE = 1
GENERATION_N_SAMPLES = 10

# 2. 阶段 2：测试用例生成参数
# 策略选择: 'ast_extract' (保守提取) 或 'generator_script' (脚本生成，如TrickCatcher)
TESTCASE_GENERATION_STRATEGY = "generator_script"

# 模型参数
TESTCASE_MAX_TESTS = 50  # AST策略下每次 LLM 请求生成的最大用例数
TESTCASE_REPEAT_PER_MODEL = 1  # AST策略下每个模型的重复采样次数
GENERATOR_SCRIPT_TOTAL_TESTS = 100  # Script策略下生成的目标测试用例总数

# 过滤控制
TESTCASE_LENGTH_THRESHOLD = 8000  # 判定为压力测试用例的长度阈值（字符数）
# TESTCASE_INPUT_MAX_LENGTH = 150 # 最大输入长度限制（超过则过滤）

# Probe机制 (生成用例后的校验)
GENERATOR_PROBE_ENABLED = False  # 是否启用 probe 校验机制
GENERATOR_PROBE_NUM = 10  # 校验阶段提取的用例数量
GENERATOR_PROBE_RETRY_MAX = 5  # 生成格式不对时的重试上限

# 3. 阶段 3：辩论 / 评估参数
# 辩论温度（低温度保障推导严谨性）
DEBATE_TEMPERATURE = 0.3

# 消融实验模式开关
# 可选值:
#   "code_only"            : 仅代码 + 题面
#   "mds_only"             : 仅差异测试用例(MDS) + 题面
#   "all_tests_only"       : 全量测试用例差异 + 题面
#   "code_plus_mds"        : 代码 + MDS + 题面
#   "code_plus_all_tests"  : 代码 + 全量测试用例差异 + 题面
DEBATE_EVIDENCE_MODE = "mds_only"

# (旧开关已废弃，兼容代码会转换该值。仅作为提醒保留或直接删除，为避免误导这里注释掉)
# DEBATE_INCLUDE_SOURCE_CODE = False

# Stage1 / Stage2 陷入僵局时的辩论轮数
DEBATE_MAX_ROUNDS_STAGE1 = 1
DEBATE_MAX_ROUNDS_STAGE2 = 1

# 去重后用于辩论的测试用例倍率（n=1 为原始行为）
DEDUP_TESTCASE_MULTIPLIER = 3

# 参与辩论的裁判模型
DEBATE_MODELS = GENERATION_MODELS

# 4. 数据运行切片 (断点续传/局部测试)
DATASET_MAX_TEST_NUM = 1000  # 限制最大处理题数
DATASET_LOWER_BOUND = 0  # 跳过前 N 题


# ============================================================================
#                        二、 LiveCodeBench (LCB) 专属配置
# ============================================================================
# 筛选题目难度: 'easy', 'medium', 'hard', 或 None (全集)
TARGET_DIFFICULTY = "hard"

# LCB 的输出目录
# 手动指定路径，如 "runs/my_exp"，为 None 则自动生成如 runs/hard_gpt-5.2
RUN_OUTPUT_DIR = None


def get_output_dir():
    """获取 LCB 实验的输出目录路径"""
    if RUN_OUTPUT_DIR is not None:
        output_dir = RUN_OUTPUT_DIR
    else:
        models_str = "_".join(GENERATION_MODELS)
        output_dir = os.path.join("runs", f"{TARGET_DIFFICULTY}_{models_str}")
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


# ============================================================================
#                        三、 EvalPlus (HumanEval/MBPP) 专属配置
# ============================================================================
# 数据集选择: "humaneval" 或 "mbpp"
EVALPLUS_DATASET = "mbpp"

# 调试模式: 仅测试少量数据集
EVALPLUS_MINI = False

# EvalPlus 的输出目录
# 为 None 则自动生成如 runs/mbpp+_gpt-5.2
EVALPLUS_OUTPUT_DIR = None


def get_evalplus_output_dir():
    """获取 EvalPlus 实验的输出目录路径"""
    if EVALPLUS_OUTPUT_DIR is not None:
        output_dir = EVALPLUS_OUTPUT_DIR
    else:
        dataset_tag = EVALPLUS_DATASET + "+"
        models_str = "_".join(GENERATION_MODELS)
        output_dir = os.path.join("runs", f"{dataset_tag}_{models_str}")
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


# ============================================================================
#                        四、 CodeContest 专属配置
# ============================================================================
# 数据集 split: "test" / "train" / "valid"
CODECONTEST_SPLIT = "test"

# 筛选题目难度: None=全部, "basic"/"advanced"
CODECONTEST_DIFFICULTY = "advanced"

# CodeContest 的输出目录
# 手动指定路径，如 "runs/my_exp"，为 None 则自动生成如 runs/codecontest_all_gpt-5.2
CODECONTEST_OUTPUT_DIR = None


def get_codecontest_output_dir():
    """获取 CodeContest 实验的输出目录路径"""
    if CODECONTEST_OUTPUT_DIR is not None:
        output_dir = CODECONTEST_OUTPUT_DIR
    else:
        diff_tag = CODECONTEST_DIFFICULTY or "all"
        models_str = "_".join(GENERATION_MODELS)
        output_dir = os.path.join("runs", f"codecontest_{diff_tag}_{models_str}")
    os.makedirs(output_dir, exist_ok=True)
    return output_dir
