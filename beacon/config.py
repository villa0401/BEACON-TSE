import os
from openai import AsyncOpenAI

# ============================================================================
#  API Configuration
#  Required: API_KEY_GEN, API_KEY_DEBATE
#  Optional: API_BASE_URL — set only when using a proxy or custom endpoint.
#            When unset, the OpenAI SDK uses its built-in default (https://api.openai.com/v1).
# ============================================================================
API_BASE_URL = os.getenv("API_BASE_URL")  # None = use OpenAI SDK default
API_KEY_GEN = os.environ["API_KEY_GEN"]
API_KEY_DEBATE = os.environ["API_KEY_DEBATE"]

# Global async API clients
client_gen = AsyncOpenAI(
    api_key=API_KEY_GEN,
    max_retries=int(os.getenv("BEACON_GENERATION_SDK_MAX_RETRIES", "2")),
    **({"base_url": API_BASE_URL} if API_BASE_URL else {}),
)
client_debate = AsyncOpenAI(
    api_key=API_KEY_DEBATE, **({"base_url": API_BASE_URL} if API_BASE_URL else {})
)


# ============================================================================
#  Stage 1 — Candidate Code Generation
# ============================================================================
GENERATION_MODELS = ["gpt-5.2"]
if os.getenv("BEACON_MODEL"):
    GENERATION_MODELS = [os.environ["BEACON_MODEL"]]
GENERATION_TEMPERATURE = 1
GENERATION_N_SAMPLES = int(os.getenv("BEACON_CANDIDATE_COUNT", "10"))
# If set, split this total sample budget evenly across GENERATION_MODELS.
# Example: total=10, models=2 => 5 + 5.
GENERATION_TOTAL_SAMPLES = GENERATION_N_SAMPLES
GENERATION_TASK_CONCURRENCY = int(os.getenv('BEACON_GENERATION_TASK_CONCURRENCY', '5'))  # default matches main experiments
API_MAX_CONCURRENCY = int(os.getenv("API_MAX_CONCURRENCY", "50"))

# ============================================================================
#  Stage 2 — Testcase Generation & Clustering
# ============================================================================
# Strategy: 'ast_extract' (conservative) or 'generator_script' (script-based)
TESTCASE_GENERATION_STRATEGY = "generator_script"

TESTCASE_MAX_TESTS = 50  # cases requested per direct LLM call
TESTCASE_REPEAT_PER_MODEL = 1  # LLM sampling repeats per model (ast_extract mode)
# Section IV-D specifies a combined target of 100. Use 50 attempts per source.
TESTCASE_STEP1_TOTAL_REQUESTS = 50
GENERATOR_SCRIPT_TOTAL_TESTS = 50
GENERATOR_RANDOM_SEED = 42
TESTCASE_INPUT_MAX_LENGTH = int(os.getenv("BEACON_TESTCASE_INPUT_MAX_LENGTH", "500"))
TESTCASE_ZERO_RETRY_MAX = int(os.getenv("BEACON_TESTCASE_ZERO_RETRY_MAX", "2"))  # Additional full hybrid attempts only if no usable tests are generated.
TESTCASE_LENGTH_THRESHOLD = 8000  # inputs longer than this are treated as stress tests

GENERATOR_PROBE_ENABLED = False
GENERATOR_PROBE_NUM = 10
GENERATOR_PROBE_RETRY_MAX = 5

# ============================================================================
#  Stage 3 — Debate-Based Selection
# ============================================================================
DEBATE_TEMPERATURE = 0.3
# Evidence mode: "mds_only" | "code_only" | "all_tests_only" | "code_plus_mds"
DEBATE_EVIDENCE_MODE = "mds_only"
DEBATE_MAX_ROUNDS_STAGE1 = 1
DEBATE_MAX_ROUNDS_STAGE2 = 1
# 'gain_first': maximize newly separated representative-code pairs, then favor short evidence.
# 'length_first': shortest-first greedy ordering.
DEDUP_TESTCASE_SELECTION_STRATEGY = os.getenv("BEACON_TESTCASE_SELECTION_STRATEGY", "length_first")
DEDUP_TESTCASE_MULTIPLIER = int(os.getenv("BEACON_DEDUP_TESTCASE_MULTIPLIER", "2"))
DEBATE_MODELS = GENERATION_MODELS

# ============================================================================
#  Data Slicing (checkpoint / partial runs)
# ============================================================================
DATASET_MAX_TEST_NUM = int(os.getenv("BEACON_DATASET_MAX_TEST_NUM", "1000"))  # pilot scope / full scope
DATASET_LOWER_BOUND = int(os.getenv("BEACON_DATASET_LOWER_BOUND", "0"))


# ============================================================================
#  LiveCodeBench (LCB) Settings
# ============================================================================
# Difficulty filter: 'easy', 'medium', 'hard', or None (all)
TARGET_DIFFICULTY = os.getenv("LCB_DIFFICULTY", "hard")

# Output directory for LCB runs. None = auto-generate from difficulty + models.
RUN_OUTPUT_DIR = os.getenv("BEACON_STATE_DIR")


def get_output_dir():
    """Return (and create) the output directory for a LCB run."""
    if RUN_OUTPUT_DIR is not None:
        output_dir = RUN_OUTPUT_DIR
    else:
        models_str = "_".join(GENERATION_MODELS)
        output_dir = os.path.join("runs", f"{TARGET_DIFFICULTY or 'all'}_{models_str}_lcb")
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


# ============================================================================
#  CodeContests Settings
# ============================================================================
# Dataset split: "test" / "train" / "valid"
CODECONTEST_SPLIT = "test"

# Difficulty filter: None = all, or "basic" / "advanced"
CODECONTEST_DIFFICULTY = os.getenv("CODECONTEST_DIFFICULTY", "advanced")

# Output directory for CodeContests runs. None = auto-generate.
CODECONTEST_OUTPUT_DIR = os.getenv("CODECONTEST_OUTPUT_DIR") or os.getenv("BEACON_STATE_DIR")


def get_codecontest_output_dir():
    """Return (and create) the output directory for a CodeContests run."""
    if CODECONTEST_OUTPUT_DIR is not None:
        output_dir = CODECONTEST_OUTPUT_DIR
    else:
        diff_tag = CODECONTEST_DIFFICULTY or "all"
        models_str = "_".join(GENERATION_MODELS)
        output_dir = os.path.join("runs", f"codecontest_{diff_tag}_{models_str}")
    os.makedirs(output_dir, exist_ok=True)
    return output_dir
