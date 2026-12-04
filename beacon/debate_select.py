import os
import asyncio
import sys
import time
import nest_asyncio
from tqdm import tqdm
import ast
import json
from collections import defaultdict
import re
import unicodedata
import datetime
import config
from utils import safe_replace, llm_call, TokenCounter, RunLogger
from experiment_config import digest, ensure_manifest, read_json

nest_asyncio.apply()
if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Load debate model list from config.
DEBATE_MODELS = config.DEBATE_MODELS


def clean_text(text: str) -> str:
    """
    Normalize text for LLM input/output.
    - Unify whitespace variants to ASCII space
    - Remove zero-width characters
    - Remove bidi / direction control characters
    - Remove unsafe control characters, keeping \n and \t
    """

    if not text:
        return text

    # 1. Unicode normalization
    text = unicodedata.normalize("NFKC", text)

    # 2. Replace non-standard spaces with normal space
    text = re.sub(r"[\u00A0\u1680\u2000-\u200A\u202F\u205F\u3000]", " ", text)

    # 3. Remove zero-width & bidi control characters
    text = re.sub(r"[\u200B-\u200F\u202A-\u202E\u2066-\u2069\uFEFF]", "", text)

    # 4. Remove unsafe ASCII control characters, keeping \n and \t
    text = re.sub(r"[\x00-\x08\x0B-\x1F\x7F]", "", text)

    return text.strip()


def extract_result(output, default_fallback=1):
    """Extract ranking as list[int] from model output."""
    if not output:
        return [default_fallback]

    # Try JSON block first.
    m_json = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", output, re.DOTALL)
    if not m_json:
        m_json = re.search(r"(\{.*?\})", output, re.DOTALL)

    if m_json:
        try:
            data = json.loads(m_json.group(1))
            raw_ranking = data.get("ranking")
            if isinstance(raw_ranking, list) and len(raw_ranking) > 0:
                ranking = []
                if all(isinstance(x, dict) for x in raw_ranking):
                    for obj in raw_ranking:
                        found = False
                        for k, v in obj.items():
                            if "code" in k.lower() or "id" in k.lower():
                                if isinstance(v, int):
                                    ranking.append(v)
                                    found = True
                                    break
                                elif isinstance(v, str):
                                    nums = re.findall(r"\d+", v)
                                    if nums:
                                        ranking.append(int(nums[0]))
                                        found = True
                                        break
                        if not found:
                            for v in obj.values():
                                if isinstance(v, int):
                                    ranking.append(v)
                                    found = True
                                    break
                else:
                    ranking = raw_ranking
                if len(ranking) == len(raw_ranking) and all(
                    isinstance(x, int) and x > 0 for x in ranking
                ):
                    return ranking
        except Exception:
            pass

    patterns = [
        r"<RESULT>\s*(.*?)\s*</RESULT>",
        r"(\[\s*[\d,\s]*\])",
    ]

    for pat in patterns:
        if not output:
            continue
        m = re.search(pat, output, re.DOTALL)
        if not m:
            continue
        raw = m.group(1).strip()

        # Attempt a: parse pure integer list.
        try:
            val = ast.literal_eval(raw)
            if (
                isinstance(val, list)
                and len(val) > 0
                and all(isinstance(x, int) and x > 0 for x in val)
            ):
                return val
            elif isinstance(val, int):
                return [val]
        except Exception:
            pass

        # Attempt b: remove common string prefixes then parse.
        cleaned = re.sub(r"(?i)\b(code|snippet)\s*", "", raw)
        try:
            val = ast.literal_eval(cleaned)
            if (
                isinstance(val, list)
                and len(val) > 0
                and all(isinstance(x, int) and x > 0 for x in val)
            ):
                return val
        except Exception:
            pass

        # Attempt c: extract all integers.
        nums = re.findall(r"\d+", raw)
        if nums:
            return [int(x) for x in nums]

    return [default_fallback]


def borda_count(rankings):
    """
    rankings: List[List[int]]
    Allow partial rankings.
    Missing candidates are treated as tied-last with score 0.
    """
    # Drop duplicate ids in one ranking while preserving order.
    cleaned_rankings = []
    for r in rankings:
        seen = set()
        cleaned_r = []
        for x in r:
            if x not in seen:
                cleaned_r.append(x)
                seen.add(x)
        cleaned_rankings.append(cleaned_r)

    # Full candidate set.
    all_candidates = set()
    for r in cleaned_rankings:
        all_candidates.update(r)

    N = len(all_candidates)
    scores = defaultdict(int)

    for ranking in cleaned_rankings:
        for i, candidate in enumerate(ranking):
            scores[candidate] += N - i - 1
        # Missing candidates implicitly receive 0.

    sorted_candidates = sorted(all_candidates, key=lambda x: (-scores[x], x))
    return sorted_candidates, dict(scores)


async def selection(
    text, code, fallback_idx=1, code_snippets_str="", debate_mode="mds_only"
):
    def extract_result_and_conclusion(output: str) -> str:
        """Extract ranking/conclusion from JSON or fallback tags."""
        # Prefer JSON parsing.
        m_json = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", output, re.DOTALL)
        if not m_json:
            m_json = re.search(r"(\{.*?\})", output, re.DOTALL)

        if m_json:
            try:
                data = json.loads(m_json.group(1))
                conclusion = data.get("conclusion", "No conclusion provided")
                ranking = data.get("ranking", [fallback_idx])
                return f"Ranking: {ranking}\nReason: {conclusion}"
            except Exception:
                pass

        # Fallback to legacy tag extraction.
        def extract_tag(tag: str, default: str) -> str:
            if not output:
                return default
            pattern = rf"<{tag}>\s*(.*?)\s*</{tag}>"
            m = re.search(pattern, output, re.DOTALL)
            if m:
                return m.group(1).strip()
            return default

        result = extract_tag("RESULT", f"[{fallback_idx}]")
        conclusion = extract_tag("CONCLUSION", "No conclusion provided")

        return f"Ranking: {result}\nReason: {conclusion}"

    include_source = bool(code_snippets_str and code_snippets_str.strip())

    if debate_mode == "code_only":
        # Round-1 prompt (code-only mode).
        evaluation_prompt = """You are an expert algorithmic problem solver.

You are given a problem description and the source code of several candidate solutions.
Your task is to determine which implementation is most correct through rigorous static code analysis.

You MUST follow this exact reasoning process:

## Step 1: Understand the Problem [MANDATORY]
Analyze the problem description and explicitly identify the core algorithmic requirements, edge cases, and expected time/space complexity constraints.

## Step 2: Code Review & Vulnerability Search
For each candidate code:
- Trace the logic to see if it correctly implements the required algorithm.
- Check for common vulnerabilities: edge case failures, out-of-bounds errors, infinite loops, variable initialization errors, or logic flaws.
- Explicitly list any logical errors or unhandled edge cases you find. Count the number of fatal flaws.

## Step 3: Rank
Rank codes by the fewest found errors (most correct first).

CRITICAL REQUIREMENTS:
1. Code indices strictly start from 1 (e.g., Code 1, Code 2). NEVER use 0 or -1 as an index.
2. Every claim of an error must be supported by explicitly referring to the problematic logic in the code.
3. You MUST output your final answer strictly in the following JSON format, wrapped in a markdown block. The `ranking` field MUST be a flat list of integers.

```json
{
    "conclusion": "Your reasoning and explanation of which code is correct and why, referencing specific logic flaws.",
    "ranking": [3, 1, 2]
}
```

Do NOT output a list of objects or dictionaries for the ranking. It must be a flat array of integers.
Do NOT output any other XML tags.
"""
        # Later-round prompt (code-only mode).
        evaluate_prompt_CI = """You are an expert algorithmic problem solver.

You have received other agents' rankings and your own previous draft based on static code analysis.
Your task is to re-evaluate with fresh rigor.

You MUST follow this exact reasoning process:

## Step 1: Re-evaluate the Logic
Re-read the problem description and candidate codes. Check if you missed any edge cases or logic flaws in your previous analysis.

## Step 2: Evaluate Other Agents' Claims
For each point where another agent's ranking differs from yours:
- Identify the specific logic flaw they pointed out.
- Trace the code to verify if their claim is true.
- If they found a real bug you missed, update your evaluation.
- If they did not provide concrete evidence of a logic bug, do not change your ranking.

RULE: You may only change your ranking if another agent identified a specific, verifiable bug in the code. Confidence or persuasive writing are NOT valid reasons to change.

## Step 3: Self-Contradiction Check
Verify: does your conclusion contradict any analysis made in Steps 1-2?

## Step 4: Rank
Rank codes by the fewest found errors (most correct first).

CRITICAL REQUIREMENTS:
1. Code indices strictly start from 1 (e.g., Code 1, Code 2). NEVER use 0 or -1 as an index.
2. You MUST output your final answer strictly in the following JSON format, wrapped in a markdown block. The `ranking` field MUST be a flat list of integers.

```json
{
    "conclusion": "Your updated reasoning.",
    "ranking": [3, 1, 2]
}
```

Do NOT output a list of objects or dictionaries for the ranking. It must be a flat array of integers.
Do NOT output any other XML tags.
"""
    else:
        # Round-1 prompt (with testcase evidence).
        evaluation_prompt = """You are an expert algorithmic problem solver.

You are given a problem description and evidence about several candidate codes.
The evidence may include execution outputs on specific test inputs and/or candidate source code.

Your task is to determine which implementation is most correct.

You MUST follow this exact reasoning process:

## Step 1: Compute Ground Truth [MANDATORY, do this BEFORE looking at any code output]
For each test case, independently compute the expected correct output from the problem
definition alone.
- Show your derivation step by step.
- Write down your computed answer explicitly for each test case and each output position.
- Do NOT reference any code's output at this step.

## Step 2: Score Each Code
For each test case, compare each code's actual output against your Step 1 ground truth.
- Mark each value as CORRECT or WRONG with explicit justification.
- Count total errors per code.

## Step 3: Self-Contradiction Check
Before ranking, verify: does your conclusion contradict any calculation you made in Step 1 or Step 2?
If yes, resolve the contradiction explicitly.

## Step 4: Rank
Rank codes by fewest verified errors (most correct first).
- Base your ranking ONLY on Step 2 error counts.
- Do NOT use intuition, writing style, or output "plausibility".

CRITICAL REQUIREMENTS:
1. Code indices strictly start from 1 (e.g., Code 1, Code 2). NEVER use 0 or -1 as an index.
2. Every claim must be supported by an explicit calculation. Never use: probably, likely, seems, appears.
3. If execution output contradicts your verbal reasoning, recheck your reasoning — do not silently override evidence.
4. You MUST output your final answer strictly in the following JSON format, wrapped in a markdown block. The `ranking` field MUST be a flat list of integers.

```json
{
    "conclusion": "Your reasoning and explanation of which code is correct and why.",
    "ranking": [3, 1, 2]
}
```

Do NOT output a list of objects or dictionaries for the ranking. It must be a flat array of integers.
Do NOT output any other XML tags.
"""
        # Later-round prompt (with testcase evidence).
        evaluate_prompt_CI = """You are an expert algorithmic problem solver.

You have received other agents' rankings and your own previous draft.
Your task is to re-evaluate with fresh rigor.

You MUST follow this exact reasoning process:

## Step 1: Re-derive Ground Truth Independently
Recompute the expected correct output for each test case from the problem definition.
- Show your derivation. Do NOT copy from any agent's previous reasoning.
- Write down your answer explicitly for each test case and each output position.

## Step 2: Score Each Code Against Your Ground Truth
For each test case, mark each code's output as CORRECT or WRONG.
Count total errors per code.

## Step 3: Evaluate Other Agents' Claims
For each point where another agent's ranking differs from yours:
- Identify the specific test case and output position in dispute.
- Check if they found a computation error YOU made in Step 1.
- If they did: correct your Step 1 and re-score.
- If they did NOT provide a concrete counter-calculation: do not change your ranking.

RULE: You may only change your ranking if another agent identified a specific,
verifiable error in your Step 1 ground truth computation.
Confidence, persuasive writing, or argument length are NOT valid reasons to change.

## Step 4: Self-Contradiction Check
Verify: does your conclusion contradict any calculation made in Steps 1-3?
Resolve any contradiction explicitly before finalizing.

## Step 5: Final Ranking
Rank codes by fewest verified errors from Step 2 (most correct first).

CRITICAL REQUIREMENTS:
1. Code indices strictly start from 1 (e.g., Code 1, Code 2). NEVER use 0 or -1 as an index.
2. Every claim must cite a specific test case index and output position. Never use: probably, likely, seems, appears.
3. If execution output contradicts your verbal reasoning, recheck your reasoning — do not silently override evidence.
4. You MUST output your final answer strictly in the following JSON format, wrapped in a markdown block. The `ranking` field MUST be a flat list of integers.

```json
{
    "conclusion": "Your updated reasoning and explanation.",
    "ranking": [3, 1, 2]
}
```

Do NOT output a list of objects or dictionaries for the ranking. It must be a flat array of integers.
Do NOT output any other XML tags.
"""

    source_block = ""
    if include_source:
        source_block = f"""

### Candidate Source Codes:
{code_snippets_str}
"""

    if debate_mode == "code_only":
        prompt = f"""
### Code functionality description:
{text}
{source_block}

Now provide your answer.
"""
        prompt_CI = f"""
### Code functionality description:
{text}
{source_block}
"""
    else:
        prompt = f"""
### Code functionality description:
{text}

### Execution Output Differences on Test Cases:
{code}
{source_block}

Now provide your answer.
"""
        prompt_CI = f"""
### Code functionality description:
{text}

### Execution Output Differences on Test Cases:
{code}
{source_block}
"""

    async def call_agent(client, model, temperature, evaluation_prompt, prompt):
        import copy

        messages = [
            {"role": "system", "content": evaluation_prompt},
            {"role": "user", "content": prompt},
        ]
        max_attempts = int(os.getenv("BEACON_JUDGE_PARSE_MAX_ATTEMPTS", "3"))
        if max_attempts < 1:
            raise ValueError("BEACON_JUDGE_PARSE_MAX_ATTEMPTS must be >= 1")
        last_answer = ""
        for attempt in range(max_attempts):
            answer = await llm_call(
                client=client,
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=int(os.getenv("BEACON_JUDGE_MAX_TOKENS", "16384")),
                timeout=int(os.getenv("BEACON_JUDGE_REQUEST_TIMEOUT", "300")),
                max_retries=int(os.getenv("BEACON_JUDGE_MAX_RETRIES", "5")),
                rate_limit_wait=60.0,
                label=f"stage1({model})",
            )
            if not answer or not answer.strip():
                error_msg = "Your previous response was empty. Please generate the response again following the JSON format strictly."
                messages.append({"role": "user", "content": error_msg})
                continue

            answer = clean_text(answer)
            last_answer = answer

            # Check JSON
            m_json = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", answer, re.DOTALL)
            if not m_json:
                m_json = re.search(r"(\{.*?\})", answer, re.DOTALL)

            if not m_json:
                error_msg = "Your previous response did not contain a valid JSON object. Please output your response strictly in the requested JSON format wrapped in a markdown code block."
                messages.append({"role": "assistant", "content": answer})
                messages.append({"role": "user", "content": error_msg})
                continue

            try:
                data = json.loads(m_json.group(1))
                if "ranking" not in data or not isinstance(data["ranking"], list):
                    raise ValueError(
                        "The JSON object is missing the 'ranking' array or it is not a list."
                    )
                ranking = data["ranking"]
                if len(ranking) == 0:
                    raise ValueError("The 'ranking' array cannot be empty.")
                if not all(isinstance(x, int) for x in ranking):
                    raise ValueError("The 'ranking' array must contain only integers.")
                invalid_indices = [x for x in ranking if x <= 0]
                if invalid_indices:
                    raise ValueError(
                        f"Code indices strictly start from 1. You provided invalid indices: {invalid_indices}. Indices like 0 or -1 are NOT allowed."
                    )
                # Success
                print(
                    f"model: {model} generation completed successfully on attempt {attempt + 1}."
                )
                return answer
            except Exception as e:
                error_msg = f"Your previous response failed to parse or violated the constraints.\nError: {str(e)}\nPlease carefully correct the format and try again. Output strictly valid JSON."
                messages.append({"role": "assistant", "content": answer})
                messages.append({"role": "user", "content": error_msg})

        print(
            f"model: {model} generation finished with parse errors after {max_attempts} attempts."
        )
        return last_answer if last_answer else ""

    # ================================================================
    #                         Multi-round execution
    # ================================================================
    history = []  # stores each round's outputs
    print(
        "\n"
        + "======================================================================================================"
    )
    print("# Round 1")
    print(
        "======================================================================================================"
        + "\n"
    )
    # ================================================================
    #                         Round 1
    # ================================================================

    tasks = [
        asyncio.create_task(
            call_agent(
                config.client_debate,
                model_name,
                config.DEBATE_TEMPERATURE,
                evaluation_prompt,
                prompt,
            )
        )
        for model_name in DEBATE_MODELS
    ]

    results = await asyncio.gather(*tasks)

    # Normalize outputs into a unified structure.

    outputs = {f"agent_{i}": res for i, res in enumerate(results)}
    history.append(outputs)

    all_outputs = [
        extract_result(outputs[f"agent_{i}"], fallback_idx)
        for i in range(len(DEBATE_MODELS))
    ]
    # Consensus is reached if top-1 choice matches across all agents.
    if all(o[0] == all_outputs[0][0] for o in all_outputs if o and all_outputs[0]):
        return history

    # ================================================================
    #                       Additional CI rounds
    # ================================================================
    # Number of additional debate rounds.
    print(
        "\n\n------------------------------------------------------------------Improving------------------------------------------------------------------\n\n"
    )
    n_rounds = config.DEBATE_MAX_ROUNDS_STAGE1
    for r in range(1, n_rounds + 1):
        print(
            "\n"
            + "======================================================================================================"
        )
        print(f"# Round {r + 1}")
        print(
            "======================================================================================================"
            + "\n"
        )
        latest_history = history[-1]

        tasks = []
        for i, model_name in enumerate(DEBATE_MODELS):
            agent_id = f"agent_{i}"
            prompt_CI_dynamic = prompt_CI

            # Add other agents' drafts.
            other_agents = [f"agent_{j}" for j in range(len(DEBATE_MODELS)) if j != i]
            for idx, other_agent in enumerate(other_agents):
                prompt_CI_dynamic += (
                    f"\n\n### Other agents' previous drafts {idx + 1}:\n"
                )
                prompt_CI_dynamic += extract_result_and_conclusion(
                    latest_history.get(other_agent, "")
                )

            # Add own previous draft.
            prompt_CI_dynamic += f"\n\n### Your previous draft:\n"
            prompt_CI_dynamic += latest_history.get(agent_id, "")

            tasks.append(
                asyncio.create_task(
                    call_agent(
                        config.client_debate,
                        model_name,
                        config.DEBATE_TEMPERATURE,
                        evaluate_prompt_CI,
                        prompt_CI_dynamic,
                    )
                )
            )

        results = await asyncio.gather(*tasks)

        round_outputs = {f"agent_{i}": res for i, res in enumerate(results)}
        history.append(round_outputs)

        all_outputs = [
            extract_result(round_outputs[f"agent_{i}"], fallback_idx)
            for i in range(len(DEBATE_MODELS))
        ]
        # Stop early once top-1 reaches consensus.
        if all(o[0] == all_outputs[0][0] for o in all_outputs if o and all_outputs[0]):
            break

    return history


def save_history(
    task_id,
    history,
    input_output_str,
    best_idx,
    skip_debate,
    save_path,
):
    """Persist debate logs, keeping only the latest per task_id."""
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_record = {
        "task_id": task_id,
        "last_updated": current_time,
        "skipped_debate": skip_debate,
        "final_selected_idx": best_idx,
        "input_output_pairs": input_output_str,
        "history": history,
    }

    # 1) Load existing data.
    data = []
    if os.path.exists(save_path):
        with open(save_path, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                pass

    # 2) Deduplicate/update by task_id.
    records_dict = {
        item.get("task_id", ""): item
        for item in data
        if isinstance(item, dict) and "task_id" in item
    }
    records_dict[task_id] = new_record

    # 3) Atomic write-back.
    temp_path = save_path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(list(records_dict.values()), f, ensure_ascii=False, indent=2)
    safe_replace(temp_path, save_path)


def calculate(n, history, fallback_idx=1, allowed_candidate_ids=None):
    if n <= 0:
        raise ValueError("n must be >= 1")

    if n <= len(history):
        length = n
        round_outputs = history[n - 1]
    else:
        length = len(history)
        round_outputs = history[-1]

    rankings = [
        extract_result(output, fallback_idx)
        for agent_id, output in round_outputs.items()
    ]
    if allowed_candidate_ids is not None:
        allowed = set(allowed_candidate_ids)
        if not allowed or fallback_idx not in allowed:
            raise ValueError("Invalid candidate ID allowlist or fallback")
        # A Judge may hallucinate a code ID outside the representatives.
        # Filter those IDs BEFORE Borda; do not let them win a tie.
        rankings = [[candidate for candidate in ranking if candidate in allowed]
                    for ranking in rankings]
    best_result, scores = borda_count(rankings)

    if not best_result:
        return fallback_idx, length
    return best_result[0], length


def is_context_overflow_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    keywords = [
        "413",
        "context",
        "length",
        "token",
        "exceeded",
        "invalid_request",
        "maximum context",
    ]
    return any(k in msg for k in keywords)


async def main():
    print("================== Current Configuration ==================")
    for key in dir(config):
        if key.isupper() and not key.startswith("API_KEY"):
            print(f"{key}: {getattr(config, key)}")
    print("===========================================================\n")
    # Stage-3 outputs are stored under run output directory.
    output_dir = config.get_output_dir()
    print(f"Resolved output directory: {output_dir}")

    save_log_path = os.path.join(output_dir, "debate_logs.json")
    load_path_list = [os.path.join(output_dir, "clusters.json")]
    final_output_path = os.path.join(output_dir, "selected_codes.json")
    debug_output_path = os.path.join(output_dir, "generated_codes.json")
    stage2_path = os.path.join(output_dir, "stage2_manifest.json")
    ensure_manifest(os.path.join(output_dir, "stage3_manifest.json"), {
        "clusters_digest": digest(read_json(load_path_list[0])),
        "stage2_source": read_json(stage2_path) if os.path.exists(stage2_path) else None,
        "judge_models": list(config.DEBATE_MODELS),
        "judge_settings": {key: getattr(config, key) for key in dir(config)
                           if key.startswith("DEBATE_")},
    }, [final_output_path, debug_output_path, save_log_path])

    logger = RunLogger(output_dir)

    records = []
    for json_path in load_path_list:
        if os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            records += data.get("records", [])
    count = 0

    task_id_list = []
    # 1) Resume from existing saved outputs.
    final_results = []
    if os.path.exists(final_output_path):
        with open(final_output_path, "r", encoding="utf-8") as f:
            try:
                final_results = json.load(f)
            except json.JSONDecodeError:
                pass

    debug_all_codes = []
    if os.path.exists(debug_output_path):
        with open(debug_output_path, "r", encoding="utf-8") as f:
            try:
                debug_all_codes = json.load(f)
            except json.JSONDecodeError:
                pass

    # Include existing task_ids to ensure true resume-skip behavior.
    for item in final_results:
        if item.get("question_id") not in task_id_list:
            task_id_list.append(item["question_id"])

    for record in records:
        count += 1
        current_task_id = record.get("question_id", record.get("testcase_id"))
        if current_task_id in task_id_list:
            continue

        task_id = current_task_id
        code_description = record.get("prompt", "")
        code_list = record.get("code_list", [])
        input_output_str = record.get("input_output_str", "")
        output_cluster = record.get("output_cluster", [])
        outputs_candidates = record.get("outputs_candidates", [])
        print(
            "\n"
            + "======================================================================================================"
        )
        print(f"# Task id: {task_id}            Count: {count}")
        print(
            "======================================================================================================"
            + "\n"
        )

        t0 = time.time()
        tok_snap = TokenCounter.snapshot()

        candidate_ids = [
            idx
            for idx in outputs_candidates
            if isinstance(idx, int) and 1 <= idx <= len(code_list)
        ]
        if not candidate_ids:
            for cluster in output_cluster:
                if not cluster:
                    continue
                idx = cluster[0]
                if (
                    isinstance(idx, int)
                    and 1 <= idx <= len(code_list)
                    and idx not in candidate_ids
                ):
                    candidate_ids.append(idx)
        if not candidate_ids and code_list:
            candidate_ids = [1]

        best_idx = candidate_ids[0] if candidate_ids else 1
        all_input_output_str = record.get("all_input_output_str", "")
        safe_input_output_str = input_output_str or ""

        debate_mode = getattr(config, "DEBATE_EVIDENCE_MODE", "mds_only")
        # Backward-compat for legacy config values.
        legacy_mode_map = {
            "tests_only": "mds_only",
            "both": "code_plus_mds",
        }
        debate_mode = legacy_mode_map.get(debate_mode, debate_mode)

        use_all_tests = debate_mode in ["all_tests_only", "code_plus_all_tests"]
        if use_all_tests:
            safe_input_output_str = all_input_output_str or input_output_str or ""

        has_test_signal = bool(safe_input_output_str.strip())
        candidate_count = len(candidate_ids)

        include_tests = debate_mode in [
            "mds_only",
            "all_tests_only",
            "code_plus_mds",
            "code_plus_all_tests",
        ]
        include_source = debate_mode in [
            "code_only",
            "code_plus_mds",
            "code_plus_all_tests",
        ]

        can_use_tests = include_tests and has_test_signal
        can_use_code = include_source

        should_debate = candidate_count >= 2 and (can_use_tests or can_use_code)

        if should_debate:
            if debate_mode == "code_only":
                print(
                    "\n=== Stage Debate: Code Only (Static Review without Test Outputs) ==="
                )
                print("=" * 60)
            elif debate_mode in ["all_tests_only", "code_plus_all_tests"]:
                print("\n=== Stage Debate: Full-Test Evidence ===")
                if len(safe_input_output_str) > 500:
                    print(safe_input_output_str[:500] + "\n... [Output Truncated] ...")
                else:
                    print(safe_input_output_str)
                print("=" * 60)
            elif can_use_tests:
                print("\n=== Stage Debate: Data-Driven Evidence ===")
                if len(safe_input_output_str) > 500:
                    print(safe_input_output_str[:500] + "\n... [Output Truncated] ...")
                else:
                    print(safe_input_output_str)
                print("=" * 60)
            else:
                print(
                    "\n=== Stage Debate: Source-Code-Driven (No short I/O differences) ==="
                )

            code_snippets_str = ""
            if include_source:
                for idx in candidate_ids:
                    code_snippets_str += f"=== Code {idx} ===\n{code_list[idx - 1]}\n\n"

            # If test evidence is disabled, clear test signal text.
            if not include_tests:
                safe_input_output_str = ""

            try:
                logs = await selection(
                    code_description,
                    safe_input_output_str,
                    fallback_idx=best_idx,
                    code_snippets_str=code_snippets_str,
                    debate_mode=debate_mode,
                )
                best_idx, _ = calculate(
                    len(logs), logs, fallback_idx=best_idx,
                    allowed_candidate_ids=candidate_ids,
                )
            except Exception as e:
                if is_context_overflow_error(e):
                    logs = []
                    best_idx = candidate_ids[0] if candidate_ids else 1
                    print(
                        f"[{task_id}] Context overflow detected. Fallback to first candidate Code {best_idx}."
                    )
                else:
                    raise
        else:
            logs = []
            if candidate_count <= 1:
                print(f"[{task_id}] Only 1 candidate, skipping debate.")
            else:
                print(
                    f"[{task_id}] No short-diff testcases and code-debate disabled, skipping debate."
                )

        # Defense in depth: final selection must be one of the supplied representatives.
        if best_idx not in candidate_ids:
            best_idx = candidate_ids[0] if candidate_ids else 1

        # 4) Select winning code (1-based id -> 0-based index).
        selected_code = code_list[0] if code_list else ""
        if code_list and 1 <= best_idx <= len(code_list):
            selected_code = code_list[best_idx - 1]

        # 5) Save into final results.
        new_result = {"question_id": task_id, "code_list": [selected_code]}

        # Avoid duplicate entries in final_results.
        updated_final = False
        for i, item in enumerate(final_results):
            if item.get("question_id") == task_id:
                final_results[i] = new_result
                updated_final = True
                break
        if not updated_final:
            final_results.append(new_result)

        # Avoid duplicate entries in debug_all_codes.
        new_debug = {"question_id": task_id, "code_list": code_list}
        updated_debug = False
        for i, item in enumerate(debug_all_codes):
            if item.get("question_id") == task_id:
                debug_all_codes[i] = new_debug
                updated_debug = True
                break
        if not updated_debug:
            debug_all_codes.append(new_debug)

        # Save supporting records before marking the question selected.
        save_history(
            task_id,
            logs,
            safe_input_output_str,
            best_idx,
            not should_debate,
            save_log_path,
        )

        logger.log_question(
            task_id, "stage3_debate", time.time() - t0, TokenCounter.delta(tok_snap)
        )

        temp_debug = debug_output_path + ".tmp"
        with open(temp_debug, "w", encoding="utf-8") as f:
            json.dump(debug_all_codes, f, ensure_ascii=False, indent=4)
        safe_replace(temp_debug, debug_output_path)

        temp_final = final_output_path + ".tmp"
        with open(temp_final, "w", encoding="utf-8") as f:
            json.dump(final_results, f, ensure_ascii=False, indent=4)
        safe_replace(temp_final, final_output_path)
        print(f"Saved intermediate results for {task_id}.")

    # ==========================================
    # End of loop
    # ==========================================
    print("\nAll tasks finished.")
    print(f"Final selected code saved to: {final_output_path}")
    print(f"Debug code bundle saved to: {debug_output_path}")


if __name__ == "__main__":
    asyncio.run(main())
