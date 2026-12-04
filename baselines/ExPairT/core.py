"""Algorithm 1 of ExPairT-LLM, adapted to frozen BEACON candidates.

Paper: https://arxiv.org/abs/2511.10855v3
Original implementation: https://github.com/TomYuviler/ExPairT-LLM
Full Copeland tournaments are intentional; the upstream early exit is not used.
"""

import json
import re


PROTOCOL = "expairt-project-json-v1"
ERROR = "__error__"  # Existing project executor's failure sentinel.


class Incomplete(RuntimeError):
    """A task cannot produce a selection under the configured protocol."""


def json_reply(text):
    text = text.strip()
    match = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    return json.loads(match.group(1) if match else text)


def encode_input(value, function_name):
    if function_name:
        if not isinstance(value, list) or not value:
            raise ValueError("Function input must be a nonempty positional-argument array")
        return "\n".join(json.dumps(arg, ensure_ascii=False, allow_nan=False) for arg in value)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Standard input must be a nonempty string")
    return value


def parse_inputs(text, function_name):
    values = json_reply(text)
    if not isinstance(values, list):
        raise ValueError("Initial inputs must be a JSON array")
    inputs = []
    for value in values:
        try:
            encoded = encode_input(value, function_name)
        except (ValueError, TypeError):
            continue
        if encoded not in inputs:
            inputs.append(encoded)
        if len(inputs) == 5:
            break
    return inputs


def input_format(function_name):
    if function_name:
        return (f"The program is called through {function_name}. Each input is a JSON array "
                "of positional arguments, in signature order. An array argument is nested "
                "inside that array; for example, [[1,2],3] represents two arguments.")
    return ("The program reads stdin and writes stdout. Each input is one JSON string "
            "containing the COMPLETE stdin, with newlines escaped as \\n. Preserve all "
            "required test-count headers and line structure.")


def initial_prompt(problem, function_name):
    return ("Generate 5 valid, diverse input examples covering the valid input space of "
            "this Python coding task. Provide inputs only, without expected outputs.\n\n"
            + input_format(function_name)
            + "\nReturn only a JSON array containing the five inputs, without explanation."
            + "\n\nTask:\n" + problem)


def membership_prompt(problem, inputs, left, right, function_name):
    examples = []
    for inp, a, b in zip(inputs, left, right):
        if a == b:
            continue
        examples.append({
            "input": inp,
            "Program 1": {"execution_error": a == ERROR, "output": None if a == ERROR else a},
            "Program 2": {"execution_error": b == ERROR, "output": None if b == ERROR else b},
        })
    encoding = ("Inputs below encode each positional argument as one JSON line."
                if function_name else "Inputs below contain the complete stdin.")
    return ("Determine which program's outputs better align with the task on the supplied "
            "inputs. Return only Program 1 or Program 2, without explanation.\n\nTask:\n"
            + problem + "\n\n" + encoding + "\nDiffering input-output examples:\n"
            + json.dumps(examples, ensure_ascii=False))


def equivalence_prompt(problem, code_a, code_b, function_name):
    return ("Find a VALID input for which these two Python programs produce different "
            "outputs. Return only one input in the specified JSON format, or NO_DIFF if "
            "you cannot find one. Do not include explanation or expected outputs.\n\n"
            + input_format(function_name) + "\n\nTask:\n" + problem
            + "\n\nProgram 1:\n" + code_a + "\n\nProgram 2:\n" + code_b)


def partition(indices, matrix, inputs):
    usable = [j for j in range(len(inputs)) if any(row[j] != ERROR for row in matrix)]
    removed = [indices[i] for i, row in enumerate(matrix)
               if not usable or all(row[j] == ERROR for j in usable)]
    groups, vectors = [], []
    for index, row in zip(indices, matrix):
        if index in removed:
            continue
        vector = [row[j] for j in usable]
        if vector not in vectors:
            vectors.append(vector)
            groups.append([])
        groups[vectors.index(vector)].append(index)
    return groups, vectors, [inputs[j] for j in usable], usable, removed


def select(record, function_name, ask, execute, trace=None):
    """ask(stage, stable_key, prompt, temperature); execute(code, inputs, fn) -> outputs.

    Internal indices are zero-based; serialized candidate identifiers are one-based.
    Callbacks provide caching, transport and process isolation outside the algorithm.
    """
    trace = trace if trace is not None else {}
    codes, problem = record["code_list"], record["prompt"]
    if not codes:
        raise Incomplete("empty_candidate_pool")
    raw = ask("initial", "initial", initial_prompt(problem, function_name), 1.0)
    try:
        inputs = parse_inputs(raw, function_name)
    except (ValueError, TypeError) as exc:
        raise Incomplete("unparseable_initial_inputs") from exc
    trace.update(initial_inputs=inputs, initial_count=len(inputs), rounds=[])
    if not inputs:
        raise Incomplete("no_usable_initial_inputs")
    indices = list(range(len(codes)))
    # Every verified refinement strictly splits the retained cluster, hence <= K rounds.
    for iteration in range(len(codes)):
        matrix = [execute(codes[i], inputs, function_name) for i in indices]
        groups, vectors, usable_inputs, usable, removed = partition(indices, matrix, inputs)
        step = {"round": iteration, "candidate_indices": [i + 1 for i in indices],
                "inputs": inputs, "outputs": matrix, "usable_input_indices": usable,
                "removed_candidate_indices": [i + 1 for i in removed],
                "clusters": [[i + 1 for i in g] for g in groups],
                "membership": [], "equivalence": []}
        trace["rounds"].append(step)
        if not groups:
            raise Incomplete("no_usable_inputs_or_candidates")
        scores = [0] * len(groups)
        step["scores"] = scores
        for left in range(len(groups)):
            for right in range(left + 1, len(groups)):
                prompt = membership_prompt(problem, usable_inputs, vectors[left], vectors[right], function_name)
                fallback = len(prompt) > 20000
                raw = ("Program 2" if fallback else
                       ask("membership", f"r{iteration}_m{left}_{right}", prompt, 0.3))
                match = re.fullmatch(r"Program\s*([12])", raw.strip())
                choice = int(match[1]) if match else None
                comparison = {"clusters": [left, right], "reply": raw}
                if fallback:
                    comparison.update(decision_source="long_prompt_fallback",
                                      prompt_characters=len(prompt))
                step["membership"].append(comparison)
                if choice is None:
                    comparison["reason"] = "unrecognized_reply_no_vote"
                    continue
                winner = left if choice == 1 else right
                scores[winner] += 1
                comparison["winning_cluster"] = winner
        winner = max(range(len(groups)), key=lambda i: scores[i])
        indices = groups[winner]
        step["winning_cluster"] = winner
        representative = indices[0]
        for other in indices[1:]:
            raw = ask("equivalence", f"r{iteration}_e{representative}_{other}",
                      equivalence_prompt(problem, codes[representative], codes[other], function_name), None)
            check = {"candidate_indices": [representative + 1, other + 1],
                     "reply": raw, "verified": False}
            step["equivalence"].append(check)
            if raw.strip() == "NO_DIFF":
                check["reason"] = "NO_DIFF"
                continue
            try:
                counterexample = encode_input(json_reply(raw), function_name)
            except (ValueError, TypeError):
                check["reason"] = "unparseable_counterexample"
                continue
            outputs = [execute(codes[i], [counterexample], function_name)[0]
                       for i in (representative, other)]
            check.update(input=counterexample, outputs=outputs)
            check["verified"] = outputs[0] != outputs[1] and any(o != ERROR for o in outputs)
            if check["verified"]:
                inputs = [counterexample]
                break
            check["reason"] = "not_distinguishing"
        else:
            trace.update(selected_idx=representative + 1, status="complete")
            return representative
    raise Incomplete("refinement_did_not_terminate")
