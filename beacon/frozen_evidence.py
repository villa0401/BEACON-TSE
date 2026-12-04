"""The input contract for Stage 3; no legacy imports, execution or API clients."""
import random

from experiment_config import digest

SCHEMA = "beacon-frozen-evidence-v1"
ERROR = "__error__"


def output_options(question_id, problem, test_input, outputs, seed=42):
    values = sorted({str(value) for value in outputs.values() if str(value) != ERROR})
    order_seed = digest([seed, question_id, problem, test_input, values])
    random.Random(int(order_seed, 16)).shuffle(values)
    options, mapping = [], {}
    for i, value in enumerate(values):
        option_id = f"O{i + 1}"
        options.append({"id": option_id, "output": value})
        mapping[option_id] = [int(cid) for cid, actual in outputs.items() if str(actual) == value]
    return options, mapping


def validate_evidence(data):
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError(f"Expected {SCHEMA}")
    if data.get("dataset") not in ("lcb", "codecontest"):
        raise ValueError("Evidence dataset must be lcb or codecontest")
    records = data.get("records")
    if not isinstance(records, list):
        raise ValueError("Evidence records must be a list")
    seen = set()
    for record in records:
        qid = record.get("question_id")
        if not isinstance(qid, str) or not qid or qid in seen:
            raise ValueError("Missing or duplicate question_id")
        seen.add(qid)
        if not isinstance(record.get("problem"), str):
            raise ValueError(f"{qid}: problem must be text")
        reps = record.get("representatives")
        if not isinstance(reps, list) or not reps:
            raise ValueError(f"{qid}: no frozen representatives")
        ids = [rep.get("candidate_id") for rep in reps]
        if any(type(cid) is not int or cid < 1 for cid in ids) or len(set(ids)) != len(ids):
            raise ValueError(f"{qid}: invalid representative IDs")
        if any(not isinstance(rep.get("code"), str) or not rep["code"].strip() for rep in reps):
            raise ValueError(f"{qid}: missing representative code")
        cases = record.get("testcases")
        if not isinstance(cases, list):
            raise ValueError(f"{qid}: testcases must be a list")
        case_ids = set()
        for case in cases:
            tid = case.get("testcase_id")
            if not isinstance(tid, str) or not tid or tid in case_ids:
                raise ValueError(f"{qid}: missing or duplicate testcase ID")
            case_ids.add(tid)
            outputs = case.get("representative_outputs")
            if not isinstance(case.get("input"), str) or not isinstance(outputs, dict) or set(outputs) != {str(i) for i in ids}:
                raise ValueError(f"{qid}/{tid}: representative output columns differ")
            if any(not isinstance(value, str) for value in outputs.values()):
                raise ValueError(f"{qid}/{tid}: outputs must be text")
            options, mapping = case.get("output_options"), case.get("option_mapping")
            if not isinstance(options, list) or not isinstance(mapping, dict):
                raise ValueError(f"{qid}/{tid}: missing options/mapping")
            option_ids = [option.get("id") for option in options]
            if any(not isinstance(i, str) or not i for i in option_ids) or len(set(option_ids)) != len(option_ids) or set(mapping) != set(option_ids):
                raise ValueError(f"{qid}/{tid}: invalid option IDs")
            values = [option.get("output") for option in options]
            if any(not isinstance(v, str) or v == ERROR for v in values) or len(set(values)) != len(values):
                raise ValueError(f"{qid}/{tid}: outputs must be distinct normal values")
            covered = []
            for option in options:
                group = mapping[option["id"]]
                if not isinstance(group, list) or not group or any(type(i) is not int or i not in ids for i in group):
                    raise ValueError(f"{qid}/{tid}: invalid mapping")
                if any(outputs[str(i)] != option["output"] for i in group):
                    raise ValueError(f"{qid}/{tid}: mapping does not match execution output")
                covered.extend(group)
            expected = {i for i in ids if outputs[str(i)] != ERROR}
            if len(set(covered)) != len(covered) or set(covered) != expected:
                raise ValueError(f"{qid}/{tid}: mapping omits or duplicates a normal representative")
    return records
