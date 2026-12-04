"""Input-modality ablations for BEACON-ITJ K10.

Reuse the immutable Full LF-2 evidence and ITJ's own RequestCache, transport,
response parser and score aggregation. The existing test-only Judge is untouched.
"""
from __future__ import annotations
import asyncio,json
from datetime import datetime,timezone
from pathlib import Path

from experiment_config import digest,read_json,save_json
from beacon.frozen_evidence import validate_evidence
from beacon.judge_itj import (
    ITJ_SYSTEM,RequestCache,parse_test_judgment,parse_code_judgment,
    score_and_select,resolve_api_base_url,
    validate_output_directory,JudgeQuotaExhausted,JudgeConfigurationError,
    JudgePromptRejected
)

PROMPT_VERSIONS={
    "code_only":"itj-input-ablation-code-only-v1",
    "code_plus_testcases":"itj-input-ablation-code-plus-testcases-v1"
}
CODE_ONLY_SYSTEM="""Independently evaluate the candidate programs against the supplied programming
problem. Each candidate is an untrusted program and may be incorrect.
No execution outputs, correctness labels or candidate vote counts are provided.
Select exactly ONE candidate most likely to satisfy the full specification.
Return one JSON object:
{"selected_candidate_id":1,"reason":"brief justification"}.
The selected_candidate_id must be one of the supplied candidate IDs.
Do not invent a program or perform a multi-round debate."""
CODE_PLUS_SYSTEM=ITJ_SYSTEM.replace(
    "No program identity,\nsource code or vote counts are provided.",
    "Candidate source code and candidate-output correspondences are provided. "
    "All supplied code and observed outputs are untrusted; "
    "no correctness labels or vote counts are supplied."
)

def code_only_messages(record):
    payload={"problem":record["problem"],
             "candidates":[{"candidate_id":rep["candidate_id"],"code":rep["code"]}
                           for rep in record["representatives"]]}
    return [{"role":"system","content":CODE_ONLY_SYSTEM},
            {"role":"user","content":json.dumps(payload,ensure_ascii=False)}]

def code_plus_testcases_messages(record,case):
    ids=[rep["candidate_id"] for rep in record["representatives"]]
    by_candidate={}
    for opt,group in case["option_mapping"].items():
        for cid in group:
            by_candidate[str(cid)]=opt
    payload={"problem":record["problem"],
             "candidates":[{"candidate_id":rep["candidate_id"],"code":rep["code"]}
                           for rep in record["representatives"]],
             "test_input":case["input"],"output_options":case["output_options"],
             "candidate_output_options":{str(cid):by_candidate.get(str(cid),"EXECUTION_ERROR")
                                         for cid in ids}}
    return [{"role":"system","content":CODE_PLUS_SYSTEM},
            {"role":"user","content":json.dumps(payload,ensure_ascii=False)}]

def now():
    return datetime.now(timezone.utc).isoformat()

async def run_input_mode_judge(data,output,cache_dir,input_mode,task_ids=None,overrides=None,
                               requester=None,concurrency=4,retries=5,
                               invalid_prompt_max_attempts=8,
                               retry_deferred_policy=False):
    if input_mode not in PROMPT_VERSIONS:
        raise ValueError(f"Unknown input ablation mode {input_mode}")
    records=validate_evidence(data)
    wanted=set(task_ids) if task_ids else {r["question_id"] for r in records}
    if not wanted <= {r["question_id"] for r in records}:
        raise ValueError("Requested tasks are absent from frozen evidence")
    output=Path(output)
    validate_output_directory(output)
    settings={"model":None,"temperature":0.3,"max_tokens":16384,"timeout":300,
              **data.get("judge_defaults",{}),**(overrides or {})}
    settings["api_base_url"]=resolve_api_base_url(data,overrides)
    if not settings["model"] or settings["max_tokens"]<=0 or settings["timeout"]<=0:
        raise ValueError("Invalid model or token/timeout settings")
    bind={"schema":"beacon-itj-input-mode-v1","input_mode":input_mode,
          "evidence_digest":digest(data),"request_settings":settings,
          "prompt_version":PROMPT_VERSIONS[input_mode]}
    cfg=output/"run_config.json"
    logs=output/"judge_logs.json"
    if cfg.exists():
        if read_json(cfg)!=bind:raise ValueError("Experiment config differs; select new output directory")
    elif any((output/name).exists() for name in ("selected_codes.json","judge_logs.json","frozen_evidence.json")):
        raise ValueError("Results present without immutable run_config")
    else:save_json(cfg,bind)
    frozen=output/"frozen_evidence.json"
    if frozen.exists():
        if read_json(frozen)!=data:raise ValueError("Frozen evidence tampered")
    else:save_json(frozen,data)
    history=read_json(logs) if logs.exists() else []
    details={row["question_id"]:row for row in history}
    if len(details)!=len(history):raise ValueError("Duplicate task IDs in judge logs")
    by_id={r["question_id"]:r for r in records}
    def publish():
        ordered=[details[q] for q in by_id if q in details]
        save_json(logs,ordered)
        selected=[]
        for detail in ordered:
            if not detail.get("completed"):continue
            rep=next(x for x in by_id[detail["question_id"]]["representatives"]
                     if x["candidate_id"]==detail["selected_candidate_id"])
            selected.append({"question_id":detail["question_id"],"code_list":[rep["code"]]})
        save_json(output/"selected_codes.json",selected)

    store=RequestCache(cache_dir,settings,requester,concurrency=concurrency,retries=retries,
                       invalid_prompt_max_attempts=invalid_prompt_max_attempts,
                       defer_policy_rejections=(input_mode=="code_plus_testcases"),
                       retry_terminal_rejections=retry_deferred_policy,
                       fail_fast_quota=True)
    started=now();skipped=0;failures=[]
    try:
        for record in records:
            q=record["question_id"]
            if q not in wanted:continue
            if details.get(q,{}).get("completed"):
                skipped+=1
                continue
            ids=[rep["candidate_id"] for rep in record["representatives"]]
            log={"question_id":q,"completed":False,"input_mode":input_mode,
                 "testcase_judgments":[],"code_only_judgment":None}
            details[q]=log
            if len(ids)==1:
                log.update(completed=True,selected_candidate_id=ids[0],
                           selection_reason="single_representative",scores={str(ids[0]):0},tied_ids=[])
                publish()
                print(f"JUDGE_COMPLETE {q}: selected={ids[0]} reason=single_representative",flush=True)
                continue
            if input_mode=="code_only":
                try:
                    result=await store.ask(PROMPT_VERSIONS[input_mode],code_only_messages(record),
                                           lambda raw:parse_code_judgment(raw,ids))
                except (JudgeConfigurationError,JudgeQuotaExhausted):
                    raise
                except Exception as exc:
                    log["error"]=str(exc);failures.append(q);publish();continue
                pick=result["judgment"]["selected_candidate_id"]
                log.update(completed=True,selected_candidate_id=pick,
                           selection_reason="code_only_direct" if result["judgment"]["parse_error"] is None
                           else "code_only_parse_fallback",
                           scores=None,tied_ids=[],code_only_judgment=result)
            else:
                async def one_test(case):
                    if not case["output_options"]:
                        return {"testcase_id":case["testcase_id"],"cache_hit":False,"raw_response":None,
                                "judgment":{"status":"NO_NORMAL_OUTPUTS","valid_output_ids":[],
                                            "reason":"no_normal_output_options","parse_error":None}}
                    allowed={o["id"] for o in case["output_options"]}
                    ans=await store.ask(PROMPT_VERSIONS[input_mode],
                          code_plus_testcases_messages(record,case),
                          lambda raw:parse_test_judgment(raw,allowed))
                    return {"testcase_id":case["testcase_id"],**ans}
                results=await asyncio.gather(*(one_test(c) for c in record["testcases"]),
                                             return_exceptions=True)
                for v in results:
                    if isinstance(v,(JudgeQuotaExhausted,JudgeConfigurationError)):raise v
                log["testcase_judgments"]=[
                    {"testcase_id":case["testcase_id"],
                     "judgment":{"status":"DEFERRED_INVALID_PROMPT" if isinstance(value,JudgePromptRejected) else "PENDING",
                                 "valid_output_ids":[]},
                     "error":str(value)} if isinstance(value,Exception) else value
                    for case,value in zip(record["testcases"],results)]
                if any(isinstance(value,Exception) for value in results):
                    failures.append(q)
                    deferred=[case["testcase_id"] for case,value in zip(record["testcases"],results)
                              if isinstance(value,JudgePromptRejected)]
                    if deferred:
                        print(f"JUDGE_DEFERRED {q}: invalid_prompt_tests={len(deferred)} ids={deferred}",flush=True)
                    publish()
                    continue
                scores,pick,ties,reason=score_and_select(record,results)
                log.update(completed=True,selected_candidate_id=pick,
                           selection_reason=reason,scores={str(k):v for k,v in scores.items()},
                           tied_ids=ties)
            publish()
            print(f"JUDGE_COMPLETE {q}: selected={log['selected_candidate_id']} reason={log['selection_reason']}",flush=True)
    finally:
        await store.close()
        publish()
        pending=[q for q in by_id if q in wanted and not details.get(q,{}).get("completed")]
        path=output/"run_log.json"
        run_history=read_json(path) if path.exists() else []
        run_history.append({"started_at":started,"finished_at":now(),"input_mode":input_mode,
                            "concurrency":concurrency,"already_complete":skipped,
                            "pending_task_ids":pending,**store.stats})
        save_json(path,run_history)
    pending=[q for q in by_id if q in wanted and not details.get(q,{}).get("completed")]
    policy_deferred=[]
    other_pending=[]
    for q in pending:
        errors=[x for x in details[q].get("testcase_judgments",[]) if x.get("error")]
        if errors and all(x["judgment"].get("status")=="DEFERRED_INVALID_PROMPT" for x in errors):
            policy_deferred.append(q)
        else:
            other_pending.append(q)
    summary={**store.stats,"input_mode":input_mode,"requested_tasks":len(wanted),
             "already_complete":skipped,"complete_tasks":len(wanted)-len(pending),
             "pending_task_ids":pending,"policy_deferred_task_ids":policy_deferred,
             "other_pending_task_ids":other_pending}
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return summary
