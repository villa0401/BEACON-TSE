"""Shared JSON I/O, experiment settings and frozen-test inputs."""

import hashlib
import json
import os
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    # Windows may briefly lock JSON files during indexing/antivirus scans.
    # Retry only transient sharing/access failures; never silently drop a save.
    for attempt in range(6):
        try:
            os.replace(temporary, path)
            return
        except PermissionError as exc:
            if os.name != "nt" or getattr(exc, "winerror", None) not in (5, 32) or attempt == 5:
                raise
            import time
            time.sleep(min(0.5 * (2 ** attempt), 8.0))


def candidate_identity(source, dataset, difficulty=None, models=None):
    source = Path(source).resolve()
    records = read_json(source)["records"]
    metadata_path = source.with_name("candidate_manifest.json")
    snapshot_path = source.with_name("config_snapshot.json")
    metadata = read_json(metadata_path) if metadata_path.exists() else {}
    snapshot = read_json(snapshot_path) if snapshot_path.exists() else {}
    name = source.parent.name
    tagged_dataset = next((ds for ds in ("lcb", "codecontest", "evalplus")
                           if name.endswith("_" + ds)), None)
    if name.startswith("codecontest_"):
        tagged_dataset = "codecontest"
    resolved_dataset = snapshot.get("DATASET") or metadata.get("dataset") or tagged_dataset
    if resolved_dataset and resolved_dataset != dataset:
        raise ValueError(f"Candidate dataset mismatch: {source}")
    resolved_models = metadata.get("models") or snapshot.get("GENERATION_MODELS")
    origins = sorted({item["model"] for record in records
                      for item in record.get("candidate_sources", [])})
    if origins:
        if resolved_models and set(origins) != set(resolved_models):
            raise ValueError(f"Candidate model metadata mismatch: {source}")
        resolved_models = origins
    tagged = name[:-len("_" + tagged_dataset)] if tagged_dataset and name.endswith("_" + tagged_dataset) else name
    if tagged.startswith("codecontest_"):
        tagged = tagged[len("codecontest_"):]
    parts = tagged.split("_", 1)
    valid_difficulties = {"lcb": ("easy", "medium", "hard", "all"),
                          "codecontest": ("basic", "advanced", "all"),
                          "evalplus": ("humaneval+", "mbpp+")}
    tagged_difficulty = parts[0] if parts[0] in valid_difficulties[dataset] else None
    if not resolved_dataset and not tagged_difficulty and not metadata:
        raise ValueError(f"Candidate source needs dataset metadata or a recognizable directory name: {source}")
    if not resolved_models and tagged_difficulty and len(parts) == 2:
        resolved_models = parts[1].split("_")
    resolved_difficulty = metadata.get("difficulty") or snapshot.get(
        "CODECONTEST_DIFFICULTY" if dataset == "codecontest" else "TARGET_DIFFICULTY"
    ) or tagged_difficulty or "all"
    if difficulty and difficulty != "all" and resolved_difficulty != difficulty:
        raise ValueError(f"Candidate difficulty mismatch: {source}")
    if not resolved_models or (models is not None and set(resolved_models) != set(models)):
        raise ValueError(f"Candidate model mismatch or missing model metadata: {source}")
    if difficulty and difficulty != "all" and any(
            record.get("difficulty", difficulty) != difficulty for record in records):
        raise ValueError(f"Candidate records have a different difficulty: {source}")
    return {"source": str(source), "dataset": dataset, "difficulty": resolved_difficulty,
            "models": resolved_models}


def validate_frozen_candidates(source, current, dataset, difficulty, models):
    identity = candidate_identity(source, dataset, difficulty, models)
    previous = {str(item["question_id"]): item for item in read_json(source)["records"]}
    for record in read_json(current)["records"]:
        old = previous.get(str(record["question_id"]))
        if (not old or old.get("prompt") != record.get("prompt") or
                old["code_list"] != record["code_list"][:len(old["code_list"])]):
            raise ValueError(f"Frozen candidate source differs for {record['question_id']}")
    return identity


def save_run_config(path, settings):
    """Keep a small settings record; resume only under the same settings."""
    path = Path(path)
    if path.exists() and read_json(path) != settings:
        raise ValueError(f"Run settings changed; use a new output directory: {path}")
    if not path.exists():
        save_json(path, settings)


def beacon_test_source(output_dir, dataset, config):
    output = Path(output_dir)
    source = output / "candidates.json"
    difficulty = (config.TARGET_DIFFICULTY if dataset == "lcb" else config.CODECONTEST_DIFFICULTY) or "all"
    candidate_identity(source, dataset, difficulty, config.GENERATION_MODELS)
    mode = os.getenv("BEACON_TESTCASE_MODE", "fresh").lower()
    if mode not in ("fresh", "frozen"):
        raise ValueError("BEACON_TESTCASE_MODE must be fresh or frozen")
    frozen = None
    if mode == "frozen":
        value = os.getenv("BEACON_FROZEN_TESTCASE_DIR")
        if not value:
            raise ValueError("Frozen mode requires BEACON_FROZEN_TESTCASE_DIR")
        frozen = Path(value).resolve()
        validate_frozen_candidates(
            frozen.parent / "candidates.json", source, dataset, difficulty, config.GENERATION_MODELS
        )
        files = sorted(frozen.glob("*_testcases.json"))
        if not files:
            raise ValueError(f"Frozen testcase directory is empty: {frozen}")
        for record in read_json(source)["records"]:
            if record.get("candidate_generation_incomplete"):
                continue
            safe_id = "".join(c if c.isalnum() else "_" for c in str(record["question_id"]))
            if not (frozen / f"{safe_id}_testcases.json").is_file():
                raise ValueError(f"Frozen testcase file missing for {record['question_id']}: {frozen}")
    save_run_config(output / "test_config.json", {
        "dataset": dataset, "difficulty": difficulty, "test_policy": mode,
        "frozen_testcase_dir": str(frozen) if frozen else None,
        "settings": {key: getattr(config, key) for key in dir(config)
                     if key.startswith(("TESTCASE_", "GENERATOR_", "DEDUP_TESTCASE_"))},
        "generation_temperature": config.GENERATION_TEMPERATURE,
    })
    return str(frozen) if frozen else None


def baseline_test_source(candidates_file, dataset, difficulty, config, testcases_path):
    candidate_identity(candidates_file, dataset, difficulty)
    mode = os.getenv("BASELINE_TESTCASE_MODE", "fresh").lower()
    if mode not in ("fresh", "frozen"):
        raise ValueError("BASELINE_TESTCASE_MODE must be fresh or frozen")
    frozen_file = os.getenv("BASELINE_FROZEN_TESTCASE_FILE") if mode == "frozen" else None
    if mode == "frozen" and not frozen_file:
        raise ValueError("Frozen baseline mode requires BASELINE_FROZEN_TESTCASE_FILE")
    current = {"test_policy": mode}
    if frozen_file:
        frozen_file = Path(frozen_file).resolve()
        if frozen_file == Path(testcases_path).resolve():
            raise ValueError("Copy frozen tests to a separate target checkpoint before running")
        frozen_pool = os.getenv("BASELINE_FROZEN_CANDIDATES_DIR")
        if not frozen_pool:
            raise ValueError("Frozen baseline tests require BASELINE_FROZEN_CANDIDATES_DIR")
        frozen_identity = validate_frozen_candidates(
            Path(frozen_pool) / "candidates.json", candidates_file, dataset, difficulty,
            config.BASELINE_TESTCASE_MODELS)
        if frozen_file.name != Path(testcases_path).name:
            raise ValueError("Frozen baseline testcase filename does not match this experiment")
        current["test_source"] = str(frozen_file)
        validate_baseline_test_source(frozen_file, frozen_identity, config.BASELINE_TESTCASE_MODELS)
        frozen_ids = {str(item["question_id"]) for item in read_json(frozen_file)}
        if any(str(item["question_id"]) not in frozen_ids for item in read_json(candidates_file)["records"]
               if not item.get("candidate_generation_incomplete")):
            raise ValueError("Frozen baseline testcase source is missing candidate tasks")
    save_run_config(Path(testcases_path).with_suffix(".config.json"), {
        **current, "dataset": dataset, "difficulty": difficulty,
        "test_models": config.BASELINE_TESTCASE_MODELS,
        "settings": {key: getattr(config, key) for key in (
            "TESTCASE_MAX_TESTS", "TESTCASE_TOTAL_ROUNDS", "CODET_TESTCASE_MAX_TESTS",
            "CODET_TESTCASE_TOTAL_ROUNDS", "CODET_TESTCASE_MAX_TOKENS", "BASELINE_TESTCASE_TEMPERATURE")},
    })
    return current


def validate_baseline_test_source(path, identity, models):
    """Validate the testcase record structure before B4/S* consumes it."""
    records = read_json(path)
    if not isinstance(records, list):
        raise ValueError(f"Expected a list of testcase records: {path}")
    ids = [str(item["question_id"]) for item in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate testcase task IDs: {path}")
    candidate_ids = {str(item["question_id"]) for item in read_json(identity["source"])["records"]}
    if ids and not set(ids).intersection(candidate_ids):
        raise ValueError(f"No matching candidate tasks: {path}")
    for item in records:
        if not isinstance(item.get("codet_testcases", []), list):
            raise ValueError(f"Invalid CodeT testcases: {path}")
        if item.get("test_model") and item["test_model"] not in models:
            raise ValueError(f"CodeT model differs: {path}")


def candidate_run_log(candidates_dir, dataset):
    """Only read Stage-1 statistics attached to this candidate source."""
    source = Path(candidates_dir) / "run_log.json"
    if source.exists():
        return str(source)
    # The standard layout keeps metrics outside the aggregate candidate folder.
    identity = candidate_identity(Path(candidates_dir) / "candidates.json", dataset)
    if len(identity["models"]) == 1:
        root = Path(__file__).resolve().parent
        expected_pool = (root / "run_state" / "beacon" / identity["dataset"] /
                         identity["difficulty"] / identity["models"][0] / Path(candidates_dir).name)
        if Path(candidates_dir).resolve() == expected_pool:
            return str(root / "run_logs" / identity["dataset"] / identity["difficulty"] /
                       identity["models"][0] / "metrics" / "beacon" / "run_log.json")
    return str(source)
