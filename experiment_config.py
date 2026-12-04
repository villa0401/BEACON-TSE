"""Resolve experiment sources and reject incompatible resumable state."""

import hashlib
import json
import os
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
    resolved_dataset = metadata.get("dataset") or tagged_dataset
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
        raise ValueError(f"Candidate source needs candidate_manifest.json: {source}")
    if not resolved_models and tagged_difficulty and len(parts) == 2:
        resolved_models = parts[1].split("_")
    resolved_difficulty = metadata.get("difficulty") or snapshot.get(
        "CODECONTEST_DIFFICULTY" if dataset == "codecontest" else "TARGET_DIFFICULTY"
    ) or tagged_difficulty or "all"
    if difficulty and difficulty != "all" and resolved_difficulty != difficulty:
        raise ValueError(f"Candidate difficulty mismatch: {source}")
    if not resolved_models or (models is not None and set(resolved_models) != set(models)):
        raise ValueError(f"Candidate model mismatch or missing provenance: {source}")
    if difficulty and difficulty != "all" and any(
            record.get("difficulty", difficulty) != difficulty for record in records):
        raise ValueError(f"Candidate records have a different difficulty: {source}")
    return {"source": str(source), "dataset": dataset, "difficulty": resolved_difficulty,
            "models": resolved_models, "candidate_pool_digest": digest(records)}


def validate_frozen_candidates(source, current, dataset, difficulty, models):
    identity = candidate_identity(source, dataset, difficulty, models)
    previous = {str(item["question_id"]): item for item in read_json(source)["records"]}
    for record in read_json(current)["records"]:
        old = previous.get(str(record["question_id"]))
        if (not old or old.get("prompt") != record.get("prompt") or
                old["code_list"] != record["code_list"][:len(old["code_list"])]):
            raise ValueError(f"Frozen candidate source differs for {record['question_id']}")
    return identity


def ensure_manifest(path, current, cache_paths=(), allow_legacy=False):
    path = Path(path)
    if path.exists():
        if read_json(path) != current:
            raise ValueError(f"Experiment sources/configuration changed; use a new state directory: {path}")
    else:
        if any(Path(item).exists() for item in cache_paths):
            if not allow_legacy and os.getenv("EXPERIMENT_ALLOW_LEGACY_CACHE") != "1":
                raise ValueError(f"Cache lacks provenance: {path}. Use a new state directory, or explicitly "
                                 "set EXPERIMENT_ALLOW_LEGACY_CACHE=1 after auditing the legacy sources.")
            print(f"Adopting explicitly approved legacy cache: {path}")
        save_json(path, current)


def beacon_test_manifest(output_dir, dataset, config):
    output = Path(output_dir)
    source = output / "candidates.json"
    difficulty = (config.TARGET_DIFFICULTY if dataset == "lcb" else config.CODECONTEST_DIFFICULTY) or "all"
    current = candidate_identity(source, dataset, difficulty, config.GENERATION_MODELS)
    mode = os.getenv("BEACON_TESTCASE_MODE", "fresh").lower()
    if mode not in ("fresh", "frozen"):
        raise ValueError("BEACON_TESTCASE_MODE must be fresh or frozen")
    frozen = None
    current["test_policy"] = mode
    if mode == "frozen":
        value = os.getenv("BEACON_FROZEN_TESTCASE_DIR")
        if not value:
            raise ValueError("Frozen mode requires BEACON_FROZEN_TESTCASE_DIR")
        frozen = Path(value).resolve()
        current["frozen_candidates"] = validate_frozen_candidates(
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
        current["test_source"] = str(frozen)
        current["test_inputs_digest"] = digest({file.name: [item["input"] for item in read_json(file)]
                                                for file in files})
    current["settings"] = {key: getattr(config, key) for key in dir(config)
                           if key.startswith(("TESTCASE_", "GENERATOR_", "DEDUP_TESTCASE_"))}
    current["settings"]["GENERATION_TEMPERATURE"] = config.GENERATION_TEMPERATURE
    manifest_path = output / "stage2_manifest.json"
    if manifest_path.exists():
        previous = read_json(manifest_path)
        # Old completed runs predate the optional zero-test retry setting.
        # Missing meant zero extra retries; permit exactly that legacy value
        # without modifying the saved manifest or accepting other differences.
        previous_settings = previous.get("settings", {})
        if ("TESTCASE_ZERO_RETRY_MAX" not in previous_settings
                and current["settings"].get("TESTCASE_ZERO_RETRY_MAX") == 0):
            current["settings"].pop("TESTCASE_ZERO_RETRY_MAX", None)
    ensure_manifest(manifest_path, current,
                    [output / "clusters.json", output / "selected_codes.json"])
    return str(frozen) if frozen else None


def baseline_manifest(candidates_file, dataset, difficulty, config, testcases_path, result_paths):
    current = candidate_identity(candidates_file, dataset, difficulty)
    current["test_models"] = config.BASELINE_TESTCASE_MODELS
    current["test_settings"] = {key: getattr(config, key) for key in (
        "TESTCASE_MAX_TESTS", "TESTCASE_TOTAL_ROUNDS", "CODET_TESTCASE_MAX_TESTS",
        "CODET_TESTCASE_TOTAL_ROUNDS", "CODET_TESTCASE_MAX_TOKENS", "BASELINE_TESTCASE_TEMPERATURE")}
    mode = os.getenv("BASELINE_TESTCASE_MODE", "fresh").lower()
    if mode not in ("fresh", "frozen"):
        raise ValueError("BASELINE_TESTCASE_MODE must be fresh or frozen")
    frozen_file = os.getenv("BASELINE_FROZEN_TESTCASE_FILE") if mode == "frozen" else None
    if mode == "frozen" and not frozen_file:
        raise ValueError("Frozen baseline mode requires BASELINE_FROZEN_TESTCASE_FILE")
    allow_legacy = False
    current["test_policy"] = "frozen" if frozen_file else "fresh"
    if frozen_file:
        frozen_file = Path(frozen_file).resolve()
        if frozen_file == Path(testcases_path).resolve():
            raise ValueError("Copy frozen tests to a separate target checkpoint before running")
        frozen_pool = os.getenv("BASELINE_FROZEN_CANDIDATES_DIR")
        if not frozen_pool:
            raise ValueError("Frozen baseline tests require BASELINE_FROZEN_CANDIDATES_DIR")
        current["frozen_candidates"] = validate_frozen_candidates(
            Path(frozen_pool) / "candidates.json", candidates_file, dataset, difficulty,
            config.BASELINE_TESTCASE_MODELS)
        if frozen_file.name != Path(testcases_path).name:
            raise ValueError("Frozen baseline testcase filename does not match this experiment")
        current["test_source"] = str(frozen_file)
        current["test_source_digest"] = file_digest(frozen_file)
        if frozen_file.with_suffix(".manifest.json").exists():
            validate_baseline_test_source(frozen_file, current["frozen_candidates"],
                                          config.BASELINE_TESTCASE_MODELS)
        frozen_ids = {str(item["question_id"]) for item in read_json(frozen_file)}
        if any(str(item["question_id"]) not in frozen_ids for item in read_json(candidates_file)["records"]
               if not item.get("candidate_generation_incomplete")):
            raise ValueError("Frozen baseline testcase source is missing candidate tasks")
        allow_legacy = (Path(testcases_path).exists() and
                        read_json(testcases_path) == read_json(frozen_file) and
                        not any(Path(path).exists() for path in result_paths))
    path = Path(testcases_path).with_suffix(".manifest.json")
    ensure_manifest(path, current, [testcases_path, *result_paths], allow_legacy)
    return current


def validate_baseline_checkpoint(item, manifest, frozen_records):
    saved = item.get("provenance")
    expected = {"experiment_digest": digest(manifest),
                "tests_digest": digest([item.get("codet_testcases", []), item.get("srank_inputs", [])])}
    if saved != expected:
        # A verified frozen K10 record still carries its original experiment digest
        # until the K50 runner saves it under the new candidate source.
        approved_legacy = not saved and os.getenv("EXPERIMENT_ALLOW_LEGACY_CACHE") == "1"
        if not approved_legacy and item != frozen_records.get(str(item["question_id"])):
            raise ValueError(f"Testcase cache provenance changed: {item['question_id']}")
    return expected


def validate_baseline_test_source(path, identity, models):
    """Check the CodeT source consumed by B4/S*, including copied same-name files."""
    path = Path(path)
    manifest_path = path.with_suffix(".manifest.json")
    if not manifest_path.exists():
        if os.getenv("EXPERIMENT_ALLOW_LEGACY_CACHE") != "1":
            raise ValueError(f"CodeT source lacks provenance: {manifest_path}. Audit the legacy source "
                             "and explicitly set EXPERIMENT_ALLOW_LEGACY_CACHE=1, or regenerate it.")
        return
    source = read_json(manifest_path)
    if (source.get("dataset") != identity["dataset"] or
            source.get("difficulty") != identity["difficulty"] or
            source.get("candidate_pool_digest") != identity["candidate_pool_digest"] or
            source.get("test_models") != list(models)):
        raise ValueError(f"CodeT source belongs to another experiment: {path}")
    for item in read_json(path):
        provenance = item.get("provenance")
        if not provenance and os.getenv("EXPERIMENT_ALLOW_LEGACY_CACHE") == "1":
            continue
        if provenance != {
                "experiment_digest": digest(source),
                "tests_digest": digest([item.get("codet_testcases", []), item.get("srank_inputs", [])])}:
            raise ValueError(f"CodeT testcase contents/provenance changed: {path}")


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
