import hashlib
import inspect
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from sciopt.bo.label_oracle import LabelOracle, LabelOracleError, verify_log
from sciopt.bo.llm_optimizer import LLMOptimizer, _parse_selected_id
from sciopt.bo.prompt_audit import PromptAuditError, audit_round
from sciopt.data.module import BaseDataModule
from sciopt.reproduce.runner import _local_llm_environment


ROOT = Path(__file__).resolve().parents[1]


def test_llm_native_data_configs_use_supported_constructor_fields():
    supported = set(inspect.signature(BaseDataModule.__init__).parameters)
    for path in sorted(
        (ROOT / "configs/experiments/llm_v2/tasks").glob("*/*.yaml")
    ):
        config = yaml.safe_load(path.read_text())
        assert set(config["data"]["init_args"]) <= supported, path


@pytest.mark.parametrize(
    ("response", "valid", "expected"),
    [
        ("## selected_id ##\n7", {7, 8}, (7, "ok")),
        ('{"selected_id": 8}', {7, 8}, (8, "ok")),
        ("## selected_id ##\n9", {7, 8}, (None, "out_of_pool")),
        ("## selected_id ##\nnone", {7, 8}, (None, "ambiguous")),
        ("I choose 7", {7, 8}, (None, "no_delimiter")),
    ],
)
def test_strict_response_parser(response, valid, expected):
    assert _parse_selected_id(response, valid) == expected


def test_prompt_audit_accepts_unlabeled_pool_and_rejects_value_column():
    clean = "## Pool\n0: ACGT\n1: TGCA\n\n## Task\nChoose."
    assert audit_round(
        prompt=clean,
        unmeasured_values=[12.34567, -98.76543],
        full_scan=True,
    )["pool_unlabeled"] == "ok"
    leaked = "## Pool\n0: ACGT | 12.34567\n1: TGCA\n\n## Task\nChoose."
    with pytest.raises(PromptAuditError):
        audit_round(
            prompt=leaked,
            unmeasured_values=[12.34567],
            full_scan=True,
        )


def test_label_oracle_is_append_only_and_rejects_double_reveal(tmp_path):
    path = tmp_path / "oracle.jsonl"
    oracle = LabelOracle(path, run_id="test")
    assert oracle.reveal(1, 4, 0.25, valid_ids={4, 5}) == 0.25
    with pytest.raises(LabelOracleError):
        oracle.reveal(1, 5, 0.5, valid_ids={4, 5})
    assert verify_log(path, expected_rounds=1) == {
        "ok": True,
        "problems": [],
        "n": 1,
    }


def test_trace_path_rotates_stale_run_and_is_deterministic(tmp_path, monkeypatch):
    monkeypatch.setenv("SCIOPT_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("SCIOPT_RUN_ID", "task__seed1")
    directory = tmp_path / "llm_traces"
    directory.mkdir()
    stale = directory / "task__seed1.jsonl"
    stale.write_text('{"round": 1}\n')
    optimizer = object.__new__(LLMOptimizer)
    optimizer._trace_path_cache = None
    resolved = optimizer._trace_path()
    assert resolved == stale
    assert not resolved.exists()
    archived = list((directory / "superseded").glob("task__seed1.*.jsonl"))
    assert len(archived) == 1
    assert optimizer._trace_path() == resolved


def test_release_contains_only_clean_llm_v2_and_sanitized_columns():
    frame = pd.read_parquet(ROOT / "results/primary/llm_v2.parquet")
    assert frame["experiment_id"].eq("llm_v2").all()
    forbidden = {
        "prompt",
        "response",
        "sequence",
        "selected_id",
        "provider_request_id",
        "config_path",
    }
    assert forbidden.isdisjoint(frame.columns)
    audit = pd.read_csv(ROOT / "evidence/tables/llm_audit.csv")
    assert audit["cohort"].tolist() == ["clean_llm_icbo_v2"]
    assert audit["n_runs"].tolist() == [245]


def test_local_qwen_process_excludes_credential_like_environment_values():
    sensitive_name = "MODEL_" + "ACCESS_" + "TOKEN"
    environment = _local_llm_environment(
        {"PATH": "/usr/bin", sensitive_name: "runtime-only-value"}
    )
    assert environment == {"PATH": "/usr/bin"}


def test_all_configs_freeze_one_model_revision_and_five_seed_manifest():
    configs = sorted(
        (ROOT / "configs/experiments/llm_v2/tasks").glob("*/*.yaml")
    )
    assert len(configs) == 49
    revisions = set()
    for path in configs:
        import yaml

        config = yaml.safe_load(path.read_text())
        revisions.add(config["bo"]["init_args"]["llm_model_revision"])
    assert revisions == {"95a723d08a9490559dae23d0cff1d9466213d989"}


def test_matched_manifest_does_not_overstate_candidate_level_start_identity():
    manifest = yaml.safe_load(
        (
            ROOT
            / "manifests/experiments/llm_v2_matched_fmbo.yaml"
        ).read_text()
    )
    alignment = manifest["configuration"]["initialization_alignment"]
    assert alignment["seed_labels"] == [1, 2, 3, 4, 5]
    assert alignment["candidate_identity"].startswith("Not asserted")


def test_llm_manifest_hashes_the_shipped_prompt_implementation():
    manifest = yaml.safe_load(
        (ROOT / "manifests/experiments/llm_v2.yaml").read_text()
    )
    prompt = manifest["configuration"]["prompt_template"]
    path = ROOT / prompt["path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == prompt["sha256"]
