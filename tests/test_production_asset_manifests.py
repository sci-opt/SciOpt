from pathlib import Path

import pandas as pd
import yaml

from sciopt.reproduce.assets import _records
from sciopt.reproduce.verify import (
    verify_configuration_receipts,
    verify_production_asset_manifests,
    verify_qwen_production_runtime,
)


ROOT = Path(__file__).resolve().parents[1]


def test_production_asset_manifests_cover_every_reported_input():
    errors, warnings = verify_production_asset_manifests(ROOT)
    assert errors == []
    assert any("122 FM feature tables" in warning for warning in warnings)

    records = _records(ROOT)
    by_section = {}
    for record in records.values():
        by_section.setdefault(record["_section"], 0)
        by_section[record["_section"]] += 1
    assert by_section["feature_assets"] == 122
    assert by_section["representation_assets"] == 60
    assert by_section["saprot_structure_assets"] == 18


def test_representation_matrix_has_no_removed_initialization_control():
    production = yaml.safe_load(
        (
            ROOT / "configs/production/representation_controls.yaml"
        ).read_text(encoding="utf-8")
    )
    assert set(production["representations"]) == {
        "ae_pool",
        "dae_pool",
        "llm_t5base",
    }
    frame = pd.read_csv(ROOT / "manifests/representation_assets.csv")
    assert set(frame["representation"]) == set(production["representations"])
    assert len(frame) == 60


def test_saprot_inputs_are_row_aligned_and_checksum_pinned():
    cohort = yaml.safe_load(
        (ROOT / "configs/paper/cohort.yaml").read_text(encoding="utf-8")
    )
    protein = {
        task["name"]: task["rows"]
        for task in cohort["tasks"]
        if task["modality"] == "protein"
    }
    frame = pd.read_csv(ROOT / "manifests/saprot_structure_assets.csv")
    assert set(frame["task"]) == set(protein)
    assert len(frame) == 18
    assert frame["id"].is_unique
    assert frame["path"].is_unique
    assert frame["sha256"].str.fullmatch(r"[0-9a-f]{64}").all()
    assert {
        row.task: int(row.rows) for row in frame.itertuples(index=False)
    } == protein


def test_t5_control_model_has_an_immutable_revision():
    assets = yaml.safe_load(
        (ROOT / "manifests/assets.yaml").read_text(encoding="utf-8")
    )
    matches = [
        asset
        for asset in assets["model_assets"]
        if asset["id"] == "foundation-model:t5-base"
    ]
    assert len(matches) == 1
    assert matches[0]["revision"] == (
        "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1"
    )


def test_every_experiment_configuration_receipt_is_current():
    errors, warnings = verify_configuration_receipts(ROOT)
    assert errors == []
    assert warnings == []


def test_qwen_runtime_freezes_the_exact_isolated_production_stack():
    errors, warnings = verify_qwen_production_runtime(ROOT)
    assert errors == []
    assert any("Python 3.12.11/CUDA 12.9.1" in warning for warning in warnings)


def test_qwen_runtime_is_shipped_but_not_added_to_the_core_lock():
    release = yaml.safe_load(
        (ROOT / "manifests/release.yaml").read_text(encoding="utf-8")
    )
    assert "configs/production/qwen_vllm.yaml" in release["required"]
    assert "scripts/build_qwen_vllm_env.sh" in release["required"]
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    llm_extra = pyproject.split("llm = [", 1)[1].split("]", 1)[0]
    assert "vllm" not in llm_extra.lower()
