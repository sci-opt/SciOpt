"""Dataset-level integrity tests for the exact 61-task paper cohort."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

from sciopt.assets import resolve_asset_path


ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


VERIFIER = _load_script("verify_paper_assets.py")
MANIFEST = VERIFIER.load_manifest()
DATA_LICENSES = VERIFIER.load_data_licenses()
BUNDLED = VERIFIER.bundled_task_names(DATA_LICENSES)
REQUIRE_ALL = os.environ.get("SCIOPT_REQUIRE_ALL_DATA") == "1"


@pytest.mark.paper_data
@pytest.mark.parametrize("task", MANIFEST["tasks"], ids=lambda task: task["name"])
def test_paper_dataset_matches_frozen_receipt(task):
    """Validate every available pool; external pools are opt-in, never hidden."""
    try:
        resolve_asset_path(task["data_path"])
    except FileNotFoundError:
        if task["name"] in BUNDLED or REQUIRE_ALL:
            pytest.fail(f"{task['name']}: required dataset is missing")
        pytest.skip(
            f"{task['name']}: external dataset; stage it with "
            "scripts/stage_paper_data.py"
        )

    errors = VERIFIER.validate_task(
        task,
        models=MANIFEST["foundation_models"],
        model_sets=(),
        check_hash=True,
        check_embeddings=False,
    )
    assert errors == []


def test_default_clone_has_every_rights_gated_release_pool():
    receipts = DATA_LICENSES["task_pool_receipts"]
    expected = {
        receipt["task"]
        for receipt in receipts
        if receipt["review_status"] == "verified-redistributable"
        and receipt["redistribution_decision"] == "include-in-release-archive"
    }
    assert BUNDLED == expected
    assert len(MANIFEST["tasks"]) == 61
    assert all(
        (ROOT / task["data_path"]).is_file()
        for task in MANIFEST["tasks"]
        if task["name"] in BUNDLED
    )
