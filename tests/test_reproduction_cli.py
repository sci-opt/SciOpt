from pathlib import Path

import pandas as pd
import pytest
import yaml

from sciopt.reproduce.cli import main
from sciopt.reproduce.runner import (
    _config_for_cell,
    expand_cells,
    load_experiment,
    manifest_status,
    execution_seed,
    smoke,
    write_slurm_plan,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("identifier", "expected"),
    [
        ("fmbo_sequential", 2745),
        ("fmbo_batch", 13725),
        ("fmbo_alternative_backbone", 2745),
        ("llm_v2", 245),
        ("llm_v2_matched_fmbo", 735),
        ("sgpo_comparison", 60),
        ("rebuttal_representation_bo", 300),
    ],
)
def test_manifest_expansion_matches_declared_cell_count(identifier, expected):
    manifest = load_experiment(ROOT, identifier)
    cells = expand_cells(ROOT, manifest)
    assert len(cells) == manifest["expected_cell_count"] == expected
    assert len(
        {
            (
                cell["task"],
                cell["method"],
                cell["representation"],
                cell["batch_size"],
                cell["seed"],
            )
            for cell in cells
        }
    ) == expected


def test_status_distinguishes_shipped_and_independent_rerun_cells():
    report = manifest_status(ROOT, "llm_v2")
    assert report["expected_cells"] == 245
    assert report["shipped_cells"] == 245
    assert report["local_rerun_cells"] == 0
    assert report["declared_status"] == "offline_verified"


def test_published_gap_ledgers_enumerate_the_exact_missing_cells():
    batch = pd.read_csv(
        ROOT / "manifests/gaps/fmbo_batch_missing_cells.csv"
    )
    assert len(batch) == 180
    assert set(batch["method"]) == {"mlp_ensemble"}
    assert batch.groupby("batch_size").size().to_dict() == {
        24: 8,
        48: 50,
        192: 58,
        384: 64,
    }
    alternative = pd.read_csv(
        ROOT
        / "manifests/gaps/fmbo_alternative_backbone_missing_cells.csv"
    )
    assert alternative.to_dict("records") == [
        {
            "task": "cpeb3_ribozyme",
            "method": "mlp_ensemble",
            "seed": 5,
        },
        {
            "task": "zhang_line1_full_ribozyme",
            "method": "mlp_ensemble",
            "seed": 5,
        },
    ]


def test_release_to_execution_seed_mapping_is_method_specific():
    fmbo = load_experiment(ROOT, "fmbo_sequential")
    assert execution_seed(fmbo, {"method": "random", "seed": 1}) == 1
    assert execution_seed(
        fmbo, {"method": "mlp_ensemble", "seed": 1}
    ) == 0
    sgpo = load_experiment(ROOT, "sgpo_comparison")
    assert execution_seed(
        sgpo, {"method": "vbll_thompson", "seed": 1}
    ) == 0


def test_matched_fmbo_config_uses_frozen_llm_pool_policy(tmp_path):
    manifest = load_experiment(ROOT, "llm_v2_matched_fmbo")
    subsampled = {
        "task": "dream",
        "method": "mlp_greedy",
        "representation": "default",
        "batch_size": 1,
        "seed": 1,
    }
    path = _config_for_cell(ROOT, manifest, subsampled, tmp_path, 1)
    config = yaml.safe_load(path.read_text())
    assert (
        config["data"]["init_args"]["subsample_path"]
        == "datasets/subsamples/dream_3111.npy"
    )
    full_pool = {**subsampled, "task": "gb1"}
    path = _config_for_cell(ROOT, manifest, full_pool, tmp_path, 1)
    config = yaml.safe_load(path.read_text())
    assert "subsample_path" not in config["data"]["init_args"]
    assert config["data"]["init_args"]["deduplicate"] is False


def test_llm_and_sgpo_smokes_are_model_free():
    assert smoke(ROOT, "llm")["task_configs"] == 49
    assert smoke(ROOT, "sgpo")["cells"] == 60


def test_generic_slurm_plan_has_no_account_or_partition(tmp_path, monkeypatch):
    manifest = load_experiment(ROOT, "sgpo_comparison")
    manifest = {**manifest, "output": {**manifest["output"], "location": str(tmp_path)}}
    cells = expand_cells(ROOT, manifest)
    _, script = write_slurm_plan(ROOT, manifest, cells)
    text = script.read_text()
    assert "#SBATCH --array=0-59" in text
    assert "--account" not in text
    assert "--partition" not in text
    assert "sbatch " not in text


def test_cli_status_is_available(capsys):
    assert main(["--repo-root", str(ROOT), "status", "--manifest", "sgpo_comparison"]) == 0
    output = capsys.readouterr().out
    assert '"expected_cells": 60' in output
    assert "externally_blocked_for_rerun" in output
