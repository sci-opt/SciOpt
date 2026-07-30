import hashlib
import inspect
from pathlib import Path

import pandas as pd
import pytest
import yaml

from sciopt.data.module import BaseDataModule
from sciopt.reproduce.artifacts import RunRecorder
from sciopt.reproduce.sgpo_runner import SGPOBaselineConfig, run_sgpo
from sciopt.reproduce.sgpo_tasks import TASKS


ROOT = Path(__file__).resolve().parents[1]


def test_sgpo_native_data_configs_use_supported_constructor_fields():
    supported = set(inspect.signature(BaseDataModule.__init__).parameters)
    for path in sorted(
        (ROOT / "configs/paper/sgpo_comparison").glob("*/*.yaml")
    ):
        config = yaml.safe_load(path.read_text())
        assert set(config["data"]["init_args"]) <= supported, path


def test_sgpo_contract_is_three_by_four_by_five():
    manifest = yaml.safe_load(
        (ROOT / "manifests/experiments/sgpo_comparison.yaml").read_text()
    )
    assert manifest["expected_cell_count"] == 60
    assert len(manifest["matrix"]["tasks"]) == 3
    assert len(manifest["matrix"]["methods"]) == 4
    assert manifest["matrix"]["seeds"] == [1, 2, 3, 4, 5]
    frame = pd.read_parquet(ROOT / "results/primary/sgpo.parquet")
    assert len(
        frame[["task", "method", "seed"]].drop_duplicates()
    ) == 60


def test_sgpo_claim_is_scoped_to_densely_measured_pools():
    claims = yaml.safe_load((ROOT / "manifests/claims.yaml").read_text())
    claim = next(row for row in claims["claims"] if row["id"] == "sgpo_scope")
    assert "densely measured" in claim["population"]
    assert any(
        "absent from a measured pool" in caveat for caveat in claim["caveats"]
    )


def test_full_measured_pools_and_embedding_receipts_are_released():
    assets = yaml.safe_load((ROOT / "manifests/assets.yaml").read_text())
    pools = [
        record
        for record in assets["sgpo_assets"]
        if record["kind"] == "measured-pool"
    ]
    assert len(pools) == 3
    for record in pools:
        path = ROOT / record["path"]
        assert record["distribution"] == "bundled"
        assert record["license_status"] == "verified-redistributable"
        assert record["redistribution_decision"] == "include-in-release-archive"
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
        assert len(pd.read_parquet(path)) == record["rows"]
    embeddings = [
        record
        for record in assets["sgpo_assets"]
        if record["kind"] == "derived-embedding"
    ]
    assert len(embeddings) == 3
    assert all(
        len(record["sha256"]) == 64
        and len(record["model_revision"]) == 40
        and record["source_pool"].startswith("sgpo-pool-")
        for record in embeddings
    )


def test_upstream_commit_license_notice_and_initializations_are_frozen():
    vendor = ROOT / "src/sciopt/_vendor/sgpo"
    commit = (vendor / "UPSTREAM_COMMIT").read_text().strip()
    assert len(commit) == 40 and set(commit) <= set("0123456789abcdef")
    assert "Apache License" in (vendor / "LICENSE").read_text()
    notice = (vendor / "NOTICE.md").read_text().lower()
    assert "third-party origin" in notice
    assert "modification status" in notice
    for task in TASKS:
        for seed in range(5):
            for suffix in ("csv", "fasta"):
                path = (
                    ROOT
                    / "configs/paper/sgpo_comparison/initialization"
                    / task
                    / f"seed_{seed}.{suffix}"
                )
                assert path.is_file()
                assert hashlib.sha256(path.read_bytes()).hexdigest()


def test_candidate_id_mapping_is_exactly_four_residues():
    for spec in TASKS.values():
        for length in spec.positions_by_length:
            assert spec.candidate_id("A" * length) == "AAAA"
        with pytest.raises(ValueError):
            spec.candidate_id("A")


def test_missing_checkpoint_fails_with_staging_instruction(tmp_path):
    config = SGPOBaselineConfig(
        task="gb1_4site",
        seed=0,
        output_dir=tmp_path / "output",
        artifact_root=tmp_path / "assets",
        repo_root=ROOT,
    )
    with pytest.raises(FileNotFoundError, match="sciopt-assets stage"):
        run_sgpo(config)


def test_cpu_run_recorder_tracks_duplicates_and_off_pool_candidates(tmp_path):
    recorder = RunRecorder(
        tmp_path,
        task="toy",
        method="sgpo",
        seed=1,
        candidate_id_column="Combo",
    )
    pool = pd.DataFrame(
        {"Combo": ["AAAA", "BBBB"], "Fitness": [0.1, 0.9]}
    )
    proposals = pd.DataFrame(
        {"sequence": ["AAAA", "AAAA", "CCCC"]}
    )
    recorder.record_proposals(
        proposals,
        pool,
        round_number=1,
        candidate_id_fn=lambda value: value,
    )
    recorder.complete()
    trajectory = pd.read_parquet(tmp_path / "trajectory.parquet")
    assert trajectory["is_duplicate"].tolist() == [False, True, False]
    assert trajectory["in_pool"].tolist() == [True, True, False]
    assert trajectory["is_accepted"].tolist() == [True, False, False]
