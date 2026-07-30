"""Offline tests for the manifest-driven parquet producer."""

import json
from pathlib import Path
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq

from sciopt.parquet_production import (
    build_jobs,
    load_yaml,
    validate_production_manifest,
)


ROOT = Path(__file__).resolve().parents[1]
COHORT = load_yaml(ROOT / "configs" / "paper" / "cohort.yaml")
PRODUCTION = load_yaml(ROOT / "configs" / "paper" / "parquet_production.yaml")


def test_production_manifest_defines_all_122_canonical_jobs():
    assert validate_production_manifest(COHORT, PRODUCTION) == []
    jobs = build_jobs(
        COHORT,
        PRODUCTION,
        model_sets=("primary", "alternative"),
    )
    assert len(jobs) == 122
    assert len({job.relative_output for job in jobs}) == 122
    assert {job.runtime["backend"] for job in jobs} == {
        "esmc",
        "hf_causal_lm",
        "hf_masked_lm",
        "ntv3_kstripe",
        "saprot",
        "smited",
        "evo2",
    }


def test_deterministic_cli_smoke_is_schema_exact_and_resumable(tmp_path):
    command = [
        sys.executable,
        str(ROOT / "scripts" / "produce_paper_parquets.py"),
        "--task",
        "nelfe_aptamer",
        "--foundation-model",
        "primary",
        "--backend",
        "deterministic",
        "--smoke-n",
        "3",
        "--output-root",
        str(tmp_path),
    ]
    first = subprocess.run(
        command,
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "written" in first.stdout
    second = subprocess.run(
        command,
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "reused" in second.stdout

    output = (
        tmp_path
        / ".sciopt_artifacts"
        / "parquet-smoke"
        / "rna"
        / "rnafm__nelfe_aptamer.parquet"
    )
    table = pq.read_table(output)
    assert table.num_rows == 3
    assert table.column_names == [
        "row_id",
        "sequence",
        "target",
        "pll",
        "ppl",
        "emb",
    ]
    assert table.schema.field("row_id").type == pa.int64()
    assert table.schema.field("target").type == pa.float32()
    assert table.schema.field("pll").type == pa.float32()
    assert table.schema.field("ppl").type == pa.float32()
    emb_type = table.schema.field("emb").type
    assert pa.types.is_fixed_size_list(emb_type)
    assert emb_type.list_size == 640
    assert emb_type.value_type == pa.float16()

    receipt = json.loads(output.with_suffix(".meta.json").read_text())
    assert receipt["complete"] is True
    assert receipt["scientific_features"] is False
    assert receipt["model_revision"] == (
        "7d6e73ad3b48e042b378f9a788a56ccb4d573a27"
    )
    assert receipt["dataset_sha256"] == (
        "b1f85af367998f3880737292ed04d740f0b92bcb77e2e0843b7de800ad7cfb60"
    )
    assert "pipeline_git_commit" not in receipt
    assert str(tmp_path) not in json.dumps(receipt)
