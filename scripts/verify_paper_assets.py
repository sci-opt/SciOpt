#!/usr/bin/env python3
"""Validate the exact 61-task release cohort, datasets, and cached embeddings."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from sciopt.assets import resolve_asset_path
from sciopt.parquet_production import validate_production_manifest

MANIFEST = ROOT / "configs" / "paper" / "cohort.yaml"
DATA_LICENSES = ROOT / "DATA_LICENSES.yaml"
ASSET_MANIFEST = ROOT / "manifests" / "assets.yaml"
DATA_SOURCE_MANIFEST = ROOT / "manifests" / "dataset_sources.yaml"
PARQUET_PRODUCTION = ROOT / "configs" / "paper" / "parquet_production.yaml"
TASK_ROOT = ROOT / "configs" / "paper" / "tasks"
METHOD_ROOT = ROOT / "configs" / "paper" / "methods"

EXPECTED_METHODS = {
    "random",
    "zero_shot",
    "rf_greedy",
    "linear_greedy",
    "mlp_greedy",
    "rf_logei",
    "gp_logei",
    "mlp_ensemble",
    "vbll",
}
EXPECTED_TASKS = {
    "protein": {
        "aav",
        "alpha_amylase",
        "brenan",
        "cas12f",
        "doud",
        "gb1",
        "giacomelli",
        "haddox",
        "hydro",
        "ired",
        "jones",
        "lee",
        "meltome_human",
        "meltome_mixed",
        "phoq",
        "stiffler",
        "trpb_4site",
        "zikv_E",
    },
    "chemistry": {
        "d3r_dopamine",
        "delta_opioid",
        "enamine10k",
        "f2_thrombin",
        "fx_factor_x",
        "hrh3_histamine",
        "kappa_opioid",
        "laser_multi10k",
        "mor_mu_opioid",
        "photovoltaics_pce10k",
        "pparg",
        "serotonin_5ht1a",
    },
    "rna": {
        "andreasson_ribozyme",
        "cpeb3_ribozyme",
        "domingo_trna",
        "hairpin_ribozyme",
        "hammerhead_ribozyme",
        "hdv_ribozyme",
        "ke_mrna",
        "mcrae_5tu_ribozyme",
        "mcrae_t1_ribozyme",
        "nelfe_aptamer",
        "osa_twister_ribozyme",
        "peri_ribozyme",
        "pistol_aptazyme",
        "soo_ribozyme",
        "sup4_trna_tyr",
        "trna_arg",
        "twister_ribozyme",
        "zhang_line1_full_ribozyme",
        "zhang_line1_mini_ribozyme",
        "zhang_or4k15_ribozyme",
    },
    "dna": {
        "barbadilla_hepg2",
        "barbadilla_hepg2_nutlin3a_lfc",
        "barbadilla_k562",
        "barbadilla_k562_heatshock_lfc",
        "barbadilla_k562_pma_lfc",
        "deepstarr_dev",
        "deepstarr_hk",
        "dream",
        "gosai_hepg2",
        "gosai_k562",
        "gosai_sknsh",
    },
}
EXPECTED_MODELS = {
    "primary": {
        "protein": {
            "key": "esmc_600m",
            "model_id": "biohub/esmc-600m-2024-12",
            "revision": "e4d83bc7e10fd55c92e598e545f4a76bf04a6e5c",
            "embedding_dim": 1152,
            "pooling": "average_no_special",
        },
        "chemistry": {
            "key": "chemfm_1b",
            "model_id": "ChemFM/ChemFM-1B",
            "revision": "f99dc2e89726539bb9cf31b2e2b4360650bac6a8",
            "embedding_dim": 2048,
            "pooling": "average_no_special",
        },
        "rna": {
            "key": "rnafm",
            "model_id": "multimolecule/rnafm",
            "revision": "7d6e73ad3b48e042b378f9a788a56ccb4d573a27",
            "embedding_dim": 640,
            "pooling": "average_no_special",
        },
        "dna": {
            "key": "ntv3_650m",
            "model_id": "InstaDeepAI/NTv3_650M_pre",
            "revision": "5e6050bed864a5a8fb32481096bf555495316b31",
            "embedding_dim": 1536,
            "pooling": "average_no_special",
        },
    },
    "alternative": {
        "protein": {
            "key": "saprot_650m",
            "model_id": "westlake-repl/SaProt_650M_AF2",
            "revision": "d9b9ad00ef61c0990e611b2b43f2231c7de24b38",
            "embedding_dim": 1280,
            "pooling": "average_no_special",
        },
        "chemistry": {
            "key": "smited_289m",
            "model_id": "ibm-research/materials.smi-ted",
            "revision": "414c3ea0a8603ef49d1c5bb3db336e09877c01ce",
            "embedding_dim": 768,
            "pooling": "average_no_special",
        },
        "rna": {
            "key": "rinalmo_giga",
            "model_id": "multimolecule/rinalmo-giga",
            "revision": "2a71f6f98fb41dd2e6542a5e131d3778111d1468",
            "embedding_dim": 1280,
            "pooling": "average_no_special",
        },
        "dna": {
            "key": "evo2_1b_base",
            "model_id": "arcinstitute/evo2_1b_base",
            "revision": "2279e1df422c991037470302360edd40d0d2ea1e",
            "embedding_dim": 1920,
            "pooling": "average_no_special",
        },
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest() -> dict:
    with MANIFEST.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_data_licenses() -> dict:
    with DATA_LICENSES.open(encoding="utf-8") as handle:
        pointer = yaml.safe_load(handle)
    authoritative = pointer.get("authoritative_manifest")
    if authoritative:
        with (ROOT / authoritative).open(encoding="utf-8") as handle:
            return yaml.safe_load(handle)
    return pointer


def load_parquet_production() -> dict:
    with PARQUET_PRODUCTION.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def bundled_task_names(data_licenses: dict) -> set[str]:
    if "task_pool_receipts" in data_licenses:
        return {
            receipt["task"]
            for receipt in data_licenses["task_pool_receipts"]
            if receipt.get("review_status") == "verified-redistributable"
            and receipt.get("redistribution_decision")
            == "include-in-release-archive"
        }
    sources = data_licenses.get("sources", {})
    source_ids = data_licenses.get("bundled", {}).get("source_ids", [])
    return {
        task_name
        for source_id in source_ids
        for task_name in sources.get(source_id, {}).get("tasks", [])
    }


def validate_data_licenses(manifest: dict, data_licenses: dict) -> list[str]:
    if "task_pool_receipts" in data_licenses:
        return validate_task_rights_ledger(manifest, data_licenses)
    errors = []
    manifest_tasks = {task["name"]: task for task in manifest["tasks"]}
    sources = data_licenses.get("sources", {})
    bundle_config = data_licenses.get("bundled", {})
    bundled_source_ids = bundle_config.get("source_ids", [])
    rebuild_receipts = bundle_config.get("exact_rebuild_receipts", {})
    source_by_task = {}

    if data_licenses.get("scope", {}).get("bundled_data_covered_by_code_license"):
        errors.append("bundled data must remain outside the code license")
    if len(bundled_source_ids) != len(set(bundled_source_ids)):
        errors.append("bundled source roster contains duplicates")
    unknown_bundled_sources = set(bundled_source_ids).difference(sources)
    if unknown_bundled_sources:
        errors.append(
            f"unknown bundled data sources: {sorted(unknown_bundled_sources)}"
        )

    for source_id, source in sources.items():
        required = {
            "name",
            "manifest_source",
            "tasks",
            "upstream_url",
            "license_expression",
            "access",
            "redistribution",
            "release_status",
        }
        missing = required.difference(source)
        if missing:
            errors.append(
                f"data source {source_id}: missing metadata {sorted(missing)}"
            )
        if source.get("redistribution") not in {
            "permitted",
            "restricted",
            "unresolved",
        }:
            errors.append(
                f"data source {source_id}: invalid redistribution status"
            )
        is_bundled = source_id in bundled_source_ids
        if is_bundled and source.get("redistribution") != "permitted":
            errors.append(
                f"data source {source_id}: bundled source is not redistributable"
            )
        if is_bundled and source.get("release_status") != "bundled":
            errors.append(
                f"data source {source_id}: bundled source has inconsistent release status"
            )
        if not is_bundled and source.get("release_status") == "bundled":
            errors.append(
                f"data source {source_id}: external source is marked bundled"
            )
        for task_name in source.get("tasks", []):
            if task_name in source_by_task:
                errors.append(
                    f"{task_name}: listed under multiple data-license sources"
                )
            source_by_task[task_name] = source_id

    if set(source_by_task) != set(manifest_tasks):
        errors.append(
            "data-license task roster does not exactly match the 61-task cohort"
        )

    for task_name, task in manifest_tasks.items():
        source_id = source_by_task.get(task_name)
        if source_id is None:
            continue
        source = sources[source_id]
        if task["source"] != source.get("manifest_source"):
            errors.append(
                f"{task_name}: cohort source {task['source']!r} does not match "
                f"data-license source {source.get('manifest_source')!r}"
            )
        if task["source_url"] != source.get("upstream_url"):
            errors.append(
                f"{task_name}: cohort source URL does not match data-license source"
            )

    bundled_tasks = bundled_task_names(data_licenses)
    for task_name in bundled_tasks:
        task = manifest_tasks.get(task_name)
        if task is None:
            errors.append(f"{task_name}: bundled task is outside the cohort")
            continue
        data_path = ROOT / task["data_path"]
        if not data_path.is_file():
            errors.append(f"{task_name}: bundled dataset is missing")
        elif sha256(data_path) != task["sha256"]:
            errors.append(f"{task_name}: bundled dataset SHA-256 mismatch")

    for task_name, entry in rebuild_receipts.items():
        task = manifest_tasks.get(task_name)
        if task_name not in bundled_tasks or task is None:
            errors.append(f"{task_name}: rebuild receipt is outside the bundle")
            continue
        if entry.get("path") != task["data_path"]:
            errors.append(f"{task_name}: rebuild path does not match cohort")
        if entry.get("rows") != task["rows"]:
            errors.append(f"{task_name}: rebuild row count does not match cohort")
        if entry.get("processed_sha256") != task["sha256"]:
            errors.append(f"{task_name}: rebuild hash does not match cohort")

    return errors


def validate_task_rights_ledger(
    manifest: dict, data_licenses: dict
) -> list[str]:
    """Validate the task-level rights ledger without collapsing licenses."""
    errors: list[str] = []
    manifest_tasks = {task["name"]: task for task in manifest["tasks"]}
    receipts = data_licenses.get("task_pool_receipts", [])
    by_task: dict[str, dict] = {}
    source_reviews = data_licenses.get("source_reviews", [])
    paper_reviews = data_licenses.get("paper_reviews", [])
    source_ids = {source["id"] for source in source_reviews}
    paper_ids = {paper["id"] for paper in paper_reviews}
    if len(source_reviews) != len(source_ids):
        errors.append("source-rights ledger contains duplicate source IDs")
    if len(paper_reviews) != len(paper_ids):
        errors.append("paper ledger contains duplicate paper IDs")
    if data_licenses.get("generated_from") != (
        "manifests/dataset_sources.yaml"
    ):
        errors.append("task-rights ledger has an unknown source manifest")
    if not DATA_SOURCE_MANIFEST.is_file():
        errors.append("audited dataset-source manifest is missing")
        source_manifest = {}
    else:
        source_manifest = yaml.safe_load(
            DATA_SOURCE_MANIFEST.read_text(encoding="utf-8")
        )
        source_tasks = source_manifest.get("tasks", {})
        if set(source_tasks) != set(manifest_tasks):
            errors.append(
                "dataset-source manifest does not exactly cover the cohort"
            )
    for receipt in receipts:
        task_name = receipt.get("task")
        if task_name in by_task:
            errors.append(f"{task_name}: duplicate task-level rights receipt")
            continue
        by_task[task_name] = receipt
        required_rights = {
            "software",
            "raw_data",
            "processed_data",
            "model_weights",
            "derived_results",
        }
        missing = required_rights - set(receipt.get("rights", {}))
        if missing:
            errors.append(
                f"{task_name}: missing separated rights {sorted(missing)}"
            )
        if receipt.get("source_id") not in source_ids:
            errors.append(
                f"{task_name}: unknown source review {receipt.get('source_id')!r}"
            )
        paper = receipt.get("primary_paper", {})
        required_paper = {"id", "title", "year", "doi", "url"}
        if not required_paper.issubset(paper):
            errors.append(f"{task_name}: incomplete primary-paper receipt")
        elif paper["id"] not in paper_ids:
            errors.append(
                f"{task_name}: unknown paper review {paper['id']!r}"
            )
        source_mapping = source_manifest.get("tasks", {}).get(task_name, {})
        if source_mapping and (
            source_mapping.get("distribution") != receipt.get("source_id")
            or source_mapping.get("primary_paper") != paper.get("id")
        ):
            errors.append(
                f"{task_name}: generated source/paper mapping is stale"
            )
        verified = receipt.get("review_status") == "verified-redistributable"
        decision = receipt.get("redistribution_decision")
        if verified != (decision == "include-in-release-archive"):
            errors.append(
                f"{task_name}: review status and archive decision disagree"
            )
        if receipt.get("review_status") not in {
            "verified-redistributable",
            "review-needed-external",
        }:
            errors.append(f"{task_name}: invalid task review status")
        for right_name in ("raw_data", "processed_data"):
            right = receipt.get("rights", {}).get(right_name, {})
            if right.get("status") != receipt.get("review_status"):
                errors.append(
                    f"{task_name}: {right_name} status disagrees with review"
                )
            if " OR " in str(right.get("license", "")):
                errors.append(
                    f"{task_name}: composite {right_name} license expression"
                )
    if set(by_task) != set(manifest_tasks):
        errors.append(
            "task-level rights ledger does not exactly cover the 61-task cohort"
        )
        return errors
    for task_name, task in manifest_tasks.items():
        receipt = by_task[task_name]
        if receipt.get("processed_path") != task["data_path"]:
            errors.append(f"{task_name}: processed path differs from cohort")
        if receipt.get("processed_sha256") != task["sha256"]:
            errors.append(f"{task_name}: processed hash differs from cohort")
        if receipt.get("processed_rows") != task["rows"]:
            errors.append(f"{task_name}: processed row count differs from cohort")
        if receipt.get("review_status") == "verified-redistributable":
            path = ROOT / task["data_path"]
            if not path.is_file():
                errors.append(f"{task_name}: verified release dataset is missing")
            elif sha256(path) != task["sha256"]:
                errors.append(
                    f"{task_name}: verified release dataset SHA-256 mismatch"
                )
    verified_count = sum(
        receipt.get("review_status") == "verified-redistributable"
        for receipt in receipts
    )
    external = [
        receipt["task"]
        for receipt in receipts
        if receipt.get("review_status") == "review-needed-external"
    ]
    external_sources = sorted(
        {
            receipt["source_id"]
            for receipt in receipts
            if receipt.get("review_status") == "review-needed-external"
        }
    )
    expected_summary = {
        "total": len(receipts),
        "verified_redistributable": verified_count,
        "review_needed_external": len(external),
        "external_source_groups": len(external_sources),
        "external_sources": external_sources,
        "external_tasks": external,
    }
    if data_licenses.get("task_summary") != expected_summary:
        errors.append("task-rights summary is stale")
    return errors


def validate_release_surface(manifest: dict) -> list[str]:
    errors = []
    tasks = manifest["tasks"]
    methods = manifest["methods"]
    models = manifest["foundation_models"]
    task_names = [task["name"] for task in tasks]
    expected_modality_counts = {
        "protein": 18,
        "chemistry": 12,
        "rna": 20,
        "dna": 11,
    }

    if len(tasks) != 61:
        errors.append(f"cohort has {len(tasks)} tasks, expected 61")
    if len(task_names) != len(set(task_names)):
        errors.append("cohort contains duplicate task names")
    actual_modality_counts = {
        modality: sum(task["modality"] == modality for task in tasks)
        for modality in expected_modality_counts
    }
    if actual_modality_counts != expected_modality_counts:
        errors.append(
            f"cohort modality counts are {actual_modality_counts}, "
            f"expected {expected_modality_counts}"
        )
    actual_tasks = {
        modality: {
            task["name"] for task in tasks if task["modality"] == modality
        }
        for modality in EXPECTED_TASKS
    }
    if actual_tasks != EXPECTED_TASKS:
        errors.append("task roster does not exactly match the 61 paper tasks")
    if set(methods) != EXPECTED_METHODS or len(methods) != len(EXPECTED_METHODS):
        errors.append("method roster does not exactly match the nine paper methods")
    if models != EXPECTED_MODELS:
        errors.append("foundation-model metadata does not exactly match the paper roster")
    if set(models) != {"primary", "alternative"}:
        errors.append(
            "foundation-model roster must contain primary and alternative sets"
        )
    else:
        modalities = {"protein", "chemistry", "rna", "dna"}
        for model_set, entries in models.items():
            if set(entries) != modalities:
                errors.append(
                    f"{model_set} foundation-model set must contain exactly "
                    "protein, chemistry, RNA, and DNA entries"
                )
            for modality, model in entries.items():
                required = {
                    "key",
                    "model_id",
                    "revision",
                    "embedding_dim",
                    "pooling",
                }
                if not required.issubset(model):
                    errors.append(
                        f"{model_set}/{modality}: incomplete foundation-model metadata"
                    )
        for task in tasks:
            paths = task.get("embedding_paths", {})
            if set(paths) != {"primary", "alternative"}:
                errors.append(
                    f"{task['name']}: embedding paths must contain primary and alternative"
                )
                continue
            for model_set in ("primary", "alternative"):
                key = models[model_set][task["modality"]]["key"]
                expected = (
                    f"embeddings/enriched/{task['modality']}/"
                    f"{key}__{task['name']}.parquet"
                )
                if paths[model_set] != expected:
                    errors.append(
                        f"{task['name']}/{model_set}: embedding path mismatch"
                    )

    task_files = sorted(TASK_ROOT.glob("*/*.yaml"))
    method_files = sorted(METHOD_ROOT.glob("*.yaml"))
    if {path.stem for path in task_files} != set(task_names):
        errors.append("task config files do not exactly match the manifest")
    if {path.stem for path in method_files} != set(methods):
        errors.append("method config files do not exactly match the manifest")
    return errors


def validate_task(
    task: dict,
    models: dict,
    model_sets: tuple[str, ...],
    check_hash: bool,
    check_embeddings: bool,
) -> list[str]:
    errors = []
    name = task["name"]
    try:
        data_path = resolve_asset_path(task["data_path"])
    except FileNotFoundError:
        return [f"{name}: missing dataset {task['data_path']}"]

    try:
        frame = pd.read_csv(data_path, low_memory=False)
    except Exception as exc:
        return [f"{name}: cannot read dataset: {exc}"]

    required = {task["input_column"], task["target_column"]}
    missing = required.difference(frame.columns)
    if missing:
        errors.append(f"{name}: missing dataset columns {sorted(missing)}")
    if len(frame) != task["rows"]:
        errors.append(f"{name}: {len(frame)} rows, expected {task['rows']}")
    if check_hash and sha256(data_path) != task["sha256"]:
        errors.append(f"{name}: dataset SHA-256 mismatch")

    if not check_embeddings:
        return errors

    for model_set in model_sets:
        embedding_path_value = task["embedding_paths"][model_set]
        label = f"{name}/{model_set}"
        try:
            embedding_path = resolve_asset_path(embedding_path_value)
        except FileNotFoundError:
            errors.append(f"{label}: missing embeddings {embedding_path_value}")
            continue
        try:
            table = pq.read_table(embedding_path)
        except Exception as exc:
            errors.append(f"{label}: cannot read embeddings: {exc}")
            continue

        required_columns = {"row_id", "sequence", "target", "pll", "ppl", "emb"}
        missing_columns = required_columns.difference(table.column_names)
        if missing_columns:
            errors.append(
                f"{label}: missing embedding columns {sorted(missing_columns)}"
            )
            continue
        if table.num_rows != len(frame):
            errors.append(
                f"{label}: embedding rows {table.num_rows}, expected {len(frame)}"
            )
            continue
        expected_types = {
            "row_id": pa.int64(),
            "sequence": pa.string(),
            "target": pa.float32(),
            "pll": pa.float32(),
            "ppl": pa.float32(),
        }
        for column, expected_type in expected_types.items():
            actual_type = table.schema.field(column).type
            if actual_type != expected_type:
                errors.append(
                    f"{label}: {column} type {actual_type}, expected {expected_type}"
                )
        emb_type = table.schema.field("emb").type
        expected_dim = models[model_set][task["modality"]]["embedding_dim"]
        if not hasattr(emb_type, "list_size") or emb_type.list_size != expected_dim:
            errors.append(
                f"{label}: embedding dimension "
                f"{getattr(emb_type, 'list_size', None)}, expected {expected_dim}"
            )
        elif emb_type.value_type != pa.float16():
            errors.append(
                f"{label}: embedding value type {emb_type.value_type}, "
                "expected halffloat"
            )
        row_ids = table.column("row_id").to_numpy()
        if not np.array_equal(row_ids, np.arange(len(frame), dtype=np.int64)):
            errors.append(f"{label}: row_id is not zero-based dataset row order")
        sequences = table.column("sequence").to_pylist()
        expected_sequences = frame[task["input_column"]].astype(str).tolist()
        if sequences != expected_sequences:
            errors.append(
                f"{label}: embedding sequence order does not match the dataset"
            )
        targets = table.column("target").to_numpy()
        expected_targets = pd.to_numeric(
            frame[task["target_column"]], errors="coerce"
        ).to_numpy(dtype=np.float32)
        if not np.array_equal(targets, expected_targets, equal_nan=True):
            errors.append(
                f"{label}: embedding targets/order do not match the dataset"
            )
        pll = table.column("pll").to_numpy()
        ppl = table.column("ppl").to_numpy()
        if not np.array_equal(np.isnan(pll), np.isnan(ppl)):
            errors.append(f"{label}: PLL/perplexity NaN masks differ")
        finite = np.isfinite(pll)
        if finite.any():
            with np.errstate(over="ignore"):
                expected_ppl = np.exp(-pll[finite]).astype(np.float32)
            if not np.allclose(
                ppl[finite], expected_ppl, rtol=2e-5, equal_nan=True
            ):
                errors.append(
                    f"{label}: perplexity is inconsistent with exp(-PLL)"
                )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs-only",
        action="store_true",
        help="Check the 61-task/nine-method release surface without local assets",
    )
    parser.add_argument(
        "--bundled-only",
        action="store_true",
        help="Check release metadata and only the intentionally bundled datasets",
    )
    parser.add_argument(
        "--skip-hash", action="store_true", help="Skip dataset SHA-256 checks"
    )
    parser.add_argument(
        "--skip-embeddings",
        "--datasets-only",
        dest="skip_embeddings",
        action="store_true",
        help="Check datasets only",
    )
    parser.add_argument(
        "--foundation-model",
        choices=("primary", "alternative", "both"),
        default="both",
        help="Embedding set to validate (default: both)",
    )
    args = parser.parse_args()
    if args.configs_only and args.bundled_only:
        parser.error("--configs-only and --bundled-only cannot be combined")

    manifest = load_manifest()
    errors = validate_release_surface(manifest)
    production = load_parquet_production()
    errors.extend(
        f"parquet production: {error}"
        for error in validate_production_manifest(manifest, production)
    )
    data_licenses = load_data_licenses()
    errors.extend(validate_data_licenses(manifest, data_licenses))
    if not args.configs_only:
        model_sets = (
            ("primary", "alternative")
            if args.foundation_model == "both"
            else (args.foundation_model,)
        )
        bundled_tasks = bundled_task_names(data_licenses)
        selected_tasks = (
            [
                task
                for task in manifest["tasks"]
                if task["name"] in bundled_tasks
            ]
            if args.bundled_only
            else manifest["tasks"]
        )
        for task in selected_tasks:
            errors.extend(
                validate_task(
                    task,
                    models=manifest["foundation_models"],
                    model_sets=model_sets,
                    check_hash=not args.skip_hash,
                    check_embeddings=not args.skip_embeddings
                    and not args.bundled_only,
                )
            )

    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(
        f"OK: {len(manifest['tasks'])} tasks, {len(manifest['methods'])} methods, "
        "8 foundation models (4 primary + 4 alternative)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
