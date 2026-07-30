"""Offline manifest, result, evidence, figure, and release verification."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import load_yaml, repo_root, sha256
from .release_safety import scan_release_safety


SHA256 = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_EXPERIMENT_FIELDS = {
    "schema_version",
    "id",
    "kind",
    "family",
    "description",
    "command",
    "configuration",
    "status",
}
REQUIRED_RESULT_COLUMNS = {
    "schema_version",
    "experiment_id",
    "run_id",
    "family",
    "task",
    "modality",
    "method",
    "backbone",
    "representation",
    "seed",
    "batch_size",
    "round",
    "evaluation_count",
    "status",
    "config_sha256",
    "input_sha256",
}
FORBIDDEN_RESULT_COLUMNS = {
    "sequence",
    "prompt",
    "response",
    "candidate_id",
    "selected_id",
    "provider_request_id",
    "tracker_entity",
    "source_path",
    "source_receipt",
    "run_dir",
    "config_path",
    "project",
    "group",
}
_MISSING = object()


def _nested_value(value: Any, dotted_path: str) -> Any:
    current = value
    for part in dotted_path.split("."):
        if not isinstance(current, dict) or part not in current:
            return _MISSING
        current = current[part]
    return current


def _resolve_axis(root: Path, spec: Any) -> list[Any]:
    if isinstance(spec, list):
        return spec
    if not isinstance(spec, dict) or len(spec) != 1:
        raise ValueError(f"unsupported matrix axis {spec!r}")
    key, value = next(iter(spec.items()))
    if key == "from_cohort" and value == "paper61":
        cohort = load_yaml(root / "configs/paper/cohort.yaml")
        return [task["name"] for task in cohort["tasks"]]
    if key == "from_configs":
        return sorted(path.stem for path in root.glob(value))
    if key == "from_result":
        return sorted(pd.read_parquet(root / value)["task"].unique())
    raise ValueError(f"unsupported matrix selector {key}: {value}")


def lint_experiment_manifests(root: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    seen: set[str] = set()
    for path in sorted((root / "manifests/experiments").glob("*.yaml")):
        try:
            manifest = load_yaml(path)
        except Exception as error:
            errors.append(f"{path.relative_to(root)}: {error}")
            continue
        missing = REQUIRED_EXPERIMENT_FIELDS - set(manifest)
        if missing:
            errors.append(f"{path.relative_to(root)}: missing fields {sorted(missing)}")
            continue
        identifier = str(manifest["id"])
        if identifier in seen:
            errors.append(f"duplicate experiment ID {identifier}")
        seen.add(identifier)
        if path.stem != identifier:
            errors.append(f"{path.relative_to(root)}: filename must equal id")
        configuration = manifest.get("configuration", {})
        if "overrides" not in configuration:
            errors.append(f"{identifier}: configuration overrides are undocumented")
        if manifest["kind"] != "experiment":
            continue
        matrix = manifest.get("matrix")
        if not isinstance(matrix, dict):
            errors.append(f"{identifier}: missing run matrix")
            continue
        required_axes = {"tasks", "methods", "seeds", "batch_sizes"}
        missing_axes = required_axes - set(matrix)
        if missing_axes:
            errors.append(f"{identifier}: missing axes {sorted(missing_axes)}")
            continue
        try:
            axes = {
                name: _resolve_axis(root, matrix[name])
                for name in required_axes
            }
            if "representations" in matrix:
                axes["representations"] = _resolve_axis(
                    root, matrix["representations"]
                )
        except Exception as error:
            errors.append(f"{identifier}: {error}")
            continue
        for name, values in axes.items():
            if not values or len(values) != len(set(values)):
                errors.append(f"{identifier}: axis {name} is empty or duplicated")
        seeds = axes["seeds"]
        if len(seeds) != 5 or any(not isinstance(seed, int) for seed in seeds):
            errors.append(f"{identifier}: exactly five integer seeds are required")
        seed_mapping = manifest.get("configuration", {}).get("seed_mapping")
        if not isinstance(seed_mapping, dict):
            errors.append(f"{identifier}: configuration.seed_mapping is missing")
        else:
            if seed_mapping.get("release_seeds") != seeds:
                errors.append(
                    f"{identifier}: seed_mapping.release_seeds does not match "
                    "the experiment matrix"
                )
            default_offset = seed_mapping.get("default_execution_offset")
            method_offsets = seed_mapping.get("method_offsets")
            if not isinstance(default_offset, int):
                errors.append(
                    f"{identifier}: default_execution_offset must be an integer"
                )
            if not isinstance(method_offsets, dict) or any(
                method not in axes["methods"]
                or not isinstance(offset, int)
                for method, offset in (method_offsets or {}).items()
            ):
                errors.append(
                    f"{identifier}: method_offsets contains an unknown method "
                    "or non-integer offset"
                )
            if isinstance(default_offset, int) and isinstance(method_offsets, dict):
                for method in axes["methods"]:
                    offset = method_offsets.get(method, default_offset)
                    execution_seeds = [seed + offset for seed in seeds]
                    if min(execution_seeds) < 0 or len(execution_seeds) != len(
                        set(execution_seeds)
                    ):
                        errors.append(
                            f"{identifier}: invalid execution seeds for {method}: "
                            f"{execution_seeds}"
                        )
        count = 1
        for values in axes.values():
            count *= len(values)
        expected = int(manifest.get("expected_cell_count", -1))
        if count != expected:
            errors.append(
                f"{identifier}: expected_cell_count={expected}, matrix expands to {count}"
            )
        output = manifest.get("output", {})
        for field in ("location", "primary_result", "schema", "resume_key"):
            if field not in output:
                errors.append(f"{identifier}: output.{field} is missing")
        if manifest["status"] in {
            "frozen_published_incomplete",
            "externally_blocked_for_rerun",
        }:
            warnings.append(f"{identifier}: {manifest['status']}")
    return errors, warnings


def verify_method_contract(root: Path) -> tuple[list[str], list[str]]:
    """Verify the exact nine reported method configurations."""
    errors: list[str] = []
    warnings: list[str] = []
    contract_path = root / "configs/paper/method_contract.yaml"
    if not contract_path.is_file():
        return ["missing configs/paper/method_contract.yaml"], warnings
    contract = load_yaml(contract_path)
    cohort = load_yaml(root / "configs/paper/cohort.yaml")
    expected_methods = list(cohort.get("methods", []))
    records = contract.get("methods", [])
    method_ids = [record.get("id") for record in records]
    if len(method_ids) != len(set(method_ids)) or method_ids != expected_methods:
        errors.append(
            "method contract must list the cohort's nine methods exactly and in order"
        )
    if len(method_ids) != 9:
        errors.append(f"method contract has {len(method_ids)} methods, expected 9")

    for record in records:
        identifier = record.get("id", "<missing>")
        relative = record.get("config")
        if not isinstance(relative, str):
            errors.append(f"{identifier}: method config path is missing")
            continue
        path = root / relative
        if not path.is_file():
            errors.append(f"{identifier}: missing method config {relative}")
            continue
        expected_hash = record.get("config_sha256")
        if sha256(path) != expected_hash:
            errors.append(f"{identifier}: method config SHA-256 mismatch")
        config = load_yaml(path)
        for dotted_path, expected in record.get("assertions", {}).items():
            actual = _nested_value(config, dotted_path)
            if actual is _MISSING:
                errors.append(f"{identifier}: missing required setting {dotted_path}")
            elif actual != expected:
                errors.append(
                    f"{identifier}: {dotted_path}={actual!r}, expected {expected!r}"
                )
        for dotted_path in record.get("absent_paths", []):
            if _nested_value(config, dotted_path) is not _MISSING:
                errors.append(f"{identifier}: prohibited setting {dotted_path} is present")

    protocol = contract.get("shared_protocol", {})
    if protocol.get("execution_seed_offsets") != {
        "default": 0,
        "mlp_ensemble": -1,
    }:
        errors.append(
            "method contract must freeze the MLP-Ensemble 0..4 execution-seed "
            "mapping"
        )
    task_paths = sorted((root / "configs/paper/tasks").glob("*/*.yaml"))
    if len(task_paths) != int(protocol.get("task_count", -1)):
        errors.append(
            f"shared protocol expects {protocol.get('task_count')} task configs, "
            f"found {len(task_paths)}"
        )
    for path in task_paths:
        task = load_yaml(path)
        args = task.get("data", {}).get("init_args", {})
        initializer = args.get("initializer", {}).get("init_args", {})
        checks = {
            "initializer.method": (
                initializer.get("method"),
                protocol.get("initializer"),
            ),
            "initializer.n_initial": (
                initializer.get("n_initial"),
                protocol.get("initial_observations"),
            ),
            "data.exclude_above": (args.get("exclude_above"), True),
            "data.exclude_quantile": (
                args.get("exclude_quantile"),
                protocol.get("exclude_above_quantile"),
            ),
            "run.n_iters": (
                task.get("run", {}).get("n_iters"),
                protocol.get("sequential_rounds"),
            ),
        }
        for name, (actual, expected) in checks.items():
            if actual != expected:
                errors.append(
                    f"{path.relative_to(root)}: {name}={actual!r}, expected {expected!r}"
                )

    return errors, warnings


def verify_results(root: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    manifest = load_yaml(root / "manifests/results.yaml")
    registered_primary: set[str] = set()
    for shard in manifest.get("shards", []):
        identifier = shard["id"]
        registered_primary.add(shard["path"])
        path = root / shard["path"]
        if not path.is_file():
            errors.append(f"{identifier}: missing {shard['path']}")
            continue
        actual_hash = sha256(path)
        if actual_hash != shard["sha256"]:
            errors.append(f"{identifier}: SHA-256 mismatch")
        frame = pd.read_parquet(path)
        if len(frame) != int(shard["rows"]):
            errors.append(
                f"{identifier}: expected {shard['rows']} rows, found {len(frame)}"
            )
        missing = REQUIRED_RESULT_COLUMNS - set(frame.columns)
        if missing:
            errors.append(f"{identifier}: missing columns {sorted(missing)}")
            continue
        forbidden = FORBIDDEN_RESULT_COLUMNS.intersection(map(str.lower, frame.columns))
        if forbidden:
            errors.append(f"{identifier}: forbidden columns {sorted(forbidden)}")
        if set(frame["experiment_id"].astype(str)) != {identifier}:
            errors.append(f"{identifier}: experiment_id values do not match the shard")
        keys = [
            "experiment_id",
            "task",
            "method",
            "representation",
            "seed",
            "batch_size",
            "round",
        ]
        if frame.duplicated(keys).any():
            errors.append(f"{identifier}: duplicate trajectory steps")
        run_keys = keys[:-1]
        if (
            frame.sort_values(run_keys + ["round"])
            .groupby(run_keys, dropna=False)["evaluation_count"]
            .diff()
            .dropna()
            .lt(0)
            .any()
        ):
            errors.append(f"{identifier}: non-monotone evaluation counts")
        for column in ("config_sha256", "input_sha256"):
            if not frame[column].astype(str).map(lambda value: bool(SHA256.fullmatch(value))).all():
                errors.append(f"{identifier}: invalid {column}")
        actual_cells = frame[run_keys].drop_duplicates().shape[0]
        if actual_cells != int(shard["completed_cells"]):
            errors.append(
                f"{identifier}: result manifest says {shard['completed_cells']} "
                f"cells, found {actual_cells}"
            )
        expected_plus_support = int(shard["expected_cells"]) + int(
            shard.get("supporting_cells", 0)
        )
        if actual_cells < expected_plus_support:
            warnings.append(
                f"{identifier}: {actual_cells}/{expected_plus_support} specified cells shipped"
            )
        seed_counts = frame.groupby(
            ["task", "method", "representation", "batch_size"], dropna=False
        )["seed"].nunique()
        if (seed_counts > 5).any() or (seed_counts < 1).any():
            errors.append(f"{identifier}: invalid seed multiplicity")
        if (seed_counts < 5).any():
            warnings.append(
                f"{identifier}: {int((seed_counts < 5).sum())} matrix cells have fewer than five seeds"
            )
        experiment = load_yaml(root / shard["experiment_manifest"])
        gap = experiment.get("known_gap", {})
        ledger_value = gap.get("cell_ledger")
        if ledger_value:
            from .runner import expand_cells

            resume_key = list(experiment["output"]["resume_key"])
            expected = pd.DataFrame(
                expand_cells(root, experiment)
            )[resume_key]
            completed = frame[resume_key].drop_duplicates()
            missing = (
                expected.merge(
                    completed,
                    on=resume_key,
                    how="left",
                    indicator=True,
                    validate="one_to_one",
                )
                .loc[lambda value: value["_merge"] == "left_only", resume_key]
                .sort_values(resume_key, kind="stable")
                .reset_index(drop=True)
            )
            ledger_path = root / ledger_value
            if not ledger_path.is_file():
                errors.append(f"{identifier}: missing exact gap ledger")
            else:
                ledger = (
                    pd.read_csv(ledger_path)
                    .sort_values(resume_key, kind="stable")
                    .reset_index(drop=True)
                )
                try:
                    pd.testing.assert_frame_equal(
                        missing, ledger, check_dtype=False
                    )
                except AssertionError:
                    errors.append(
                        f"{identifier}: exact gap ledger does not match "
                        "the experiment matrix and shipped cells"
                    )
            if len(missing) != int(gap.get("missing_cells", -1)):
                errors.append(
                    f"{identifier}: declared missing-cell count is stale"
                )
    for auxiliary in manifest.get("auxiliary_results", []):
        registered_primary.add(auxiliary["path"])
        path = root / auxiliary["path"]
        if not path.is_file():
            errors.append(
                f"{auxiliary['id']}: missing auxiliary result {auxiliary['path']}"
            )
            continue
        if sha256(path) != auxiliary["sha256"]:
            errors.append(f"{auxiliary['id']}: SHA-256 mismatch")
        frame = (
            pd.read_csv(path)
            if path.suffix == ".csv"
            else pd.read_parquet(path)
            if path.suffix == ".parquet"
            else None
        )
        if frame is not None and len(frame) != int(auxiliary["rows"]):
            errors.append(f"{auxiliary['id']}: row-count mismatch")
        if frame is not None:
            forbidden = FORBIDDEN_RESULT_COLUMNS.intersection(
                map(str.lower, frame.columns)
            )
            if forbidden:
                errors.append(
                    f"{auxiliary['id']}: forbidden columns "
                    f"{sorted(forbidden)}"
                )
        if auxiliary["id"] == "rebuttal_calibration_cells" and frame is not None:
            required = {
                "schema_version",
                "record_id",
                "method",
                "task",
                "seed",
                "iter",
                "source_occurrence",
                "ece_pool",
                "ece_true_top5",
                "ece_pred_topk",
                "ece_acq_topk",
            }
            missing = required - set(frame.columns)
            if missing:
                errors.append(
                    "rebuttal_calibration_cells: missing columns "
                    f"{sorted(missing)}"
                )
            elif (
                frame["record_id"].duplicated().any()
                or not frame["record_id"]
                .astype(str)
                .map(lambda value: bool(SHA256.fullmatch(value)))
                .all()
            ):
                errors.append(
                    "rebuttal_calibration_cells: invalid record identity"
                )
            if set(frame["method"].unique()) != {
                "gp",
                "vbll",
                "mlp_ensemble",
            }:
                errors.append(
                    "rebuttal_calibration_cells: unexpected method cohort"
                )
            if frame["task"].nunique() != 61:
                errors.append(
                    "rebuttal_calibration_cells: expected 61 tasks"
                )
            seed_counts = frame.groupby(["task", "method"])[
                "seed"
            ].nunique()
            if set(seed_counts.unique()) != {4, 5}:
                errors.append(
                    "rebuttal_calibration_cells: unexpected seed coverage"
                )
            else:
                warnings.append(
                    "rebuttal_calibration_cells: "
                    f"{int((seed_counts == 4).sum())} of "
                    f"{len(seed_counts)} task-method cells have four "
                    "available prediction-dump seeds"
                )
    actual_primary = {
        str(path.relative_to(root))
        for path in (root / "results/primary").iterdir()
        if path.is_file() and path.suffix in {".csv", ".parquet"}
    }
    if actual_primary != registered_primary:
        errors.append(
            "primary result directory and result manifest disagree: "
            f"unregistered={sorted(actual_primary - registered_primary)}, "
            f"missing={sorted(registered_primary - actual_primary)}"
        )
    return errors, warnings


def verify_assets_and_rights(root: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    assets = load_yaml(root / "manifests/assets.yaml")
    receipts = assets.get("task_pool_receipts", [])
    cohort = load_yaml(root / "configs/paper/cohort.yaml")
    task_names = {task["name"] for task in cohort["tasks"]}
    receipt_names = [receipt.get("task") for receipt in receipts]
    if len(receipt_names) != len(set(receipt_names)):
        errors.append("task-level rights ledger contains duplicate tasks")
    if set(receipt_names) != task_names:
        errors.append("task-level rights ledger does not cover the cohort")
    required_rights = {
        "software",
        "raw_data",
        "processed_data",
        "model_weights",
        "derived_results",
    }
    allowed_paths: set[str] = set()
    for receipt in receipts:
        task = receipt.get("task")
        missing = required_rights - set(receipt.get("rights", {}))
        if missing:
            errors.append(f"{task}: missing rights classes {sorted(missing)}")
        verified = receipt.get("review_status") == "verified-redistributable"
        included = (
            receipt.get("redistribution_decision")
            == "include-in-release-archive"
        )
        if verified != included:
            errors.append(f"{task}: rights status disagrees with archive decision")
        if included:
            relative = receipt["processed_path"]
            allowed_paths.add(relative)
            path = root / relative
            if not path.is_file():
                errors.append(f"{task}: verified release asset is missing")
            elif sha256(path) != receipt["processed_sha256"]:
                errors.append(f"{task}: verified release asset hash mismatch")
    sgpo_pools = [
        asset
        for asset in assets.get("sgpo_assets", [])
        if asset.get("kind") == "measured-pool"
    ]
    if len(sgpo_pools) != 3:
        errors.append(
            f"SGPO asset ledger has {len(sgpo_pools)} measured pools, expected 3"
        )
    for asset in sgpo_pools:
        identifier = asset.get("id", "<missing>")
        required_pool_fields = {
            "source_url",
            "source_revision_or_doi",
            "retrieved",
            "raw_data_license",
            "processed_data_license",
            "license_url",
            "attribution",
            "review_reason",
        }
        missing = required_pool_fields - set(asset)
        if missing:
            errors.append(
                f"{identifier}: incomplete SGPO rights receipt "
                f"{sorted(missing)}"
            )
        included = (
            asset.get("distribution") == "bundled"
            and asset.get("license_status") == "verified-redistributable"
            and asset.get("redistribution_decision")
            == "include-in-release-archive"
        )
        if not included:
            errors.append(f"{identifier}: SGPO pool is not cleared for release")
            continue
        relative = asset["path"]
        allowed_paths.add(relative)
        path = root / relative
        if not path.is_file():
            errors.append(f"{identifier}: bundled SGPO pool is missing")
        elif sha256(path) != asset.get("sha256"):
            errors.append(f"{identifier}: bundled SGPO pool hash mismatch")
        else:
            frame = pd.read_parquet(path)
            if len(frame) != int(asset.get("rows", -1)):
                errors.append(f"{identifier}: bundled SGPO pool row mismatch")
    sgpo_embeddings = [
        asset
        for asset in assets.get("sgpo_assets", [])
        if asset.get("kind") == "derived-embedding"
    ]
    if len(sgpo_embeddings) != 3:
        errors.append(
            f"SGPO asset ledger has {len(sgpo_embeddings)} embeddings, expected 3"
        )
    for asset in sgpo_embeddings:
        identifier = asset.get("id", "<missing>")
        if not isinstance(asset.get("sha256"), str) or not SHA256.fullmatch(
            asset["sha256"]
        ):
            errors.append(f"{identifier}: SGPO embedding hash is unresolved")
        if not isinstance(asset.get("model_revision"), str) or not re.fullmatch(
            r"[0-9a-f]{40}", asset["model_revision"]
        ):
            errors.append(f"{identifier}: SGPO embedding model revision is unresolved")
    referenced_subsamples = {
        config["data"]["init_args"]["subsample_path"]
        for path in (root / "configs/experiments/llm_v2/tasks").glob(
            "*/*.yaml"
        )
        for config in [load_yaml(path)]
        if config["data"]["init_args"].get("subsample_path")
    }
    actual_subsamples = {
        str(path.relative_to(root))
        for path in (root / "datasets/subsamples").glob("*.npy")
    }
    if referenced_subsamples != actual_subsamples:
        errors.append(
            "LLM subsample directory and task configs disagree: "
            f"unreferenced={sorted(actual_subsamples - referenced_subsamples)}, "
            f"missing={sorted(referenced_subsamples - actual_subsamples)}"
        )
    for archive_path in sorted((root / "dist").glob("*.tar.gz")):
        try:
            with tarfile.open(archive_path) as archive:
                for member in archive.getmembers():
                    parts = Path(member.name).parts
                    if len(parts) < 2:
                        continue
                    relative = str(Path(*parts[1:]))
                    if relative.startswith("datasets/benchmarks/") and (
                        relative not in allowed_paths
                    ):
                        errors.append(
                            f"{archive_path.name}: unresolved raw asset included: "
                            f"{relative}"
                        )
                    if "excluded" in parts:
                        errors.append(
                            f"{archive_path.name}: nonrelease path included"
                        )
        except (OSError, tarfile.TarError) as error:
            errors.append(f"{archive_path.name}: unreadable archive: {error}")
    warnings.append(
        f"{len(allowed_paths)} release data assets pass the "
        "verified-redistributable archive gate "
        f"({len(receipts)} FMBO task pools plus {len(sgpo_pools)} SGPO "
        "measured pools)"
    )
    return errors, warnings


def verify_production_asset_manifests(
    root: Path,
) -> tuple[list[str], list[str]]:
    """Validate every exact external input needed to rerun reported cells."""
    errors: list[str] = []
    warnings: list[str] = []
    cohort = load_yaml(root / "configs/paper/cohort.yaml")
    tasks = {task["name"]: task for task in cohort["tasks"]}

    feature_path = root / "manifests/feature_assets.csv"
    feature_required = {
        "id",
        "task",
        "modality",
        "track",
        "model",
        "path",
        "sha256",
        "bytes",
        "rows",
        "embedding_dimension",
        "distribution",
        "producer",
    }
    if not feature_path.is_file():
        errors.append("missing manifests/feature_assets.csv")
        features = pd.DataFrame()
    else:
        features = pd.read_csv(feature_path, dtype=str).fillna("")
        missing = feature_required - set(features.columns)
        if missing:
            errors.append(
                f"feature asset manifest is missing {sorted(missing)}"
            )
    expected_features: dict[str, dict[str, Any]] = {}
    for task_name, task in tasks.items():
        modality = task["modality"]
        for track in ("primary", "alternative"):
            model = cohort["foundation_models"][track][modality]
            identifier = f"feature:{track}:{task_name}"
            expected_features[identifier] = {
                "task": task_name,
                "modality": modality,
                "track": track,
                "model": model["key"],
                "path": task["embedding_paths"][track],
                "rows": str(task["rows"]),
                "embedding_dimension": str(model["embedding_dim"]),
                "distribution": "external-user-generated",
                "producer": "scripts/produce_paper_parquets.py",
            }
    if not features.empty and feature_required.issubset(features.columns):
        if (
            features["id"].duplicated().any()
            or features["path"].duplicated().any()
        ):
            errors.append("feature asset manifest contains duplicate IDs or paths")
        observed = set(features["id"])
        if observed != set(expected_features):
            errors.append(
                "feature asset manifest does not contain the exact 122 "
                "task/backbone outputs"
            )
        for record in features.to_dict("records"):
            identifier = record["id"]
            expected = expected_features.get(identifier)
            if expected is None:
                continue
            for field, value in expected.items():
                if record.get(field) != value:
                    errors.append(
                        f"{identifier}: {field}={record.get(field)!r}, "
                        f"expected {value!r}"
                    )
            if not SHA256.fullmatch(record.get("sha256", "")):
                errors.append(f"{identifier}: invalid SHA-256")
            try:
                if int(record.get("bytes", "0")) < 1:
                    raise ValueError
            except ValueError:
                errors.append(f"{identifier}: invalid byte count")

    production_path = root / "configs/production/representation_controls.yaml"
    representation_path = root / "manifests/representation_assets.csv"
    representation_required = {
        "id",
        "task",
        "modality",
        "representation",
        "path",
        "sha256",
        "bytes",
        "rows",
        "embedding_dimension",
        "dtype",
        "distribution",
        "producer",
    }
    if not production_path.is_file():
        errors.append("missing configs/production/representation_controls.yaml")
        production: dict[str, Any] = {}
    else:
        production = load_yaml(production_path)
    if not representation_path.is_file():
        errors.append("missing manifests/representation_assets.csv")
        representations = pd.DataFrame()
    else:
        representations = pd.read_csv(
            representation_path, dtype=str
        ).fillna("")
        missing = representation_required - set(representations.columns)
        if missing:
            errors.append(
                f"representation asset manifest is missing {sorted(missing)}"
            )
    expected_representations: dict[str, dict[str, Any]] = {}
    production_tasks = {
        task
        for values in production.get("tasks", {}).values()
        for task in values
    }
    if len(production_tasks) != 20 or not production_tasks.issubset(tasks):
        errors.append(
            "representation production config must declare 20 cohort tasks"
        )
    dimensions = {
        "ae_pool": production.get("representations", {})
        .get("ae_pool", {})
        .get("latent_dimension"),
        "dae_pool": production.get("representations", {})
        .get("dae_pool", {})
        .get("hidden_and_output_dimension"),
        "llm_t5base": production.get("representations", {})
        .get("llm_t5base", {})
        .get("hidden_and_output_dimension"),
    }
    for task_name in sorted(production_tasks):
        task = tasks[task_name]
        for representation, dimension in dimensions.items():
            config_path = (
                root
                / "configs/experiments/representation_bo"
                / representation
                / f"{task_name}__vbll.yaml"
            )
            if not config_path.is_file():
                errors.append(
                    f"{task_name}/{representation}: missing exact VBLL config"
                )
                continue
            config = load_yaml(config_path)
            output = config["data"]["init_args"]["featurizer"]["init_args"][
                "parquet_path"
            ]
            identifier = f"representation:{representation}:{task_name}"
            expected_representations[identifier] = {
                "task": task_name,
                "modality": task["modality"],
                "representation": representation,
                "path": output,
                "rows": str(task["rows"]),
                "embedding_dimension": str(dimension),
                "dtype": "float32",
                "distribution": "external-user-generated",
                "producer": "scripts/produce_representation_controls.py",
            }
    if (
        not representations.empty
        and representation_required.issubset(representations.columns)
    ):
        if (
            representations["id"].duplicated().any()
            or representations["path"].duplicated().any()
        ):
            errors.append(
                "representation asset manifest contains duplicate IDs or paths"
            )
        if set(representations["id"]) != set(expected_representations):
            errors.append(
                "representation asset manifest does not contain the exact "
                "20-task by three-representation matrix"
            )
        for record in representations.to_dict("records"):
            identifier = record["id"]
            expected = expected_representations.get(identifier)
            if expected is None:
                continue
            for field, value in expected.items():
                if record.get(field) != value:
                    errors.append(
                        f"{identifier}: {field}={record.get(field)!r}, "
                        f"expected {value!r}"
                    )
            if not SHA256.fullmatch(record.get("sha256", "")):
                errors.append(f"{identifier}: invalid SHA-256")
            try:
                if int(record.get("bytes", "0")) < 1:
                    raise ValueError
            except ValueError:
                errors.append(f"{identifier}: invalid byte count")

    structure_config_path = root / "configs/production/saprot_structures.yaml"
    structure_path = root / "manifests/saprot_structure_assets.csv"
    structure_required = {
        "id",
        "task",
        "modality",
        "path",
        "sha256",
        "rows",
        "distribution",
        "status",
        "strategy",
    }
    if not structure_config_path.is_file():
        errors.append("missing configs/production/saprot_structures.yaml")
        structure_config: dict[str, Any] = {}
    else:
        structure_config = load_yaml(structure_config_path)
    if not structure_path.is_file():
        errors.append("missing manifests/saprot_structure_assets.csv")
        structures = pd.DataFrame()
    else:
        structures = pd.read_csv(structure_path, dtype=str).fillna("")
        missing = structure_required - set(structures.columns)
        if missing:
            errors.append(
                f"SaProt structure asset manifest is missing {sorted(missing)}"
            )
    protein_tasks = {
        name for name, task in tasks.items() if task["modality"] == "protein"
    }
    strategy_by_task = {
        task: strategy
        for strategy, specification in structure_config.get(
            "task_strategies", {}
        ).items()
        for task in specification.get("tasks", [])
    }
    if set(strategy_by_task) != protein_tasks:
        errors.append(
            "SaProt production strategies do not cover the 18 protein tasks"
        )
    if not structures.empty and structure_required.issubset(structures.columns):
        if structures["id"].duplicated().any() or structures["path"].duplicated().any():
            errors.append(
                "SaProt structure manifest contains duplicate IDs or paths"
            )
        if set(structures["task"]) != protein_tasks or len(structures) != 18:
            errors.append(
                "SaProt structure manifest must cover the 18 protein tasks once"
            )
        for record in structures.to_dict("records"):
            task_name = record["task"]
            task = tasks.get(task_name)
            if task is None:
                continue
            expected = {
                "id": f"saprot-3di:{task_name}",
                "modality": "protein",
                "path": f"embeddings/structures/{task_name}/all_3di.parquet",
                "rows": str(task["rows"]),
                "distribution": "external-user-generated",
                "status": "hash-verified-user-generated",
                "strategy": strategy_by_task.get(task_name),
            }
            for field, value in expected.items():
                if record.get(field) != value:
                    errors.append(
                        f"saprot-3di:{task_name}: "
                        f"{field}={record.get(field)!r}, expected {value!r}"
                    )
            if not SHA256.fullmatch(record.get("sha256", "")):
                errors.append(f"saprot-3di:{task_name}: invalid SHA-256")

    warnings.append(
        "Exact reruns declare 122 FM feature tables, 60 representation-control "
        "tables, and 18 SaProt 3Di tables as checksum-pinned staged assets"
    )
    return errors, warnings


def verify_qwen_production_runtime(
    root: Path,
) -> tuple[list[str], list[str]]:
    """Verify the exact isolated Qwen/vLLM production contract."""
    errors: list[str] = []
    warnings: list[str] = []
    relative = "configs/production/qwen_vllm.yaml"
    path = root / relative
    if not path.is_file():
        return [f"missing {relative}"], warnings
    runtime = load_yaml(path)

    expected = {
        "model.id": "Qwen/Qwen3.6-35B-A3B-FP8",
        "model.revision": "95a723d08a9490559dae23d0cff1d9466213d989",
        "model.transformers_version": "4.57.6",
        "toolchain.python": "3.12.11",
        "toolchain.cuda_toolkit_distribution": "12.9.1",
        "toolchain.cuda_compiler_release": "12.9",
        "toolchain.gcc": "13.2.0",
        "toolchain.cmake": "3.31.6",
        "toolchain.pytorch": "2.11.0",
        "toolchain.torchvision": "0.26.0",
        "toolchain.torchaudio": "2.11.0",
        "toolchain.vllm.repository": (
            "https://github.com/vllm-project/vllm.git"
        ),
        "toolchain.vllm.commit": (
            "e9f331d72e90f34614363101528afe6c6fcdf7c5"
        ),
        "toolchain.vllm.install": "source",
        "toolchain.vllm.build_isolation": False,
        "toolchain.sciopt_runtime_packages.botorch": "0.15.1",
        "toolchain.sciopt_runtime_packages.gpytorch": "1.14",
        "toolchain.sciopt_runtime_packages.linear-operator": "0.6",
        "toolchain.sciopt_runtime_packages.scikit-learn": "1.7.2",
        "toolchain.sciopt_runtime_packages.pandas": "2.3.3",
        "toolchain.sciopt_runtime_packages.pyarrow": "25.0.0",
        "toolchain.sciopt_runtime_packages.pyyaml": "6.0.3",
        "toolchain.sciopt_runtime_packages.numpy": "1.26.4",
        "runtime_environment.VLLM_USE_V1": "1",
        "runtime_environment.TOKENIZERS_PARALLELISM": "false",
        "engine.backend": "vllm",
        "engine.tensor_parallel_size": 1,
        "engine.gpu_memory_utilization": 0.9,
        "engine.max_model_len": 262144,
        "engine.kv_cache_dtype": "fp8",
        "engine.enable_prefix_caching": True,
        "engine.trust_remote_code": True,
        "sampling.temperature": 1.0,
        "sampling.top_p": 0.95,
        "sampling.top_k": 20,
        "sampling.presence_penalty": 1.5,
        "sampling.max_tokens.default": 32768,
        "hardware.gpu_count_used_by_engine": 1,
        "hardware.gpu_memory_gb_minimum": 80,
    }
    for dotted_path, value in expected.items():
        actual = _nested_value(runtime, dotted_path)
        if actual != value:
            errors.append(
                f"Qwen runtime {dotted_path}={actual!r}, expected {value!r}"
            )
    max_token_overrides = _nested_value(
        runtime, "sampling.max_tokens.task_overrides"
    )
    expected_overrides = {
        "gosai_hepg2": 24576,
        "gosai_k562": 24576,
        "gosai_sknsh": 24576,
    }
    if max_token_overrides != expected_overrides:
        errors.append("Qwen runtime max-token overrides are stale")
    if _nested_value(runtime, "execution.seeds_per_process") != [1, 2, 3, 4, 5]:
        errors.append("Qwen runtime must freeze five ordered seeds per process")

    script_path = root / "scripts/build_qwen_vllm_env.sh"
    if not script_path.is_file():
        errors.append("missing scripts/build_qwen_vllm_env.sh")
    else:
        if not script_path.stat().st_mode & 0o111:
            errors.append("Qwen runtime builder is not executable")
        script = script_path.read_text(encoding="utf-8")
        assignments = dict(
            re.findall(r'^([A-Z][A-Z0-9_]*)="([^"]+)"$', script, re.MULTILINE)
        )
        script_expected = {
            "PYTHON_VERSION": "3.12.11",
            "CUDA_COMPILER_RELEASE": "12.9",
            "GCC_VERSION": "13.2.0",
            "CMAKE_VERSION": "3.31.6",
            "TORCH_VERSION": "2.11.0",
            "TORCHVISION_VERSION": "0.26.0",
            "TORCHAUDIO_VERSION": "2.11.0",
            "TRANSFORMERS_VERSION": "4.57.6",
            "BOTORCH_VERSION": "0.15.1",
            "GPYTORCH_VERSION": "1.14",
            "LINEAR_OPERATOR_VERSION": "0.6",
            "SCIKIT_LEARN_VERSION": "1.7.2",
            "PANDAS_VERSION": "2.3.3",
            "PYARROW_VERSION": "25.0.0",
            "PYYAML_VERSION": "6.0.3",
            "NUMPY_VERSION": "1.26.4",
            "VLLM_COMMIT": (
                "e9f331d72e90f34614363101528afe6c6fcdf7c5"
            ),
            "VLLM_REPOSITORY": (
                "https://github.com/vllm-project/vllm.git"
            ),
            "PYTORCH_CUDA_INDEX": (
                "https://download.pytorch.org/whl/cu129"
            ),
        }
        if any(assignments.get(key) != value for key, value in script_expected.items()):
            errors.append("Qwen runtime builder and production manifest disagree")
        if "--no-build-isolation" not in script:
            errors.append("Qwen runtime builder does not freeze build isolation")

    configs = sorted(
        (root / "configs/experiments/llm_v2/tasks").glob("*/*.yaml")
    )
    if len(configs) != 49:
        errors.append(f"Qwen runtime expected 49 task configs, found {len(configs)}")
    engine_expected = {
        "llm_model_name": expected["model.id"],
        "llm_model_revision": expected["model.revision"],
        "backend": "vllm",
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": 0.9,
        "max_model_len": 262144,
        "kv_cache_dtype": "fp8",
        "enable_prefix_caching": True,
        "trust_remote_code": True,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 1.5,
    }
    for config_path in configs:
        config = load_yaml(config_path)
        arguments = config.get("bo", {}).get("init_args", {})
        for field, value in engine_expected.items():
            if arguments.get(field) != value:
                errors.append(
                    f"{config_path.relative_to(root)}: "
                    f"{field}={arguments.get(field)!r}, expected {value!r}"
                )
        expected_max_tokens = expected_overrides.get(config_path.stem, 32768)
        if arguments.get("max_tokens") != expected_max_tokens:
            errors.append(
                f"{config_path.relative_to(root)}: max_tokens is stale"
            )

    llm_manifest = load_yaml(root / "manifests/experiments/llm_v2.yaml")
    if _nested_value(
        llm_manifest, "configuration.production_runtime"
    ) != relative:
        errors.append("llm_v2 does not reference the Qwen production runtime")
    if _nested_value(llm_manifest, "resources.full.gpu") != 1:
        errors.append("llm_v2 resource count disagrees with tensor parallelism 1")

    warnings.append(
        "Qwen exact reruns use an isolated Python 3.12.11/CUDA 12.9.1 "
        "source-built vLLM environment and one >=80 GB GPU"
    )
    return errors, warnings


def verify_configuration_receipts(
    root: Path,
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    receipt_path = root / "manifests/configuration_hashes.yaml"
    if not receipt_path.is_file():
        return ["missing manifests/configuration_hashes.yaml"], warnings
    receipt = load_yaml(receipt_path)
    experiments = receipt.get("experiments", {})
    manifests = {
        path.stem: load_yaml(path)
        for path in sorted((root / "manifests/experiments").glob("*.yaml"))
    }
    if set(experiments) != set(manifests):
        errors.append(
            "configuration receipt IDs and experiment manifests disagree"
        )
    for identifier, tree in experiments.items():
        files = tree.get("files")
        if not isinstance(files, list) or not files:
            errors.append(f"{identifier}: configuration receipt has no files")
            continue
        paths = [record.get("path") for record in files]
        if len(paths) != len(set(paths)) or paths != sorted(paths):
            errors.append(
                f"{identifier}: configuration receipt paths are duplicated "
                "or unsorted"
            )
        for record in files:
            relative = record.get("path")
            expected_hash = record.get("sha256")
            if not isinstance(relative, str):
                errors.append(f"{identifier}: invalid receipt path")
                continue
            path = Path(relative)
            if path.is_absolute() or ".." in path.parts:
                errors.append(
                    f"{identifier}: nonportable configuration receipt path"
                )
                continue
            absolute = root / path
            if not absolute.is_file():
                errors.append(f"{identifier}: missing receipt file {relative}")
            elif sha256(absolute) != expected_hash:
                errors.append(f"{identifier}: stale receipt hash for {relative}")
        digest = hashlib.sha256(
            json.dumps(
                files, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
        if digest != tree.get("sha256"):
            errors.append(f"{identifier}: stale configuration tree hash")
        if int(tree.get("file_count", -1)) != len(files):
            errors.append(f"{identifier}: stale configuration file count")
        manifest = manifests.get(identifier, {})
        pointer = manifest.get("configuration", {}).get("receipt")
        expected_pointer = (
            "manifests/configuration_hashes.yaml"
            f"#experiments.{identifier}"
        )
        if pointer != expected_pointer:
            errors.append(
                f"{identifier}: experiment manifest has an invalid "
                "configuration receipt pointer"
            )
    return errors, warnings


def verify_evidence_manifest(root: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    manifest_path = root / "manifests/evidence.yaml"
    if not manifest_path.is_file():
        return ["missing manifests/evidence.yaml"], warnings
    manifest = load_yaml(manifest_path)
    records = manifest.get("tables", [])
    policy = manifest.get("policy", {})
    active = sorted((root / "evidence/tables").glob("*.csv"))
    paths = [record.get("path") for record in records]
    expected = {str(path.relative_to(root)) for path in active}
    if set(paths) != expected or len(paths) != len(set(paths)):
        errors.append("evidence manifest does not map every active table once")
    if int(policy.get("active_table_count", -1)) != len(records):
        errors.append("evidence manifest active-table count is stale")
    claims = load_yaml(root / "manifests/claims.yaml")
    known_claims = {claim["id"] for claim in claims.get("claims", [])}
    allowed_statuses = {
        "rebuilt_from_shipped_primary",
        "rebuilt_from_sanitized_trace_receipt",
        "rebuilt_from_bundled_pools",
        "sanitized_primary_metadata",
        "externally_blocked_frozen_derived",
    }
    for record in records:
        claim_ids = set(record.get("claim_ids", []))
        if not claim_ids:
            errors.append(
                f"{record.get('id')}: active evidence has no paper/rebuttal claim"
            )
        unknown_claims = claim_ids - known_claims
        if unknown_claims:
            errors.append(
                f"{record.get('id')}: unknown claim IDs "
                f"{sorted(unknown_claims)}"
            )
        path = root / record["path"]
        if record.get("status") not in allowed_statuses:
            errors.append(f"{record.get('id')}: invalid evidence status")
        if not path.is_file():
            errors.append(f"{record.get('id')}: missing evidence table")
            continue
        if sha256(path) != record.get("sha256"):
            errors.append(f"{record.get('id')}: evidence SHA-256 mismatch")
        if record.get("status") == "rebuilt_from_shipped_primary" and not record.get(
            "command"
        ):
            errors.append(f"{record.get('id')}: missing rebuild command")
        for value in record.get("primary_inputs", []):
            if value.startswith(("external:", "user-staged:")):
                continue
            if not (root / value).exists():
                errors.append(
                    f"{record.get('id')}: missing primary input {value}"
                )
    warnings.extend(
        f"{record['id']}: externally blocked"
        for record in records
        if record.get("status") == "externally_blocked_frozen_derived"
    )
    return errors, warnings


def _release_endpoints(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["task", "method", "seed"]
    pieces = []
    for metric in ("normalized_best_so_far", "top5_count"):
        pieces.append(
            frame.dropna(subset=[metric])
            .sort_values("round", kind="stable")
            .groupby(keys, as_index=False)
            .tail(1)[keys + [metric]]
        )
    return pieces[0].merge(
        pieces[1],
        on=keys,
        validate="one_to_one",
    )


def verify_evidence(root: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    pool_metadata = pd.read_csv(
        root / "evidence/tables/task_pool_metadata.csv"
    )
    cohort = load_yaml(root / "configs/paper/cohort.yaml")
    expected_tasks = {task["name"] for task in cohort["tasks"]}
    observed_tasks = set(pool_metadata["task"])
    if observed_tasks != expected_tasks or len(pool_metadata) != len(
        expected_tasks
    ):
        errors.append(
            "task-pool metadata does not cover the frozen 61-task cohort once"
        )
    for row in pool_metadata.itertuples(index=False):
        config_path = root / row.source_config
        data_path = root / row.data_path
        if not config_path.is_file():
            errors.append(f"{row.task}: missing source config")
        elif sha256(config_path) != row.config_sha256:
            errors.append(f"{row.task}: source-config SHA-256 mismatch")
        if not data_path.is_file():
            errors.append(f"{row.task}: missing bundled pool")
        elif sha256(data_path) != row.data_sha256:
            errors.append(f"{row.task}: bundled-pool SHA-256 mismatch")

    primary = pd.read_parquet(root / "results/primary/fmbo_sequential.parquet")
    method_map = {
        "gp_logei": "gp",
        "mlp_greedy": "mlp_argmax",
        "mlp_ensemble": "mlp_ensemble",
        "vbll": "vbll",
    }
    rebuilt = _release_endpoints(primary[primary.method.isin(method_map)])
    rebuilt["method"] = rebuilt["method"].map(method_map)
    rebuilt["modality"] = rebuilt["task"].map(
        primary.drop_duplicates("task").set_index("task")["modality"]
    )
    rebuilt = rebuilt.rename(
        columns={
            "normalized_best_so_far": "bo/normalized_best_so_far",
            "top5_count": "bo/top_5%_count",
        }
    )
    stored = pd.read_csv(root / "evidence/tables/headline_endpoints.csv")
    columns = [
        "task",
        "method",
        "seed",
        "bo/normalized_best_so_far",
        "bo/top_5%_count",
        "modality",
    ]
    rebuilt = rebuilt[columns].sort_values(["task", "method", "seed"]).reset_index(drop=True)
    stored = stored[columns].sort_values(["task", "method", "seed"]).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(
            rebuilt, stored, check_dtype=False, atol=2e-12, rtol=2e-12
        )
    except AssertionError as error:
        errors.append(f"headline endpoint evidence is stale: {str(error).splitlines()[0]}")

    sgpo = pd.read_parquet(root / "results/primary/sgpo.parquet")
    final = sgpo.sort_values("round").groupby(
        ["task", "method", "seed"], as_index=False
    ).tail(1)
    rebuilt_sgpo = (
        final.groupby(["task", "method"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            final_round=("round", "mean"),
            unique_candidates=("n_unique", "mean"),
            measured_unique_candidates=("n_measured_unique", "mean"),
            nbsf=("normalized_best_so_far", "mean"),
            top5_count=("top5_count", "mean"),
        )
        .sort_values(["task", "method"])
        .reset_index(drop=True)
    )
    stored_sgpo = (
        pd.read_csv(root / "evidence/tables/sgpo_summary.csv")
        .sort_values(["task", "method"])
        .reset_index(drop=True)
    )
    try:
        pd.testing.assert_frame_equal(
            rebuilt_sgpo, stored_sgpo, check_dtype=False, atol=2e-12, rtol=2e-12
        )
    except AssertionError as error:
        errors.append(f"SGPO evidence is stale: {str(error).splitlines()[0]}")

    calibration = pd.read_parquet(
        root / "results/primary/rebuttal_calibration_cells.parquet"
    )
    calibration_task = calibration.groupby(
        ["task", "method"], as_index=False
    )[
        [
            "ece_pool",
            "ece_true_top5",
            "ece_pred_topk",
            "ece_acq_topk",
        ]
    ].mean()
    rebuilt_calibration = (
        calibration_task.groupby("method", as_index=False)
        .agg(
            n_tasks=("task", "nunique"),
            ece_pool=("ece_pool", "mean"),
            ece_true_top5=("ece_true_top5", "mean"),
            ece_pred_topk=("ece_pred_topk", "mean"),
            ece_acq_topk=("ece_acq_topk", "mean"),
        )
        .sort_values("method")
        .reset_index(drop=True)
    )
    stored_calibration = (
        pd.read_csv(root / "evidence/tables/calibration_elite_summary.csv")
        .drop(
            columns=[
                "method_display",
                "difference_true_top5_minus_pool",
            ]
        )
        .sort_values("method")
        .reset_index(drop=True)
    )
    try:
        pd.testing.assert_frame_equal(
            rebuilt_calibration,
            stored_calibration,
            check_dtype=False,
            atol=2e-12,
            rtol=2e-12,
        )
    except AssertionError as error:
        errors.append(
            "calibration evidence is stale: "
            f"{str(error).splitlines()[0]}"
        )

    llm = _release_endpoints(
        pd.read_parquet(root / "results/primary/llm_v2.parquet")
    )
    matched = _release_endpoints(
        pd.read_parquet(root / "results/primary/llm_v2_matched_fmbo.parquet")
    )
    llm_task = llm.groupby("task")[["normalized_best_so_far", "top5_count"]].mean()
    matched_task = matched.groupby(["task", "method"])[
        ["normalized_best_so_far", "top5_count"]
    ].mean()
    stored_llm = pd.read_csv(root / "evidence/tables/llm_matched_comparison.csv").set_index(
        "method"
    )
    for method in ("gp_logei", "mlp_greedy", "vbll"):
        values = matched_task.xs(method, level="method")
        common = sorted(set(values.index).intersection(llm_task.index))
        checks = {
            "llm_nbsf_mean": llm_task.loc[common, "normalized_best_so_far"].mean(),
            "method_nbsf_mean": values.loc[common, "normalized_best_so_far"].mean(),
            "llm_top5_mean": llm_task.loc[common, "top5_count"].mean(),
            "method_top5_mean": values.loc[common, "top5_count"].mean(),
        }
        for column, actual in checks.items():
            expected = float(stored_llm.loc[method, column])
            if not np.isclose(actual, expected, atol=2e-12, rtol=2e-12):
                errors.append(
                    f"LLM evidence {method}/{column}: expected {expected}, found {actual}"
                )
    return errors, warnings


def verify_registry(root: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    registry = load_yaml(root / "manifests/figures.yaml")
    claims_path = root / "manifests/claims.yaml"
    claims = load_yaml(claims_path) if claims_path.exists() else {"claims": []}
    claim_ids = {claim["id"] for claim in claims.get("claims", [])}
    referenced_claims: set[str] = set()
    registered_derived: set[str] = set()
    registered_figures: set[str] = set()
    for figure in registry.get("figures", []):
        for value in figure.get("primary_inputs", []):
            if not (root / value).is_file():
                errors.append(f"{figure['id']}: missing primary input {value}")
        for value in figure.get("derived_tables", []):
            registered_derived.add(value)
            if not (root / value).is_file():
                errors.append(f"{figure['id']}: missing derived table {value}")
        for value in figure.get("expected_outputs", []):
            registered_figures.add(value)
            if not (root / value).is_file():
                errors.append(f"{figure['id']}: missing output {value}")
        referenced_claims.update(figure.get("claim_ids", []))
    for table in registry.get("tables", []):
        referenced_claims.update(table.get("claim_ids", []))
        outputs = table.get("expected_outputs", {})
        matches = list(root.glob(outputs.get("glob", "")))
        if len(matches) != int(outputs.get("count", -1)):
            errors.append(
                f"{table['id']}: expected {outputs.get('count')} outputs, found {len(matches)}"
            )
    actual_derived = {
        str(path.relative_to(root))
        for path in (root / "results/derived").glob("*.csv")
    }
    if actual_derived != registered_derived:
        errors.append(
            "derived result directory and figure registry disagree: "
            f"unregistered={sorted(actual_derived - registered_derived)}, "
            f"missing={sorted(registered_derived - actual_derived)}"
        )
    actual_figures = {
        str(path.relative_to(root))
        for path in (root / "figures/paper").iterdir()
        if path.is_file() and path.suffix in {".pdf", ".png"}
    }
    if actual_figures != registered_figures:
        errors.append(
            "rendered figure directory and figure registry disagree: "
            f"unregistered={sorted(actual_figures - registered_figures)}, "
            f"missing={sorted(registered_figures - actual_figures)}"
        )
    unknown = referenced_claims - claim_ids
    if unknown:
        errors.append(f"figure registry references unknown claims {sorted(unknown)}")
    orphaned = claim_ids - referenced_claims
    if orphaned:
        errors.append(f"claim ledger contains orphaned claims {sorted(orphaned)}")
    cohort = load_yaml(root / "configs/paper/cohort.yaml")
    provenance = cohort.get("objective_provenance", {})
    computed = provenance.get("computed_tasks", [])
    computed_names = {row.get("task") for row in computed}
    expected_computed = {
        "enamine10k",
        "laser_multi10k",
        "photovoltaics_pce10k",
    }
    if (
        provenance.get("total") != 61
        or provenance.get("measured") != 58
        or provenance.get("computed") != 3
        or computed_names != expected_computed
    ):
        errors.append("cohort objective-provenance classification is stale")
    return errors, warnings


def verify_offline(
    root: str | Path | None = None, *, include_release_safety: bool = True
) -> dict[str, Any]:
    root = repo_root(root)
    checks = []
    all_errors: list[str] = []
    all_warnings: list[str] = []
    functions = [
        ("experiment manifests", lint_experiment_manifests),
        ("configuration receipts", verify_configuration_receipts),
        ("reported method contract", verify_method_contract),
        ("assets and task-level rights", verify_assets_and_rights),
        ("production asset manifests", verify_production_asset_manifests),
        ("Qwen production runtime", verify_qwen_production_runtime),
        ("primary results", verify_results),
        ("numerical evidence", verify_evidence),
        ("evidence registry", verify_evidence_manifest),
        ("figure/claim registry", verify_registry),
    ]
    for name, function in functions:
        errors, warnings = function(root)
        checks.append(
            {"name": name, "status": "pass" if not errors else "fail", "errors": errors, "warnings": warnings}
        )
        all_errors.extend(errors)
        all_warnings.extend(warnings)
    if include_release_safety:
        errors = scan_release_safety(root)
        checks.append(
            {
                "name": "release safety",
                "status": "pass" if not errors else "fail",
                "errors": errors,
                "warnings": [],
            }
        )
        all_errors.extend(errors)
    return {
        "status": "pass" if not all_errors else "fail",
        "offline": True,
        "checks": checks,
        "errors": all_errors,
        "warnings": all_warnings,
    }
