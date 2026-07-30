"""Manifest expansion, smoke checks, execution plans, and rerun status."""

from __future__ import annotations

import copy
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import pandas as pd
import yaml

from .common import load_yaml, repo_root, sha256


MANIFEST_ID = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
SENSITIVE_RUNTIME_ENV = re.compile(
    r"(?i)(?:key|token|secret|password|authorization|credential)"
)


def load_experiment(root: Path, identifier: str) -> dict[str, Any]:
    if not MANIFEST_ID.fullmatch(identifier):
        raise ValueError(f"invalid manifest identifier {identifier!r}")
    path = root / "manifests" / "experiments" / f"{identifier}.yaml"
    if not path.is_file():
        known = sorted(
            item.stem
            for item in (root / "manifests/experiments").glob("*.yaml")
        )
        raise ValueError(
            f"unknown manifest {identifier!r}; choose from {known}"
        )
    return load_yaml(path)


def _axis(root: Path, spec: Any) -> list[Any]:
    if isinstance(spec, list):
        return list(spec)
    if not isinstance(spec, dict) or len(spec) != 1:
        raise ValueError(f"unsupported matrix axis {spec!r}")
    selector, value = next(iter(spec.items()))
    if selector == "from_cohort" and value == "paper61":
        cohort = load_yaml(root / "configs/paper/cohort.yaml")
        return [task["name"] for task in cohort["tasks"]]
    if selector == "from_configs":
        return sorted(path.stem for path in root.glob(value))
    if selector == "from_result":
        return sorted(pd.read_parquet(root / value)["task"].unique())
    raise ValueError(f"unsupported matrix selector {selector}: {value}")


def expand_cells(root: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    if manifest["kind"] != "experiment":
        return []
    matrix = manifest["matrix"]
    ordered = ["tasks", "methods", "representations", "batch_sizes", "seeds"]
    axes = {
        name: _axis(root, matrix[name])
        for name in ordered
        if name in matrix
    }
    cells = []
    for values in itertools.product(*(axes[name] for name in axes)):
        cell = dict(zip(axes, values))
        cells.append(
            {
                "task": cell["tasks"],
                "method": cell["methods"],
                "representation": cell.get("representations", "default"),
                "batch_size": int(cell["batch_sizes"]),
                "seed": int(cell["seeds"]),
            }
        )
    return cells


def _slug(cell: dict[str, Any]) -> str:
    return "__".join(
        [
            str(cell["task"]),
            str(cell["method"]),
            str(cell.get("representation", "default")),
            f"b{cell['batch_size']}",
            f"s{cell['seed']}",
        ]
    )


def _result_entry(root: Path, identifier: str) -> dict[str, Any] | None:
    results = load_yaml(root / "manifests/results.yaml")
    for shard in results.get("shards", []):
        experiment = Path(shard["experiment_manifest"]).stem
        if experiment == identifier:
            return shard
    return None


def execution_seed(manifest: dict[str, Any], cell: dict[str, Any]) -> int:
    """Map a release seed to the seed used for exact execution."""
    mapping = manifest.get("configuration", {}).get("seed_mapping", {})
    default_offset = int(mapping.get("default_execution_offset", 0))
    method_offsets = mapping.get("method_offsets", {})
    if not isinstance(method_offsets, dict):
        raise ValueError(
            f"{manifest['id']}: configuration.seed_mapping.method_offsets "
            "must be a mapping"
        )
    offset = int(method_offsets.get(str(cell["method"]), default_offset))
    seed = int(cell["seed"]) + offset
    if seed < 0:
        raise ValueError(
            f"{manifest['id']}: release seed {cell['seed']} and offset "
            f"{offset} produce invalid seed {seed}"
        )
    return seed


def manifest_status(root: Path, identifier: str) -> dict[str, Any]:
    manifest = load_experiment(root, identifier)
    cells = expand_cells(root, manifest)
    run_root = root / manifest.get("output", {}).get(
        "location", f"runs/{identifier}"
    )
    completed = sum(
        (run_root / "cells" / f"{_slug(cell)}.complete.json").is_file()
        for cell in cells
    )
    shard = _result_entry(root, identifier)
    blockers = list(manifest.get("blockers", []))
    if manifest.get("status") == "frozen_published_incomplete":
        gap = manifest.get("known_gap", {})
        blockers.append(
            f"Published result matrix is incomplete by "
            f"{gap.get('missing_cells', 'unknown')} cell(s)."
        )
    if manifest["kind"] == "analysis":
        expected = manifest.get("expected_outputs", {})
        matches = list(root.glob(expected.get("glob", "")))
        analysis_completed = len(matches)
        analysis_expected = int(expected.get("count", 0))
        return {
            "manifest": identifier,
            "kind": "analysis",
            "declared_status": manifest["status"],
            "expected_outputs": analysis_expected,
            "present_outputs": analysis_completed,
            "blockers": blockers,
        }
    return {
        "manifest": identifier,
        "kind": "experiment",
        "family": manifest["family"],
        "declared_status": manifest["status"],
        "expected_cells": len(cells),
        "shipped_cells": int(shard["completed_cells"]) if shard else 0,
        "full_budget_shipped_cells": (
            int(shard.get("full_budget_cells", 0)) if shard else 0
        ),
        "local_rerun_cells": completed,
        "configuration_receipt": manifest["configuration"].get("receipt"),
        "primary_result": manifest["output"]["primary_result"],
        "blockers": blockers,
    }


def smoke(root: Path, family: str) -> dict[str, Any]:
    if family == "fmbo":
        from sciopt.cli import run_simulation

        config = load_yaml(root / "configs/examples/synthetic_random.yaml")
        result = run_simulation(config, seed=20260729, n_iters=2)
        if result["completed_rounds"] != 2:
            raise RuntimeError("FMBO smoke did not complete two rounds")
        return {
            "family": family,
            "status": "pass",
            "mode": "offline-cpu",
            "rounds": result["completed_rounds"],
        }
    if family == "llm":
        from sciopt.bo.llm_optimizer import (
            PROMPT_VERSION,
            _parse_selected_id,
        )
        from sciopt.bo.prompt_audit import audit_round

        configs = sorted(
            (root / "configs/experiments/llm_v2/tasks").glob("*/*.yaml")
        )
        if len(configs) != 49:
            raise RuntimeError(f"expected 49 LLM-v2 configs, found {len(configs)}")
        revisions = {
            load_yaml(path)["bo"]["init_args"].get("llm_model_revision")
            for path in configs
        }
        if len(revisions) != 1 or None in revisions:
            raise RuntimeError("LLM model revision is not frozen consistently")
        prompt = "## Pool\n0: ACGT\n1: TGCA\n\n## Task\nChoose one ID."
        audit_round(
            prompt=prompt,
            unmeasured_values=[12.34567, -98.76543],
            full_scan=True,
        )
        parsed, status = _parse_selected_id(
            "## reasoning ##\nshort\n## selected_id ##\n1", {0, 1}
        )
        if (parsed, status) != (1, "ok"):
            raise RuntimeError("LLM response parser smoke failed")
        primary = pd.read_parquet(root / "results/primary/llm_v2.parquet")
        if set(primary["experiment_id"].astype(str)) != {"llm_v2"}:
            raise RuntimeError("LLM result identity does not match llm_v2")
        return {
            "family": family,
            "status": "pass",
            "mode": "mocked-provider",
            "prompt_version": PROMPT_VERSION,
            "task_configs": len(configs),
            "model_revision": next(iter(revisions)),
        }
    if family == "sgpo":
        from .sgpo_tasks import TASKS

        upstream = (
            root / "src/sciopt/_vendor/sgpo/UPSTREAM_COMMIT"
        ).read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"[0-9a-f]{40}", upstream):
            raise RuntimeError("SGPO upstream commit is not a full Git hash")
        for spec in TASKS.values():
            length = min(spec.positions_by_length)
            if len(spec.candidate_id("A" * length)) != 4:
                raise RuntimeError(f"{spec.task_id}: candidate mapping failed")
            for seed in range(5):
                for suffix in ("csv", "fasta"):
                    path = (
                        root
                        / "configs/paper/sgpo_comparison/initialization"
                        / spec.task_id
                        / f"seed_{seed}.{suffix}"
                    )
                    if not path.is_file():
                        raise RuntimeError(f"missing frozen initialization {path}")
        frame = pd.read_parquet(root / "results/primary/sgpo.parquet")
        keys = ["task", "method", "seed", "batch_size"]
        cells = frame[keys].drop_duplicates()
        if len(cells) != 60:
            raise RuntimeError(f"expected 60 SGPO cells, found {len(cells)}")
        return {
            "family": family,
            "status": "pass",
            "mode": "offline-cpu-mocked-model",
            "cells": len(cells),
            "upstream_commit": upstream,
        }
    raise ValueError(f"unknown smoke family {family!r}")


def write_plan(
    root: Path, manifest: dict[str, Any], cells: list[dict[str, Any]]
) -> Path:
    location = root / manifest["output"]["location"] / "plan"
    location.mkdir(parents=True, exist_ok=True)
    path = location / "cells.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for index, cell in enumerate(cells):
            handle.write(
                json.dumps(
                    {"index": index, "cell_id": _slug(cell), **cell},
                    sort_keys=True,
                )
                + "\n"
            )
    return path


def write_slurm_plan(
    root: Path, manifest: dict[str, Any], cells: list[dict[str, Any]]
) -> tuple[Path, Path]:
    plan = write_plan(root, manifest, cells)
    resources = manifest.get("resources", {}).get("full", {})
    cpus = int(resources.get("cpu", 4))
    memory = int(resources.get("memory_gb", 16))
    gpus = int(resources.get("gpu", 0))
    script = plan.parent / "submit.sh"
    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name=sciopt-{manifest['id'][:40]}",
        f"#SBATCH --array=0-{len(cells) - 1}",
        f"#SBATCH --cpus-per-task={cpus}",
        f"#SBATCH --mem={memory}G",
    ]
    if gpus:
        lines.append(f"#SBATCH --gpus={gpus}")
    lines.extend(
        [
            "set -euo pipefail",
            (
                "sciopt-reproduce run "
                f"--manifest {manifest['id']} --profile full --backend local "
                '--cell-index "${SLURM_ARRAY_TASK_ID}"'
            ),
        ]
    )
    script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    script.chmod(0o755)
    return plan, script


def _config_for_cell(
    root: Path,
    manifest: dict[str, Any],
    cell: dict[str, Any],
    config_dir: Path,
    execution_seed_value: int,
) -> Path:
    identifier = manifest["id"]
    output = config_dir / f"{_slug(cell)}.yaml"
    output.parent.mkdir(parents=True, exist_ok=True)
    if identifier.startswith("fmbo_") or identifier == "llm_v2_matched_fmbo":
        foundation = (
            "alternative"
            if identifier == "fmbo_alternative_backbone"
            else "primary"
        )
        command = [
            sys.executable,
            str(root / "scripts/compose_paper_config.py"),
            str(cell["task"]),
            str(cell["method"]),
            "--batch-size",
            str(cell["batch_size"]),
            "--seed",
            str(execution_seed_value),
            "--foundation-model",
            foundation,
            "--output",
            str(output),
        ]
        subprocess.run(command, cwd=root, check=True)
        if identifier == "llm_v2_matched_fmbo":
            matches = list(
                (root / "configs/experiments/llm_v2/tasks").glob(
                    f"*/{cell['task']}.yaml"
                )
            )
            if len(matches) != 1:
                raise FileNotFoundError(
                    f"{identifier}: could not resolve LLM pool config for "
                    f"{cell['task']}"
                )
            config = load_yaml(output)
            llm_config = load_yaml(matches[0])
            data = config["data"]["init_args"]
            subsample = llm_config["data"]["init_args"].get("subsample_path")
            if subsample is not None:
                data["subsample_path"] = subsample
            # GB1 used the full candidate table but disabled embedding-space
            # deduplication so both arms saw the same rows.
            if cell["task"] == "gb1":
                data["deduplicate"] = False
            output.write_text(
                yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
            )
        return output
    if identifier == "llm_v2":
        matches = list(
            (root / "configs/experiments/llm_v2/tasks").glob(
                f"*/{cell['task']}.yaml"
            )
        )
    elif identifier == "rebuttal_representation_bo":
        matches = [
            root
            / "configs/experiments/representation_bo"
            / str(cell["representation"])
            / f"{cell['task']}__{cell['method']}.yaml"
        ]
    elif identifier == "sgpo_comparison" and cell["method"] != "sgpo":
        matches = [
            root
            / "configs/paper/sgpo_comparison"
            / str(cell["task"])
            / f"{cell['method']}.yaml"
        ]
    else:
        raise ValueError(f"{identifier}: no native configuration for this cell")
    if len(matches) != 1 or not matches[0].is_file():
        raise FileNotFoundError(
            f"{identifier}: could not resolve config for {_slug(cell)}"
        )
    config = load_yaml(matches[0])
    config.setdefault("run", {})["seed"] = execution_seed_value
    output.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return output


def _resolve_external_paths(
    root: Path, config_path: Path, asset_root: Path
) -> None:
    config = load_yaml(config_path)
    changed = False
    data_args = config.get("data", {}).get("init_args", {})
    candidates = [
        (data_args, "data_path"),
        (data_args.get("featurizer", {}).get("init_args", {}), "parquet_path"),
    ]
    for parent, key in candidates:
        value = parent.get(key)
        if not isinstance(value, str) or "{" in value:
            continue
        checkout = root / value
        staged = asset_root / value
        if not checkout.exists() and staged.exists():
            parent[key] = str(staged.resolve())
            changed = True
    if changed:
        config_path.write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )


def _write_completion_marker(
    root: Path,
    *,
    manifest: dict[str, Any],
    cell: dict[str, Any],
    execution_seed_value: int,
    result_path: Path,
    marker: Path,
) -> None:
    receipt = {
        "schema_version": "1.0",
        "manifest": manifest["id"],
        "cell": cell,
        "execution_seed": execution_seed_value,
        "result": str(result_path.relative_to(root)),
        "result_sha256": sha256(result_path),
        "status": "complete",
    }
    marker.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _local_llm_environment(
    source: dict[str, str] | None = None,
) -> dict[str, str]:
    """Exclude credential-like variables from the local model process."""
    source = dict(os.environ if source is None else source)
    return {
        key: value
        for key, value in source.items()
        if not SENSITIVE_RUNTIME_ENV.search(key)
    }


def _run_llm_groups(
    root: Path,
    manifest: dict[str, Any],
    cells: list[dict[str, Any]],
    *,
    asset_root: Path,
) -> dict[str, Any]:
    """Run each task/provider in one process while reusing its model."""
    location = root / manifest["output"]["location"]
    config_dir = location / "resolved_configs"
    cell_dir = location / "cells"
    cell_dir.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for cell in cells:
        key = (
            cell["task"],
            cell["method"],
            cell.get("representation", "default"),
            cell["batch_size"],
        )
        groups.setdefault(key, []).append(cell)

    completed = skipped = 0
    processed = 0
    for key, group in groups.items():
        incomplete = []
        for cell in group:
            marker = cell_dir / f"{_slug(cell)}.complete.json"
            if marker.is_file():
                skipped += 1
            else:
                incomplete.append(cell)
        processed += len(group)
        if not incomplete:
            print(
                f"[{processed}/{len(cells)}] resume group: "
                f"{key[0]} / {key[1]}"
            )
            continue

        print(
            f"[{processed - len(group) + 1}-{processed}/{len(cells)}] "
            f"run group: {key[0]} / {key[1]} "
            f"({len(incomplete)} seed(s))",
            flush=True,
        )
        config_paths = []
        execution_seeds = []
        result_paths = []
        run_ids = []
        for cell in incomplete:
            execution_seed_value = execution_seed(manifest, cell)
            config_path = _config_for_cell(
                root,
                manifest,
                cell,
                config_dir,
                execution_seed_value,
            )
            _resolve_external_paths(root, config_path, asset_root)
            config_paths.append(config_path)
            execution_seeds.append(execution_seed_value)
            result_paths.append(cell_dir / f"{_slug(cell)}.json")
            run_ids.append(_slug(cell))

        reference = load_yaml(config_paths[0])
        reference.setdefault("run", {})["seed"] = None
        for config_path in config_paths[1:]:
            candidate = load_yaml(config_path)
            candidate.setdefault("run", {})["seed"] = None
            if candidate != reference:
                raise RuntimeError(
                    f"{key[0]}/{key[1]}: seed configs differ beyond run.seed"
                )

        command = [
            sys.executable,
            str(root / "scripts/run_llm_multi_seed.py"),
            "--config",
            str(config_paths[0]),
        ]
        for seed, run_id, result_path in zip(
            execution_seeds, run_ids, result_paths
        ):
            command.extend(["--seed", str(seed)])
            command.extend(["--run-id", run_id])
            command.extend(["--output", str(result_path)])

        environment = _local_llm_environment()
        environment["SCIOPT_RUN_DIR"] = str(location.resolve())
        process = subprocess.run(
            command,
            cwd=root,
            env=environment,
            check=False,
        )
        completed_in_group = 0
        for cell, execution_seed_value, result_path in zip(
            incomplete, execution_seeds, result_paths
        ):
            if not result_path.is_file():
                continue
            marker = cell_dir / f"{_slug(cell)}.complete.json"
            _write_completion_marker(
                root,
                manifest=manifest,
                cell=cell,
                execution_seed_value=execution_seed_value,
                result_path=result_path,
                marker=marker,
            )
            completed += 1
            completed_in_group += 1
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
        if completed_in_group != len(incomplete):
            raise RuntimeError(
                f"{key[0]}/{key[1]}: multi-seed runner returned without "
                "writing every result"
            )
    return {
        "manifest": manifest["id"],
        "selected_cells": len(cells),
        "completed_now": completed,
        "resumed": skipped,
        "output": str(location.relative_to(root)),
    }


def run_cells(
    root: Path,
    manifest: dict[str, Any],
    cells: list[dict[str, Any]],
    *,
    asset_root: Path,
) -> dict[str, Any]:
    if manifest["id"] == "llm_v2":
        return _run_llm_groups(
            root, manifest, cells, asset_root=asset_root
        )
    location = root / manifest["output"]["location"]
    config_dir = location / "resolved_configs"
    cell_dir = location / "cells"
    cell_dir.mkdir(parents=True, exist_ok=True)
    completed = skipped = 0
    for offset, cell in enumerate(cells, start=1):
        slug = _slug(cell)
        marker = cell_dir / f"{slug}.complete.json"
        if marker.is_file():
            skipped += 1
            print(f"[{offset}/{len(cells)}] resume: {slug}")
            continue
        print(f"[{offset}/{len(cells)}] run: {slug}", flush=True)
        execution_seed_value = execution_seed(manifest, cell)
        if manifest["id"] == "sgpo_comparison" and cell["method"] == "sgpo":
            from .sgpo_runner import SGPOBaselineConfig, run_sgpo

            output_dir = location / "raw" / slug
            run_sgpo(
                SGPOBaselineConfig(
                    task=str(cell["task"]),
                    seed=int(execution_seed_value),
                    output_dir=output_dir,
                    artifact_root=asset_root,
                    repo_root=root,
                )
            )
            result_path = output_dir / "BO_summary.csv"
        else:
            config_path = _config_for_cell(
                root,
                manifest,
                cell,
                config_dir,
                execution_seed_value,
            )
            _resolve_external_paths(root, config_path, asset_root)
            result_path = cell_dir / f"{slug}.json"
            environment = os.environ.copy()
            environment["SCIOPT_RUN_DIR"] = str(location.resolve())
            environment["SCIOPT_RUN_ID"] = slug
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "sciopt.cli",
                    "--config",
                    str(config_path),
                    "--seed",
                    str(execution_seed_value),
                    "--output",
                    str(result_path),
                ],
                cwd=root,
                env=environment,
                check=True,
            )
        _write_completion_marker(
            root,
            manifest=manifest,
            cell=cell,
            execution_seed_value=execution_seed_value,
            result_path=result_path,
            marker=marker,
        )
        completed += 1
    return {
        "manifest": manifest["id"],
        "selected_cells": len(cells),
        "completed_now": completed,
        "resumed": skipped,
        "output": str(location.relative_to(root)),
    }


def execute_manifest(
    identifier: str,
    *,
    root: str | Path | None = None,
    profile: str,
    backend: str,
    cell_index: int | None = None,
    max_cells: int | None = None,
    asset_root: str | Path | None = None,
) -> dict[str, Any]:
    root = repo_root(root)
    manifest = load_experiment(root, identifier)
    if manifest["kind"] != "experiment":
        raise ValueError(
            f"{identifier} is an analysis manifest; use figures --all"
        )
    if profile == "smoke":
        return smoke(root, manifest["family"])
    cells = expand_cells(root, manifest)
    write_plan(root, manifest, cells)
    if backend == "slurm":
        plan, script = write_slurm_plan(root, manifest, cells)
        return {
            "manifest": identifier,
            "status": "planned_not_submitted",
            "cells": len(cells),
            "plan": str(plan.relative_to(root)),
            "script": str(script.relative_to(root)),
        }
    if cell_index is not None:
        if cell_index < 0 or cell_index >= len(cells):
            raise ValueError(
                f"cell index {cell_index} outside 0..{len(cells) - 1}"
            )
        cells = [cells[cell_index]]
    if max_cells is not None:
        if max_cells < 1:
            raise ValueError("--max-cells must be positive")
        cells = cells[:max_cells]
    explicit_asset_root = Path(
        asset_root
        or os.environ.get("SCIOPT_ASSET_ROOT", ".sciopt_assets")
    )
    if not explicit_asset_root.is_absolute():
        explicit_asset_root = root / explicit_asset_root
    return run_cells(
        root,
        manifest,
        cells,
        asset_root=explicit_asset_root.resolve(),
    )
