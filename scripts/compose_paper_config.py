#!/usr/bin/env python3
"""Compose one runnable SciOpt config from a paper task and method."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
PAPER_CONFIG_ROOT = ROOT / "configs" / "paper"
MANIFEST = PAPER_CONFIG_ROOT / "cohort.yaml"
TASK_ROOT = PAPER_CONFIG_ROOT / "tasks"
METHOD_ROOT = PAPER_CONFIG_ROOT / "methods"
BATCH_ROUNDS = {1: 100, 24: 32, 48: 16, 96: 8, 192: 4, 384: 2}


def _load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def _task_paths() -> dict[str, Path]:
    paths = {}
    for path in sorted(TASK_ROOT.glob("*/*.yaml")):
        task = path.stem
        if task in paths:
            raise ValueError(f"Duplicate task name: {task}")
        paths[task] = path
    return paths


def _method_paths() -> dict[str, Path]:
    return {path.stem: path for path in sorted(METHOD_ROOT.glob("*.yaml"))}


def compose(
    task: str,
    method: str,
    batch_size: int = 1,
    seed: int = -1,
    foundation_model: str = "primary",
) -> dict:
    tasks = _task_paths()
    methods = _method_paths()
    if task not in tasks:
        raise ValueError(f"Unknown paper task {task!r}; choose from {sorted(tasks)}")
    if method not in methods:
        raise ValueError(
            f"Unknown paper method {method!r}; choose from {sorted(methods)}"
        )
    if batch_size not in BATCH_ROUNDS:
        raise ValueError(
            f"Unsupported paper batch size {batch_size}; "
            f"choose from {sorted(BATCH_ROUNDS)}"
        )
    manifest = _load_yaml(MANIFEST)
    model_sets = manifest["foundation_models"]
    if foundation_model not in model_sets:
        raise ValueError(
            f"Unknown foundation-model set {foundation_model!r}; "
            f"choose from {sorted(model_sets)}"
        )

    config = _load_yaml(tasks[task])
    method_config = copy.deepcopy(_load_yaml(methods[method]))
    feature_column = method_config.pop("feature_column")

    featurizer_args = config["data"]["init_args"]["featurizer"]["init_args"]
    if feature_column == "identity":
        config["data"]["init_args"]["featurizer"] = {
            "class_path": "sciopt.data.module.Featurizer",
            "init_args": {"representation": "identity"},
        }
    else:
        modality = tasks[task].parent.name
        model_key = model_sets[foundation_model][modality]["key"]
        featurizer_args["parquet_path"] = (
            f"embeddings/enriched/{modality}/{model_key}__{task}.parquet"
        )
        featurizer_args["parquet_embedding_column"] = feature_column

    for key, value in method_config.items():
        config[key] = value

    config["bo"]["init_args"]["batch_size"] = batch_size
    config["run"]["n_iters"] = BATCH_ROUNDS[batch_size]
    config["run"]["seed"] = seed
    return config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("method")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument(
        "--foundation-model",
        choices=("primary", "alternative"),
        default="primary",
        help="Use the primary or alternative paper backbone for the task modality",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output YAML (default: .sciopt_artifacts/configs/<task>__<method>.yaml)",
    )
    parser.add_argument("--list", action="store_true", help="List the release scope")
    args = parser.parse_args()

    if args.list:
        print("tasks:")
        for task in _task_paths():
            print(f"  {task}")
        print("methods:")
        for method in _method_paths():
            print(f"  {method}")
        return 0

    config = compose(
        args.task,
        args.method,
        args.batch_size,
        args.seed,
        args.foundation_model,
    )
    output = args.output or (
        ROOT
        / ".sciopt_artifacts"
        / "configs"
        / (
            f"{args.task}__{args.method}__{args.foundation_model}"
            f"__b{args.batch_size}.yaml"
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
