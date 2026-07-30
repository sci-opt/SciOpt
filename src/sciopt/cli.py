"""Run a finite-pool optimization simulation without external tracking."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import random
import secrets
from typing import Any, Callable

import numpy as np
import torch
import yaml

from sciopt.constants import ALLOWED_CLASS_PATH_PREFIXES
from sciopt.utils.config import instantiate_class


def validate_class_paths(value: Any) -> None:
    """Reject configuration-driven imports outside the runtime allowlist."""
    if isinstance(value, dict):
        for key, child in value.items():
            if key == "class_path" and isinstance(child, str):
                if not child.startswith(ALLOWED_CLASS_PATH_PREFIXES):
                    raise ValueError(f"Unsupported class_path {child!r}")
            else:
                validate_class_paths(child)
    elif isinstance(value, list):
        for child in value:
            validate_class_paths(child)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _delete_rows(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    mask = torch.ones(tensor.shape[0], dtype=torch.bool, device=tensor.device)
    mask[indices.to(tensor.device)] = False
    return tensor[mask]


def _run_loop(
    data_module: Any,
    optimizer: Any,
    *,
    resolved_seed: int,
    resolved_iters: int,
) -> dict:
    """Execute the finite-pool loop with already-instantiated components."""
    trajectory = []
    for step in range(int(resolved_iters)):
        if data_module.heldout_x.shape[0] == 0:
            break
        _, selected, acquisition_values = optimizer.suggest_next_experiments(
            data_module.train_x,
            data_module.train_y,
            data_module.heldout_x,
            heldout_indices=data_module.heldout_indices,
        )
        selected_tensor = torch.as_tensor(selected, dtype=torch.long)
        selected_original = data_module.heldout_indices[selected_tensor].clone()
        observed = data_module.heldout_y[selected_tensor].clone()

        data_module.train_x = torch.cat(
            [data_module.train_x, data_module.heldout_x[selected_tensor]], dim=0
        )
        data_module.train_y = torch.cat([data_module.train_y, observed], dim=0)
        data_module.train_indexes = torch.cat(
            [
                torch.as_tensor(data_module.train_indexes, dtype=torch.long),
                selected_original.cpu(),
            ]
        )
        data_module.heldout_x = _delete_rows(
            data_module.heldout_x, selected_tensor
        )
        data_module.heldout_y = _delete_rows(
            data_module.heldout_y, selected_tensor
        )
        data_module.heldout_indices = _delete_rows(
            data_module.heldout_indices, selected_tensor
        )

        best_position = int(torch.argmax(data_module.train_y).item())
        best_internal = float(data_module.train_y[best_position].item())
        sign = 1.0 if data_module.maximize else -1.0
        trajectory.append(
            {
                "round": step + 1,
                "selected_indices": [int(value) for value in selected_original],
                "selected_objectives": [
                    sign * float(value) for value in observed.reshape(-1)
                ],
                "acquisition_values": acquisition_values,
                "best_index": int(data_module.train_indexes[best_position]),
                "best_objective": sign * best_internal,
            }
        )

    best_position = int(torch.argmax(data_module.train_y).item())
    sign = 1.0 if data_module.maximize else -1.0
    return {
        "seed": int(resolved_seed),
        "completed_rounds": len(trajectory),
        "batch_size": int(optimizer.batch_size),
        "best_index": int(data_module.train_indexes[best_position]),
        "best_objective": sign * float(data_module.train_y[best_position].item()),
        "trajectory": trajectory,
    }


def _data_module_for_seed(config: dict, resolved_seed: int) -> Any:
    _seed_everything(int(resolved_seed))
    initializer_args = (
        config["data"]["init_args"]["initializer"].setdefault("init_args", {})
    )
    initializer_args["seed"] = int(resolved_seed)
    return instantiate_class(config["data"])


def run_simulation(
    config: dict, seed: int | None = None, n_iters: int | None = None
) -> dict:
    """Run one resolved simulation config and return a JSON-safe trajectory."""
    config = copy.deepcopy(config)
    validate_class_paths(config)
    run_config = config.get("run", {}) or {}
    resolved_seed = run_config.get("seed", -1) if seed is None else seed
    if resolved_seed == -1:
        resolved_seed = secrets.randbelow(2**31 - 1)
    resolved_iters = (
        run_config.get("n_iters", 100) if n_iters is None else n_iters
    )

    data_module = _data_module_for_seed(config, int(resolved_seed))
    optimizer = instantiate_class(
        config["bo"],
        design_space=data_module.heldout_x,
        surrogate_model_config=config.get("surrogate_model"),
        acq_function_config=config.get("acquisition"),
    )
    if hasattr(optimizer, "set_data_source"):
        optimizer.set_data_source(data_module, data_module.input_column)
    return _run_loop(
        data_module,
        optimizer,
        resolved_seed=int(resolved_seed),
        resolved_iters=int(resolved_iters),
    )


def run_simulations_reusing_optimizer(
    config: dict,
    *,
    seeds: list[int],
    n_iters: int | None = None,
    run_ids: list[str] | None = None,
    result_callback: Callable[[int, dict], None] | None = None,
) -> list[dict]:
    """Run ordered LLM seeds while keeping one model instance resident.

    The optimizer must expose ``reset_for_new_seed``. Each seed receives a
    newly initialized data module; model weights remain resident while all
    optimizer state, random-number generators, trace routing, and prefix-cache
    state are reset.
    """
    config = copy.deepcopy(config)
    validate_class_paths(config)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("seeds must be nonempty and unique")
    if run_ids is not None and len(run_ids) != len(seeds):
        raise ValueError("run_ids must align one-to-one with seeds")
    resolved_iters = int(
        config.get("run", {}).get("n_iters", 100)
        if n_iters is None
        else n_iters
    )
    prior_run_id = os.environ.get("SCIOPT_RUN_ID")
    optimizer = None
    results = []
    try:
        for index, seed in enumerate(seeds):
            if run_ids is not None:
                os.environ["SCIOPT_RUN_ID"] = run_ids[index]
            seed_config = copy.deepcopy(config)
            seed_config.setdefault("run", {})["seed"] = int(seed)
            data_module = _data_module_for_seed(seed_config, int(seed))
            if optimizer is None:
                optimizer = instantiate_class(
                    seed_config["bo"],
                    design_space=data_module.heldout_x,
                    surrogate_model_config=seed_config.get("surrogate_model"),
                    acq_function_config=seed_config.get("acquisition"),
                )
                if not hasattr(optimizer, "reset_for_new_seed"):
                    raise TypeError(
                        "optimizer reuse requires reset_for_new_seed"
                    )
            optimizer.reset_for_new_seed(int(seed))
            if hasattr(optimizer, "set_data_source"):
                optimizer.set_data_source(
                    data_module, data_module.input_column
                )
            result = _run_loop(
                data_module,
                optimizer,
                resolved_seed=int(seed),
                resolved_iters=resolved_iters,
            )
            results.append(result)
            if result_callback is not None:
                result_callback(index, result)
    finally:
        if prior_run_id is None:
            os.environ.pop("SCIOPT_RUN_ID", None)
        else:
            os.environ["SCIOPT_RUN_ID"] = prior_run_id
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--n-iters", "--n_iters", dest="n_iters", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    result = run_simulation(config, seed=args.seed, n_iters=args.n_iters)
    output = args.output or (
        Path(".sciopt_artifacts")
        / "runs"
        / f"{args.config.stem}__seed{result['seed']}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
