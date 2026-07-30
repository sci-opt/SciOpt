"""Discrete Bayesian-optimization loop used by the paper simulations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from sciopt.utils.config import instantiate_class


def _rand_argmax(vals: Tensor) -> Tuple[Tensor, int, int]:
    """Return a maximum with uniform random tie breaking."""
    values = vals.reshape(-1)
    if values.numel() == 0:
        raise ValueError("_rand_argmax received an empty tensor")
    finite_values = values.nan_to_num(float("-inf"))
    if values.isnan().all():
        index = int(torch.randint(values.numel(), (1,)).item())
        return values[index], index, values.numel()
    maximum = finite_values.max()
    ties = (values == maximum).nonzero(as_tuple=False).reshape(-1)
    if ties.numel() == 0:
        index = int(torch.randint(values.numel(), (1,)).item())
        return values[index], index, values.numel()
    choice = int(torch.randint(ties.numel(), (1,)).item())
    return maximum, int(ties[choice].item()), int(ties.numel())


def _reservoir_update(
    best_val,
    best_idx: int,
    tie_count: int,
    new_val,
    new_idx: int,
    new_ties: int,
):
    """Combine chunk maxima while preserving uniform tie breaking."""
    if best_val is None:
        return new_val, new_idx, new_ties
    old = best_val.item() if isinstance(best_val, Tensor) else best_val
    new = new_val.item() if isinstance(new_val, Tensor) else new_val
    if new > old:
        return new_val, new_idx, new_ties
    if new == old:
        total = tie_count + new_ties
        if torch.rand(1).item() < new_ties / total:
            return new_val, new_idx, total
        return best_val, best_idx, total
    return best_val, best_idx, tie_count


class BotorchOptimizer:
    """Optimize one reported acquisition over a finite candidate pool."""

    def __init__(
        self,
        design_space: Optional[Tensor] = None,
        surrogate_model_config: Optional[Dict[str, Any]] = None,
        acq_function_config: Optional[Dict[str, Any]] = None,
        batch_strategy: str = "kriging",
        batch_size: int = 1,
        acq_eval_batch_size: int = 2048,
        candidate_pool_size: Optional[int] = None,
        **kwargs,
    ):
        del kwargs
        self.design_space = design_space
        self.surrogate_model_config = surrogate_model_config
        self.acq_function_config = acq_function_config
        self.batch_strategy = batch_strategy
        self.batch_size = batch_size
        self.acq_eval_batch_size = acq_eval_batch_size
        self.candidate_pool_size = candidate_pool_size
        self.surrogate_model = None
        self.acquisition_function = None

    def _is_thompson_sampling(self) -> bool:
        path = (self.acq_function_config or {}).get("class_path", "")
        return path.endswith(".ThompsonSampling")

    def train_surrogate_model(
        self,
        train_x: Tensor,
        train_y: Tensor,
        heldout_x: Optional[Tensor] = None,
    ) -> None:
        if self.surrogate_model_config is None:
            raise ValueError("A surrogate model is required for this method")
        extra = {"train_x": train_x, "train_y": train_y}
        if (
            heldout_x is not None
            and self.surrogate_model_config.get("init_args", {}).get("pca_dim")
            is not None
        ):
            extra["heldout_x"] = heldout_x
        self.surrogate_model = instantiate_class(
            self.surrogate_model_config,
            **extra,
        )
        self.surrogate_model.fit()

    def update_acquisition_function_params(self, train_y: Tensor) -> Dict[str, Any]:
        params: Dict[str, Any] = {"model": self.surrogate_model}
        path = (self.acq_function_config or {}).get("class_path", "")
        if "ExpectedImprovement" in path:
            params["best_f"] = float(train_y.max().item())
        return params

    def _candidate_subset(self, design_space: Tensor) -> tuple[Tensor, Tensor]:
        indices = torch.arange(design_space.shape[0], device=design_space.device)
        if (
            self.candidate_pool_size is not None
            and design_space.shape[0] > self.candidate_pool_size
        ):
            indices = torch.randperm(
                design_space.shape[0], device=design_space.device
            )[: self.candidate_pool_size]
        return design_space[indices], indices

    def _analytic_scores(self, candidates: Tensor, train_y: Tensor) -> Tensor:
        params = self.update_acquisition_function_params(train_y)
        self.acquisition_function = instantiate_class(
            self.acq_function_config,
            **params,
        )
        if getattr(self.acquisition_function, "maximize", True) is False:
            raise ValueError(
                "Acquisition maximize must be true because minimizing datasets "
                "are already negated by the data module"
            )
        device = candidates.device
        model_parameters = getattr(self.surrogate_model, "parameters", None)
        if callable(model_parameters):
            try:
                device = next(model_parameters()).device
            except (StopIteration, TypeError):
                pass
        values = []
        with torch.no_grad():
            for start in range(0, len(candidates), self.acq_eval_batch_size):
                chunk = candidates[start : start + self.acq_eval_batch_size].to(device)
                values.append(
                    self.acquisition_function(chunk.unsqueeze(-2))
                    .detach()
                    .cpu()
                    .reshape(-1)
                )
        return torch.cat(values)

    def _thompson_scores(self, candidates: Tensor) -> Tensor:
        if not hasattr(self.surrogate_model, "thompson_sample"):
            raise ValueError("The configured surrogate does not support Thompson sampling")
        with torch.no_grad():
            scores = self.surrogate_model.thompson_sample(candidates, n_samples=1)
        return scores.detach().cpu().reshape(-1)

    def suggest_next_experiments(
        self,
        train_x: Tensor,
        train_y: Tensor,
        design_space: Tensor,
        heldout_indices: Optional[Tensor] = None,
    ) -> Tuple[List[Tensor], List[int], List[Optional[float]]]:
        del heldout_indices
        if design_space.shape[0] == 0:
            raise ValueError("The candidate pool is empty")
        pool, pool_indices = self._candidate_subset(design_space)
        count = min(self.batch_size, len(pool))

        if self.batch_strategy == "random":
            chosen = torch.randperm(len(pool), device=pool.device)[:count]
            global_indices = pool_indices[chosen].cpu().tolist()
            return (
                [design_space[index].unsqueeze(0) for index in global_indices],
                global_indices,
                [None] * count,
            )

        self.train_surrogate_model(train_x, train_y, heldout_x=design_space)
        if self._is_thompson_sampling():
            selected: list[int] = []
            values: list[float] = []
            available = torch.ones(len(pool), dtype=torch.bool)
            for _ in range(count):
                scores = self._thompson_scores(pool)
                scores[~available] = float("-inf")
                value, local_index, _ = _rand_argmax(scores)
                selected.append(int(pool_indices[local_index].item()))
                values.append(float(value.item()))
                available[local_index] = False
        else:
            scores = self._analytic_scores(pool, train_y)
            selected = []
            values = []
            available = torch.ones(len(pool), dtype=torch.bool)
            for _ in range(count):
                masked = scores.clone()
                masked[~available] = float("-inf")
                value, local_index, _ = _rand_argmax(masked)
                selected.append(int(pool_indices[local_index].item()))
                values.append(float(value.item()))
                available[local_index] = False

        return (
            [design_space[index].unsqueeze(0) for index in selected],
            selected,
            values,
        )

    @staticmethod
    def default_surrogate_model_config() -> Dict[str, Any]:
        return {
            "class_path": "sciopt.surrogate_models.gp.GP",
            "init_args": {"standardize": True, "normalize": True},
        }

    @staticmethod
    def default_acq_function_config() -> Dict[str, Any]:
        return {
            "class_path": "botorch.acquisition.analytic.LogExpectedImprovement",
            "init_args": {"maximize": True},
        }
