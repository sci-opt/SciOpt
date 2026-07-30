"""Runtime checks for the local-only simulation entry point."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from sciopt.bo.acquisition import ArgMax
from sciopt.bo.llm_optimizer import LLMOptimizer
from sciopt.bo.optimizer import BotorchOptimizer
import sciopt.cli as simulation_cli
from sciopt.cli import run_simulation, run_simulations_reusing_optimizer


ROOT = Path(__file__).resolve().parents[1]


class DummyPredictModel:
    def __init__(self, outputs):
        self.outputs = outputs

    def predict(self, X, return_var=False):
        del X, return_var
        return self.outputs


def test_argmax_respects_objective_direction():
    maximum = ArgMax(
        model=DummyPredictModel(torch.tensor([[1.0], [3.0]])),
        maximize=True,
    )
    minimum = ArgMax(
        model=DummyPredictModel(torch.tensor([[1.0], [3.0]])),
        maximize=False,
    )
    inputs = torch.zeros(2, 1, 4)
    assert torch.equal(maximum(inputs), torch.tensor([1.0, 3.0]))
    assert torch.equal(minimum(inputs), torch.tensor([-1.0, -3.0]))


def test_synthetic_random_simulation_runs_without_tracking():
    config = yaml.safe_load(
        (ROOT / "configs" / "examples" / "synthetic_random.yaml").read_text()
    )
    result = run_simulation(config, seed=42, n_iters=2)
    assert result["seed"] == 42
    assert result["completed_rounds"] == 2
    assert len(result["trajectory"]) == 2


def test_thompson_batch_draws_a_fresh_function_for_each_member(monkeypatch):
    class CountingThompsonSurrogate:
        def __init__(self):
            self.calls = 0

        def thompson_sample(self, candidates, n_samples=1):
            assert n_samples == 1
            selected = min(self.calls, len(candidates) - 1)
            self.calls += 1
            scores = torch.zeros(len(candidates))
            scores[selected] = 10.0
            return scores.unsqueeze(0)

    optimizer = BotorchOptimizer(
        surrogate_model_config={"class_path": "unused"},
        acq_function_config={
            "class_path": "sciopt.bo.acquisition.ThompsonSampling"
        },
        batch_strategy="thompson_sampling",
        batch_size=3,
    )
    surrogate = CountingThompsonSurrogate()

    def install_surrogate(*args, **kwargs):
        del args, kwargs
        optimizer.surrogate_model = surrogate

    monkeypatch.setattr(optimizer, "train_surrogate_model", install_surrogate)
    _, indices, _ = optimizer.suggest_next_experiments(
        train_x=torch.zeros(2, 1),
        train_y=torch.zeros(2, 1),
        design_space=torch.arange(4, dtype=torch.float32).unsqueeze(-1),
    )
    assert surrogate.calls == 3
    assert indices == [0, 1, 2]


def test_llm_seed_reset_clears_every_pool_specific_state():
    optimizer = LLMOptimizer(prompt_config={})
    optimizer._bo_iteration = 9
    optimizer._observed = [{"id": 1}]
    optimizer._candidates = [{"id": 2}]
    optimizer._pool_full = [{"id": 2}]
    optimizer._tested_ids = {1}
    optimizer._pending_selection = {"id": 2}
    optimizer._last_resolved = {"id": 1}
    optimizer._initialized = True
    optimizer._pool_cap = 200
    optimizer._wt_sequence = "ACGT"
    optimizer._variable_positions_1idx = [1]
    optimizer._wt_at_positions = ["A"]
    optimizer._mutation_tuples = {2: "A1T"}
    optimizer._lower_is_better = True
    optimizer._trace_path_cache = Path("old-trace.jsonl")
    optimizer._chunked_warned = True

    optimizer.reset_for_new_seed(17)

    assert optimizer._bo_iteration == 0
    assert optimizer._observed == []
    assert optimizer._candidates == []
    assert optimizer._pool_full == []
    assert optimizer._tested_ids == set()
    assert optimizer._pending_selection is None
    assert optimizer._last_resolved is None
    assert optimizer._initialized is False
    assert optimizer._pool_cap is None
    assert optimizer._wt_sequence is None
    assert optimizer._variable_positions_1idx == []
    assert optimizer._wt_at_positions == []
    assert optimizer._mutation_tuples == {}
    assert optimizer._lower_is_better is False
    assert optimizer._trace_path_cache is None
    assert not hasattr(optimizer, "_chunked_warned")
    assert np.array_equal(
        optimizer._rng.randint(0, 1000, size=4),
        np.random.RandomState(17).randint(0, 1000, size=4),
    )


def test_multi_seed_runner_reuses_one_optimizer_and_rotates_run_ids(
    monkeypatch,
):
    created = []

    class ReusableOptimizer:
        batch_size = 1

        def __init__(self):
            self.resets = []
            self.sources = []

        def reset_for_new_seed(self, seed):
            self.resets.append(seed)

        def set_data_source(self, data_module, input_column):
            self.sources.append((data_module.seed, input_column))

    optimizer = ReusableOptimizer()

    def fake_data_module(config, seed):
        del config
        return SimpleNamespace(
            seed=seed,
            input_column="sequence",
            heldout_x=torch.zeros(2, 1),
        )

    def fake_instantiate(config, **kwargs):
        del config, kwargs
        created.append(optimizer)
        return optimizer

    seen_run_ids = []

    def fake_loop(data_module, current_optimizer, **kwargs):
        assert current_optimizer is optimizer
        seen_run_ids.append(os.environ["SCIOPT_RUN_ID"])
        return {
            "seed": kwargs["resolved_seed"],
            "completed_rounds": kwargs["resolved_iters"],
        }

    monkeypatch.setattr(
        simulation_cli, "_data_module_for_seed", fake_data_module
    )
    monkeypatch.setattr(simulation_cli, "instantiate_class", fake_instantiate)
    monkeypatch.setattr(simulation_cli, "_run_loop", fake_loop)
    monkeypatch.setenv("SCIOPT_RUN_ID", "prior")

    callbacks = []
    results = run_simulations_reusing_optimizer(
        {
            "data": {"class_path": "sciopt.data.module.BaseDataModule"},
            "bo": {"class_path": "sciopt.bo.llm_optimizer.LLMOptimizer"},
            "run": {"n_iters": 3},
        },
        seeds=[1, 2, 3],
        run_ids=["task-s1", "task-s2", "task-s3"],
        result_callback=lambda index, result: callbacks.append(
            (index, result["seed"])
        ),
    )

    assert created == [optimizer]
    assert optimizer.resets == [1, 2, 3]
    assert optimizer.sources == [
        (1, "sequence"),
        (2, "sequence"),
        (3, "sequence"),
    ]
    assert seen_run_ids == ["task-s1", "task-s2", "task-s3"]
    assert [result["seed"] for result in results] == [1, 2, 3]
    assert callbacks == [(0, 1), (1, 2), (2, 3)]
    assert os.environ["SCIOPT_RUN_ID"] == "prior"
