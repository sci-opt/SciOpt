"""Tests for custom acquisition functions."""

import pytest
import torch
from collections import Counter

from sciopt.bo.acquisition import ThompsonSampling, ArgMax, _DummyModel
from sciopt.bo.optimizer import _rand_argmax, _reservoir_update


class TestThompsonSampling:

    def test_init_no_model(self):
        """TS can be created without a real model (config parsing path)."""
        ts = ThompsonSampling()
        assert ts.maximize is True

    def test_init_maximize_false(self):
        ts = ThompsonSampling(maximize=False)
        assert ts.maximize is False

    def test_forward_raises(self):
        """TS.forward() should raise NotImplementedError."""
        ts = ThompsonSampling()
        with pytest.raises(NotImplementedError, match="ThompsonSampling does not support direct evaluation"):
            ts.forward(torch.randn(5, 3))

    def test_repr(self):
        ts = ThompsonSampling(maximize=True)
        assert "ThompsonSampling" in repr(ts)
        assert "maximize=True" in repr(ts)

    def test_with_extra_kwargs(self):
        """Extra kwargs should be silently ignored."""
        ts = ThompsonSampling(maximize=True, some_extra_arg="ignored")
        assert ts.maximize is True


class TestDummyModel:

    def test_num_outputs(self):
        dm = _DummyModel()
        assert dm.num_outputs == 1

    def test_posterior_raises(self):
        dm = _DummyModel()
        with pytest.raises(NotImplementedError):
            dm.posterior(torch.randn(3, 2))


class TestRandArgmax:

    def test_unique_max(self):
        """When there is a unique max, returns the same index as torch.max."""
        vals = torch.tensor([1.0, 3.0, 2.0, 0.5])
        max_val, idx, n_ties = _rand_argmax(vals)
        assert max_val.item() == 3.0
        assert idx == 1
        assert n_ties == 1

    def test_all_tied_returns_varied_indices(self):
        """When all values are equal, different seeds produce different indices."""
        vals = torch.zeros(100)
        indices_seen = set()
        for seed in range(50):
            torch.manual_seed(seed)
            _, idx, n_ties = _rand_argmax(vals)
            assert n_ties == 100
            indices_seen.add(idx)
        # With 50 different seeds over 100 candidates, we should see multiple indices
        assert len(indices_seen) > 1, "All-tied argmax always returned same index"

    def test_partial_ties_only_returns_tied_indices(self):
        """When max appears at specific indices, only those are ever returned."""
        vals = torch.tensor([0.0, 5.0, 3.0, 5.0, 1.0, 5.0])
        valid_indices = {1, 3, 5}
        for seed in range(30):
            torch.manual_seed(seed)
            max_val, idx, n_ties = _rand_argmax(vals)
            assert max_val.item() == 5.0
            assert n_ties == 3
            assert idx in valid_indices

    def test_single_element(self):
        vals = torch.tensor([42.0])
        max_val, idx, n_ties = _rand_argmax(vals)
        assert max_val.item() == 42.0
        assert idx == 0
        assert n_ties == 1


class TestReservoirUpdate:

    def test_first_call_initializes(self):
        val, idx, tc = _reservoir_update(None, None, 0, 1.0, 5, 3)
        assert val == 1.0
        assert idx == 5
        assert tc == 3

    def test_strict_better_replaces(self):
        val, idx, tc = _reservoir_update(1.0, 5, 3, 2.0, 10, 1)
        assert val == 2.0
        assert idx == 10
        assert tc == 1

    def test_strict_worse_keeps(self):
        val, idx, tc = _reservoir_update(2.0, 10, 1, 1.0, 5, 3)
        assert val == 2.0
        assert idx == 10
        assert tc == 1

    def test_ties_accumulate_count(self):
        """Tied updates should accumulate the tie count."""
        val, idx, tc = _reservoir_update(1.0, 5, 3, 1.0, 10, 7)
        assert val == 1.0
        assert tc == 10  # 3 + 7

    def test_ties_produce_approximately_uniform_distribution(self):
        """Over many tie updates, both old and new indices should be selected."""
        old_count = 0
        new_count = 0
        n_trials = 2000
        for seed in range(n_trials):
            torch.manual_seed(seed)
            _, idx, _ = _reservoir_update(0.0, 0, 1, 0.0, 1, 1)
            if idx == 0:
                old_count += 1
            else:
                new_count += 1
        # With 1 old tie and 1 new tie, expect ~50/50 split
        ratio = old_count / n_trials
        assert 0.35 < ratio < 0.65, f"Expected ~50% old, got {ratio:.2%}"

    def test_works_with_tensors(self):
        """Should handle 0-dim Tensor values (from torch.max)."""
        val, idx, tc = _reservoir_update(
            torch.tensor(1.0), 5, 3,
            torch.tensor(2.0), 10, 1,
        )
        assert idx == 10


class TestArgMaxNoNoise:

    def test_forward_returns_clean_predictions(self):
        """ArgMax.forward() should return exact predictions, no noise added."""

        class FakeModel(torch.nn.Module):
            def predict(self, X, return_var=False):
                return torch.ones(X.shape[0]) * 0.5

        acq = ArgMax(model=FakeModel(), maximize=True)
        X = torch.randn(10, 3)
        result = acq.forward(X)
        assert torch.allclose(result, torch.ones(10) * 0.5)
