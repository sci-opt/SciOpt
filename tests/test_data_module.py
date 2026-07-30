"""Tests for BaseDataModule: train/heldout splits, update_results, preprocessing."""

import numpy as np
import pandas as pd
import pytest
import torch

from sciopt.data.utils import find_duplicates, find_nan_rows, torch_delete_rows


# ---------------------------------------------------------------------------
# Data utilities (no file I/O needed)
# ---------------------------------------------------------------------------

class TestTorchDeleteRows:

    def test_delete_single_row(self):
        t = torch.arange(15).reshape(5, 3)
        result = torch_delete_rows(t, [2])
        assert result.shape == (4, 3)
        # Row 2 should be gone
        assert not torch.any(result == 6).item()  # first element of row 2

    def test_delete_multiple_rows(self):
        t = torch.arange(20).reshape(5, 4)
        result = torch_delete_rows(t, [0, 4])
        assert result.shape == (3, 4)

    def test_delete_no_rows(self):
        t = torch.randn(5, 3)
        result = torch_delete_rows(t, [])
        assert torch.equal(result, t)


class TestFindNanRows:

    def test_finds_nan(self):
        t = torch.tensor([[1.0, 2.0], [float("nan"), 3.0], [4.0, 5.0]])
        nan_rows = find_nan_rows(t)
        assert 1 in nan_rows

    def test_no_nans(self):
        t = torch.randn(5, 3)
        nan_rows = find_nan_rows(t)
        assert len(nan_rows) == 0


class TestFindDuplicates:

    def test_finds_duplicates(self):
        t = torch.tensor([[1.0, 2.0], [3.0, 4.0], [1.0, 2.0]])
        dups = find_duplicates(t)
        assert len(dups) > 0

    def test_no_duplicates(self):
        t = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        dups = find_duplicates(t)
        assert len(dups) == 0


# ---------------------------------------------------------------------------
# BaseDataModule integration (requires CSV + featurizer)
# ---------------------------------------------------------------------------

class TestBaseDataModuleIntegration:
    """Integration tests using a small numeric pool."""

    def _make_module(self, csv_path, n_initial=5):
        from sciopt.initialization.initializers import BOInitializer
        from sciopt.data.module import BaseDataModule

        class NumericFeaturizer:
            def featurize(self, values):
                return values.to_numpy(dtype=np.float32)

        return BaseDataModule(
            data_path=csv_path,
            input_column=["feat_0", "feat_1", "feat_2"],
            target_column="target",
            maximize=True,
            featurizer=NumericFeaturizer(),
            initializer=BOInitializer(method="true_random", n_initial=n_initial, seed=42),
            normalize_input="original",
        )

    def test_setup_creates_splits(self, csv_dataset):
        dm = self._make_module(csv_dataset)
        assert dm.train_x.shape[0] == 5
        assert dm.heldout_x.shape[0] == 25  # 30 - 5

    def test_train_y_shape(self, csv_dataset):
        dm = self._make_module(csv_dataset)
        assert dm.train_y.ndim == 2
        assert dm.train_y.shape[1] == 1

    def test_update_results_moves_candidates(self, csv_dataset):
        dm = self._make_module(csv_dataset)
        initial_train_n = dm.train_x.shape[0]
        initial_heldout_n = dm.heldout_x.shape[0]

        # Ensure train_indexes is a tensor (initializer may return a list)
        if not isinstance(dm.train_indexes, torch.Tensor):
            dm.train_indexes = torch.tensor(dm.train_indexes)

        # Select first 2 heldout candidates
        indices = torch.tensor([0, 1])
        results = dm.heldout_y[indices]
        dm.update_results(results, indices)

        assert dm.train_x.shape[0] == initial_train_n + 2
        assert dm.heldout_x.shape[0] == initial_heldout_n - 2

    def test_heldout_sorted_by_target(self, csv_dataset):
        """Heldout candidates should be sorted by target value."""
        dm = self._make_module(csv_dataset)
        heldout_vals = dm.heldout_y.squeeze()
        sorted_vals, _ = torch.sort(heldout_vals)
        assert torch.allclose(heldout_vals, sorted_vals)

    def test_fixed_subsample_and_candidate_id_column(self, csv_dataset, tmp_path):
        from sciopt.data.module import BaseDataModule
        from sciopt.initialization.initializers import BOInitializer

        class NumericFeaturizer:
            def featurize(self, values):
                return values.to_numpy(dtype=np.float32)

        subsample = tmp_path / "subsample.npy"
        np.save(subsample, np.array([2, 7, 11, 19, 23, 29], dtype=np.int64))
        dm = BaseDataModule(
            data_path=csv_dataset,
            input_column=["feat_0", "feat_1", "feat_2"],
            target_column="target",
            featurizer=NumericFeaturizer(),
            initializer=BOInitializer(
                method="true_random", n_initial=2, seed=42
            ),
            normalize_input="original",
            subsample_path=subsample,
            candidate_id_column="candidate_id",
        )

        assert len(dm.data) == 6
        assert dm.candidate_id_column == "candidate_id"
        assert dm.train_x.shape[0] == 2
        assert dm.heldout_x.shape[0] == 4

    def test_fixed_subsample_rejects_out_of_range_indices(
        self, csv_dataset, tmp_path
    ):
        from sciopt.data.module import BaseDataModule

        subsample = tmp_path / "bad.npy"
        np.save(subsample, np.array([0, 30], dtype=np.int64))
        with pytest.raises(IndexError, match="outside 0..29"):
            BaseDataModule(
                data_path=csv_dataset,
                input_column=["feat_0", "feat_1", "feat_2"],
                target_column="target",
                normalize_input="original",
                subsample_path=subsample,
            )
