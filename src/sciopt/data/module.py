import pandas as pd
import numpy as np
import torch
from typing import Optional, Union, List

from sciopt.data.utils import torch_delete_rows
from sciopt.initialization.initializers import BOInitializer
from sciopt.data.utils import find_duplicates, find_nan_rows
from sciopt.featurization.base import Featurizer
from abc import ABC
import os
os.environ["OMP_NUM_THREADS"] = "28"

from sciopt.assets import resolve_asset_path


class BaseDataModule(ABC):
    def __init__(
        self,
        data_path: str,
        input_column: Union[str, List[str]] = "input",
        target_column: str = "target",
        maximize: bool = True,
        featurizer: Featurizer = Featurizer(),
        initializer: BOInitializer = None,
        exclude_above: bool = False,
        exclude_quantile: float = 0.5,
        normalize_input: str = "standard_scaling",
        subsample_path: Optional[str] = None,
        candidate_id_column: Optional[str] = None,
        deduplicate: bool = True,
    ) -> None:
        self.data_path = data_path
        self.subsample_path = subsample_path
        self.candidate_id_column = candidate_id_column
        self.target_column = target_column
        self.input_column = input_column
        self.featurizer = featurizer
        self.initializer = (
            initializer
            if initializer is not None
            else BOInitializer(method="true_random", n_initial=10)
        )
        self.exclude_above = exclude_above
        self.exclude_quantile = exclude_quantile
        self.normalize_input = normalize_input
        self.maximize = maximize
        # Deduplication is performed on the selected cached representation.
        self.deduplicate = deduplicate
        self.setup()

    def load_data(self):
        data_path = resolve_asset_path(self.data_path)
        if str(data_path).lower().endswith((".parquet", ".pq")):
            self.data = pd.read_parquet(data_path)
        else:
            self.data = pd.read_csv(data_path, low_memory=False)

        if self.subsample_path is not None:
            subsample_path = resolve_asset_path(self.subsample_path)
            indices = np.load(subsample_path)
            if indices.ndim != 1:
                raise ValueError(
                    f"subsample indices must be one-dimensional: {subsample_path}"
                )
            if not np.issubdtype(indices.dtype, np.integer):
                raise ValueError(
                    f"subsample indices must be integers: {subsample_path}"
                )
            if len(indices) and (
                int(indices.min()) < 0 or int(indices.max()) >= len(self.data)
            ):
                raise IndexError(
                    f"subsample indices outside 0..{len(self.data) - 1}: "
                    f"{subsample_path}"
                )
            original_size = len(self.data)
            self.data = self.data.iloc[indices].reset_index(drop=True)
            print(
                f"Fixed subsample: {original_size:,} -> {len(self.data):,} rows "
                f"(from {subsample_path})"
            )

        if not self.maximize:
            self.data[self.target_column] = -self.data[self.target_column]

    def featurize_data(self):
        x = self.featurizer.featurize(self.data[self.input_column])
        # Pandas 3 may expose a read-only view; PyTorch requires writable NumPy
        # storage because the BO loop updates observed targets in place.
        y = self.data[self.target_column].to_numpy(copy=True)

        self.x = torch.from_numpy(x).to(torch.float32)
        self.y = torch.from_numpy(y).to(torch.float32).unsqueeze(-1)

    def preprocess_data(self):
        nan_rows = find_nan_rows(self.x)
        self.x = torch_delete_rows(self.x, nan_rows)
        self.y = torch_delete_rows(self.y, nan_rows)
        self.data = self.data.drop(self.data.index[nan_rows]).reset_index(drop=True)

        if self.deduplicate:
            duplicates = find_duplicates(self.x)
            self.x = torch_delete_rows(self.x, duplicates)
            self.y = torch_delete_rows(self.y, duplicates)
            self.data = self.data.drop(self.data.index[duplicates]).reset_index(drop=True)
        else:
            duplicates = []

        self.original_indices = np.arange(len(self.x))

        print(f"Removed {len(nan_rows)} nan rows")
        if self.deduplicate:
            print(f"Removed {len(duplicates)} duplicate rows")
        else:
            n_dup = len(find_duplicates(self.x))
            print(f"Deduplication DISABLED: kept {n_dup} duplicate-feature rows "
                  f"(pool pinned for cross-arm comparison)")

    def split_data(self):
        if self.exclude_above:
            # Adaptive quantile: if the initial pool has too few unique fitness
            # values (e.g. GB1's bottom 10% is all zeros), increase the quantile
            # until the pool has enough signal for the surrogate to learn from.
            q = self.exclude_quantile
            n_initial = self.initializer.n_initial
            y_sq = self.y.squeeze()

            while q <= 0.5:
                qv = torch.quantile(y_sq, q)
                pool_mask = y_sq <= qv
                pool_size = int(pool_mask.sum())
                n_unique = len(torch.unique(y_sq[pool_mask]))
                min_unique = min(50, n_initial, pool_size // 2)
                if n_unique >= min_unique:
                    break
                q += 0.05

            if q != self.exclude_quantile:
                print(
                    f"[Adaptive quantile] {self.exclude_quantile} → {q:.2f} "
                    f"(pool={pool_size}, {n_unique} unique values, need ≥{min_unique})"
                )
                self.exclude_quantile = q

            indices = torch.arange(len(self.y))
            quantile_value = torch.quantile(y_sq, self.exclude_quantile)
            condition = y_sq > quantile_value
            self.exclude = indices[condition.squeeze()].tolist()
        else:
            self.exclude = None

        init_indexes, _ = self.initializer.fit(self.x, exclude=self.exclude)
        print(f"Selected indices: {init_indexes}")

        train_df_indices = self.original_indices[init_indexes].tolist()
        self.train_indexes = (
            init_indexes  
        )

        all_index_set = set(self.original_indices.tolist())
        train_index_set = set(train_df_indices)
        heldout_df_indices = list(all_index_set - train_index_set)

       
        self.train_x = self.x[init_indexes]
        self.train_y = self.y[init_indexes]

        index_to_position = {
            idx.item(): pos for pos, idx in enumerate(self.original_indices)
        }
        heldout_positions = [index_to_position[idx] for idx in heldout_df_indices]

        self.heldout_x = self.x[heldout_positions]
        self.heldout_y = self.y[heldout_positions]
        self.heldout_indices = torch.tensor(heldout_df_indices)

        sorted_indices = torch.argsort(self.heldout_y.squeeze())

        self.heldout_x = self.heldout_x[sorted_indices]
        self.heldout_y = self.heldout_y[sorted_indices]
        self.heldout_indices = self.heldout_indices[sorted_indices]

        train_df = self.data.loc[train_df_indices].copy()
        heldout_df = self.data.loc[self.heldout_indices.tolist()].copy()
        self.data = pd.concat([train_df, heldout_df])
        

    def update_results(self, experiment_results, experiment_indices):
        if self.target_column not in self.data.columns:
            self.data[self.target_column] = 0.0

        
        self.y[experiment_indices] = experiment_results

        self.train_y = torch.cat([self.train_y, experiment_results], dim=0)
        self.train_x = torch.cat(
            [self.train_x, self.heldout_x[experiment_indices]], dim=0
        )

        self.heldout_x = torch_delete_rows(self.heldout_x, experiment_indices)
        self.heldout_y = torch_delete_rows(self.heldout_y, experiment_indices)

        self.train_indexes = torch.cat([self.train_indexes, experiment_indices], dim=0)

    def normalize_data(self):
        def standard_scaling(X):
            return (X - X.mean()) / X.std()

        def l2_max_scaling(X):
            return X / torch.norm(X, dim=1).max()

        def l2_normalize(X):
            return X / torch.norm(X, dim=1, keepdim=True)

        if self.normalize_input == "standard_scaling":
            self.x = standard_scaling(self.x)
        elif self.normalize_input == "l2_max_scaling":
            self.x = l2_max_scaling(self.x)
        elif self.normalize_input == "l2_normalize":
            self.x = l2_normalize(self.x)
        elif self.normalize_input == "original":
            pass

    def setup(self, stage: Optional[str] = None) -> None:
        self.load_data()
        self.featurize_data()
        self.preprocess_data()
        self.normalize_data()
        self.split_data()
