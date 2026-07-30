"""Initialization used by every reported simulation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


class BOInitializer:
    """Select a reproducible uniform-random initial design."""

    def __init__(
        self,
        method: str = "true_random",
        n_initial: int = 10,
        seed: int | None = None,
        **kwargs,
    ):
        del kwargs
        if method != "true_random":
            raise ValueError(
                f"Unsupported initialization {method!r}; only 'true_random' is reported"
            )
        self.n_initial = int(n_initial)
        self.seed = seed

    def fit(self, x, exclude=None):
        excluded = set(int(index) for index in (exclude or []))
        available = np.asarray(
            [index for index in range(len(x)) if index not in excluded],
            dtype=np.int64,
        )
        count = min(self.n_initial, len(available))
        selected = np.random.default_rng(self.seed).permutation(available)[:count]
        return selected.tolist(), {}


class ManifestInitializer:
    """Resolve a frozen initialization by candidate ID instead of row order."""

    def __init__(
        self,
        manifest_path: str,
        data_path: str,
        candidate_column: str = "Combo",
        manifest_column: str = "candidate_id",
        n_initial: int | None = None,
        seed: int | None = None,
        **kwargs,
    ):
        del kwargs
        if seed is None and "{seed}" in manifest_path:
            raise ValueError("manifest_path contains {seed}, but no seed was supplied")
        self.manifest_path = Path(manifest_path.format(seed=seed))
        self.data_path = Path(data_path)
        self.candidate_column = candidate_column
        self.manifest_column = manifest_column
        manifest = self._read_table(self.manifest_path)
        if manifest_column not in manifest:
            raise ValueError(
                f"{self.manifest_path} is missing column {manifest_column!r}"
            )
        self.candidate_ids = manifest[manifest_column].astype(str).tolist()
        if len(self.candidate_ids) != len(set(self.candidate_ids)):
            raise ValueError(f"{self.manifest_path} contains duplicate candidate IDs")
        self.n_initial = (
            len(self.candidate_ids) if n_initial is None else int(n_initial)
        )
        if self.n_initial != len(self.candidate_ids):
            raise ValueError(
                f"n_initial={self.n_initial}, but the manifest contains "
                f"{len(self.candidate_ids)} IDs"
            )

    def fit(self, x, exclude=None):
        data = self._read_table(self.data_path)
        if len(data) != len(x):
            raise ValueError(
                f"{self.data_path} has {len(data)} rows, while the feature "
                f"matrix has {len(x)} rows"
            )
        if self.candidate_column not in data:
            raise ValueError(
                f"{self.data_path} is missing column {self.candidate_column!r}"
            )
        candidates = data[self.candidate_column].astype(str)
        if candidates.duplicated().any():
            raise ValueError(
                f"{self.data_path}:{self.candidate_column} is not unique"
            )
        positions = dict(zip(candidates, range(len(candidates))))
        missing = [
            candidate for candidate in self.candidate_ids if candidate not in positions
        ]
        if missing:
            raise ValueError(
                f"{len(missing)} initialization IDs are absent from "
                f"{self.data_path}: {missing[:5]}"
            )
        selected = [positions[candidate] for candidate in self.candidate_ids]
        overlap = set(int(index) for index in (exclude or [])).intersection(selected)
        if overlap:
            raise ValueError(
                f"the initialization selects {len(overlap)} excluded candidates"
            )
        return selected, {}

    @staticmethod
    def _read_table(path: Path) -> pd.DataFrame:
        if path.suffix.lower() in {".parquet", ".pq"}:
            return pd.read_parquet(path)
        return pd.read_csv(path, low_memory=False)
