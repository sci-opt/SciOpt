"""Featurization boundary for the paper simulations."""

from typing import Optional

import numpy as np


class Featurizer:
    """Load identity features or one verified cached-parquet feature column."""

    def __init__(
        self,
        representation: str = "identity",
        parquet_path: Optional[str] = None,
        parquet_sequence_column: str = "sequence",
        parquet_embedding_column: str = "emb",
    ):
        self.representation = representation
        self.parquet_path = parquet_path
        self.parquet_sequence_column = parquet_sequence_column
        self.parquet_embedding_column = parquet_embedding_column
        self._output_dim = None

    @property
    def output_dim(self) -> int:
        if self._output_dim is None:
            raise ValueError("Output dimension is unavailable before featurization")
        return self._output_dim

    def featurize(self, data) -> np.ndarray:
        values = data.tolist() if hasattr(data, "tolist") else data
        if self.representation == "identity":
            from sciopt.featurization.general import identity

            features = identity(values)
        elif self.representation == "cached_parquet_embeddings":
            from sciopt.featurization.cached import cached_parquet_embeddings

            features = cached_parquet_embeddings(
                values,
                parquet_path=self.parquet_path,
                parquet_sequence_column=self.parquet_sequence_column,
                parquet_embedding_column=self.parquet_embedding_column,
            )
        else:
            raise ValueError(
                f"Unsupported representation {self.representation!r}; "
                "choose 'identity' or 'cached_parquet_embeddings'"
            )
        features = np.asarray(features)
        self._output_dim = features.shape[1] if features.ndim > 1 else 1
        return features
