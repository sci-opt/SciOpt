"""Tests for the two representations exposed by the paper runtime."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sciopt.featurization.base import Featurizer


def test_identity_features():
    featurizer = Featurizer(representation="identity")
    result = featurizer.featurize(["a", "b", "c"])
    assert result.shape == (3, 1)
    assert featurizer.output_dim == 1


def test_cached_parquet_features_are_aligned(tmp_path):
    path = tmp_path / "features.parquet"
    pq.write_table(
        pa.table(
            {
                "sequence": ["b", "a"],
                "emb": [[3.0, 4.0], [1.0, 2.0]],
                "pll": [0.2, 0.1],
            }
        ),
        path,
    )
    featurizer = Featurizer(
        representation="cached_parquet_embeddings",
        parquet_path=str(path),
    )
    result = featurizer.featurize(["a", "b"])
    np.testing.assert_allclose(result, [[1.0, 2.0], [3.0, 4.0]])
    assert featurizer.output_dim == 2


def test_rejects_unreported_representation():
    with pytest.raises(ValueError, match="Unsupported representation"):
        Featurizer(representation="unreported").featurize(["x"])
