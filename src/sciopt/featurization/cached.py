"""Load pre-computed foundation-model embeddings from a parquet file.

The paper simulations consume immutable cached features rather than loading
foundation models during every optimization run.
"""
from __future__ import annotations

from typing import Iterable, List

import numpy as np

from sciopt.assets import resolve_asset_path


def cached_parquet_embeddings(
    data: Iterable[str],
    parquet_path: str,
    parquet_sequence_column: str = "sequence",
    parquet_embedding_column: str = "emb",
    **kwargs,
) -> np.ndarray:
    """Return cached embeddings matched to `data` (a list of sequences).

    Args:
        data: Sequences to featurize (order determines output row order).
        parquet_path: Path to the parquet file containing cached embeddings.
        parquet_sequence_column: Column holding the sequence string (used as join key).
        parquet_embedding_column: Column holding the embedding (list[float] of length D).
        **kwargs: Swallowed — keeps Featurizer's registry call compatible.

    Returns:
        np.ndarray of shape [N, D] with dtype float32, aligned to `data`'s order.

    Raises:
        KeyError: if any sequence in `data` is not present in the parquet.
    """
    import pyarrow.parquet as pq

    resolved_path = resolve_asset_path(parquet_path)
    table = pq.read_table(
        resolved_path,
        columns=[parquet_sequence_column, parquet_embedding_column],
    )
    seq_col = table.column(parquet_sequence_column).to_pylist()
    emb_col = table.column(parquet_embedding_column).to_pylist()

    seq_to_emb = {s: e for s, e in zip(seq_col, emb_col)}

    sequences: List[str] = list(data)
    missing = [s for s in sequences if s not in seq_to_emb]
    if missing:
        raise KeyError(
            f"{len(missing)} sequences from data are missing in {resolved_path}. "
            f"First missing: {missing[0][:80]!r}"
        )

    out = np.asarray([seq_to_emb[s] for s in sequences], dtype=np.float32)
    if out.ndim == 1:
        # Scalar score columns (e.g. `pll`) come back as [N]; align to [N, 1]
        # so downstream surrogates can index feature dim consistently.
        out = out[:, None]
    return out
