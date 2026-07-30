"""Canonical task definitions for the SciOpt-versus-SGPO comparison."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class PaperTaskSpec:
    task_id: str
    display_name: str
    legacy_name: str
    pool_path: str
    input_column: str
    embedding_artifact: str
    sgpo_checkpoint: str
    sgpo_data_config: str
    positions_by_length: dict[int, tuple[int, ...]]

    def candidate_id(self, sequence: str) -> str:
        sequence = str(sequence)
        positions = self.positions_by_length.get(len(sequence))
        if positions is None:
            supported = ", ".join(str(length) for length in sorted(self.positions_by_length))
            raise ValueError(
                f"{self.task_id} sequence length {len(sequence)} is unsupported; expected {supported}"
            )
        return "".join(sequence[position] for position in positions)

    def load_pool(self, repo_root: str | Path) -> pd.DataFrame:
        path = Path(repo_root) / self.pool_path
        frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        required = {"Combo", "Fitness"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing required columns {sorted(missing)}")
        if frame["Combo"].astype(str).duplicated().any():
            raise ValueError(f"{path} contains duplicate candidate IDs")
        return frame


TASKS: dict[str, PaperTaskSpec] = {
    "gb1_4site": PaperTaskSpec(
        task_id="gb1_4site",
        display_name="GB1",
        legacy_name="GB1_quad",
        pool_path="datasets/benchmarks/protein/gb1_4site/gb1_4site.parquet",
        input_column="Seq_56aa",
        embedding_artifact="esmc_600m__gb1_4site.parquet",
        sgpo_checkpoint="mdlm/GB1",
        sgpo_data_config="GB1_quad",
        positions_by_length={56: (38, 39, 40, 53)},
    ),
    "phoq": PaperTaskSpec(
        task_id="phoq",
        display_name="PhoQ",
        legacy_name="PhoQ",
        pool_path="datasets/benchmarks/protein/phoq/phoq_sgpo_comparison.parquet",
        input_column="Seq_100aa",
        embedding_artifact="esmc_600m__phoq.parquet",
        sgpo_checkpoint="mdlm/PhoQ",
        sgpo_data_config="PhoQ",
        positions_by_length={100: (49, 50, 53, 54), 486: (283, 284, 287, 288)},
    ),
    "trpb_4site": PaperTaskSpec(
        task_id="trpb_4site",
        display_name="TrpB",
        legacy_name="TrpB4",
        pool_path="datasets/benchmarks/protein/trpb_4site/trpb_4site_sgpo_comparison.parquet",
        input_column="Seq_100aa",
        embedding_artifact="esmc_600m__trpb_4site.parquet",
        sgpo_checkpoint="mdlm/TrpB",
        sgpo_data_config="TrpB4",
        positions_by_length={100: (33, 34, 77, 78), 389: (182, 183, 226, 227)},
    ),
}


def get_task(task_id: str) -> PaperTaskSpec:
    try:
        return TASKS[task_id]
    except KeyError as error:
        raise ValueError(f"unknown SGPO comparison task {task_id!r}; choose {sorted(TASKS)}") from error
