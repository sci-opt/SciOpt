"""Durable, tracker-independent artifacts for finite-pool optimization runs."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


SCHEMA_VERSION = "1.0"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunRecorder:
    """Write one resumable local run record.

    Local ledgers may contain proposal identifiers required to resume a run.
    They live below the ignored ``runs/`` tree and are never primary release
    results. The release builder accepts only the sanitized trajectory schema.
    """

    trajectory_columns = (
        "schema_version",
        "task",
        "method",
        "seed",
        "round",
        "proposal_index",
        "candidate_index",
        "candidate_id",
        "sequence",
        "fitness",
        "is_initial",
        "in_pool",
        "is_duplicate",
        "is_accepted",
    )
    round_columns = (
        "schema_version",
        "task",
        "method",
        "seed",
        "round",
        "requested",
        "proposed",
        "accepted",
        "unique_new",
        "measured",
        "duplicates",
        "unmeasured",
        "cumulative_unique",
        "runtime_seconds",
    )

    def __init__(
        self,
        output_dir: str | Path,
        *,
        task: str,
        method: str,
        seed: int,
        config: dict[str, Any] | None = None,
        candidate_id_column: str | None = None,
        sequence_columns: str | Sequence[str] = "sequence",
        target_column: str = "Fitness",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.task = str(task)
        self.method = str(method)
        self.seed = int(seed)
        self.config = _jsonable(config or {})
        self.candidate_id_column = candidate_id_column
        self.sequence_columns = (
            [sequence_columns]
            if isinstance(sequence_columns, str)
            else list(sequence_columns)
        )
        self.target_column = target_column
        self.started_at = _utc_now()
        self._trajectory = self._load_existing(
            "trajectory.parquet", self.trajectory_columns
        )
        self._rounds = self._load_existing("rounds.csv", self.round_columns)
        self._write_metadata("running")

    def _load_existing(
        self, name: str, columns: Sequence[str]
    ) -> pd.DataFrame:
        path = self.output_dir / name
        if not path.exists():
            return pd.DataFrame(columns=columns)
        frame = (
            pd.read_parquet(path)
            if path.suffix == ".parquet"
            else pd.read_csv(path)
        )
        missing = set(columns) - set(frame.columns)
        if missing:
            raise ValueError(
                f"{path} uses an incompatible artifact schema; "
                f"missing {sorted(missing)}"
            )
        identities = frame[["task", "method", "seed"]].drop_duplicates()
        expected = (self.task, self.method, self.seed)
        if any(
            tuple(row) != expected
            for row in identities.itertuples(index=False, name=None)
        ):
            raise ValueError(f"{path} belongs to a different task/method/seed")
        return frame.loc[:, list(columns)].copy()

    @staticmethod
    def _value(row: pd.Series, columns: Sequence[str]) -> Any:
        for column in columns:
            if column in row and pd.notna(row[column]):
                return row[column]
        return None

    def _candidate_id(self, row: pd.Series, candidate_index: int) -> str:
        columns = [
            column
            for column in (
                self.candidate_id_column,
                "Combo",
                "candidate_id",
            )
            if column
        ]
        value = self._value(row, columns)
        if value is None:
            value = self._value(row, self.sequence_columns)
        return str(candidate_index if value is None else value)

    def record_pool_indices(
        self,
        data: pd.DataFrame,
        indices: Iterable[int],
        *,
        round_number: int,
        is_initial: bool = False,
        runtime_seconds: float | None = None,
    ) -> None:
        indices = [int(index) for index in indices]
        existing = (
            set(
                zip(
                    self._trajectory["round"].astype(int),
                    self._trajectory["candidate_index"].astype(int),
                )
            )
            if not self._trajectory.empty
            else set()
        )
        rows: list[dict[str, Any]] = []
        for proposal_index, candidate_index in enumerate(indices):
            if (int(round_number), candidate_index) in existing:
                continue
            row = data.loc[candidate_index]
            sequence = self._value(row, self.sequence_columns)
            fitness = row.get(
                self.target_column,
                row.get(
                    "Fitness",
                    row.get("fitness", row.get("target", np.nan)),
                ),
            )
            rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "task": self.task,
                    "method": self.method,
                    "seed": self.seed,
                    "round": int(round_number),
                    "proposal_index": proposal_index,
                    "candidate_index": candidate_index,
                    "candidate_id": self._candidate_id(row, candidate_index),
                    "sequence": None if sequence is None else str(sequence),
                    "fitness": float(fitness),
                    "is_initial": bool(is_initial),
                    "in_pool": True,
                    "is_duplicate": False,
                    "is_accepted": True,
                }
            )
        if rows:
            additions = pd.DataFrame(rows)
            self._trajectory = (
                additions
                if self._trajectory.empty
                else pd.concat(
                    [self._trajectory, additions], ignore_index=True
                )
            )
        self._upsert_round(
            round_number=round_number,
            requested=len(indices),
            proposed=len(indices),
            accepted=len(indices),
            unique_new=len(indices),
            measured=len(indices),
            duplicates=0,
            unmeasured=0,
            runtime_seconds=runtime_seconds,
        )

    def record_proposals(
        self,
        proposals: pd.DataFrame,
        pool: pd.DataFrame,
        *,
        round_number: int,
        candidate_id_fn: Callable[[str], str],
        sequence_column: str = "sequence",
        pool_id_column: str = "Combo",
        pool_fitness_column: str = "Fitness",
        requested: int | None = None,
        is_initial: bool = False,
        runtime_seconds: float | None = None,
    ) -> None:
        if sequence_column not in proposals:
            raise ValueError(
                f"proposals are missing sequence column {sequence_column!r}"
            )
        if pool_id_column not in pool or pool_fitness_column not in pool:
            raise ValueError(
                f"pool must contain {pool_id_column!r} and "
                f"{pool_fitness_column!r}"
            )
        pool_ids = pool[pool_id_column].astype(str)
        if pool_ids.duplicated().any():
            raise ValueError(
                f"pool candidate IDs in {pool_id_column!r} are not unique"
            )
        lookup: Mapping[str, tuple[int, float]] = {
            candidate_id: (int(index), float(fitness))
            for index, candidate_id, fitness in zip(
                pool.index, pool_ids, pool[pool_fitness_column]
            )
        }
        seen = set(self._trajectory["candidate_id"].astype(str))
        rows: list[dict[str, Any]] = []
        for proposal_index, (_, proposal) in enumerate(proposals.iterrows()):
            sequence = str(proposal[sequence_column])
            candidate_id = str(candidate_id_fn(sequence))
            duplicate = candidate_id in seen
            if not duplicate:
                seen.add(candidate_id)
            pool_value = lookup.get(candidate_id)
            in_pool = pool_value is not None
            candidate_index, fitness = (
                pool_value if pool_value is not None else (-1, np.nan)
            )
            rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "task": self.task,
                    "method": self.method,
                    "seed": self.seed,
                    "round": int(round_number),
                    "proposal_index": proposal_index,
                    "candidate_index": candidate_index,
                    "candidate_id": candidate_id,
                    "sequence": sequence,
                    "fitness": fitness,
                    "is_initial": bool(is_initial),
                    "in_pool": in_pool,
                    "is_duplicate": duplicate,
                    "is_accepted": in_pool and not duplicate,
                }
            )
        frame = pd.DataFrame(rows, columns=self.trajectory_columns)
        self._trajectory = (
            frame
            if self._trajectory.empty
            else pd.concat([self._trajectory, frame], ignore_index=True)
        )
        accepted = int(frame["is_accepted"].sum())
        self._upsert_round(
            round_number=round_number,
            requested=len(frame) if requested is None else int(requested),
            proposed=len(frame),
            accepted=accepted,
            unique_new=int((~frame["is_duplicate"].astype(bool)).sum()),
            measured=int(frame["in_pool"].sum()),
            duplicates=int(frame["is_duplicate"].sum()),
            unmeasured=int((~frame["in_pool"].astype(bool)).sum()),
            runtime_seconds=runtime_seconds,
        )

    def _upsert_round(
        self,
        *,
        round_number: int,
        requested: int,
        proposed: int,
        accepted: int,
        unique_new: int,
        measured: int,
        duplicates: int,
        unmeasured: int,
        runtime_seconds: float | None,
    ) -> None:
        cumulative = int(
            self._trajectory.loc[
                self._trajectory["is_accepted"].astype(bool), "candidate_id"
            ].nunique()
        )
        row = {
            "schema_version": SCHEMA_VERSION,
            "task": self.task,
            "method": self.method,
            "seed": self.seed,
            "round": int(round_number),
            "requested": int(requested),
            "proposed": int(proposed),
            "accepted": int(accepted),
            "unique_new": int(unique_new),
            "measured": int(measured),
            "duplicates": int(duplicates),
            "unmeasured": int(unmeasured),
            "cumulative_unique": cumulative,
            "runtime_seconds": runtime_seconds,
        }
        self._rounds = self._rounds[
            self._rounds["round"].astype(int) != int(round_number)
        ]
        self._rounds = pd.concat(
            [self._rounds, pd.DataFrame([row])], ignore_index=True
        )
        self.flush()

    def flush(self) -> None:
        trajectory = self.output_dir / "trajectory.parquet"
        rounds = self.output_dir / "rounds.csv"
        trajectory_tmp = trajectory.with_suffix(".parquet.tmp")
        rounds_tmp = rounds.with_suffix(".csv.tmp")
        self._trajectory.sort_values(
            ["round", "proposal_index"], kind="stable"
        ).to_parquet(trajectory_tmp, index=False)
        self._rounds.sort_values("round", kind="stable").to_csv(
            rounds_tmp, index=False
        )
        trajectory_tmp.replace(trajectory)
        rounds_tmp.replace(rounds)

    def _write_metadata(self, status: str) -> None:
        config_bytes = json.dumps(
            self.config, sort_keys=True, separators=(",", ":")
        ).encode()
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "task": self.task,
            "method": self.method,
            "seed": self.seed,
            "status": status,
            "started_at": self.started_at,
            "updated_at": _utc_now(),
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "config": self.config,
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
            },
        }
        path = self.output_dir / "run.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    def complete(self) -> None:
        self.flush()
        self._write_metadata("complete")

    def fail(self) -> None:
        self.flush()
        self._write_metadata("failed")
