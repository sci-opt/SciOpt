"""Manifest-driven production and validation of SciOpt feature parquets.

This module contains the dependency-light parts of the pipeline. Model
inference lives in :mod:`sciopt.parquet_backends` so inventory, dry runs,
resume checks, and deterministic plumbing tests do not import GPU libraries.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
from importlib import metadata as importlib_metadata
import json
import os
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml


REQUIRED_COLUMNS = ("row_id", "sequence", "target", "pll", "ppl", "emb")


@dataclass(frozen=True)
class ParquetJob:
    """One task/model pair from the frozen paper cohort."""

    task: Mapping[str, object]
    model_set: str
    model: Mapping[str, object]
    runtime: Mapping[str, object]

    @property
    def label(self) -> str:
        return f"{self.task['name']}/{self.model_set}/{self.model['key']}"

    @property
    def relative_output(self) -> Path:
        paths = self.task["embedding_paths"]
        assert isinstance(paths, Mapping)
        return Path(str(paths[self.model_set]))


@dataclass
class BackendResult:
    """Normalized output returned by every inference backend."""

    pll: np.ndarray
    emb: np.ndarray
    n_scorable: int
    n_truncated: int = 0
    extra_columns: dict[str, np.ndarray] = field(default_factory=dict)
    details: dict[str, object] = field(default_factory=dict)


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return value


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_production_manifest(cohort: dict, production: dict) -> list[str]:
    """Cross-check operational settings against the authoritative cohort."""
    errors: list[str] = []
    runtime_models = production.get("models", {})
    cohort_models = cohort.get("foundation_models", {})
    expected: dict[str, tuple[str, str, dict]] = {}
    for model_set, modalities in cohort_models.items():
        for modality, model in modalities.items():
            expected[str(model["key"])] = (model_set, modality, model)

    if set(runtime_models) != set(expected):
        errors.append(
            "parquet-production model keys do not exactly match the eight "
            "cohort model keys"
        )

    known_backends = {
        "esmc",
        "hf_causal_lm",
        "hf_masked_lm",
        "ntv3_kstripe",
        "saprot",
        "smited",
        "evo2",
    }
    for key, runtime in runtime_models.items():
        if key not in expected:
            continue
        model_set, modality, _ = expected[key]
        if runtime.get("set") != model_set:
            errors.append(f"{key}: model set does not match cohort")
        if runtime.get("modality") != modality:
            errors.append(f"{key}: modality does not match cohort")
        if runtime.get("backend") not in known_backends:
            errors.append(f"{key}: unknown backend {runtime.get('backend')!r}")
        for required in (
            "batch_size",
            "max_length",
            "pll_method",
            "pll_normalization",
            "dependency_extra",
        ):
            if required not in runtime:
                errors.append(f"{key}: missing operational setting {required!r}")

    expected_schema = {
        "row_id": "int64",
        "sequence": "string",
        "target": "float32",
        "pll": "float32",
        "ppl": "float32",
        "emb": "fixed_size_list<float16>",
    }
    if production.get("output_schema") != expected_schema:
        errors.append("parquet output schema is not the frozen SciOpt schema")
    if production.get("compression") != "zstd":
        errors.append("parquet compression must be zstd")
    return errors


def build_jobs(
    cohort: dict,
    production: dict,
    *,
    task_names: Sequence[str] = (),
    modalities: Sequence[str] = (),
    model_sets: Sequence[str] = ("primary",),
) -> list[ParquetJob]:
    """Select jobs without importing or downloading any model."""
    tasks = cohort["tasks"]
    known_tasks = {task["name"] for task in tasks}
    unknown_tasks = set(task_names).difference(known_tasks)
    if unknown_tasks:
        raise ValueError(f"unknown tasks: {sorted(unknown_tasks)}")

    known_modalities = {"protein", "chemistry", "rna", "dna"}
    unknown_modalities = set(modalities).difference(known_modalities)
    if unknown_modalities:
        raise ValueError(f"unknown modalities: {sorted(unknown_modalities)}")

    unknown_sets = set(model_sets).difference(cohort["foundation_models"])
    if unknown_sets:
        raise ValueError(f"unknown model sets: {sorted(unknown_sets)}")

    jobs: list[ParquetJob] = []
    for task in tasks:
        if task_names and task["name"] not in task_names:
            continue
        if modalities and task["modality"] not in modalities:
            continue
        for model_set in model_sets:
            model = cohort["foundation_models"][model_set][task["modality"]]
            runtime = production["models"][model["key"]]
            jobs.append(
                ParquetJob(
                    task=task,
                    model_set=model_set,
                    model=model,
                    runtime=runtime,
                )
            )
    return jobs


def deterministic_backend(
    sequences: Sequence[str], model_key: str, embedding_dim: int
) -> BackendResult:
    """Produce stable fake features for an explicitly non-scientific smoke test."""
    emb = np.empty((len(sequences), embedding_dim), dtype=np.float16)
    pll = np.empty(len(sequences), dtype=np.float32)
    for row, sequence in enumerate(sequences):
        seed = f"sciopt-smoke-v1\0{model_key}\0{sequence}".encode()
        raw = hashlib.shake_256(seed).digest(embedding_dim * 2)
        integers = np.frombuffer(raw, dtype="<u2").astype(np.float32)
        emb[row] = (integers / np.float32(32767.5) - np.float32(1.0)).astype(
            np.float16
        )
        pll[row] = -np.log1p(np.float32(len(sequence)))
    return BackendResult(
        pll=pll,
        emb=emb,
        n_scorable=len(sequences),
        details={"scientific_features": False, "algorithm": "shake256-v1"},
    )


def _fixed_size_list(values: np.ndarray, dimension: int) -> pa.FixedSizeListArray:
    flat = pa.array(values.reshape(-1), type=pa.float16())
    return pa.FixedSizeListArray.from_arrays(flat, dimension)


def write_enriched_parquet(
    path: Path,
    sequences: Sequence[str],
    targets: np.ndarray,
    result: BackendResult,
    embedding_dim: int,
    *,
    compression: str = "zstd",
) -> None:
    """Atomically write the exact schema consumed by the simulation code."""
    n_rows = len(sequences)
    pll = np.asarray(result.pll, dtype=np.float32)
    emb = np.asarray(result.emb, dtype=np.float16)
    targets = np.asarray(targets, dtype=np.float32)
    if pll.shape != (n_rows,):
        raise ValueError(f"PLL has shape {pll.shape}, expected {(n_rows,)}")
    if targets.shape != (n_rows,):
        raise ValueError(f"targets have shape {targets.shape}, expected {(n_rows,)}")
    if emb.shape != (n_rows, embedding_dim):
        raise ValueError(
            f"embeddings have shape {emb.shape}, expected "
            f"{(n_rows, embedding_dim)}"
        )

    with np.errstate(over="ignore", invalid="ignore"):
        ppl = np.exp(-pll).astype(np.float32)
    ppl[np.isnan(pll)] = np.nan
    columns: dict[str, pa.Array] = {
        "row_id": pa.array(np.arange(n_rows, dtype=np.int64)),
        "sequence": pa.array(list(sequences), type=pa.string()),
        "target": pa.array(targets, type=pa.float32()),
        "pll": pa.array(pll, type=pa.float32()),
        "ppl": pa.array(ppl, type=pa.float32()),
        "emb": _fixed_size_list(emb, embedding_dim),
    }
    for name, values in result.extra_columns.items():
        if name in columns:
            raise ValueError(f"backend attempted to replace required column {name!r}")
        array = np.asarray(values)
        if array.shape == (n_rows, embedding_dim):
            columns[name] = _fixed_size_list(array.astype(np.float16), embedding_dim)
        elif array.shape == (n_rows,):
            columns[name] = pa.array(array)
        else:
            raise ValueError(f"unsupported extra column {name!r} shape {array.shape}")

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        pq.write_table(pa.table(columns), temporary, compression=compression)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def validate_enriched_parquet(
    path: Path,
    sequences: Sequence[str],
    targets: np.ndarray,
    embedding_dim: int,
) -> list[str]:
    """Validate schema, order, values, and score consistency."""
    errors: list[str] = []
    if not path.is_file():
        return [f"missing parquet {path}"]
    try:
        table = pq.read_table(path)
    except Exception as exc:
        return [f"cannot read parquet: {exc}"]

    missing = set(REQUIRED_COLUMNS).difference(table.column_names)
    if missing:
        return [f"missing parquet columns {sorted(missing)}"]
    expected_types = {
        "row_id": pa.int64(),
        "sequence": pa.string(),
        "target": pa.float32(),
        "pll": pa.float32(),
        "ppl": pa.float32(),
    }
    for name, expected_type in expected_types.items():
        actual = table.schema.field(name).type
        if actual != expected_type:
            errors.append(f"{name} type is {actual}, expected {expected_type}")
    emb_type = table.schema.field("emb").type
    if not pa.types.is_fixed_size_list(emb_type):
        errors.append(f"emb type is {emb_type}, expected fixed-size list")
    else:
        if emb_type.list_size != embedding_dim:
            errors.append(
                f"embedding dimension is {emb_type.list_size}, expected {embedding_dim}"
            )
        if emb_type.value_type != pa.float16():
            errors.append(
                f"embedding value type is {emb_type.value_type}, expected halffloat"
            )

    n_rows = len(sequences)
    if table.num_rows != n_rows:
        errors.append(f"parquet has {table.num_rows} rows, expected {n_rows}")
        return errors
    row_ids = table.column("row_id").to_numpy()
    if not np.array_equal(row_ids, np.arange(n_rows, dtype=np.int64)):
        errors.append("row_id is not the zero-based dataset row order")
    if table.column("sequence").to_pylist() != list(sequences):
        errors.append("sequence values/order do not match the dataset")
    actual_targets = table.column("target").to_numpy()
    if not np.array_equal(
        actual_targets, np.asarray(targets, dtype=np.float32), equal_nan=True
    ):
        errors.append("target values/order do not match the dataset")

    pll = table.column("pll").to_numpy()
    ppl = table.column("ppl").to_numpy()
    if not np.array_equal(np.isnan(pll), np.isnan(ppl)):
        errors.append("PLL and perplexity NaN masks differ")
    finite = np.isfinite(pll)
    if finite.any():
        with np.errstate(over="ignore"):
            expected_ppl = np.exp(-pll[finite]).astype(np.float32)
        if not np.allclose(ppl[finite], expected_ppl, rtol=2e-5, equal_nan=True):
            errors.append("perplexity is inconsistent with exp(-PLL)")
    if pa.types.is_fixed_size_list(emb_type):
        combined = table.column("emb").combine_chunks()
        if combined.null_count or combined.values.null_count:
            errors.append("embedding column contains Arrow nulls")
    return errors


def metadata_path(parquet_path: Path) -> Path:
    return parquet_path.with_suffix(".meta.json")


def dependency_versions() -> dict[str, str]:
    names = (
        "torch",
        "transformers",
        "huggingface-hub",
        "esm",
        "multimolecule",
        "evo2",
        "pytorch-fast-transformers",
        "pyarrow",
        "numpy",
    )
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            continue
    return versions


def build_metadata(
    job: ParquetJob,
    *,
    dataset_sha256: str,
    n_rows: int,
    result: BackendResult,
    output_sha256: str,
    repository_root: Path,
    smoke: bool,
    backend_name: str,
) -> dict[str, object]:
    """Build a portable receipt without recording private absolute paths."""
    return {
        "format_version": 1,
        "complete": True,
        "scientific_features": not smoke,
        "task": job.task["name"],
        "modality": job.task["modality"],
        "model_set": job.model_set,
        "model_key": job.model["key"],
        "model_id": job.model["model_id"],
        "model_revision": job.model["revision"],
        "embedding_dim": job.model["embedding_dim"],
        "pooling": job.model["pooling"],
        "backend": backend_name,
        "pll_method": job.runtime["pll_method"],
        "pll_normalization": job.runtime["pll_normalization"],
        "dataset_path": job.task["data_path"],
        "dataset_sha256": dataset_sha256,
        "n_rows": n_rows,
        "n_scorable": int(result.n_scorable),
        "n_truncated": int(result.n_truncated),
        "output_path": str(job.relative_output),
        "output_sha256": output_sha256,
        "backend_details": result.details,
        "dependency_versions": dependency_versions(),
        "computed_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def write_metadata(path: Path, receipt: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def resumable_output(
    job: ParquetJob,
    parquet_path: Path,
    *,
    dataset_sha256: str,
    sequences: Sequence[str],
    targets: np.ndarray,
    smoke: bool,
) -> tuple[bool, str]:
    """Return whether a prior artifact and receipt can be safely reused."""
    receipt_path = metadata_path(parquet_path)
    if not parquet_path.exists() and not receipt_path.exists():
        return False, "absent"
    if not parquet_path.is_file() or not receipt_path.is_file():
        return False, "parquet/receipt pair is incomplete"
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"invalid receipt: {exc}"
    expected = {
        "complete": True,
        "scientific_features": not smoke,
        "task": job.task["name"],
        "model_set": job.model_set,
        "model_key": job.model["key"],
        "model_id": job.model["model_id"],
        "model_revision": job.model["revision"],
        "embedding_dim": job.model["embedding_dim"],
        "dataset_sha256": dataset_sha256,
        "n_rows": len(sequences),
    }
    mismatches = [
        key for key, value in expected.items() if receipt.get(key) != value
    ]
    if mismatches:
        return False, f"receipt mismatch: {', '.join(mismatches)}"
    errors = validate_enriched_parquet(
        parquet_path,
        sequences,
        targets,
        int(job.model["embedding_dim"]),
    )
    if errors:
        return False, "; ".join(errors)
    if receipt.get("output_sha256") != sha256_file(parquet_path):
        return False, "parquet SHA-256 does not match receipt"
    return True, "validated receipt and parquet"


@contextmanager
def output_lock(parquet_path: Path) -> Iterator[None]:
    """Prevent two workers from producing the same task/model artifact."""
    lock_path = parquet_path.with_suffix(parquet_path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(
            f"output is locked by another worker: {lock_path}. Remove a stale "
            "lock only after confirming no producer is running."
        ) from exc
    os.close(descriptor)
    try:
        yield
    finally:
        if lock_path.exists():
            lock_path.unlink()
