#!/usr/bin/env python3
"""Produce, resume, and validate the 122 paper feature parquets.

Real production uses the immutable model revisions in ``cohort.yaml``.
``--backend deterministic --smoke-n N`` is an offline plumbing check and is
always redirected below ``.sciopt_artifacts/``; it can never overwrite a
scientific/canonical parquet.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd

from sciopt.assets import resolve_asset_path
from sciopt.parquet_production import (
    build_jobs,
    build_metadata,
    deterministic_backend,
    load_yaml,
    metadata_path,
    output_lock,
    resumable_output,
    sha256_file,
    validate_enriched_parquet,
    validate_production_manifest,
    write_enriched_parquet,
    write_metadata,
)


COHORT = ROOT / "configs" / "paper" / "cohort.yaml"
PRODUCTION = ROOT / "configs" / "paper" / "parquet_production.yaml"


def load_dataset(job, smoke_n: int | None):
    path = resolve_asset_path(str(job.task["data_path"]))
    actual_hash = sha256_file(path)
    if actual_hash != job.task["sha256"]:
        raise ValueError(
            f"{job.label}: dataset SHA-256 mismatch for "
            f"{job.task['data_path']}"
        )
    frame = pd.read_csv(path, low_memory=False)
    if len(frame) != job.task["rows"]:
        raise ValueError(
            f"{job.label}: dataset has {len(frame)} rows, expected "
            f"{job.task['rows']}"
        )
    input_column = str(job.task["input_column"])
    target_column = str(job.task["target_column"])
    missing = {input_column, target_column}.difference(frame.columns)
    if missing:
        raise ValueError(f"{job.label}: missing dataset columns {sorted(missing)}")
    if smoke_n is not None:
        frame = frame.iloc[:smoke_n]
    sequences = frame[input_column].fillna("").astype(str).tolist()
    targets = pd.to_numeric(frame[target_column], errors="coerce").to_numpy(
        dtype=np.float32
    )
    return path, actual_hash, sequences, targets


def output_for(job, output_root: Path, smoke_n: int | None) -> Path:
    if smoke_n is None:
        return output_root / job.relative_output
    return (
        output_root
        / ".sciopt_artifacts"
        / "parquet-smoke"
        / job.task["modality"]
        / f"{job.model['key']}__{job.task['name']}.parquet"
    )


def describe_job(job, output: Path, state: str) -> str:
    return (
        f"{state:<10} {job.label:<52} "
        f"rows={job.task['rows']:<5} output={output}"
    )


def run_job(job, args) -> str:
    _, dataset_hash, sequences, targets = load_dataset(job, args.smoke_n)
    output = output_for(job, args.output_root, args.smoke_n)
    reusable, reason = resumable_output(
        job,
        output,
        dataset_sha256=dataset_hash,
        sequences=sequences,
        targets=targets,
        smoke=args.smoke_n is not None,
    )
    if reusable and not args.force:
        print(describe_job(job, output, "reused"))
        return "reused"
    if args.dry_run:
        state = "replace" if output.exists() else "planned"
        print(describe_job(job, output, state))
        if output.exists() and not reusable:
            print(f"           existing artifact is not reusable: {reason}")
        return "planned"
    if (output.exists() or metadata_path(output).exists()) and not args.force:
        raise RuntimeError(
            f"{job.label}: existing output is not safely resumable ({reason}). "
            "Inspect it, then pass --force to atomically replace it."
        )

    with output_lock(output):
        # Recheck after taking the lock in case another worker just finished.
        reusable, _ = resumable_output(
            job,
            output,
            dataset_sha256=dataset_hash,
            sequences=sequences,
            targets=targets,
            smoke=args.smoke_n is not None,
        )
        if reusable and not args.force:
            print(describe_job(job, output, "reused"))
            return "reused"

        started = time.monotonic()
        if args.backend == "deterministic":
            result = deterministic_backend(
                sequences,
                str(job.model["key"]),
                int(job.model["embedding_dim"]),
            )
        else:
            from sciopt.parquet_backends import run_real_backend

            result = run_real_backend(
                job,
                sequences,
                targets,
                cache_dir=args.model_cache,
                device_name=args.device,
                batch_size=args.batch_size,
                offline=args.offline,
            )

        candidate = output.with_name(f".{output.name}.candidate-{os.getpid()}")
        try:
            write_enriched_parquet(
                candidate,
                sequences,
                targets,
                result,
                int(job.model["embedding_dim"]),
            )
            errors = validate_enriched_parquet(
                candidate,
                sequences,
                targets,
                int(job.model["embedding_dim"]),
            )
            if errors:
                raise RuntimeError(
                    f"{job.label}: generated parquet failed validation: "
                    + "; ".join(errors)
                )
            output.parent.mkdir(parents=True, exist_ok=True)
            os.replace(candidate, output)
        finally:
            if candidate.exists():
                candidate.unlink()

        receipt = build_metadata(
            job,
            dataset_sha256=dataset_hash,
            n_rows=len(sequences),
            result=result,
            output_sha256=sha256_file(output),
            repository_root=ROOT,
            smoke=args.smoke_n is not None,
            backend_name=args.backend
            if args.backend == "deterministic"
            else str(job.runtime["backend"]),
        )
        receipt["wall_time_seconds"] = round(time.monotonic() - started, 3)
        if args.smoke_n is not None:
            receipt["output_path"] = str(
                Path(".sciopt_artifacts")
                / "parquet-smoke"
                / str(job.task["modality"])
                / output.name
            )
            receipt["smoke_rows"] = args.smoke_n
        write_metadata(metadata_path(output), receipt)

        reusable, reason = resumable_output(
            job,
            output,
            dataset_sha256=dataset_hash,
            sequences=sequences,
            targets=targets,
            smoke=args.smoke_n is not None,
        )
        if not reusable:
            raise RuntimeError(
                f"{job.label}: final receipt validation failed: {reason}"
            )
        print(describe_job(job, output, "written"))
        return "written"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--task",
        action="append",
        default=[],
        help="Task name; repeat to select multiple tasks",
    )
    selection.add_argument(
        "--modality",
        action="append",
        choices=("protein", "chemistry", "rna", "dna"),
        default=[],
        help="Modality; repeat to select multiple modalities",
    )
    selection.add_argument(
        "--all", action="store_true", help="Select all 61 tasks"
    )
    parser.add_argument(
        "--foundation-model",
        choices=("primary", "alternative", "both"),
        default="primary",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "deterministic"),
        default="auto",
        help="Use pinned model adapters, or a non-scientific smoke backend",
    )
    parser.add_argument(
        "--smoke-n",
        type=int,
        help="Process the first N rows into ignored smoke-artifact paths",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT,
        help="Root containing canonical embeddings/ (default: repository root)",
    )
    parser.add_argument(
        "--model-cache",
        type=Path,
        default=ROOT / "model_cache",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Model device (auto, cpu, cuda, or cuda:N)",
    )
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require all pinned model files to already be cached",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifests/datasets and print the plan without model imports",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Atomically replace an existing non-resumable selected output",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Attempt remaining independent jobs after a failure",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    args.output_root = args.output_root.resolve()
    args.model_cache = args.model_cache.resolve()
    if args.smoke_n is not None and args.smoke_n < 1:
        parser.error("--smoke-n must be positive")
    if args.backend == "deterministic" and args.smoke_n is None:
        parser.error("--backend deterministic requires --smoke-n")
    if args.smoke_n is not None and args.backend != "deterministic":
        parser.error(
            "--smoke-n currently requires --backend deterministic; this keeps "
            "the fast smoke test network- and GPU-independent"
        )
    if args.force and args.dry_run:
        parser.error("--force and --dry-run cannot be combined")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")

    cohort = load_yaml(COHORT)
    production = load_yaml(PRODUCTION)
    errors = validate_production_manifest(cohort, production)
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    model_sets = (
        ("primary", "alternative")
        if args.foundation_model == "both"
        else (args.foundation_model,)
    )
    try:
        jobs = build_jobs(
            cohort,
            production,
            task_names=args.task,
            modalities=args.modality,
            model_sets=model_sets,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "jobs": len(jobs),
                "tasks": len({job.task["name"] for job in jobs}),
                "model_sets": list(model_sets),
                "backend": args.backend,
                "smoke_rows": args.smoke_n,
                "dry_run": args.dry_run,
            },
            sort_keys=True,
        )
    )

    failures: list[str] = []
    for job in jobs:
        try:
            run_job(job, args)
        except Exception as exc:
            message = f"{job.label}: {exc}"
            failures.append(message)
            print(f"ERROR: {message}", file=sys.stderr)
            if not args.continue_on_error:
                break
    if failures:
        print(
            f"FAILED: {len(failures)} job(s); no failed candidate was accepted",
            file=sys.stderr,
        )
        return 1
    print(f"OK: {len(jobs)} parquet job(s) validated, reused, or produced")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
