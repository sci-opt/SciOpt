#!/usr/bin/env python3
"""Inventory or stage exact paper datasets from a user-authorized asset tree.

The public release never downloads restricted data or accepts license terms on
the user's behalf.  A source tree must use the repository-relative paths in
``configs/paper/cohort.yaml``.  Every source file is checked against the
manifest before it is copied, hard-linked, or symlinked into a destination.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
from typing import Iterable

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "paper" / "cohort.yaml"
DATA_LICENSES = ROOT / "DATA_LICENSES.yaml"


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_index(data_licenses: dict) -> dict[str, tuple[str, dict]]:
    if "task_pool_receipts" in data_licenses:
        result = {}
        for receipt in data_licenses["task_pool_receipts"]:
            task_name = receipt["task"]
            if task_name in result:
                raise ValueError(f"{task_name}: duplicate data-license source")
            verified = (
                receipt.get("review_status") == "verified-redistributable"
            )
            result[task_name] = (
                receipt["source_id"],
                {
                    "release_status": (
                        "bundled" if verified else "external-or-review-needed"
                    )
                },
            )
        return result
    result: dict[str, tuple[str, dict]] = {}
    for source_id, source in data_licenses["sources"].items():
        for task_name in source["tasks"]:
            if task_name in result:
                raise ValueError(f"{task_name}: duplicate data-license source")
            result[task_name] = (source_id, source)
    return result


def bundled_tasks(data_licenses: dict) -> set[str]:
    if "task_pool_receipts" in data_licenses:
        return {
            receipt["task"]
            for receipt in data_licenses["task_pool_receipts"]
            if receipt.get("review_status") == "verified-redistributable"
            and receipt.get("redistribution_decision")
            == "include-in-release-archive"
        }
    sources = data_licenses["sources"]
    return {
        task
        for source_id in data_licenses["bundled"]["source_ids"]
        for task in sources[source_id]["tasks"]
    }


def validate_dataset(task: dict, path: Path) -> list[str]:
    """Validate one processed pool against its frozen manifest receipt."""
    errors: list[str] = []
    if not path.is_file():
        return ["missing"]
    if sha256(path) != task["sha256"]:
        errors.append("SHA-256 mismatch")
        return errors
    try:
        frame = pd.read_csv(path, low_memory=False)
    except Exception as exc:
        return [f"unreadable CSV: {exc}"]
    if len(frame) != task["rows"]:
        errors.append(f"{len(frame)} rows (expected {task['rows']})")
    required = {task["input_column"], task["target_column"]}
    missing = required.difference(frame.columns)
    if missing:
        errors.append(f"missing columns {sorted(missing)}")
    return errors


def select_tasks(
    manifest: dict,
    data_licenses: dict,
    *,
    task_names: Iterable[str] = (),
    source_ids: Iterable[str] = (),
    include_bundled: bool = False,
) -> list[dict]:
    tasks = manifest["tasks"]
    known_names = {task["name"] for task in tasks}
    requested_names = set(task_names)
    unknown_names = requested_names.difference(known_names)
    if unknown_names:
        raise ValueError(f"unknown tasks: {sorted(unknown_names)}")

    sources = source_index(data_licenses)
    requested_sources = set(source_ids)
    known_sources = {
        source_id for source_id, _ in sources.values()
    }
    unknown_sources = requested_sources.difference(known_sources)
    if unknown_sources:
        raise ValueError(f"unknown source IDs: {sorted(unknown_sources)}")

    bundled = bundled_tasks(data_licenses)
    selected = []
    for task in tasks:
        name = task["name"]
        source_id, _ = sources[name]
        explicitly_selected = (
            not requested_names and not requested_sources
        ) or name in requested_names or source_id in requested_sources
        if not explicitly_selected:
            continue
        if include_bundled or name not in bundled:
            selected.append(task)
    return selected


def inventory(
    root: Path, manifest: dict, data_licenses: dict
) -> tuple[dict[str, str], int]:
    sources = source_index(data_licenses)
    bundled = bundled_tasks(data_licenses)
    states: dict[str, str] = {}
    invalid = 0
    print("state    release          source                 task")
    for task in manifest["tasks"]:
        name = task["name"]
        source_id, source = sources[name]
        path = root / task["data_path"]
        errors = validate_dataset(task, path)
        state = "ready" if not errors else ("missing" if errors == ["missing"] else "invalid")
        states[name] = state
        if state == "invalid":
            invalid += 1
        release = "bundled" if name in bundled else source["release_status"]
        print(f"{state:<8} {release:<16} {source_id:<22} {name}")
        if state == "invalid":
            print(f"         {'; '.join(errors)}")
    ready = sum(state == "ready" for state in states.values())
    print(
        f"SUMMARY ready={ready} missing={len(manifest['tasks']) - ready - invalid} "
        f"invalid={invalid} total={len(manifest['tasks'])}"
    )
    return states, invalid


def _temporary_destination(destination: Path) -> Path:
    return destination.with_name(
        f".{destination.name}.sciopt-stage-{os.getpid()}"
    )


def stage_one(
    task: dict,
    source_root: Path,
    destination_root: Path,
    *,
    mode: str,
    dry_run: bool,
) -> str:
    relative = Path(task["data_path"])
    source = source_root / relative
    destination = destination_root / relative

    source_errors = validate_dataset(task, source)
    if source_errors:
        raise ValueError(
            f"{task['name']}: source {source} failed validation: "
            f"{'; '.join(source_errors)}"
        )

    destination_errors = validate_dataset(task, destination)
    if not destination_errors:
        return "already-ready"
    if destination.exists() or destination.is_symlink():
        raise ValueError(
            f"{task['name']}: refusing to replace invalid destination "
            f"{destination}: {'; '.join(destination_errors)}"
        )
    if dry_run:
        return f"would-{mode}"

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_destination(destination)
    if temporary.exists() or temporary.is_symlink():
        temporary.unlink()
    try:
        if mode == "copy":
            shutil.copyfile(source, temporary)
        elif mode == "hardlink":
            os.link(source, temporary)
        elif mode == "symlink":
            temporary.symlink_to(source.resolve())
        else:  # pragma: no cover - argparse constrains this
            raise ValueError(f"unsupported staging mode {mode!r}")
        if validate_dataset(task, temporary):
            raise RuntimeError(f"{task['name']}: staged temporary file did not validate")
        os.replace(temporary, destination)
    finally:
        if temporary.exists() or temporary.is_symlink():
            temporary.unlink()
    return mode


def status_command(args: argparse.Namespace) -> int:
    manifest = load_yaml(MANIFEST)
    data_licenses = load_yaml(DATA_LICENSES)
    if data_licenses.get("authoritative_manifest"):
        data_licenses = load_yaml(
            ROOT / data_licenses["authoritative_manifest"]
        )
    states, invalid = inventory(args.root.resolve(), manifest, data_licenses)
    bundled = bundled_tasks(data_licenses)
    if args.require == "all":
        required_ready = all(state == "ready" for state in states.values())
    elif args.require == "bundled":
        required_ready = all(states.get(task) == "ready" for task in bundled)
    else:
        required_ready = True
    return 0 if invalid == 0 and required_ready else 1


def stage_command(args: argparse.Namespace) -> int:
    manifest = load_yaml(MANIFEST)
    data_licenses = load_yaml(DATA_LICENSES)
    if data_licenses.get("authoritative_manifest"):
        data_licenses = load_yaml(
            ROOT / data_licenses["authoritative_manifest"]
        )
    tasks = select_tasks(
        manifest,
        data_licenses,
        task_names=args.task,
        source_ids=args.source_id,
        include_bundled=args.include_bundled,
    )
    if not tasks:
        print("No datasets selected.", file=sys.stderr)
        return 1

    source_root = args.source_root.resolve()
    destination_root = args.destination_root.resolve()
    failures = []
    for task in tasks:
        try:
            action = stage_one(
                task,
                source_root,
                destination_root,
                mode=args.mode,
                dry_run=args.dry_run,
            )
            print(f"{action:<14} {task['name']}: {task['data_path']}")
        except ValueError as exc:
            failures.append(str(exc))
            print(f"ERROR: {exc}", file=sys.stderr)
    if failures:
        print(f"FAILED: {len(failures)} of {len(tasks)} selected datasets", file=sys.stderr)
        return 1
    print(f"OK: {len(tasks)} selected datasets are ready or validated for staging")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    status = subparsers.add_parser("status", help="Inventory the 61 manifest paths")
    status.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="Asset tree root containing datasets/ (default: repository root)",
    )
    status.add_argument(
        "--require",
        choices=("none", "bundled", "all"),
        default="bundled",
        help="Exit nonzero unless this availability level is met",
    )
    status.set_defaults(func=status_command)

    stage = subparsers.add_parser(
        "stage", help="Stage verified files from a user-authorized source tree"
    )
    stage.add_argument("--source-root", type=Path, required=True)
    stage.add_argument("--destination-root", type=Path, default=ROOT)
    stage.add_argument(
        "--mode",
        choices=("copy", "hardlink", "symlink"),
        default="copy",
    )
    stage.add_argument("--task", action="append", default=[])
    stage.add_argument("--source-id", action="append", default=[])
    stage.add_argument(
        "--include-bundled",
        action="store_true",
        help="Also stage selected redistributable datasets (external-only by default)",
    )
    stage.add_argument("--dry-run", action="store_true")
    stage.set_defaults(func=stage_command)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return args.func(args)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
