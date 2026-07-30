"""Inspect, stage, and verify license-gated reproduction assets."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

from .common import load_yaml, repo_root, sha256


CSV_ASSET_MANIFESTS = {
    "manifests/feature_assets.csv": "feature_assets",
    "manifests/representation_assets.csv": "representation_assets",
    "manifests/saprot_structure_assets.csv": "saprot_structure_assets",
}


def _records(root: Path) -> dict[str, dict[str, Any]]:
    manifest = load_yaml(root / "manifests/assets.yaml")
    records: dict[str, dict[str, Any]] = {}
    for section in (
        "task_pool_receipts",
        "model_assets",
        "llm_pool_index_assets",
        "sgpo_assets",
        "initialization_assets",
        "external_evidence_assets",
    ):
        for record in manifest.get(section, []):
            item = dict(record)
            item["_section"] = section
            identifier = item["id"]
            if identifier in records:
                raise ValueError(f"duplicate asset ID {identifier!r}")
            records[identifier] = item
    for relative, section in CSV_ASSET_MANIFESTS.items():
        path = root / relative
        if not path.is_file():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            for record in csv.DictReader(handle):
                item = dict(record)
                item["_section"] = section
                item.setdefault("status", "hash-verified-user-generated")
                identifier = item["id"]
                if identifier in records:
                    raise ValueError(f"duplicate asset ID {identifier!r}")
                records[identifier] = item
    return records


def _asset_root(root: Path, explicit: str | None) -> Path:
    value = explicit or os.environ.get("SCIOPT_ASSET_ROOT", ".sciopt_assets")
    path = Path(value)
    return path if path.is_absolute() else root / path


def _expected_path(root: Path, asset_root: Path, record: dict[str, Any]) -> Path | None:
    if record["_section"] == "task_pool_receipts":
        checkout = root / record["processed_path"]
        if checkout.exists():
            return checkout
        return asset_root / record["processed_path"]
    if record["_section"] == "llm_pool_index_assets":
        return root / record["path"]
    path = record.get("path")
    if path:
        checkout = root / path
        if checkout.exists():
            return checkout
        return asset_root / path
    return None


def _expected_hash(record: dict[str, Any]) -> str | None:
    return record.get("processed_sha256") or record.get("sha256")


def status(root: Path, asset_root: Path) -> dict[str, Any]:
    records = _records(root)
    rows = []
    for identifier, record in sorted(records.items()):
        path = _expected_path(root, asset_root, record)
        rows.append(
            {
                "id": identifier,
                "section": record["_section"],
                "status": record.get("status")
                or record.get("review_status")
                or record.get("license_status"),
                "distribution": record.get("distribution")
                or record.get("redistribution_decision"),
                "present": bool(path and path.is_file()),
                "verifiable": bool(_expected_hash(record)),
                "path": str(path.relative_to(root))
                if path and path.is_relative_to(root)
                else (str(path) if path else None),
            }
        )
    task_rows = [row for row in rows if row["section"] == "task_pool_receipts"]
    families = {}
    for section in sorted({row["section"] for row in rows}):
        family_rows = [row for row in rows if row["section"] == section]
        families[section] = {
            "total": len(family_rows),
            "present": sum(row["present"] for row in family_rows),
            "verifiable": sum(row["verifiable"] for row in family_rows),
        }
    return {
        "asset_root": str(asset_root),
        "task_pools": {
            "total": len(task_rows),
            "verified_redistributable": sum(
                row["status"] == "verified-redistributable" for row in task_rows
            ),
            "present": sum(row["present"] for row in task_rows),
            "external_or_review_needed": sum(
                row["status"] != "verified-redistributable" for row in task_rows
            ),
        },
        "asset_families": families,
        "records": rows,
    }


def verify_record(
    root: Path, asset_root: Path, identifier: str
) -> tuple[bool, str]:
    records = _records(root)
    if identifier not in records:
        return False, f"unknown asset {identifier!r}"
    record = records[identifier]
    path = _expected_path(root, asset_root, record)
    if path is None:
        return False, f"{identifier}: no redistributable or staged path is declared"
    if not path.is_file():
        return False, f"{identifier}: missing {path}"
    expected = _expected_hash(record)
    if not expected:
        return False, f"{identifier}: present but no immutable checksum is released"
    actual = sha256(path)
    if actual != expected:
        return False, f"{identifier}: SHA-256 mismatch for {path}"
    return True, f"{identifier}: verified {path}"


def stage_record(
    root: Path,
    asset_root: Path,
    identifier: str,
    source: Path,
) -> tuple[bool, str]:
    records = _records(root)
    if identifier not in records:
        return False, f"unknown asset {identifier!r}"
    record = records[identifier]
    if not source.is_file():
        return False, f"staging source does not exist: {source}"
    expected = _expected_hash(record)
    if not expected:
        return False, (
            f"{identifier}: staging is blocked because the release has no checksum; "
            "see manifests/assets.yaml"
        )
    actual = sha256(source)
    if actual != expected:
        return False, f"{identifier}: source checksum mismatch"
    destination = _expected_path(root, asset_root, record)
    if destination is None or destination.is_relative_to(root) and destination.exists():
        # Never overwrite tracked/bundled task data through the staging command.
        destination = asset_root / (
            record.get("processed_path") or record.get("path") or identifier
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return True, (
        f"{identifier}: staged and verified at {destination}. "
        "SciOpt records file identity only; it does not record acceptance of upstream terms."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sciopt-assets")
    parser.add_argument("--repo-root")
    parser.add_argument("--asset-root")
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("status")
    show.add_argument("--json", action="store_true")
    verify = commands.add_parser("verify")
    verify.add_argument("--asset", default="all")
    stage = commands.add_parser("stage")
    stage.add_argument("--asset", required=True)
    stage.add_argument("--from", dest="source", type=Path, required=True)
    args = parser.parse_args(argv)
    root = repo_root(args.repo_root)
    asset_root = _asset_root(root, args.asset_root)

    if args.command == "status":
        report = status(root, asset_root)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            summary = report["task_pools"]
            print(
                "Task pools: "
                f"{summary['verified_redistributable']} verified-redistributable, "
                f"{summary['external_or_review_needed']} external/review-needed, "
                f"{summary['present']} present in this checkout"
            )
            for section, values in report["asset_families"].items():
                if section == "task_pool_receipts":
                    continue
                print(
                    f"{section}: {values['present']}/{values['total']} present, "
                    f"{values['verifiable']}/{values['total']} checksum-pinned"
                )
            blockers = [
                row
                for row in report["records"]
                if not row["present"] or not row["verifiable"]
            ]
            print(f"Assets with a staging or checksum blocker: {len(blockers)}")
        return 0
    if args.command == "verify":
        identifiers = sorted(_records(root)) if args.asset == "all" else [args.asset]
        failed = False
        for identifier in identifiers:
            ok, message = verify_record(root, asset_root, identifier)
            print(message, file=sys.stdout if ok else sys.stderr)
            failed |= not ok
        return int(failed)
    if args.command == "stage":
        ok, message = stage_record(root, asset_root, args.asset, args.source.resolve())
        print(message, file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
