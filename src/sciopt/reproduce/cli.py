"""Unified command line for the SciOpt reproduction artifact."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .common import repo_root
from .figures import rebuild_all
from .runner import execute_manifest, manifest_status, smoke
from .verify import verify_offline


def _print_report(report: dict) -> None:
    print(json.dumps(report, indent=2, sort_keys=True))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sciopt-reproduce")
    parser.add_argument("--repo-root")
    commands = parser.add_subparsers(dest="command", required=True)

    verify = commands.add_parser(
        "verify", help="validate the shipped artifact without network access"
    )
    verify.add_argument(
        "--offline",
        action="store_true",
        help="explicitly require the offline verification profile",
    )
    verify.add_argument(
        "--no-release-safety", action="store_true", help=argparse.SUPPRESS
    )

    figures = commands.add_parser(
        "figures", help="rebuild registered paper and rebuttal visuals"
    )
    figures.add_argument("--all", action="store_true", required=True)

    smoke_parser = commands.add_parser(
        "smoke", help="run a bounded family-specific local check"
    )
    smoke_parser.add_argument(
        "--family", choices=("fmbo", "llm", "sgpo"), required=True
    )

    run = commands.add_parser(
        "run", help="execute an exact versioned experiment manifest"
    )
    run.add_argument("--manifest", required=True)
    run.add_argument("--profile", choices=("smoke", "full"), required=True)
    run.add_argument("--backend", choices=("local", "slurm"), required=True)
    run.add_argument("--asset-root")
    run.add_argument(
        "--max-cells",
        type=int,
        help="bounded local execution for debugging an exact full profile",
    )
    run.add_argument("--cell-index", type=int, help=argparse.SUPPRESS)

    status_parser = commands.add_parser(
        "status", help="show shipped, rerun, asset, and blocker state"
    )
    status_parser.add_argument("--manifest", required=True)

    args = parser.parse_args(argv)
    root = repo_root(args.repo_root)
    try:
        if args.command == "verify":
            report = verify_offline(
                root, include_release_safety=not args.no_release_safety
            )
            _print_report(report)
            return 0 if report["status"] == "pass" else 1
        if args.command == "figures":
            os.environ.setdefault(
                "MPLCONFIGDIR", str(root / ".cache" / "matplotlib")
            )
            evidence = subprocess.run(
                [
                    sys.executable,
                    str(root / "analysis/rebuild_evidence.py"),
                ],
                cwd=root,
                env={**os.environ, "PYTHONPATH": str(root / "src")},
                check=False,
            )
            if evidence.returncode:
                raise RuntimeError(
                    f"evidence rebuild exited with status {evidence.returncode}"
                )
            report = {
                "evidence": "evidence/rebuild_receipt.json",
                "figure_receipt": rebuild_all(root),
            }
            _print_report(report)
            return 0
        if args.command == "smoke":
            _print_report(smoke(root, args.family))
            return 0
        if args.command == "run":
            report = execute_manifest(
                args.manifest,
                root=root,
                profile=args.profile,
                backend=args.backend,
                cell_index=args.cell_index,
                max_cells=args.max_cells,
                asset_root=args.asset_root,
            )
            _print_report(report)
            return 0
        if args.command == "status":
            _print_report(manifest_status(root, args.manifest))
            return 0
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
