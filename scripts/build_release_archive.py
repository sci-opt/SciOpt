#!/usr/bin/env python3
"""Build a deterministic, rights-filtered release archive."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

import yaml

from sciopt.reproduce.release_safety import scan_release_safety


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def allowed_task_assets(root: Path) -> set[Path]:
    assets = yaml.safe_load((root / "manifests/assets.yaml").read_text())
    return {
        root / receipt["processed_path"]
        for receipt in assets["task_pool_receipts"]
        if receipt.get("review_status") == "verified-redistributable"
        and receipt.get("redistribution_decision")
        == "include-in-release-archive"
    }


def allowed_sgpo_pools(root: Path) -> set[Path]:
    assets = yaml.safe_load((root / "manifests/assets.yaml").read_text())
    return {
        root / receipt["path"]
        for receipt in assets.get("sgpo_assets", [])
        if receipt.get("kind") == "measured-pool"
        and receipt.get("distribution") == "bundled"
        and receipt.get("license_status") == "verified-redistributable"
        and receipt.get("redistribution_decision")
        == "include-in-release-archive"
    }


def collect_files(root: Path, manifest: dict) -> list[Path]:
    files: set[Path] = set()
    for pattern in manifest["include_globs"]:
        files.update(path for path in root.glob(pattern) if path.is_file())
    for value in manifest["required"]:
        path = root / value
        if not path.is_file():
            raise FileNotFoundError(f"required release file is missing: {value}")
        files.add(path)
    allowed_data = allowed_task_assets(root) | allowed_sgpo_pools(root)
    for path in allowed_data:
        if not path.is_file():
            raise FileNotFoundError(
                f"verified-redistributable task asset is missing: "
                f"{path.relative_to(root)}"
            )
        files.add(path)
    rejected_parts = {
        ".git",
        ".venv",
        ".cache",
        ".uv-cache",
        ".sciopt_assets",
        ".sciopt_artifacts",
        "runs",
        "logs",
        "excluded",
        "dist",
        "__pycache__",
    }
    filtered = []
    for path in files:
        relative = path.relative_to(root)
        if rejected_parts.intersection(relative.parts):
            continue
        if relative.parts[:3] == (
            "configs",
            "experiments",
            "representation_bo",
        ):
            representation = relative.parts[3] if len(relative.parts) > 3 else ""
            if (
                representation not in {"ae_pool", "dae_pool", "llm_t5base"}
                or not relative.name.endswith("__vbll.yaml")
            ):
                continue
        if relative.parts[:1] == ("datasets",):
            if relative.parts[:2] == ("datasets", "subsamples"):
                filtered.append(path)
            elif path in allowed_data:
                filtered.append(path)
            continue
        filtered.append(path)
    return sorted(set(filtered), key=lambda path: str(path.relative_to(root)))


def _tar_info(path: Path, arcname: str) -> tarfile.TarInfo:
    info = tarfile.TarInfo(arcname)
    info.size = path.stat().st_size
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = "sciopt"
    info.gname = "sciopt"
    info.mode = 0o755 if path.suffix in {".sh"} else 0o644
    return info


def build(root: Path, output: Path) -> dict:
    manifest = yaml.safe_load((root / "manifests/release.yaml").read_text())
    files = collect_files(root, manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    root_name = manifest["archive"]["root_name"]
    with temporary.open("wb") as raw:
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=0
        ) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for path in files:
                    relative = path.relative_to(root)
                    info = _tar_info(path, f"{root_name}/{relative}")
                    with path.open("rb") as handle:
                        archive.addfile(info, handle)
    temporary.replace(output)
    receipt = {
        "schema_version": "1.0",
        "archive": str(output.relative_to(root)),
        "archive_sha256": sha256(output),
        "file_count": len(files),
        "files": [
            {
                "path": str(path.relative_to(root)),
                "sha256": sha256(path),
            }
            for path in files
        ],
        "rights_filter": {
            "included_task_assets": len(allowed_task_assets(root)),
            "included_sgpo_pools": len(allowed_sgpo_pools(root)),
            "unresolved_task_assets_included": 0,
        },
    }
    receipt_path = output.with_suffix(output.suffix + ".receipt.json")
    receipt_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    safety_errors = scan_release_safety(root)
    if safety_errors:
        output.unlink(missing_ok=True)
        receipt_path.unlink(missing_ok=True)
        raise RuntimeError(
            "release safety check failed:\n" + "\n".join(safety_errors[:20])
        )
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "dist/sciopt-reproduction.tar.gz",
    )
    args = parser.parse_args()
    output = args.output
    if not output.is_absolute():
        output = ROOT / output
    receipt = build(ROOT, output.resolve())
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
