"""Portable resolution for datasets and cached paper assets."""

from __future__ import annotations

import os
from pathlib import Path


ASSET_ROOT_ENV = "SCIOPT_ASSET_ROOT"


def repository_root() -> Path:
    """Return the source-checkout root when SciOpt is used from a clone."""
    return Path(__file__).resolve().parents[2]


def asset_candidates(path: str | Path) -> list[Path]:
    """Return the ordered locations SciOpt will inspect for a relative asset."""
    value = Path(path).expanduser()
    if value.is_absolute():
        return [value]

    candidates = [Path.cwd() / value]
    configured_root = os.environ.get(ASSET_ROOT_ENV)
    if configured_root:
        candidates.append(Path(configured_root).expanduser() / value)
    candidates.append(repository_root() / value)

    unique: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        normalized = candidate.resolve(strict=False)
        if normalized not in seen:
            unique.append(normalized)
            seen.add(normalized)
    return unique


def resolve_asset_path(path: str | Path) -> Path:
    """Resolve an asset without requiring callers to run from the repo root.

    Relative paths are checked against the current working directory, then
    ``SCIOPT_ASSET_ROOT`` (when set), and finally the source-checkout root.
    The environment root should contain the manifest-relative ``datasets/``
    and/or ``embeddings/`` directories.
    """
    candidates = asset_candidates(path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    checked = "\n".join(f"  - {candidate}" for candidate in candidates)
    raise FileNotFoundError(
        f"SciOpt asset {str(path)!r} was not found. Checked:\n{checked}\n"
        f"Set {ASSET_ROOT_ENV} to the root of a verified private asset tree "
        "or stage the asset with scripts/stage_paper_data.py."
    )
