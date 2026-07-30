#!/usr/bin/env python3
"""Rebuild exact missing-cell ledgers for incomplete published matrices."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from sciopt.reproduce.runner import expand_cells, load_experiment


ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("fmbo_batch", "fmbo_alternative_backbone")


def missing_cells(identifier: str) -> pd.DataFrame:
    manifest = load_experiment(ROOT, identifier)
    resume_key = list(manifest["output"]["resume_key"])
    expected = pd.DataFrame(expand_cells(ROOT, manifest))[resume_key]
    actual = pd.read_parquet(
        ROOT / manifest["output"]["primary_result"],
        columns=resume_key,
    ).drop_duplicates()
    merged = expected.merge(
        actual,
        on=resume_key,
        how="left",
        indicator=True,
        validate="one_to_one",
    )
    return (
        merged.loc[merged["_merge"] == "left_only", resume_key]
        .sort_values(resume_key, kind="stable")
        .reset_index(drop=True)
    )


def main() -> int:
    output = ROOT / "manifests" / "gaps"
    output.mkdir(parents=True, exist_ok=True)
    for identifier in TARGETS:
        frame = missing_cells(identifier)
        path = output / f"{identifier}_missing_cells.csv"
        frame.to_csv(path, index=False)
        print(f"{path.relative_to(ROOT)}: {len(frame)} missing cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
