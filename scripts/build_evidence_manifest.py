#!/usr/bin/env python3
"""Generate the active table provenance and hash registry."""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "evidence" / "tables"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    claims = yaml.safe_load((ROOT / "manifests/claims.yaml").read_text())
    claim_map: dict[str, list[str]] = {}
    claim_inputs: dict[str, list[str]] = {}
    for claim in claims["claims"]:
        claim_inputs[claim["id"]] = list(claim.get("primary_inputs", []))
        for value in claim.get("derived_evidence", []):
            claim_map.setdefault(value, []).append(claim["id"])
    records = []
    for path in sorted(TABLES.glob("*.csv")):
        relative = str(path.relative_to(ROOT))
        claim_ids = sorted(claim_map.get(relative, []))
        if not claim_ids:
            raise ValueError(
                f"{relative} is not mapped to a paper or submitted-response claim"
            )
        if path.name == "task_pool_metadata.csv":
            status = "rebuilt_from_bundled_pools"
            inputs = [
                "configs/paper/cohort.yaml",
                "manifests/assets.yaml",
            ]
            command = "python analysis/rebuild_evidence.py"
        elif path.name == "llm_audit.csv":
            status = "rebuilt_from_sanitized_trace_receipt"
            inputs = ["results/primary/llm_v2_trace_audit.csv"]
            command = "python analysis/rebuild_evidence.py"
        else:
            status = "rebuilt_from_shipped_primary"
            inputs = sorted(
                {
                    value
                    for claim_id in claim_ids
                    for value in claim_inputs[claim_id]
                }
            )
            command = "python analysis/rebuild_evidence.py"
        records.append(
            {
                "id": path.stem,
                "path": relative,
                "sha256": sha256(path),
                "status": status,
                "primary_inputs": inputs,
                "command": command,
                "claim_ids": claim_ids,
            }
        )
    manifest = {
        "schema_version": "1.0",
        "policy": {
            "active_table_count": len(records),
            "scope": "paper_and_submitted_response_claims_only",
            "promotion": (
                "Automated rebuilding does not promote scientific claims; "
                "human promotion remains required."
            ),
        },
        "tables": records,
    }
    output = ROOT / "manifests" / "evidence.yaml"
    output.write_text(
        yaml.safe_dump(manifest, sort_keys=False, width=100),
        encoding="utf-8",
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
