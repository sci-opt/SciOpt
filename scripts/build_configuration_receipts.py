#!/usr/bin/env python3
"""Freeze deterministic hashes for every experiment configuration surface."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree_receipt(root: Path, patterns: list[str]) -> dict:
    paths = sorted(
        {
            path
            for pattern in patterns
            for path in root.glob(pattern)
            if path.is_file() and "__pycache__" not in path.parts
        }
    )
    files = [
        {"path": str(path.relative_to(root)), "sha256": file_hash(path)}
        for path in paths
    ]
    digest = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {"sha256": digest, "file_count": len(files), "files": files}


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    common_fmbo = [
        "configs/paper/cohort.yaml",
        "configs/paper/method_contract.yaml",
        "configs/paper/parquet_production.yaml",
        "configs/paper/tasks/**/*.yaml",
        "configs/paper/methods/*.yaml",
        "configs/production/saprot_structures.yaml",
        "manifests/feature_assets.csv",
        "manifests/saprot_structure_assets.csv",
        "scripts/prefetch_paper_models.py",
        "scripts/produce_paper_parquets.py",
        "src/sciopt/parquet_backends.py",
        "src/sciopt/parquet_production.py",
    ]
    receipts = {
        "schema_version": "1.0",
        "hash_algorithm": "SHA-256 over sorted path/hash JSON",
        "experiments": {
            "fmbo_sequential": tree_receipt(root, common_fmbo),
            "fmbo_batch": tree_receipt(root, common_fmbo),
            "fmbo_alternative_backbone": tree_receipt(root, common_fmbo),
            "llm_v2": tree_receipt(
                root,
                [
                    "configs/experiments/llm_v2/tasks/**/*.yaml",
                    "datasets/subsamples/*.npy",
                    "src/sciopt/bo/llm_optimizer.py",
                    "src/sciopt/bo/prompt_audit.py",
                    "src/sciopt/bo/label_oracle.py",
                    "configs/production/qwen_vllm.yaml",
                    "scripts/build_qwen_vllm_env.sh",
                    "scripts/run_llm_multi_seed.py",
                    "scripts/prefetch_paper_models.py",
                ],
            ),
            "llm_v2_matched_fmbo": tree_receipt(
                root,
                common_fmbo
                + [
                    "configs/experiments/llm_v2/tasks/**/*.yaml",
                    "datasets/subsamples/*.npy",
                ],
            ),
            "sgpo_comparison": tree_receipt(
                root,
                [
                    "configs/paper/sgpo_comparison/**/*",
                    "src/sciopt/_vendor/sgpo/**/*.py",
                    "src/sciopt/_vendor/sgpo/**/*.yaml",
                    "src/sciopt/_vendor/sgpo/LICENSE",
                    "src/sciopt/_vendor/sgpo/UPSTREAM_COMMIT",
                    "src/sciopt/_vendor/sgpo/NOTICE.md",
                    "src/sciopt/reproduce/sgpo_*.py",
                    "artifacts/sgpo_comparison/*.json",
                    "manifests/assets.yaml",
                ],
            ),
            "rebuttal_representation_bo": tree_receipt(
                root,
                [
                    "configs/production/representation_controls.yaml",
                    "configs/experiments/representation_bo/ae_pool/*__vbll.yaml",
                    "configs/experiments/representation_bo/dae_pool/*__vbll.yaml",
                    "configs/experiments/representation_bo/llm_t5base/*__vbll.yaml",
                    "manifests/representation_assets.csv",
                    "scripts/prefetch_paper_models.py",
                    "scripts/produce_representation_controls.py",
                ],
            ),
            "rebuttal_analyses": tree_receipt(
                root,
                [
                    "analysis/*.py",
                    "src/sciopt/reproduce/figures.py",
                    "src/sciopt/reproduce/verify.py",
                    "manifests/claims.yaml",
                    "manifests/figures.yaml",
                ],
            ),
        },
    }
    path = root / "manifests/configuration_hashes.yaml"
    path.write_text(yaml.safe_dump(receipts, sort_keys=False, width=100))
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
