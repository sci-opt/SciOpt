#!/usr/bin/env python3
"""Download immutable model snapshots needed by exact reproduction runs."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download
import yaml


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "paper" / "cohort.yaml"
PRODUCTION = ROOT / "configs" / "paper" / "parquet_production.yaml"
ASSETS = ROOT / "manifests" / "assets.yaml"
ADDITIONAL_MODELS = {
    "qwen": "foundation-model:qwen36-35b-a3b-fp8",
    "t5": "foundation-model:t5-base",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=ROOT / "model_cache",
        help="Local model cache (ignored by git)",
    )
    parser.add_argument(
        "--modality",
        choices=("protein", "chemistry", "rna", "dna"),
        action="append",
        help="Download selected modalities; omit to download all four modalities",
    )
    parser.add_argument(
        "--set",
        dest="model_set",
        choices=("primary", "alternative", "all"),
        default="primary",
        help="Download the primary set, alternative set, or all eight models",
    )
    parser.add_argument(
        "--additional-model",
        choices=("qwen", "t5", "all"),
        action="append",
        default=[],
        help="Also download the clean LLM-v2 model, T5 control, or both",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print pinned downloads without fetching"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Verify that pinned snapshots are already in the cache",
    )
    args = parser.parse_args()
    if args.dry_run and args.offline:
        parser.error("--dry-run and --offline cannot be combined")

    with MANIFEST.open(encoding="utf-8") as handle:
        model_sets = yaml.safe_load(handle)["foundation_models"]
    with PRODUCTION.open(encoding="utf-8") as handle:
        production_models = yaml.safe_load(handle)["models"]
    with ASSETS.open(encoding="utf-8") as handle:
        asset_models = {
            record["id"]: record
            for record in yaml.safe_load(handle)["model_assets"]
        }
    selected_sets = (
        tuple(model_sets) if args.model_set == "all" else (args.model_set,)
    )
    selected_modalities = args.modality or ("protein", "chemistry", "rna", "dna")
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    for model_set in selected_sets:
        for modality in selected_modalities:
            model = model_sets[model_set][modality]
            print(
                f"{model_set}/{modality}: {model['model_id']} "
                f"(revision={model['revision']}, dim={model['embedding_dim']})"
            )
            if args.dry_run:
                pass
            else:
                snapshot_download(
                    repo_id=model["model_id"],
                    revision=model["revision"],
                    cache_dir=args.cache_dir,
                    local_files_only=args.offline,
                )
            runtime = production_models[model["key"]]
            if "remote_code_model_id" in runtime:
                print(
                    f"  custom code: {runtime['remote_code_model_id']} "
                    f"(revision={runtime['remote_code_revision']})"
                )
                if not args.dry_run:
                    snapshot_download(
                        repo_id=runtime["remote_code_model_id"],
                        revision=runtime["remote_code_revision"],
                        cache_dir=args.cache_dir,
                        local_files_only=args.offline,
                    )
    additional = set(args.additional_model)
    if "all" in additional:
        additional = set(ADDITIONAL_MODELS)
    for name in sorted(additional):
        model = asset_models[ADDITIONAL_MODELS[name]]
        print(
            f"additional/{name}: {model['model_id']} "
            f"(revision={model['revision']})"
        )
        if not args.dry_run:
            snapshot_download(
                repo_id=model["model_id"],
                revision=model["revision"],
                cache_dir=args.cache_dir,
                local_files_only=args.offline,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
