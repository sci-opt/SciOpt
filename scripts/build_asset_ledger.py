#!/usr/bin/env python3
"""Generate task-level rights and asset receipts from audited sources."""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml


SOURCE_MANIFEST = Path("manifests/dataset_sources.yaml")
REVIEW_STATUSES = {
    "verified-redistributable",
    "review-needed-external",
}
STANDARD_LICENSE_URLS = {
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC-BY-SA-3.0": "https://creativecommons.org/licenses/by-sa/3.0/",
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "MIT": "https://opensource.org/license/mit",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_source_manifest(root: Path, cohort: dict) -> dict:
    """Load and lint the human-reviewed paper/source mapping."""
    source_path = root / SOURCE_MANIFEST
    source_manifest = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    papers = source_manifest.get("papers", {})
    distributions = source_manifest.get("distributions", {})
    task_sources = source_manifest.get("tasks", {})
    cohort_names = [task["name"] for task in cohort["tasks"]]

    errors: list[str] = []
    if len(cohort_names) != len(set(cohort_names)):
        errors.append("cohort task names are not unique")
    if set(task_sources) != set(cohort_names):
        missing = sorted(set(cohort_names).difference(task_sources))
        extra = sorted(set(task_sources).difference(cohort_names))
        errors.append(
            f"source manifest does not exactly cover cohort: "
            f"missing={missing}, extra={extra}"
        )

    used_distributions: set[str] = set()
    used_papers: set[str] = set()
    for task_name, mapping in task_sources.items():
        distribution_id = mapping.get("distribution")
        paper_id = mapping.get("primary_paper")
        if distribution_id not in distributions:
            errors.append(
                f"{task_name}: unknown distribution {distribution_id!r}"
            )
        else:
            used_distributions.add(distribution_id)
            task_terms = distributions[distribution_id].get("task_terms", {})
            if task_terms and task_name not in task_terms:
                errors.append(
                    f"{task_name}: missing task-specific terms for "
                    f"{distribution_id}"
                )
        if paper_id not in papers:
            errors.append(f"{task_name}: unknown paper {paper_id!r}")
        else:
            used_papers.add(paper_id)

    unused_distributions = sorted(set(distributions).difference(used_distributions))
    unused_papers = sorted(set(papers).difference(used_papers))
    if unused_distributions:
        errors.append(f"unused distributions: {unused_distributions}")
    if unused_papers:
        errors.append(f"unused primary papers: {unused_papers}")

    required_distribution_fields = {
        "title",
        "source_url",
        "source_revision",
        "software_license",
        "raw_data_license",
        "processed_data_license",
        "license_url",
        "status",
        "attribution",
        "reason",
    }
    for distribution_id, distribution in distributions.items():
        missing = required_distribution_fields.difference(distribution)
        if missing:
            errors.append(
                f"{distribution_id}: missing fields {sorted(missing)}"
            )
        status = distribution.get("status")
        if status not in REVIEW_STATUSES:
            errors.append(
                f"{distribution_id}: invalid review status {status!r}"
            )
        for field in (
            "software_license",
            "raw_data_license",
            "processed_data_license",
        ):
            expression = str(distribution.get(field, ""))
            if " OR " in expression:
                errors.append(
                    f"{distribution_id}: composite license expression in {field}"
                )
        if status == "verified-redistributable":
            if distribution.get("raw_data_license") == "NOASSERTION":
                errors.append(
                    f"{distribution_id}: verified raw data has no license"
                )
            if distribution.get("processed_data_license") == "NOASSERTION":
                errors.append(
                    f"{distribution_id}: verified processed data has no license"
                )

    required_paper_fields = {"title", "year", "doi", "url"}
    for paper_id, paper in papers.items():
        missing = required_paper_fields.difference(paper)
        if missing:
            errors.append(f"{paper_id}: missing fields {sorted(missing)}")
        doi = str(paper.get("doi", ""))
        if doi and paper.get("url") != f"https://doi.org/{doi}":
            errors.append(f"{paper_id}: DOI URL does not match DOI")

    if errors:
        raise ValueError(
            f"{SOURCE_MANIFEST} failed validation:\n- " + "\n- ".join(errors)
        )
    return source_manifest


def task_groups(source_manifest: dict) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Return deterministic distribution and primary-paper task groupings."""
    by_distribution: dict[str, list[str]] = {}
    by_paper: dict[str, list[str]] = {}
    for task_name, mapping in source_manifest["tasks"].items():
        by_distribution.setdefault(mapping["distribution"], []).append(task_name)
        by_paper.setdefault(mapping["primary_paper"], []).append(task_name)
    for grouping in (by_distribution, by_paper):
        for values in grouping.values():
            values.sort()
    return by_distribution, by_paper


def build_task_receipts(
    root: Path, cohort: dict, source_manifest: dict
) -> list[dict]:
    receipts = []
    distributions = source_manifest["distributions"]
    papers = source_manifest["papers"]
    for task in cohort["tasks"]:
        task_name = task["name"]
        mapping = source_manifest["tasks"][task_name]
        distribution_id = mapping["distribution"]
        distribution = distributions[distribution_id]
        paper_id = mapping["primary_paper"]
        paper = papers[paper_id]
        task_terms = distribution.get("task_terms", {}).get(task_name, {})
        raw_license = task_terms.get(
            "raw_data_license",
            task_terms.get("license", distribution["raw_data_license"]),
        )
        processed_license = task_terms.get(
            "processed_data_license",
            task_terms.get("license", distribution["processed_data_license"]),
        )
        license_url = task_terms.get(
            "license_url",
            STANDARD_LICENSE_URLS.get(raw_license, distribution["license_url"]),
        )
        status = distribution["status"]
        path = root / task["data_path"]
        receipt = {
            "id": f"task-pool:{task_name}",
            "task": task_name,
            "modality": task["modality"],
            "benchmark_import_family": task["source"],
            "source_id": distribution_id,
            "source_url": distribution["source_url"],
            "source_revision_or_doi": distribution["source_revision"],
            "retrieved": source_manifest["reviewed"],
            "primary_paper": {
                "id": paper_id,
                "title": paper["title"],
                "year": paper["year"],
                "doi": paper["doi"],
                "url": paper["url"],
            },
            "processed_path": task["data_path"],
            "processed_sha256": task["sha256"],
            "processed_rows": task["rows"],
            "present_in_source_checkout": path.is_file(),
            "rights": {
                "software": {
                    "license": distribution["software_license"],
                    "status": "separate-from-data",
                },
                "raw_data": {
                    "license": raw_license,
                    "license_url": license_url,
                    "status": status,
                },
                "processed_data": {
                    "license": processed_license,
                    "status": status,
                },
                "model_weights": {
                    "license": "not-applicable",
                    "status": "external",
                },
                "derived_results": {
                    "license": "MIT",
                    "status": "verified-redistributable",
                },
            },
            "attribution": distribution["attribution"],
            "redistribution_decision": (
                "include-in-release-archive"
                if status == "verified-redistributable"
                else "exclude-from-release-archive"
            ),
            "review_status": status,
            "review_reason": distribution["reason"],
        }
        if task_terms.get("receipt"):
            receipt["task_source_receipt"] = task_terms["receipt"]
        if distribution.get("caveat"):
            receipt["review_caveat"] = distribution["caveat"]
        if distribution.get("unblocker"):
            receipt["unblocker"] = distribution["unblocker"]
        receipts.append(receipt)
    return receipts


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    cohort = yaml.safe_load(
        (root / "configs/paper/cohort.yaml").read_text(encoding="utf-8")
    )
    source_manifest = load_source_manifest(root, cohort)
    by_distribution, by_paper = task_groups(source_manifest)
    task_receipts = build_task_receipts(root, cohort, source_manifest)

    source_reviews = []
    for distribution_id, distribution in source_manifest[
        "distributions"
    ].items():
        source_reviews.append(
            {
                "id": distribution_id,
                **distribution,
                "tasks": by_distribution[distribution_id],
                "task_count": len(by_distribution[distribution_id]),
            }
        )
    paper_reviews = []
    for paper_id, paper in source_manifest["papers"].items():
        paper_reviews.append(
            {
                "id": paper_id,
                **paper,
                "tasks": by_paper[paper_id],
                "task_count": len(by_paper[paper_id]),
            }
        )

    model_assets = []
    for track, modalities in cohort["foundation_models"].items():
        for modality, model in modalities.items():
            model_assets.append(
                {
                    "id": f"foundation-model:{model['key']}",
                    "kind": "model-weights",
                    "track": track,
                    "modality": modality,
                    "model_id": model["model_id"],
                    "revision": model["revision"],
                    "distribution": "external-download",
                    "status": "user-staged-license-gated",
                }
            )
    model_assets.append(
        {
            "id": "foundation-model:qwen36-35b-a3b-fp8",
            "kind": "model-weights",
            "model_id": "Qwen/Qwen3.6-35B-A3B-FP8",
            "revision": "95a723d08a9490559dae23d0cff1d9466213d989",
            "distribution": "external-download",
            "status": "user-staged-license-gated",
        }
    )
    model_assets.append(
        {
            "id": "foundation-model:t5-base",
            "kind": "model-weights",
            "use": "representation-control",
            "model_id": "t5-base",
            "revision": "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1",
            "distribution": "external-download",
            "status": "user-staged-license-gated",
        }
    )

    llm_pool_indices = []
    for config_path in sorted(
        (root / "configs/experiments/llm_v2/tasks").glob("*/*.yaml")
    ):
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        relative = config["data"]["init_args"].get("subsample_path")
        if not relative:
            continue
        path = root / relative
        llm_pool_indices.append(
            {
                "id": f"llm-pool-index:{config_path.stem}",
                "kind": "pool-index",
                "task": config_path.stem,
                "path": relative,
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
                "distribution": "bundled",
                "status": "verified-redistributable",
                "content_boundary": "Integer row indices only; no sequences or labels.",
            }
        )

    sgpo_manifest = yaml.safe_load(
        (root / "artifacts/sgpo_comparison/manifest.json").read_text(
            encoding="utf-8"
        )
    )
    sgpo_assets = []
    for asset in sgpo_manifest["artifacts"]:
        kind = asset.get(
            "kind",
            (
                "model-checkpoint"
                if asset["path"].startswith("checkpoints/")
                else "derived-embedding"
            ),
        )
        if asset["distribution"] == "bundled":
            license_status = asset["license_status"]
            staging = "bundled"
        elif kind == "derived-embedding":
            license_status = "hash-verified-user-generated"
            staging = "user-supplied-or-regenerated"
        else:
            license_status = "review-needed"
            staging = "user-supplied"
        record = {
            **asset,
            "kind": kind,
            "license_status": license_status,
            "staging": staging,
        }
        if kind == "measured-pool":
            distribution = source_manifest["distributions"][asset["source_id"]]
            task_terms = distribution.get("task_terms", {}).get(
                asset["source_task"], {}
            )
            raw_license = task_terms.get(
                "raw_data_license",
                task_terms.get("license", distribution["raw_data_license"]),
            )
            processed_license = task_terms.get(
                "processed_data_license",
                task_terms.get(
                    "license", distribution["processed_data_license"]
                ),
            )
            record.update(
                {
                    "source_url": distribution["source_url"],
                    "source_revision_or_doi": distribution["source_revision"],
                    "retrieved": source_manifest["reviewed"],
                    "raw_data_license": raw_license,
                    "processed_data_license": processed_license,
                    "license_url": task_terms.get(
                        "license_url",
                        STANDARD_LICENSE_URLS.get(
                            raw_license, distribution["license_url"]
                        ),
                    ),
                    "attribution": distribution["attribution"],
                    "review_reason": distribution["reason"],
                }
            )
        sgpo_assets.append(record)

    initialization_assets = []
    seen_subsamples = set()
    for config_path in sorted(
        (root / "configs/experiments/llm_v2/tasks").glob("*/*.yaml")
    ):
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        data = config["data"]["init_args"]
        logical_path = data.get("subsample_path")
        if not logical_path or logical_path in seen_subsamples:
            continue
        seen_subsamples.add(logical_path)
        path = root / logical_path
        initialization_assets.append(
            {
                "id": f"llm-subsample:{path.stem}",
                "kind": "candidate-index-initialization",
                "path": logical_path,
                "sha256": sha256(path),
                "size": path.stat().st_size,
                "distribution": "bundled",
                "status": "verified-redistributable",
                "content_policy": "Indices only; no sequences or labels.",
            }
        )

    verified_tasks = [
        receipt["task"]
        for receipt in task_receipts
        if receipt["review_status"] == "verified-redistributable"
    ]
    external_tasks = [
        receipt["task"]
        for receipt in task_receipts
        if receipt["review_status"] != "verified-redistributable"
    ]
    external_sources = sorted(
        {
            receipt["source_id"]
            for receipt in task_receipts
            if receipt["review_status"] != "verified-redistributable"
        }
    )
    ledger = {
        "schema_version": "3.0",
        "generated_from": str(SOURCE_MANIFEST),
        "policy": {
            "archive_rule": "Only raw/processed assets marked verified-redistributable may enter a release archive.",
            "acceptance_rule": "Staging verifies identity; it never records acceptance of upstream terms.",
            "legal_notice": "This ledger records artifact review, not legal advice.",
            "rights_separation": source_manifest["policy"]["separation"],
        },
        "task_summary": {
            "total": len(task_receipts),
            "verified_redistributable": len(verified_tasks),
            "review_needed_external": len(external_tasks),
            "external_source_groups": len(external_sources),
            "external_sources": external_sources,
            "external_tasks": external_tasks,
        },
        "source_reviews": source_reviews,
        "paper_reviews": paper_reviews,
        "task_pool_receipts": task_receipts,
        "model_assets": model_assets,
        "llm_pool_index_assets": llm_pool_indices,
        "sgpo_assets": sgpo_assets,
        "initialization_assets": initialization_assets,
        "external_evidence_assets": [],
    }
    output = root / "manifests/assets.yaml"
    output.write_text(
        yaml.safe_dump(ledger, sort_keys=False, width=100),
        encoding="utf-8",
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
