"""Machine-check the complete reproduction contract."""

from pathlib import Path

import pandas as pd
import yaml

from sciopt.reproduce.verify import (
    lint_experiment_manifests,
    verify_evidence_manifest,
    verify_method_contract,
    verify_registry,
    verify_results,
)


ROOT = Path(__file__).resolve().parents[1]


def load(relative: str) -> dict:
    return yaml.safe_load((ROOT / relative).read_text(encoding="utf-8"))


def test_compatibility_manifest_exposes_all_five_roles():
    pointer = load("ARTIFACT_MANIFEST.yaml")
    assert pointer["version"] == 2
    assert pointer["authoritative_manifest"] == "manifests/release.yaml"
    release = load(pointer["authoritative_manifest"])
    assert set(release["manifest_roles"]) == {
        "release",
        "assets_and_licenses",
        "experiments",
        "results",
        "figures_claims_and_evidence",
    }
    assert all((ROOT / path).is_file() for path in release["required"])


def test_experiment_result_evidence_and_claim_registries_have_no_orphans():
    errors, _ = lint_experiment_manifests(ROOT)
    assert errors == []
    errors, _ = verify_method_contract(ROOT)
    assert errors == []
    errors, _ = verify_results(ROOT)
    assert errors == []
    errors, _ = verify_evidence_manifest(ROOT)
    assert errors == []
    errors, _ = verify_registry(ROOT)
    assert errors == []


def test_task_rights_ledger_covers_exactly_the_61_task_cohort():
    cohort = load("configs/paper/cohort.yaml")
    assets = load("manifests/assets.yaml")
    tasks = [receipt["task"] for receipt in assets["task_pool_receipts"]]
    assert len(cohort["tasks"]) == 61
    assert len(tasks) == len(set(tasks)) == 61
    assert set(tasks) == {task["name"] for task in cohort["tasks"]}
    required = {
        "software",
        "raw_data",
        "processed_data",
        "model_weights",
        "derived_results",
    }
    assert all(
        set(receipt["rights"]) == required
        for receipt in assets["task_pool_receipts"]
    )


def test_active_evidence_is_24_claim_scoped_registered_tables():
    evidence = load("manifests/evidence.yaml")
    paths = [record["path"] for record in evidence["tables"]]
    actual = {
        str(path.relative_to(ROOT))
        for path in (ROOT / "evidence/tables").glob("*.csv")
    }
    assert len(paths) == len(set(paths)) == 24
    assert set(paths) == actual
    assert all(record["claim_ids"] for record in evidence["tables"])


def test_alternative_fm_shard_uses_the_reported_nine_method_roster():
    cohort = load("configs/paper/cohort.yaml")
    frame = pd.read_parquet(
        ROOT / "results/primary/fmbo_alternative_backbone.parquet",
        columns=["task", "method", "seed"],
    )
    assert set(frame["method"]) == set(cohort["methods"])
    assert len(frame.drop_duplicates(["task", "method", "seed"])) == 2743


def test_representation_bo_is_scoped_to_the_submitted_vbll_analysis():
    frame = pd.read_parquet(
        ROOT / "results/primary/representation_bo.parquet",
        columns=["task", "method", "representation", "seed"],
    )
    assert set(frame["method"]) == {"vbll"}
    assert set(frame["representation"]) == {
        "ae_pool",
        "dae_pool",
        "llm_t5base",
    }
    assert len(frame.drop_duplicates()) == 300
    displayed = pd.read_csv(
        ROOT / "evidence/tables/representation_bo_comparison.csv"
    )
    assert set(displayed["alternative"]) == {"ae_pool", "dae_pool"}


def test_elite_calibration_values_match_the_clean_rebuttal():
    table = pd.read_csv(
        ROOT / "evidence/tables/calibration_elite_summary.csv"
    ).set_index("method")
    expected = {
        "gp": (0.151, 0.467),
        "vbll": (0.218, 0.476),
        "mlp_ensemble": (0.434, 0.498),
    }
    for method, (pool, elite) in expected.items():
        assert round(float(table.loc[method, "ece_pool"]), 3) == pool
        assert round(float(table.loc[method, "ece_true_top5"]), 3) == elite
    direction = pd.read_csv(
        ROOT / "evidence/tables/calibration_elite_direction.csv"
    ).set_index("method")
    assert direction["tasks_elite_ece_worse"].to_dict() == {
        "gp": 58,
        "vbll": 60,
        "mlp_ensemble": 61,
    }
    assert all(
        abs(float(value) - 3.333494209050835e-11) < 1e-23
        for value in direction["p_holm"]
    )


def test_recovery_tables_match_the_submitted_eight_method_display():
    summary = pd.read_csv(
        ROOT / "evidence/tables/recovery_by_scope_method.csv"
    )
    aggregate = summary[summary["scope"] == "aggregate"]
    assert len(aggregate) == 8
    assert "rf_logei" not in set(aggregate["method"])
    ranks = pd.read_csv(
        ROOT / "evidence/tables/recovery_rank_stability.csv"
    ).set_index("scope")
    assert int(ranks.loc["aggregate", "n_methods"]) == 8
    assert round(float(ranks.loc["aggregate", "rank_spearman"]), 3) == 0.976
    assert round(float(ranks.loc["aggregate", "p_raw"]), 10) == round(
        3.3143960262001043e-05, 10
    )


def test_objective_provenance_matches_the_submitted_58_plus_3_split():
    cohort = load("configs/paper/cohort.yaml")
    provenance = cohort["objective_provenance"]
    assert (provenance["total"], provenance["measured"], provenance["computed"]) == (
        61,
        58,
        3,
    )
    assert {row["task"] for row in provenance["computed_tasks"]} == {
        "enamine10k",
        "laser_multi10k",
        "photovoltaics_pce10k",
    }


def test_automated_pipeline_does_not_promote_claims():
    claims = load("manifests/claims.yaml")
    assert "Human promotion is required" in claims["promotion_policy"]
    assert claims["claims"]
    assert {
        claim["status"] for claim in claims["claims"]
    } == {"verified_pending_human_promotion"}
