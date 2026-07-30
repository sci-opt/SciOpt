from pathlib import Path
import hashlib
import importlib.util

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_release_surface_is_exactly_61_tasks_and_nine_methods():
    verifier = _load_script("verify_paper_assets.py")
    manifest = verifier.load_manifest()
    assert verifier.validate_release_surface(manifest) == []
    assert (
        verifier.validate_data_licenses(
            manifest, verifier.load_data_licenses()
        )
        == []
    )
    assert len(manifest["tasks"]) == 61
    assert len(manifest["methods"]) == 9
    assert sum(len(models) for models in manifest["foundation_models"].values()) == 8


def test_data_license_manifest_covers_every_task_once():
    verifier = _load_script("verify_paper_assets.py")
    manifest = verifier.load_manifest()
    data_licenses = verifier.load_data_licenses()
    licensed_tasks = [
        receipt["task"] for receipt in data_licenses["task_pool_receipts"]
    ]
    assert len(licensed_tasks) == 61
    assert len(set(licensed_tasks)) == 61
    assert set(licensed_tasks) == {task["name"] for task in manifest["tasks"]}
    assert verifier.bundled_task_names(data_licenses) == {
        receipt["task"]
        for receipt in data_licenses["task_pool_receipts"]
        if receipt["review_status"] == "verified-redistributable"
    }


def test_audited_source_manifest_covers_every_task_and_primary_paper():
    cohort = yaml.safe_load(
        (ROOT / "configs/paper/cohort.yaml").read_text(encoding="utf-8")
    )
    sources = yaml.safe_load(
        (ROOT / "manifests/dataset_sources.yaml").read_text(
            encoding="utf-8"
        )
    )
    cohort_tasks = {task["name"] for task in cohort["tasks"]}
    assert set(sources["tasks"]) == cohort_tasks
    assert len(sources["tasks"]) == 61
    assert len(sources["distributions"]) == 13
    assert len(sources["papers"]) == 39
    assert all(
        mapping["distribution"] in sources["distributions"]
        and mapping["primary_paper"] in sources["papers"]
        for mapping in sources["tasks"].values()
    )


def test_rights_audit_clears_and_bundles_all_61_task_pools():
    assets = yaml.safe_load(
        (ROOT / "manifests/assets.yaml").read_text(encoding="utf-8")
    )
    resolved_sources = {
        "molpal_enamine10k",
        "parm_geo_gse301246",
        "phoq_zenodo_5585394",
    }
    summary = assets["task_summary"]
    assert summary == {
        "total": 61,
        "verified_redistributable": 61,
        "review_needed_external": 0,
        "external_source_groups": 0,
        "external_sources": [],
        "external_tasks": [],
    }
    assert all(
        receipt["review_status"] == "verified-redistributable"
        and receipt["redistribution_decision"]
        == "include-in-release-archive"
        and (ROOT / receipt["processed_path"]).is_file()
        for receipt in assets["task_pool_receipts"]
    )
    assert resolved_sources <= {
        receipt["source_id"] for receipt in assets["task_pool_receipts"]
    }


def test_corrected_primary_papers_and_shared_sources_are_explicit():
    sources = yaml.safe_load(
        (ROOT / "manifests/dataset_sources.yaml").read_text(
            encoding="utf-8"
        )
    )
    tasks = sources["tasks"]
    corrected = {
        "enamine10k": "molpal_2021",
        "laser_multi10k": "laser_emitters_2024",
        "photovoltaics_pce10k": "cep_2014",
        "hydro": "hydrophobic_core_2024",
        "dream": "dream_2025",
        "cas12f": "ascas12f_2023",
    }
    assert {
        task: tasks[task]["primary_paper"] for task in corrected
    } == corrected

    by_distribution = {}
    by_paper = {}
    for task, mapping in tasks.items():
        by_distribution.setdefault(mapping["distribution"], set()).add(task)
        by_paper.setdefault(mapping["primary_paper"], set()).add(task)
    assert by_distribution["parm_geo_gse301246"] == {
        "barbadilla_hepg2",
        "barbadilla_hepg2_nutlin3a_lfc",
        "barbadilla_k562",
        "barbadilla_k562_heatshock_lfc",
        "barbadilla_k562_pma_lfc",
    }
    assert by_distribution["phoq_zenodo_5585394"] == {"phoq"}
    assert len(by_distribution["moleculeace_chembl"]) == 9
    assert len(by_distribution["deepstarr_zenodo_5502060"]) == 2
    assert len(by_distribution["gosai_zenodo_14757152"]) == 3
    assert len(by_distribution["flip2_zenodo_18433203"]) == 8
    assert len(by_distribution["proteingym_zenodo_15293562"]) == 8
    assert len(by_distribution["rnagym_hf"]) == 20
    assert by_paper["roberts_ribozymes_2023"] == {
        "hairpin_ribozyme",
        "hammerhead_ribozyme",
        "hdv_ribozyme",
        "twister_ribozyme",
    }
    assert len(by_paper["mcrae_2024"]) == 2
    assert len(by_paper["zhang_2024"]) == 3


def test_dataset_licenses_are_atomic_and_separate_from_paper_and_code():
    sources = yaml.safe_load(
        (ROOT / "manifests/dataset_sources.yaml").read_text(
            encoding="utf-8"
        )
    )
    for distribution in sources["distributions"].values():
        for field in (
            "software_license",
            "raw_data_license",
            "processed_data_license",
        ):
            assert " OR " not in str(distribution[field])
    moleculeace = sources["distributions"]["moleculeace_chembl"]
    assert moleculeace["software_license"] == "MIT"
    assert moleculeace["raw_data_license"] == "CC-BY-SA-3.0"
    enamine = sources["distributions"]["molpal_enamine10k"]
    assert enamine["raw_data_license"] == "MIT"
    assert enamine["processed_data_license"] == "MIT"
    assert enamine["status"] == "verified-redistributable"
    parm = sources["distributions"]["parm_geo_gse301246"]
    assert (
        parm["raw_data_license"]
        == "LicenseRef-NCBI-GEO-No-Restrictions"
    )
    assert parm["status"] == "verified-redistributable"
    phoq = sources["distributions"]["phoq_zenodo_5585394"]
    assert phoq["raw_data_license"] == "LicenseRef-Zenodo-Other-Open"
    assert phoq["status"] == "verified-redistributable"


def test_resolved_source_receipts_pin_exact_public_files():
    sources = yaml.safe_load(
        (ROOT / "manifests/dataset_sources.yaml").read_text(
            encoding="utf-8"
        )
    )["distributions"]

    enamine = sources["molpal_enamine10k"]
    assert (
        enamine["source_revision"]
        == "fc0b913c87200e28bfc2e36028f559961f2f438b"
    )
    assert {
        item["path"]: item["sha256"] for item in enamine["source_files"]
    } == {
        "data/Enamine10k_scores.csv.gz": (
            "8c6b43d80a7cbc4f4beea4dbfee1355b3c040950a39cd58324b3a1162771619e"
        ),
        "libraries/Enamine10k.csv.gz": (
            "0694dab8d867195e617c86cea95486b3099eae8d83d14dd6873af12fc4cda4ec"
        ),
        "LICENSE": (
            "8f074f99ed973fb8422ae42f57d28d6d56d440eaa9792399249209c09d97285e"
        ),
    }

    parm = sources["parm_geo_gse301246"]
    assert parm["source_revision"] == "GEO:GSE301246"
    assert len(parm["source_files"]) == 5
    assert all(
        item["path"].endswith(".bed.gz")
        and item["bytes"] > 0
        and len(item["sha256"]) == 64
        for item in parm["source_files"]
    )

    phoq = sources["phoq_zenodo_5585394"]
    assert phoq["source_revision"] == "doi:10.5281/zenodo.5585394"
    workbook = next(
        item for item in phoq["source_files"] if item["path"].endswith(".xlsx")
    )
    assert (
        workbook["sha256"]
        == phoq["first_public_deposit"]["workbook_sha256"]
        == "a64a085629412166e8dbfa5e67ec414103c0f757dedec7d04e0973c761cf48f6"
    )
    assert (
        phoq["first_public_deposit"]["commit"]
        == "e59291458211f053f7a18abc7be729ddec5c2dde"
    )


def test_bundled_real_pool_matches_license_and_cohort_receipts():
    verifier = _load_script("verify_paper_assets.py")
    manifest = verifier.load_manifest()
    data_licenses = verifier.load_data_licenses()
    task = next(
        task for task in manifest["tasks"] if task["name"] == "nelfe_aptamer"
    )
    entry = next(
        receipt
        for receipt in data_licenses["task_pool_receipts"]
        if receipt["task"] == "nelfe_aptamer"
    )
    path = ROOT / entry["processed_path"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert path.is_file()
    assert entry["rights"]["raw_data"]["license"] == "CC-BY-4.0"
    assert entry["review_status"] == "verified-redistributable"
    assert entry["processed_sha256"] == task["sha256"] == digest
    assert entry["processed_rows"] == task["rows"] == 2652


def test_restricted_or_unresolved_tasks_are_not_archive_eligible():
    verifier = _load_script("verify_paper_assets.py")
    data_licenses = verifier.load_data_licenses()
    bundled = verifier.bundled_task_names(data_licenses)
    for receipt in data_licenses["task_pool_receipts"]:
        if receipt["review_status"] != "verified-redistributable":
            assert receipt["task"] not in bundled
            assert (
                receipt["redistribution_decision"]
                == "exclude-from-release-archive"
            )


def test_bundle_contains_every_verified_task_and_no_others():
    verifier = _load_script("verify_paper_assets.py")
    data_licenses = verifier.load_data_licenses()
    expected = {
        receipt["task"]
        for receipt in data_licenses["task_pool_receipts"]
        if receipt["review_status"] == "verified-redistributable"
    }
    assert verifier.bundled_task_names(data_licenses) == expected


def test_repository_and_data_rights_are_separate_per_task():
    verifier = _load_script("verify_paper_assets.py")
    data_licenses = verifier.load_data_licenses()
    for receipt in data_licenses["task_pool_receipts"]:
        rights = receipt["rights"]
        assert set(rights) == {
            "software",
            "raw_data",
            "processed_data",
            "model_weights",
            "derived_results",
        }
        assert rights["software"]["status"] == "separate-from-data"


@pytest.mark.parametrize(
    ("method", "surrogate"),
    [
        ("random", None),
        ("zero_shot", "sciopt.surrogate_models.cached_score.CachedScoreSurrogate"),
        ("rf_greedy", "sciopt.surrogate_models.rf.RFSurrogate"),
        ("linear_greedy", "sciopt.surrogate_models.deterministic.DeterministicHead"),
        ("mlp_greedy", "sciopt.surrogate_models.deterministic.DeterministicHead"),
        ("rf_logei", "sciopt.surrogate_models.rf.RFSurrogate"),
        ("gp_logei", "sciopt.surrogate_models.gp.GP"),
        ("mlp_ensemble", "sciopt.surrogate_models.ensemble.Ensemble"),
        ("vbll", "sciopt.surrogate_models.vbll.VBLL"),
    ],
)
def test_composer_exposes_only_reported_method_configs(method, surrogate):
    composer = _load_script("compose_paper_config.py")
    config = composer.compose("aav", method, batch_size=1, seed=42)
    if surrogate is None:
        assert "surrogate_model" not in config
        assert "acquisition" not in config
    else:
        assert config["surrogate_model"]["class_path"] == surrogate
    assert config["run"] == {"n_iters": 100, "seed": 42}


@pytest.mark.parametrize("batch_size", [1, 24, 48, 96, 192, 384])
def test_mlp_ensemble_is_thompson_for_every_reported_batch_size(batch_size):
    composer = _load_script("compose_paper_config.py")
    config = composer.compose("aav", "mlp_ensemble", batch_size=batch_size)
    assert config["bo"]["init_args"]["batch_strategy"] == "thompson_sampling"
    assert (
        config["acquisition"]["class_path"]
        == "sciopt.bo.acquisition.ThompsonSampling"
    )
    assert config["surrogate_model"]["init_args"]["n_members"] == 5


def test_reported_linear_is_full_sgd_and_never_ridge():
    composer = _load_script("compose_paper_config.py")
    config = composer.compose("aav", "linear_greedy")
    surrogate = config["surrogate_model"]
    assert (
        surrogate["class_path"]
        == "sciopt.surrogate_models.deterministic.DeterministicHead"
    )
    assert surrogate["init_args"] == {
        "hidden_features": 128,
        "num_layers": 0,
        "activation": "elu",
        "standardize": True,
        "num_epochs": 3000,
        "patience": 100,
        "batch_size": 32,
        "lr": 0.0003,
        "wd": 0.001,
        "clip_val": 1.0,
    }
    assert "ridge" not in yaml.safe_dump(config).lower()


def test_batch_protocol_round_counts():
    composer = _load_script("compose_paper_config.py")
    expected = {1: 100, 24: 32, 48: 16, 96: 8, 192: 4, 384: 2}
    for batch_size, rounds in expected.items():
        config = composer.compose("aav", "vbll", batch_size=batch_size)
        assert config["bo"]["init_args"]["batch_size"] == batch_size
        assert config["run"]["n_iters"] == rounds


@pytest.mark.parametrize(
    ("task", "primary_key", "alternative_key"),
    [
        ("aav", "esmc_600m", "saprot_650m"),
        ("d3r_dopamine", "chemfm_1b", "smited_289m"),
        ("andreasson_ribozyme", "rnafm", "rinalmo_giga"),
        ("dream", "ntv3_650m", "evo2_1b_base"),
    ],
)
def test_primary_and_alternative_models_are_selectable(
    task, primary_key, alternative_key
):
    composer = _load_script("compose_paper_config.py")
    primary = composer.compose(
        task, "vbll", foundation_model="primary"
    )
    alternative = composer.compose(
        task, "vbll", foundation_model="alternative"
    )
    primary_path = primary["data"]["init_args"]["featurizer"]["init_args"][
        "parquet_path"
    ]
    alternative_path = alternative["data"]["init_args"]["featurizer"]["init_args"][
        "parquet_path"
    ]
    assert primary_path.endswith(f"/{primary_key}__{task}.parquet")
    assert alternative_path.endswith(f"/{alternative_key}__{task}.parquet")


def test_model_prefetch_dry_run_has_all_eight_pinned_models(capsys, monkeypatch):
    prefetch = _load_script("prefetch_paper_models.py")
    monkeypatch.setattr(
        "sys.argv",
        ["prefetch_paper_models.py", "--set", "all", "--dry-run"],
    )
    assert prefetch.main() == 0
    lines = capsys.readouterr().out.strip().splitlines()
    model_lines = [line for line in lines if not line.startswith("  custom code:")]
    code_lines = [line for line in lines if line.startswith("  custom code:")]
    assert len(model_lines) == 8
    assert all("revision=" in line and "dim=" in line for line in model_lines)
    assert code_lines == [
        "  custom code: InstaDeepAI/ntv3_base_model "
        "(revision=7ccbcb20346da9eaa6bb3a0b3bc04fc3a17e17a2)"
    ]


def test_model_prefetch_includes_qwen_and_t5_when_requested(
    capsys, monkeypatch
):
    prefetch = _load_script("prefetch_paper_models.py")
    monkeypatch.setattr(
        "sys.argv",
        [
            "prefetch_paper_models.py",
            "--set",
            "all",
            "--additional-model",
            "all",
            "--dry-run",
        ],
    )
    assert prefetch.main() == 0
    output = capsys.readouterr().out
    assert "additional/qwen: Qwen/Qwen3.6-35B-A3B-FP8" in output
    assert "additional/t5: t5-base" in output
    assert "95a723d08a9490559dae23d0cff1d9466213d989" in output
    assert "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1" in output


def test_no_stale_63_task_rna_configs():
    manifest = yaml.safe_load(
        (ROOT / "configs" / "paper" / "cohort.yaml").read_text()
    )
    names = {task["name"] for task in manifest["tasks"]}
    assert "beck_cpeb3_ribozyme" not in names
    assert "roberts_cpeb3_ribozyme" not in names
