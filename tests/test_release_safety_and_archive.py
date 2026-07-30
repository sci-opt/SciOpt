import hashlib
import importlib.util
import posixpath
from pathlib import Path
import re

import yaml

import sciopt.reproduce.release_safety as release_safety
from sciopt.reproduce.release_safety import scan_release_safety


ROOT = Path(__file__).resolve().parents[1]


def load_archive_builder():
    path = ROOT / "scripts/build_release_archive.py"
    spec = importlib.util.spec_from_file_location("build_release_archive", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_source_and_generated_release_surface_passes_safety_checks():
    assert scan_release_safety(ROOT) == []


def test_minimal_tree_passes_release_checks(tmp_path):
    (tmp_path / "src/sciopt").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname = \"test-sciopt\"\nversion = \"0\"\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text(
        "Reproduction artifact.\n", encoding="utf-8"
    )
    assert scan_release_safety(tmp_path) == []


def test_release_receipt_is_part_of_safety_surface(tmp_path):
    (tmp_path / "src/sciopt").mkdir(parents=True)
    (tmp_path / "dist").mkdir()
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname = \"test-sciopt\"\nversion = \"0\"\n",
        encoding="utf-8",
    )
    (tmp_path / "dist/release.tar.gz.receipt.json").write_text(
        '{"contact": "private-person' + '@example.org"}\n',
        encoding="utf-8",
    )
    errors = scan_release_safety(tmp_path)
    assert any("identifying email" in error for error in errors)


def test_reserved_internal_identifier_is_rejected(tmp_path, monkeypatch):
    (tmp_path / "src/sciopt").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname = \"test-sciopt\"\nversion = \"0\"\n",
        encoding="utf-8",
    )
    marker = "internal-marker"
    marker_digest = hashlib.sha256(marker.encode("utf-8")).hexdigest()
    monkeypatch.setattr(
        release_safety, "BLOCKED_IDENTIFIER_SHA256", {marker_digest}
    )
    (tmp_path / "README.md").write_text(
        f"Reserved value: {marker}.\n", encoding="utf-8"
    )
    errors = scan_release_safety(tmp_path)
    assert any("reserved internal identifier" in error for error in errors)


def test_literal_provider_credentials_are_rejected(tmp_path):
    (tmp_path / "src/sciopt").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname = \"test-sciopt\"\nversion = \"0\"\n",
        encoding="utf-8",
    )
    (tmp_path / "provider.yaml").write_text(
        "api_" + "key: " + "secret-value-that-must-not-ship\n",
        encoding="utf-8",
    )
    errors = scan_release_safety(tmp_path)
    assert any("literal credential assignment" in error for error in errors)


def test_user_home_paths_are_rejected(tmp_path):
    (tmp_path / "src/sciopt").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname = \"test-sciopt\"\nversion = \"0\"\n",
        encoding="utf-8",
    )
    path = "/" + "home" + "/release-user/work/result.json"
    (tmp_path / "receipt.json").write_text(
        '{"path": "' + path + '"}\n',
        encoding="utf-8",
    )
    errors = scan_release_safety(tmp_path)
    assert any("user home filesystem path" in error for error in errors)


def test_release_file_collection_obeys_task_level_rights_filter():
    builder = load_archive_builder()
    release = yaml.safe_load((ROOT / "manifests/release.yaml").read_text())
    files = builder.collect_files(ROOT, release)
    relative = {str(path.relative_to(ROOT)) for path in files}
    assets = yaml.safe_load((ROOT / "manifests/assets.yaml").read_text())
    allowed = {
        receipt["processed_path"]
        for receipt in assets["task_pool_receipts"]
        if receipt["review_status"] == "verified-redistributable"
        and receipt["redistribution_decision"]
        == "include-in-release-archive"
    }
    allowed_sgpo = {
        receipt["path"]
        for receipt in assets["sgpo_assets"]
        if receipt.get("kind") == "measured-pool"
        and receipt.get("distribution") == "bundled"
        and receipt.get("license_status") == "verified-redistributable"
        and receipt.get("redistribution_decision")
        == "include-in-release-archive"
    }
    included_raw = {
        value
        for value in relative
        if value.startswith("datasets/benchmarks/")
    }
    assert included_raw == allowed | allowed_sgpo
    assert len(allowed_sgpo) == 3
    assert not any(value.startswith("excluded/") for value in relative)
    representation_configs = {
        value
        for value in relative
        if value.startswith("configs/experiments/representation_bo/")
    }
    assert representation_configs
    assert all(value.endswith("__vbll.yaml") for value in representation_configs)
    assert "results/primary/llm_v2.parquet" in relative
    assert "datasets/subsamples/andreasson_ribozyme_4433.npy" in relative
    assert "examples/synthetic_pool.csv" in relative
    assert "containers/reproduce.Dockerfile" in relative
    assert "configs/production/qwen_vllm.yaml" in relative
    assert "scripts/build_qwen_vllm_env.sh" in relative


def test_release_markdown_links_resolve_inside_the_archive():
    builder = load_archive_builder()
    release = yaml.safe_load((ROOT / "manifests/release.yaml").read_text())
    files = builder.collect_files(ROOT, release)
    relative = {str(path.relative_to(ROOT)) for path in files}
    markdown = [path for path in files if path.suffix == ".md"]
    missing = []
    for path in markdown:
        source = str(path.relative_to(ROOT))
        for target in re.findall(
            r"\[[^\]]+\]\(([^)]+)\)",
            path.read_text(encoding="utf-8"),
        ):
            if "://" in target or target.startswith(("#", "mailto:")):
                continue
            target = target.split("#", 1)[0].strip()
            if not target:
                continue
            resolved = posixpath.normpath(
                posixpath.join(posixpath.dirname(source), target)
            )
            packaged = resolved in relative or any(
                value.startswith(resolved.rstrip("/") + "/")
                for value in relative
            )
            if not packaged:
                missing.append(f"{source}: {target}")
    assert missing == []
