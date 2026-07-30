from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parent.parent


def load_pyproject():
    with open(ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)


def test_project_name_and_python_requirement():
    data = load_pyproject()
    project = data["project"]

    assert project["name"] == "sciopt"
    assert project["requires-python"] == ">=3.11,<3.13"
    assert "DATA_LICENSES.yaml" in project["license-files"]


def test_console_scripts_include_canonical_entrypoint():
    data = load_pyproject()
    scripts = data["project"]["scripts"]

    assert scripts["sciopt-bo"] == "sciopt.cli:main"
    assert scripts["train"] == "sciopt.cli:main"
    assert scripts["sciopt-reproduce"] == "sciopt.reproduce.cli:main"
    assert scripts["sciopt-assets"] == "sciopt.reproduce.assets:main"


def test_core_dependencies_include_merge_basics():
    data = load_pyproject()
    deps = set(data["project"]["dependencies"])

    assert "torch==2.8.0" in deps
    assert "botorch" in deps
    assert "gpytorch" in deps
    assert "pandas" in deps
    assert "pyarrow" in deps
    assert "huggingface-hub" in deps
    assert any(dep.startswith("matplotlib") for dep in deps)
