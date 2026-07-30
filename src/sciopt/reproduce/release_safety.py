"""Release content and credential checks."""

from __future__ import annotations

import hashlib
import io
import re
import subprocess
import tarfile
from pathlib import Path
import zipfile

import pandas as pd

from .common import repo_root


TEXT_SUFFIXES = {
    "",
    ".bib",
    ".cfg",
    ".csv",
    ".gitignore",
    ".ini",
    ".json",
    ".jsonl",
    ".md",
    ".py",
    ".rst",
    ".sh",
    ".tex",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
SKIP_PARTS = {
    ".git",
    ".venv",
    ".cache",
    ".uv-cache",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
}
PATTERNS = {
    "internal filesystem path": re.compile(
        r"/n/(?:home|holystore|netscratch|pehlevan|cluster|scratch)", re.I
    ),
    "user home filesystem path": re.compile(
        r"(?:/home/[^/\s]+|/Users/[^/\s]+|[A-Za-z]:\\Users\\[^\\\s]+)"
    ),
    "scheduler account": re.compile(
        r"(?i)(?:slurm[_-]?account|#SBATCH\s+--account|scheduler[_-]?account)\s*[:= ]\s*\S+"
    ),
    "tracker entity": re.compile(r"(?i)(?:wandb[_-]?entity|tracker[_-]?entity)\s*[:=]\s*\S+"),
    "OpenAI-style key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    "Anthropic-style key": re.compile(
        r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"
    ),
    "literal credential assignment": re.compile(
        r"""(?im)^\s*(?:api[_-]?key|api[_-]?token|access[_-]?token|"""
        r"""client[_-]?secret|password|authorization)\s*[:=]\s*"""
        r"""["']?(?!false\b|null\b|none\b|environment\b|\$\{)"""
        r"""[A-Za-z0-9_./+=-]{8,}"""
    ),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "provider request identifier": re.compile(
        r"(?i)(?:provider[_-]?request[_-]?id|openai[_-]?request[_-]?id)"
        r"\s*[:=]\s*[\"']?[A-Za-z0-9_-]+"
    ),
    "hosted account routing": re.compile(
        r"""(?im)^\s*(?:account[_-]?namespace|account[_-]?name|"""
        r"""authentication[_-]?profile[_-]?path)\s*[:=]\s*"""
        r"""["']?[A-Za-z0-9_./-]+"""
    ),
}
EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
WORD_TOKEN = re.compile(r"\b[A-Za-z][A-Za-z0-9_-]*\b")
BLOCKED_IDENTIFIER_SHA256 = {
    "10968da0041600494e1b1ceeaae4e3b0a263998df1ffa84bc0d652776c11b28d",
    "e4b7e999d3969bb0d51acaa0428b1ebcfc73f379331e0581aa2fd3208f0af2ff",
    "9bcf5e2cc07a2f49af8609ec081233bee3a5a15f8ebb4f18a461b7096872edce",
    "0e1e6dfd4a0f6c25065b36e091ad976856aa5e74df715469b490be707d12936a",
    "38f95d245052d37029bb1f504bb53ef8947165fa7f3339b19aea01c7b837dd90",
}


def _candidate_files(root: Path) -> list[Path]:
    command = [
        "git",
        "ls-files",
        "--cached",
        "--others",
        "--exclude-standard",
    ]
    try:
        output = subprocess.run(
            command, cwd=root, check=True, capture_output=True, text=True
        ).stdout
        values = [root / line for line in output.splitlines() if line]
    except (OSError, subprocess.CalledProcessError):
        values = list(root.rglob("*"))
    # Generated archives and receipts are required release-check targets.
    values.extend(
        path
        for pattern in (
            "*.zip",
            "*.tar",
            "*.tgz",
            "*.tar.gz",
            "*.receipt.json",
        )
        for path in (root / "dist").glob(pattern)
        if path.is_file()
    )
    return [
        path
        for path in values
        if path.is_file()
        and not SKIP_PARTS.intersection(path.relative_to(root).parts)
    ]


def _scan_text(label: str, text: str, errors: list[str]) -> None:
    # The scanner necessarily contains literal test signatures for the values
    # it rejects. Scanning its own source would report those fixtures.
    if label == "src/sciopt/reproduce/release_safety.py" or label.endswith(
        "/src/sciopt/reproduce/release_safety.py"
    ):
        return
    for token in WORD_TOKEN.findall(text):
        digest = hashlib.sha256(token.lower().encode("utf-8")).hexdigest()
        if digest in BLOCKED_IDENTIFIER_SHA256:
            errors.append(f"{label}: reserved internal identifier")
            break
    for kind, pattern in PATTERNS.items():
        match = pattern.search(text)
        if match:
            errors.append(f"{label}: {kind}: {match.group(0)[:120]!r}")
    for match in EMAIL.finditer(text):
        email = match.group(0).lower()
        errors.append(f"{label}: identifying email: {email}")


def _scan_parquet(path: Path, root: Path, errors: list[str]) -> None:
    frame = pd.read_parquet(path)
    _scan_parquet_frame(frame, str(path.relative_to(root)), errors)


def _scan_parquet_frame(
    frame: pd.DataFrame, label: str, errors: list[str]
) -> None:
    forbidden = {
        "sequence",
        "prompt",
        "response",
        "candidate_id",
        "selected_id",
        "provider_request_id",
        "tracker_entity",
        "source_path",
        "run_dir",
        "config_path",
        "project",
        "group",
    }
    present = forbidden.intersection(map(str.lower, frame.columns))
    if present:
        errors.append(f"{label}: forbidden result columns {sorted(present)}")
    for column in frame.select_dtypes(include=["object", "string"]).columns:
        values = frame[column].dropna().astype(str)
        bad = values[values.str.startswith(("/", "file:", "s3://"))]
        if len(bad):
            errors.append(f"{label}:{column}: absolute/external path value")
            break
        joined = "\n".join(values.drop_duplicates().head(5000))
        _scan_text(f"{label}:{column}", joined, errors)


def _scan_archive(path: Path, root: Path, errors: list[str]) -> None:
    members: list[tuple[str, bytes]] = []
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                for member in archive.infolist():
                    if member.file_size <= 2_000_000:
                        members.append((member.filename, archive.read(member)))
        elif tarfile.is_tarfile(path):
            with tarfile.open(path) as archive:
                for member in archive.getmembers():
                    if member.isfile() and member.size <= 2_000_000:
                        handle = archive.extractfile(member)
                        if handle is not None:
                            members.append((member.name, handle.read()))
    except (OSError, tarfile.TarError, zipfile.BadZipFile) as error:
        errors.append(f"{path.relative_to(root)}: unreadable archive: {error}")
        return
    for name, payload in members:
        label = f"{path.relative_to(root)}!{name}"
        if ".git" in Path(name).parts:
            errors.append(f"{label}: repository metadata included")
        _scan_text(label, name, errors)
        suffix = Path(name).suffix.lower()
        if suffix == ".parquet":
            try:
                frame = pd.read_parquet(io.BytesIO(payload))
            except Exception as error:
                errors.append(f"{label}: unreadable parquet: {error}")
            else:
                _scan_parquet_frame(frame, label, errors)
        elif suffix in TEXT_SUFFIXES:
            _scan_text(
                label, payload.decode("utf-8", errors="ignore"), errors
            )
        elif suffix in {".pdf", ".png"}:
            _scan_text(
                label, payload.decode("latin-1", errors="ignore"), errors
            )


def scan_release_safety(root: str | Path | None = None) -> list[str]:
    root = repo_root(root)
    errors: list[str] = []
    for path in _candidate_files(root):
        relative = path.relative_to(root)
        suffix = path.suffix.lower()
        if suffix == ".parquet" and relative.parts[:2] == ("results", "primary"):
            _scan_parquet(path, root, errors)
        elif suffix in {".zip", ".tar", ".tgz", ".gz"} and relative.parts[:1] == (
            "dist",
        ):
            _scan_archive(path, root, errors)
        elif suffix in TEXT_SUFFIXES and path.stat().st_size <= 5_000_000:
            _scan_text(
                str(relative),
                path.read_text(encoding="utf-8", errors="ignore"),
                errors,
            )
        elif suffix in {".pdf", ".png"} and relative.parts[:1] == ("figures",):
            _scan_text(
                str(relative),
                path.read_bytes().decode("latin-1", errors="ignore"),
                errors,
            )

    return sorted(set(errors))
