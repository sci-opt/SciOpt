#!/usr/bin/env python3
"""Produce the exact AE, denoising-AE, and T5 representation tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd
import torch
from torch import nn
import yaml


PRODUCTION = ROOT / "configs/production/representation_controls.yaml"
REPRESENTATIONS = ("ae_pool", "dae_pool", "llm_t5base")
PAD = "<pad>"
MASK = "<mask>"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_production() -> dict:
    return yaml.safe_load(PRODUCTION.read_text(encoding="utf-8"))


def all_tasks(production: dict) -> list[str]:
    return [
        task
        for modality in ("protein", "chemistry", "rna", "dna")
        for task in production["tasks"][modality]
    ]


def task_config(
    task: str, representation: str
) -> tuple[dict, Path, str]:
    matches = list(
        (
            ROOT
            / "configs/experiments/representation_bo"
            / representation
        ).glob(f"{task}__vbll.yaml")
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"{task}/{representation}: expected one frozen VBLL config"
        )
    config = yaml.safe_load(matches[0].read_text(encoding="utf-8"))
    data = config["data"]["init_args"]
    return config, matches[0], data["input_column"]


def load_pool(task: str, representation: str) -> tuple[str, list[str], Path]:
    config, config_path, input_column = task_config(task, representation)
    data = config["data"]["init_args"]
    data_path = ROOT / data["data_path"]
    frame = (
        pd.read_csv(data_path, low_memory=False)
        if data_path.suffix == ".csv"
        else pd.read_parquet(data_path)
    )
    sequences = frame[input_column].astype(str)
    if data.get("subsample_path"):
        indices = np.load(ROOT / data["subsample_path"])
        sequences = sequences.iloc[indices]
    output = ROOT / data["featurizer"]["init_args"]["parquet_path"]
    return str(config_path.relative_to(ROOT)), sequences.tolist(), output


def one_hot(sequences: list[str]) -> tuple[np.ndarray, int, int]:
    length = max(map(len, sequences))
    alphabet = sorted({character for value in sequences for character in value} | {"-"})
    lookup = {character: index for index, character in enumerate(alphabet)}
    encoded = np.zeros(
        (len(sequences), length, len(alphabet)), dtype=np.float32
    )
    padding = lookup["-"]
    for row, sequence in enumerate(sequences):
        for column in range(length):
            encoded[row, column, lookup[sequence[column]] if column < len(sequence) else padding] = 1.0
    return encoded, length, len(alphabet)


class PoolAutoencoder(nn.Module):
    def __init__(self, input_dimension: int, latent_dimension: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dimension, 512),
            nn.ReLU(),
            nn.Linear(512, latent_dimension),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dimension, 512),
            nn.ReLU(),
            nn.Linear(512, input_dimension),
        )

    def forward(self, values):
        latent = self.encoder(values)
        return self.decoder(latent), latent


class CharacterVocabulary:
    def __init__(self, sequences: list[str]):
        self.tokens = [PAD, MASK] + sorted(
            {character for value in sequences for character in value}
        )
        self.lookup = {
            token: index for index, token in enumerate(self.tokens)
        }
        self.pad = self.lookup[PAD]
        self.mask = self.lookup[MASK]

    def encode(self, sequence: str, length: int) -> list[int]:
        values = [self.lookup[character] for character in sequence[:length]]
        return values + [self.pad] * (length - len(values))


class DenoisingTransformer(nn.Module):
    def __init__(
        self,
        vocabulary_size: int,
        length: int,
        dimension: int = 128,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, dimension)
        self.position = nn.Parameter(torch.zeros(1, length, dimension))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            dimension,
            4,
            2 * dimension,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, 3)
        self.head = nn.Linear(dimension, vocabulary_size)

    def forward(self, values, padding_mask):
        hidden = self.embedding(values) + self.position[:, : values.size(1)]
        return self.encoder(hidden, src_key_padding_mask=padding_mask)


def _device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(name)


def build_ae_pool(
    sequences: list[str], *, device: torch.device
) -> np.ndarray:
    torch.manual_seed(0)
    np.random.seed(0)
    values, length, alphabet = one_hot(sequences)
    flattened = values.reshape(len(sequences), -1)
    rng = np.random.RandomState(0)
    count = min(10000, len(sequences))
    indices = (
        rng.choice(len(sequences), count, replace=False)
        if len(sequences) > count
        else np.arange(len(sequences))
    )
    training = torch.tensor(flattened[indices], device=device)
    targets = torch.tensor(values[indices], device=device)
    model = PoolAutoencoder(flattened.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for _ in range(300):
        optimizer.zero_grad()
        logits, _ = model(training)
        loss = nn.functional.cross_entropy(
            logits.view(-1, length, alphabet).reshape(-1, alphabet),
            targets.argmax(-1).reshape(-1),
        )
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        return (
            model.encoder(torch.tensor(flattened, device=device))
            .cpu()
            .numpy()
            .astype(np.float32)
        )


def build_dae_pool(
    sequences: list[str], *, device: torch.device
) -> np.ndarray:
    torch.manual_seed(0)
    np.random.seed(0)
    length = min(512, max(map(len, sequences)))
    vocabulary = CharacterVocabulary(sequences)
    values = torch.tensor(
        [vocabulary.encode(sequence, length) for sequence in sequences],
        dtype=torch.long,
    )
    model = DenoisingTransformer(
        len(vocabulary.tokens), length, dimension=128
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, weight_decay=1e-2
    )
    loss_function = nn.CrossEntropyLoss(ignore_index=-100)
    model.train()
    for _ in range(50):
        permutation = torch.randperm(len(values))
        for start in range(0, len(values), 256):
            batch = values[permutation[start : start + 256]].to(device)
            padding = batch == vocabulary.pad
            probabilities = torch.full(
                batch.shape, 0.15, device=device
            )
            probabilities[padding] = 0.0
            masked = torch.bernoulli(probabilities).bool()
            labels = torch.where(
                masked, batch, torch.full_like(batch, -100)
            )
            inputs = torch.where(
                masked, torch.full_like(batch, vocabulary.mask), batch
            )
            hidden = model(inputs, padding)
            loss = loss_function(
                model.head(hidden).reshape(-1, len(vocabulary.tokens)),
                labels.reshape(-1),
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    embeddings = []
    with torch.no_grad():
        for start in range(0, len(values), 256):
            batch = values[start : start + 256].to(device)
            padding = batch == vocabulary.pad
            hidden = model(batch, padding)
            mask = (~padding).unsqueeze(-1).float()
            pooled = (
                (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            )
            embeddings.append(pooled.cpu().numpy())
    return np.vstack(embeddings).astype(np.float32)


def build_t5(
    sequences: list[str],
    *,
    device: torch.device,
    model_cache: Path,
    offline: bool,
) -> np.ndarray:
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    production = load_production()["representations"]["llm_t5base"]
    snapshot = snapshot_download(
        repo_id=production["model_id"],
        revision=production["model_revision"],
        cache_dir=model_cache,
        local_files_only=offline,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True
    )
    model = AutoModel.from_pretrained(
        snapshot, local_files_only=True
    ).to(device).eval()
    embeddings = []
    with torch.no_grad():
        for start in range(0, len(sequences), 32):
            encoded = tokenizer(
                sequences[start : start + 32],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(device)
            hidden = model.encoder(
                input_ids=encoded.input_ids,
                attention_mask=encoded.attention_mask,
            ).last_hidden_state
            mask = encoded.attention_mask.unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            embeddings.append(pooled.float().cpu().numpy())
    return np.concatenate(embeddings).astype(np.float32)


def write_output(
    output: Path,
    sequences: list[str],
    embeddings: np.ndarray,
    *,
    dae_metadata: bool,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    try:
        frame = pd.DataFrame(
            {"sequence": sequences, "emb": list(embeddings)}
        )
        frame.to_parquet(temporary, index=None if dae_metadata else False)
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()


def expected_receipts() -> dict[tuple[str, str], dict]:
    path = ROOT / "manifests/representation_assets.csv"
    manifest = pd.read_csv(path).to_dict("records")
    return {
        (record["task"], record["representation"]): record
        for record in manifest
    }


def produce(
    task: str,
    representation: str,
    *,
    device: torch.device,
    model_cache: Path,
    offline: bool,
    force: bool,
) -> str:
    config_path, sequences, output = load_pool(task, representation)
    receipt = expected_receipts()[(task, representation)]
    if output.is_file() and sha256(output) == receipt["sha256"]:
        return f"reused  {task}/{representation}"
    if output.exists() and not force:
        raise RuntimeError(
            f"{output}: existing output does not match the frozen receipt; "
            "pass --force to replace it"
        )
    if representation == "ae_pool":
        embeddings = build_ae_pool(sequences, device=device)
    elif representation == "dae_pool":
        embeddings = build_dae_pool(sequences, device=device)
    elif representation == "llm_t5base":
        embeddings = build_t5(
            sequences,
            device=device,
            model_cache=model_cache,
            offline=offline,
        )
    else:
        raise ValueError(representation)
    if embeddings.shape != (
        len(sequences),
        int(receipt["embedding_dimension"]),
    ):
        raise RuntimeError(
            f"{task}/{representation}: unexpected embedding shape "
            f"{embeddings.shape}"
        )
    write_output(
        output,
        sequences,
        embeddings,
        dae_metadata=representation == "dae_pool",
    )
    metadata = {
        "schema_version": "1.0",
        "task": task,
        "representation": representation,
        "task_config": config_path,
        "rows": len(sequences),
        "embedding_dimension": embeddings.shape[1],
        "output_path": str(output.relative_to(ROOT)),
        "output_sha256": sha256(output),
    }
    output.with_suffix(".production.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if metadata["output_sha256"] != receipt["sha256"]:
        raise RuntimeError(
            f"{task}/{representation}: output does not match the frozen "
            "production hash; verify the locked environment and device"
        )
    return f"written {task}/{representation}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_mutually_exclusive_group(required=True)
    tasks.add_argument("--task", action="append")
    tasks.add_argument("--all", action="store_true")
    parser.add_argument(
        "--representation",
        action="append",
        choices=(*REPRESENTATIONS, "all"),
        required=True,
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--model-cache", type=Path, default=ROOT / "model_cache")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    production = load_production()
    selected_tasks = all_tasks(production) if args.all else args.task
    unknown = set(selected_tasks).difference(all_tasks(production))
    if unknown:
        raise SystemExit(f"unknown controlled tasks: {sorted(unknown)}")
    selected_representations = (
        list(REPRESENTATIONS)
        if "all" in args.representation
        else list(dict.fromkeys(args.representation))
    )
    device = _device(args.device)
    for task in selected_tasks:
        for representation in selected_representations:
            print(
                produce(
                    task,
                    representation,
                    device=device,
                    model_cache=args.model_cache.resolve(),
                    offline=args.offline,
                    force=args.force,
                ),
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
