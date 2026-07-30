"""Pinned model adapters used by the paper-parquet producer.

Imports are intentionally lazy: the base SciOpt installation can validate
datasets and run simulations without installing or importing these large
foundation-model stacks.
"""

from __future__ import annotations

from contextlib import nullcontext
import importlib
import os
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

from sciopt.assets import resolve_asset_path
from sciopt.parquet_production import BackendResult, ParquetJob


def _missing_extra(job: ParquetJob, exc: ImportError) -> RuntimeError:
    extra = job.runtime["dependency_extra"]
    return RuntimeError(
        f"{job.label}: missing model-backend dependency ({exc}). Install the "
        f"locked extra with `uv sync --frozen --extra {extra}`."
    )


def _snapshot(
    job: ParquetJob,
    cache_dir: Path,
    *,
    offline: bool,
    repo_id: str | None = None,
    revision: str | None = None,
) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - base dependency is required
        raise _missing_extra(job, exc) from exc
    try:
        path = snapshot_download(
            repo_id=repo_id or str(job.model["model_id"]),
            revision=revision or str(job.model["revision"]),
            cache_dir=cache_dir,
            local_files_only=offline,
        )
    except Exception as exc:
        mode = "offline cache" if offline else "model host"
        raise RuntimeError(
            f"{job.label}: could not resolve the pinned snapshot from {mode}. "
            "The model may be gated; accept its terms and authenticate with "
            "the hosting client, then rerun scripts/prefetch_paper_models.py. "
            f"Original error: {exc}"
        ) from exc
    return Path(path)


def _torch_and_device(job: ParquetJob, device_name: str):
    try:
        import torch
    except ImportError as exc:
        raise _missing_extra(job, exc) from exc
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"{job.label}: CUDA was requested but is unavailable")
    return torch, torch.device(device_name)


def _autocast(torch, device):
    if device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def _classify(
    sequences: Sequence[str], targets: np.ndarray, max_length: int
) -> np.ndarray:
    usable = max(1, max_length - 2)
    return np.asarray(
        [
            bool(sequence)
            and len(sequence) <= usable
            and bool(np.isfinite(target))
            for sequence, target in zip(sequences, targets)
        ],
        dtype=bool,
    )


def _pool_no_special(torch, hidden, attention_mask):
    mask = attention_mask.clone().bool()
    lengths = mask.sum(dim=1).long()
    mask[:, 0] = False
    rows = torch.arange(mask.shape[0], device=mask.device)
    mask[rows, (lengths - 1).clamp(min=0)] = False
    hidden = hidden.float().masked_fill(~mask[..., None], 0.0)
    return hidden.sum(dim=1) / mask.sum(dim=1).clamp(min=1)[..., None]


def _special_mask(torch, tokenizer, input_ids, attention_mask):
    rows = [
        tokenizer.get_special_tokens_mask(
            ids.tolist(), already_has_special_tokens=True
        )
        for ids in input_ids
    ]
    return attention_mask.bool() & ~torch.tensor(
        rows, dtype=torch.bool, device=input_ids.device
    )


def _freeze(model):
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _empty_result(n_rows: int, dimension: int):
    return (
        np.full(n_rows, np.nan, dtype=np.float32),
        np.full((n_rows, dimension), np.nan, dtype=np.float16),
    )


def _load_multimolecule_mlm(job: ParquetJob, snapshot: Path, torch, device):
    try:
        import multimolecule  # noqa: F401 - registers model types
        from multimolecule.tokenisers.rna import RnaTokenizer
        from transformers import AutoConfig, AutoModelForMaskedLM
    except ImportError as exc:
        raise _missing_extra(job, exc) from exc

    tokenizer = RnaTokenizer.from_pretrained(snapshot)
    config = AutoConfig.from_pretrained(snapshot)
    config.output_hidden_states = True
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    try:
        model = AutoModelForMaskedLM.from_pretrained(
            snapshot,
            config=config,
            torch_dtype=dtype,
            local_files_only=True,
        )
    except ValueError as exc:
        if "state dictionary" not in str(exc) and "corrupted" not in str(exc):
            raise
        try:
            from safetensors.torch import load_file
        except ImportError as import_exc:
            raise _missing_extra(job, import_exc) from import_exc
        model = AutoModelForMaskedLM.from_config(config)
        state = {}
        for weight_file in snapshot.glob("*.safetensors"):
            state.update(load_file(str(weight_file)))
        prefix = model.base_model_prefix
        remapped = {
            (
                f"{prefix}.{name[len('model.'):]}"
                if name.startswith("model.")
                else name
            ): value
            for name, value in state.items()
        }
        missing, _ = model.load_state_dict(remapped, strict=False)
        critical = [
            name
            for name in missing
            if ".bias" not in name and "decoder" not in name
        ]
        if critical:
            raise RuntimeError(
                f"{job.label}: checkpoint remap left critical weights missing: "
                f"{critical[:5]}"
            ) from exc
    return tokenizer, _freeze(model.to(device))


def _hf_masked_lm(
    job: ParquetJob,
    sequences: Sequence[str],
    targets: np.ndarray,
    *,
    cache_dir: Path,
    device_name: str,
    batch_size: int,
    offline: bool,
) -> BackendResult:
    torch, device = _torch_and_device(job, device_name)
    try:
        import torch.nn.functional as functional
    except ImportError as exc:  # pragma: no cover
        raise _missing_extra(job, exc) from exc
    snapshot = _snapshot(job, cache_dir, offline=offline)
    tokenizer, model = _load_multimolecule_mlm(
        job, snapshot, torch, device
    )

    dimension = int(job.model["embedding_dim"])
    max_length = int(job.runtime["max_length"])
    scorable = _classify(sequences, targets, max_length)
    indices = np.flatnonzero(scorable)
    pll, emb = _empty_result(len(sequences), dimension)
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        batch = [sequences[index].upper() for index in batch_indices]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
            return_attention_mask=True,
        )
        input_ids = encoded["input_ids"].to(device)
        attention = encoded.get(
            "attention_mask",
            (input_ids != (tokenizer.pad_token_id or 0)).long(),
        ).to(device)
        with torch.inference_mode(), _autocast(torch, device):
            output = model(
                input_ids=input_ids,
                attention_mask=attention,
                output_hidden_states=True,
            )
            if output.hidden_states is not None:
                hidden = output.hidden_states[-1]
            else:
                base = model.base_model(
                    input_ids=input_ids, attention_mask=attention
                )
                hidden = getattr(base, "last_hidden_state", base[0])
        scoring = _special_mask(torch, tokenizer, input_ids, attention)
        log_probs = functional.log_softmax(output.logits.float(), dim=-1)
        gathered = log_probs.gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)
        scores = (
            (gathered * scoring.float()).sum(dim=-1)
            / scoring.sum(dim=-1).clamp(min=1)
        )
        pooled = _pool_no_special(torch, hidden, attention)
        pll[batch_indices] = scores.cpu().numpy().astype(np.float32)
        emb[batch_indices] = pooled.cpu().numpy().astype(np.float16)
    return BackendResult(
        pll=pll,
        emb=emb,
        n_scorable=int(scorable.sum()),
        details={"snapshot": str(job.model["revision"])},
    )


def _hf_causal_lm(
    job: ParquetJob,
    sequences: Sequence[str],
    targets: np.ndarray,
    *,
    cache_dir: Path,
    device_name: str,
    batch_size: int,
    offline: bool,
) -> BackendResult:
    torch, device = _torch_and_device(job, device_name)
    try:
        import torch.nn.functional as functional
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise _missing_extra(job, exc) from exc
    snapshot = _snapshot(job, cache_dir, offline=offline)
    trust = bool(job.runtime.get("trust_remote_code", False))
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, trust_remote_code=trust, local_files_only=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    config = AutoConfig.from_pretrained(
        snapshot, trust_remote_code=trust, local_files_only=True
    )
    config.output_hidden_states = True
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = _freeze(
        AutoModelForCausalLM.from_pretrained(
            snapshot,
            config=config,
            trust_remote_code=trust,
            torch_dtype=dtype,
            local_files_only=True,
        ).to(device)
    )

    dimension = int(job.model["embedding_dim"])
    max_length = int(job.runtime["max_length"])
    scorable = _classify(sequences, targets, max_length)
    indices = np.flatnonzero(scorable)
    pll, emb = _empty_result(len(sequences), dimension)
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        encoded = tokenizer(
            [sequences[index] for index in batch_indices],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
            return_attention_mask=True,
            add_special_tokens=True,
        )
        input_ids = encoded["input_ids"].to(device)
        attention = encoded["attention_mask"].to(device)
        with torch.inference_mode(), _autocast(torch, device):
            output = model(
                input_ids=input_ids,
                attention_mask=attention,
                output_hidden_states=True,
            )
        shifted_log_probs = functional.log_softmax(
            output.logits[:, :-1, :].float(), dim=-1
        )
        shifted_targets = input_ids[:, 1:]
        gathered = shifted_log_probs.gather(
            -1, shifted_targets.unsqueeze(-1)
        ).squeeze(-1)
        scoring = _special_mask(
            torch, tokenizer, input_ids, attention
        )[:, 1:]
        scores = (
            (gathered * scoring.float()).sum(dim=-1)
            / scoring.sum(dim=-1).clamp(min=1)
        )
        pooled = _pool_no_special(
            torch, output.hidden_states[-1], attention
        )
        pll[batch_indices] = scores.cpu().numpy().astype(np.float32)
        emb[batch_indices] = pooled.cpu().numpy().astype(np.float16)
    return BackendResult(
        pll=pll,
        emb=emb,
        n_scorable=int(scorable.sum()),
        details={"snapshot": str(job.model["revision"])},
    )


def _esmc(
    job: ParquetJob,
    sequences: Sequence[str],
    targets: np.ndarray,
    *,
    cache_dir: Path,
    device_name: str,
    batch_size: int,
    offline: bool,
) -> BackendResult:
    torch, device = _torch_and_device(job, device_name)
    try:
        import torch.nn.functional as functional
        from esm.models.esmc import ESMC
        from esm.tokenization import get_esmc_model_tokenizers
    except ImportError as exc:
        raise _missing_extra(job, exc) from exc
    snapshot = _snapshot(job, cache_dir, offline=offline)
    candidates = list(snapshot.rglob("esmc_600m_2024_12_v0.pth"))
    if len(candidates) != 1:
        raise RuntimeError(
            f"{job.label}: pinned ESM-C snapshot does not contain exactly one "
            "esmc_600m_2024_12_v0.pth"
        )
    model = ESMC(
        d_model=1152,
        n_heads=18,
        n_layers=36,
        tokenizer=get_esmc_model_tokenizers(),
        use_flash_attn=device.type == "cuda",
    )
    model.load_state_dict(torch.load(candidates[0], map_location="cpu"))
    model = _freeze(model.to(device))
    if device.type == "cuda":
        model = model.to(torch.bfloat16)
    tokenizer = model.tokenizer

    dimension = int(job.model["embedding_dim"])
    max_length = int(job.runtime["max_length"])
    scorable = _classify(sequences, targets, max_length)
    indices = np.flatnonzero(scorable)
    pll, emb = _empty_result(len(sequences), dimension)
    special_ids = {
        value
        for value in (
            tokenizer.pad_token_id,
            tokenizer.cls_token_id,
            tokenizer.eos_token_id,
        )
        if value is not None
    }
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        encoded = tokenizer(
            [sequences[index].upper() for index in batch_indices],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention = encoded["attention_mask"].to(device)
        with torch.inference_mode(), _autocast(torch, device):
            output = model(sequence_tokens=input_ids)
        scoring = attention.bool()
        for token_id in special_ids:
            scoring &= input_ids != token_id
        log_probs = functional.log_softmax(
            output.sequence_logits.float(), dim=-1
        )
        gathered = log_probs.gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)
        scores = (
            (gathered * scoring.float()).sum(dim=-1)
            / scoring.sum(dim=-1).clamp(min=1)
        )
        pooled = _pool_no_special(torch, output.embeddings, attention)
        pll[batch_indices] = scores.cpu().numpy().astype(np.float32)
        emb[batch_indices] = pooled.cpu().numpy().astype(np.float16)
    return BackendResult(
        pll=pll,
        emb=emb,
        n_scorable=int(scorable.sum()),
        details={"snapshot": str(job.model["revision"])},
    )


def _saprot(
    job: ParquetJob,
    sequences: Sequence[str],
    targets: np.ndarray,
    *,
    cache_dir: Path,
    device_name: str,
    batch_size: int,
    offline: bool,
) -> BackendResult:
    torch, device = _torch_and_device(job, device_name)
    try:
        import pandas as pd
        import torch.nn.functional as functional
        from transformers import EsmForMaskedLM, EsmTokenizer
    except ImportError as exc:
        raise _missing_extra(job, exc) from exc
    snapshot = _snapshot(job, cache_dir, offline=offline)
    structure_value = str(job.runtime["structure_path"]).format(
        task=job.task["name"]
    )
    try:
        structure_path = resolve_asset_path(structure_value)
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"{job.label}: SaProt requires row-aligned Foldseek 3Di strings at "
            f"{structure_value}. See DATA.md; sequence-only substitution is not "
            "allowed for the reported feature."
        ) from exc
    structure_frame = pd.read_parquet(structure_path)
    required = {"row_id", "sa_seq"}
    if not required.issubset(structure_frame):
        raise RuntimeError(
            f"{job.label}: structure parquet needs columns {sorted(required)}"
        )
    by_row = dict(
        zip(
            structure_frame["row_id"].astype(int),
            structure_frame["sa_seq"].fillna("").astype(str),
        )
    )
    tokenizer = EsmTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = _freeze(
        EsmForMaskedLM.from_pretrained(
            snapshot,
            torch_dtype=(
                torch.bfloat16 if device.type == "cuda" else torch.float32
            ),
            local_files_only=True,
        ).to(device)
    )
    dimension = int(job.model["embedding_dim"])
    max_length = int(job.runtime["max_length"])
    sa_sequences: list[str] = []
    scorable = np.zeros(len(sequences), dtype=bool)
    n_truncated = 0
    for row, target in enumerate(targets):
        value = by_row.get(row, "")
        if not value or not np.isfinite(target):
            sa_sequences.append("")
            continue
        if len(value) // 2 > max_length - 2:
            value = value[: 2 * (max_length - 2)]
            n_truncated += 1
        sa_sequences.append(value)
        scorable[row] = True

    pll, emb = _empty_result(len(sequences), dimension)
    indices = np.flatnonzero(scorable)
    vocab = tokenizer.get_vocab()
    token_groups = {
        amino_acid: torch.tensor(
            [
                token_id
                for token, token_id in vocab.items()
                if len(token) == 2 and token[0] == amino_acid
            ],
            device=device,
        )
        for amino_acid in sorted(
            {token[0] for token in vocab if len(token) == 2 and token[0].isupper()}
        )
    }
    special_ids = {
        value
        for value in (
            tokenizer.cls_token_id,
            tokenizer.eos_token_id,
            tokenizer.pad_token_id,
            tokenizer.mask_token_id,
            tokenizer.unk_token_id,
        )
        if value is not None
    }
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        encoded = tokenizer(
            [sa_sequences[index] for index in batch_indices],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention = encoded["attention_mask"].to(device)
        with torch.inference_mode(), _autocast(torch, device):
            output = model(
                input_ids=input_ids,
                attention_mask=attention,
                output_hidden_states=True,
            )
        log_probs = functional.log_softmax(output.logits.float(), dim=-1)
        scoring = attention.bool()
        for token_id in special_ids:
            scoring &= input_ids != token_id
        per_position = torch.zeros_like(input_ids, dtype=torch.float32)
        for token_ids in token_groups.values():
            position_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            for token_id in token_ids:
                position_mask |= input_ids == token_id
            if position_mask.any():
                marginalized = torch.logsumexp(
                    log_probs.index_select(-1, token_ids), dim=-1
                )
                per_position = torch.where(
                    position_mask, marginalized, per_position
                )
        scores = (
            (per_position * scoring.float()).sum(dim=-1)
            / scoring.sum(dim=-1).clamp(min=1)
        )
        pooled = _pool_no_special(
            torch, output.hidden_states[-1], attention
        )
        pll[batch_indices] = scores.cpu().numpy().astype(np.float32)
        emb[batch_indices] = pooled.cpu().numpy().astype(np.float16)
    return BackendResult(
        pll=pll,
        emb=emb,
        n_scorable=int(scorable.sum()),
        n_truncated=n_truncated,
        details={
            "snapshot": str(job.model["revision"]),
            "structure_path": structure_value,
        },
    )


def _ntv3(
    job: ParquetJob,
    sequences: Sequence[str],
    targets: np.ndarray,
    *,
    cache_dir: Path,
    device_name: str,
    batch_size: int,
    offline: bool,
) -> BackendResult:
    torch, device = _torch_and_device(job, device_name)
    try:
        import torch.nn.functional as functional
        from transformers import AutoModelForMaskedLM, AutoTokenizer
    except ImportError as exc:
        raise _missing_extra(job, exc) from exc

    code_repo = str(job.runtime["remote_code_model_id"])
    code_revision = str(job.runtime["remote_code_revision"])
    _snapshot(
        job,
        cache_dir,
        offline=offline,
        repo_id=code_repo,
        revision=code_revision,
    )
    load_kwargs = {
        "revision": str(job.model["revision"]),
        "code_revision": code_revision,
        "cache_dir": cache_dir,
        "local_files_only": offline,
        "trust_remote_code": True,
    }
    model_id = str(job.model["model_id"])
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, **load_kwargs)
        model = AutoModelForMaskedLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            **load_kwargs,
        )
    except Exception as exc:
        raise RuntimeError(
            f"{job.label}: NTv3 requires access to both {model_id} and its "
            f"pinned custom-code repository {code_repo}. Original error: {exc}"
        ) from exc
    model = _freeze(model.to(device))
    model.config.output_hidden_states = True
    dimension = int(job.model["embedding_dim"])
    max_length = int(job.runtime["max_length"])
    stripes = int(job.runtime["mask_stripes"])
    scorable = _classify(sequences, targets, max_length)
    indices = np.flatnonzero(scorable)
    pll, emb = _empty_result(len(sequences), dimension)
    mask_id = tokenizer.mask_token_id
    pad_id = tokenizer.pad_token_id or 0
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        encoded = tokenizer(
            [sequences[index].upper() for index in batch_indices],
            padding=True,
            truncation=True,
            max_length=max_length,
            pad_to_multiple_of=int(job.runtime["pad_to_multiple_of"]),
            return_tensors="pt",
            return_attention_mask=True,
        )
        input_ids = encoded["input_ids"].to(device)
        attention = encoded.get(
            "attention_mask", (input_ids != pad_id).long()
        ).to(device)
        scoring = _special_mask(torch, tokenizer, input_ids, attention)
        with torch.inference_mode(), _autocast(torch, device):
            unmasked = model(
                input_ids=input_ids,
                attention_mask=attention,
                output_hidden_states=True,
            )
        hidden = unmasked.hidden_states[-1]
        pooled = _pool_no_special(torch, hidden, attention)
        positions = torch.arange(input_ids.shape[1], device=device)
        per_position = torch.zeros_like(input_ids, dtype=torch.float32)
        filled = torch.zeros_like(input_ids, dtype=torch.bool)
        for stripe_number in range(stripes):
            stripe = (
                (positions % stripes == stripe_number).unsqueeze(0) & scoring
            )
            if not stripe.any():
                continue
            masked = torch.where(
                stripe, torch.full_like(input_ids, mask_id), input_ids
            )
            with torch.inference_mode(), _autocast(torch, device):
                output = model(input_ids=masked, attention_mask=attention)
            log_probs = functional.log_softmax(output.logits.float(), dim=-1)
            gathered = log_probs.gather(
                -1, input_ids.unsqueeze(-1)
            ).squeeze(-1)
            per_position = torch.where(stripe, gathered, per_position)
            filled |= stripe
        scores = per_position.sum(dim=-1) / filled.sum(dim=-1).clamp(min=1)
        pll[batch_indices] = scores.cpu().numpy().astype(np.float32)
        emb[batch_indices] = pooled.cpu().numpy().astype(np.float16)
    return BackendResult(
        pll=pll,
        emb=emb,
        n_scorable=int(scorable.sum()),
        details={
            "snapshot": str(job.model["revision"]),
            "remote_code_model_id": code_repo,
            "remote_code_revision": code_revision,
            "mask_stripes": stripes,
        },
    )


def _smited(
    job: ParquetJob,
    sequences: Sequence[str],
    targets: np.ndarray,
    *,
    cache_dir: Path,
    device_name: str,
    batch_size: int,
    offline: bool,
) -> BackendResult:
    torch, device = _torch_and_device(job, device_name)
    try:
        import torch.nn.functional as functional
        import fast_transformers.masking  # noqa: F401
    except ImportError as exc:
        raise _missing_extra(job, exc) from exc
    snapshot = _snapshot(job, cache_dir, offline=offline)
    inference_root = snapshot / "smi-ted" / "inference"
    if not inference_root.is_dir():
        raise RuntimeError(
            f"{job.label}: pinned SMI-TED snapshot lacks smi-ted/inference"
        )
    sys.path.insert(0, str(inference_root))
    try:
        module = importlib.import_module("smi_ted_light.load")
    finally:
        if sys.path[0] == str(inference_root):
            sys.path.pop(0)
    model = module.load_smi_ted(
        folder=str(snapshot),
        ckpt_filename="smi-ted-Light_40.pt",
        vocab_filename="bert_vocab_curated.txt",
    )
    model = _freeze(model.to(device))
    config_length = int(model.config["max_len"])
    embedding_dim = int(job.model["embedding_dim"])
    max_length = min(int(job.runtime["max_length"]), config_length)
    scorable = _classify(sequences, targets, max_length)
    indices = np.flatnonzero(scorable)
    pll, emb = _empty_result(len(sequences), embedding_dim)
    tokenizer = model.tokenizer
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        encoded = tokenizer(
            [sequences[index] for index in batch_indices],
            padding=True,
            truncation=True,
            max_length=config_length,
            return_tensors="pt",
            add_special_tokens=True,
        )
        input_ids = encoded["input_ids"].to(device)
        attention = encoded["attention_mask"].to(device)
        with torch.inference_mode():
            token_embeddings = model.encoder(input_ids, attention)
            encoded_set = model.decoder.autoencoder.encoder(
                token_embeddings.view(
                    -1, config_length * int(model.config["n_embd"])
                )
            )
            reconstructed = model.decoder.autoencoder.decoder(encoded_set)
            logits = model.decoder.lang_model(
                reconstructed.view(
                    -1, config_length, int(model.config["n_embd"])
                )
            )
        padded_ids = functional.pad(
            input_ids,
            (0, config_length - input_ids.shape[1]),
            value=tokenizer.pad_token_id,
        )
        padded_attention = functional.pad(
            attention, (0, config_length - attention.shape[1]), value=0
        )
        log_probs = functional.log_softmax(logits.float(), dim=-1)
        gathered = log_probs.gather(
            -1, padded_ids.unsqueeze(-1)
        ).squeeze(-1)
        special = (
            (padded_ids == tokenizer.cls_token_id)
            | (padded_ids == tokenizer.sep_token_id)
            | (padded_ids == tokenizer.pad_token_id)
        )
        scoring = padded_attention.bool() & ~special
        scores = (
            (gathered * scoring.float()).sum(dim=-1)
            / scoring.sum(dim=-1).clamp(min=1)
        )
        pll[batch_indices] = scores.cpu().numpy().astype(np.float32)
        emb[batch_indices] = encoded_set.cpu().numpy().astype(np.float16)
    return BackendResult(
        pll=pll,
        emb=emb,
        n_scorable=int(scorable.sum()),
        details={"snapshot": str(job.model["revision"])},
    )


def _evo2(
    job: ParquetJob,
    sequences: Sequence[str],
    targets: np.ndarray,
    *,
    cache_dir: Path,
    device_name: str,
    batch_size: int,
    offline: bool,
) -> BackendResult:
    torch, device = _torch_and_device(job, device_name)
    if device.type != "cuda":
        raise RuntimeError(f"{job.label}: the Evo2 backend requires a CUDA GPU")
    try:
        import torch.nn.functional as functional
        from evo2 import Evo2
        from vortex.model.tokenizer import CharLevelTokenizer
    except ImportError as exc:
        raise _missing_extra(job, exc) from exc
    snapshot = _snapshot(job, cache_dir, offline=offline)
    candidates = [
        path
        for pattern in ("*.pt", "*.ckpt")
        for path in snapshot.rglob(pattern)
        if "1b" in path.name.lower() or "evo2" in path.name.lower()
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            f"{job.label}: expected one Evo2 checkpoint in the pinned snapshot, "
            f"found {len(candidates)}"
        )
    try:
        model = Evo2("evo2_1b_base", local_path=str(candidates[0]))
    except Exception as exc:
        raise RuntimeError(
            f"{job.label}: Evo2 could not initialize. Its CUDA extension stack "
            "must match the host CUDA/PyTorch installation; see DATA.md. "
            f"Original error: {exc}"
        ) from exc
    model.model.eval()
    tokenizer = CharLevelTokenizer(512)
    dimension = int(job.model["embedding_dim"])
    max_length = int(job.runtime["max_length"])
    scorable = _classify(sequences, targets, max_length)
    indices = np.flatnonzero(scorable)
    pll, emb = _empty_result(len(sequences), dimension)
    emb_final = np.full_like(emb, np.nan)
    intermediate_layer = str(job.runtime["intermediate_layer"])
    final_layer = str(job.runtime["final_layer"])
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        token_rows = [
            [0]
            + tokenizer.tokenize(sequences[index].upper())[: max_length - 2]
            + [0]
            for index in batch_indices
        ]
        length = max(map(len, token_rows))
        input_ids = torch.full(
            (len(token_rows), length),
            tokenizer.pad_id,
            dtype=torch.long,
            device=device,
        )
        attention = torch.zeros_like(input_ids)
        for row, values in enumerate(token_rows):
            input_ids[row, : len(values)] = torch.tensor(
                values, dtype=torch.long, device=device
            )
            attention[row, : len(values)] = 1
        with torch.inference_mode(), _autocast(torch, device):
            logits, embeddings = model(
                input_ids,
                return_embeddings=True,
                layer_names=[intermediate_layer, final_layer],
            )
        shifted_log_probs = functional.log_softmax(
            logits[:, :-1, :].float(), dim=-1
        )
        shifted_targets = input_ids[:, 1:]
        gathered = shifted_log_probs.gather(
            -1, shifted_targets.unsqueeze(-1)
        ).squeeze(-1)
        scoring = (
            attention[:, 1:].bool()
            & (shifted_targets != 0)
            & (shifted_targets != tokenizer.pad_id)
        )
        scores = (
            (gathered * scoring.float()).sum(dim=-1)
            / scoring.sum(dim=-1).clamp(min=1)
        )
        pooled_intermediate = _pool_no_special(
            torch, embeddings[intermediate_layer], attention
        )
        pooled_final = _pool_no_special(
            torch, embeddings[final_layer], attention
        )
        pll[batch_indices] = scores.cpu().numpy().astype(np.float32)
        emb[batch_indices] = (
            pooled_intermediate.cpu().numpy().astype(np.float16)
        )
        emb_final[batch_indices] = (
            pooled_final.cpu().numpy().astype(np.float16)
        )
    return BackendResult(
        pll=pll,
        emb=emb,
        n_scorable=int(scorable.sum()),
        extra_columns={"emb_final": emb_final},
        details={
            "snapshot": str(job.model["revision"]),
            "intermediate_layer": intermediate_layer,
            "final_layer": final_layer,
        },
    )


def run_real_backend(
    job: ParquetJob,
    sequences: Sequence[str],
    targets: np.ndarray,
    *,
    cache_dir: Path,
    device_name: str = "auto",
    batch_size: int | None = None,
    offline: bool = False,
) -> BackendResult:
    """Dispatch one job to its declared, pinned model adapter."""
    selected_batch_size = batch_size or int(job.runtime["batch_size"])
    if selected_batch_size < 1:
        raise ValueError("batch size must be positive")
    common = {
        "cache_dir": cache_dir,
        "device_name": device_name,
        "batch_size": selected_batch_size,
        "offline": offline,
    }
    backend = job.runtime["backend"]
    adapters = {
        "esmc": _esmc,
        "hf_causal_lm": _hf_causal_lm,
        "hf_masked_lm": _hf_masked_lm,
        "ntv3_kstripe": _ntv3,
        "saprot": _saprot,
        "smited": _smited,
        "evo2": _evo2,
    }
    try:
        adapter = adapters[str(backend)]
    except KeyError as exc:  # validated before execution
        raise ValueError(f"unsupported backend {backend!r}") from exc
    return adapter(job, sequences, targets, **common)
