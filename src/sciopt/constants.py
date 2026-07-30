"""Model metadata for the eight foundation-model options in the paper."""

from typing import Dict


HF_CUSTOM_CODE_REVISIONS: Dict[str, str] = {
    "InstaDeepAI/NTv3_650M_pre": "5e6050bed864a5a8fb32481096bf555495316b31",
}


MODEL_EMBEDDING_SIZES: Dict[str, int] = {
    "biohub/esmc-600m-2024-12": 1152,
    "ChemFM/ChemFM-1B": 2048,
    "multimolecule/rnafm": 640,
    "InstaDeepAI/NTv3_650M_pre": 1536,
    "westlake-repl/SaProt_650M_AF2": 1280,
    "ibm-research/materials.smi-ted": 768,
    "multimolecule/rinalmo-giga": 1280,
    "arcinstitute/evo2_1b_base": 1920,
}


POOLING_METHODS: Dict[str, str] = {
    model_id: "average_no_special" for model_id in MODEL_EMBEDDING_SIZES
}


NTV3_MODELS: Dict[str, Dict] = {
    "InstaDeepAI/NTv3_650M_pre": {
        "hidden_dim": 1024,
        "params": "0.7B",
        "description": "Primary DNA foundation model",
    },
}


ALLOWED_CLASS_PATH_PREFIXES = (
    "sciopt.",
    "botorch.",
    "gpytorch.",
    "torch.",
)


def get_hf_load_kwargs(model_name: str) -> Dict:
    """Return immutable, least-privilege Hugging Face loading arguments."""
    revision = HF_CUSTOM_CODE_REVISIONS.get(model_name)
    if revision is None:
        return {"trust_remote_code": False}
    return {"trust_remote_code": True, "revision": revision}


def get_embedding_size(model_name: str) -> int:
    """Return the declared output dimension for a paper foundation model."""
    try:
        return MODEL_EMBEDDING_SIZES[model_name]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported foundation model {model_name!r}; "
            f"choose from {sorted(MODEL_EMBEDDING_SIZES)}"
        ) from exc


def get_pooling_method(model_name: str) -> str:
    """Return the paper pooling rule for a foundation model."""
    try:
        return POOLING_METHODS[model_name]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported foundation model {model_name!r}; "
            f"choose from {sorted(POOLING_METHODS)}"
        ) from exc
