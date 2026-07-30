"""Install a minimal PyTorch fallback for the two FlashAttention calls used by SGPO."""

from __future__ import annotations

import importlib.machinery
import sys
import types

import torch
import torch.nn.functional as functional


def _module(name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    return module


def _rotate_half(value: torch.Tensor) -> torch.Tensor:
    first, second = value.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rotary_emb_qkv_(qkv, cos, sin):
    cos = torch.cat([cos, cos], dim=-1)[None, :, None, :]
    sin = torch.cat([sin, sin], dim=-1)[None, :, None, :]
    qkv[:, :, 0] = qkv[:, :, 0] * cos + _rotate_half(qkv[:, :, 0]) * sin
    qkv[:, :, 1] = qkv[:, :, 1] * cos + _rotate_half(qkv[:, :, 1]) * sin
    return qkv


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen, dropout_p, causal=False, **kwargs):
    del cu_seqlens, kwargs
    total, packed, heads, dimension = qkv.shape
    if packed != 3 or total % max_seqlen:
        raise ValueError("SciOpt's SGPO fallback requires uniform packed QKV batches")
    batch = total // max_seqlen
    qkv = qkv.view(batch, max_seqlen, 3, heads, dimension)
    query, key, value = (qkv[:, :, index].transpose(1, 2) for index in range(3))
    result = functional.scaled_dot_product_attention(
        query,
        key,
        value,
        dropout_p=dropout_p if query.is_cuda else 0.0,
        is_causal=causal,
    )
    return result.transpose(1, 2).contiguous().view(total, heads, dimension)


def install() -> None:
    try:
        import flash_attn  # noqa: F401
        return
    except ImportError:
        pass
    root = _module("flash_attn")
    root._is_sciopt_fallback = True
    layers = _module("flash_attn.layers")
    rotary = _module("flash_attn.layers.rotary")
    interface = _module("flash_attn.flash_attn_interface")
    rotary.apply_rotary_emb_qkv_ = apply_rotary_emb_qkv_
    interface.flash_attn_varlen_qkvpacked_func = flash_attn_varlen_qkvpacked_func
    layers.rotary = rotary
    root.layers = layers
    root.flash_attn_interface = interface
    sys.modules.update({
        "flash_attn": root,
        "flash_attn.layers": layers,
        "flash_attn.layers.rotary": rotary,
        "flash_attn.flash_attn_interface": interface,
    })


install()
