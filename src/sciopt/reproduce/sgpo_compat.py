"""Compatibility shims for the frozen SGPO snapshot on current dependencies."""

from __future__ import annotations

import importlib.machinery
import sys
import types


def _get_gp_samples_stub(*args, **kwargs):
    raise NotImplementedError("SGPO's retired GP-classifier path is not included in SciOpt")


def install() -> None:
    try:
        import botorch.utils  # noqa: F401
        if "botorch.utils.gp_sampling" not in sys.modules:
            module = types.ModuleType("botorch.utils.gp_sampling")
            module.__spec__ = importlib.machinery.ModuleSpec(module.__name__, loader=None)
            module.get_gp_samples = _get_gp_samples_stub
            sys.modules[module.__name__] = module
    except Exception:
        pass

    try:
        import torch
    except Exception:
        return
    if getattr(torch.load, "_sciopt_sgpo_patched", False):
        return
    original = torch.load

    def patched_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return original(*args, **kwargs)

    patched_load._sciopt_sgpo_patched = True
    torch.load = patched_load


install()
