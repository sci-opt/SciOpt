"""Load SciOpt's SGPO compatibility layer in multiprocessing workers."""

import os

if os.environ.get("SCIOPT_SGPO_SHIMS") == "1":
    from sciopt.reproduce import sgpo_compat, sgpo_flash_attn  # noqa: F401
