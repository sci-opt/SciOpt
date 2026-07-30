#!/usr/bin/env python3
"""Run one frozen LLM task across ordered seeds with one resident optimizer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from sciopt.cli import run_simulations_reusing_optimizer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument("--run-id", action="append", required=True)
    parser.add_argument("--output", type=Path, action="append", required=True)
    args = parser.parse_args()
    aligned = len(args.seed) == len(args.run_id) == len(args.output)
    unique = (
        len(args.seed) == len(set(args.seed))
        and len(args.run_id) == len(set(args.run_id))
        and len(args.output) == len(set(args.output))
    )
    if not aligned or not unique:
        parser.error(
            "--seed, --run-id, and --output must be unique one-to-one lists"
        )
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    def write_result(index: int, result: dict) -> None:
        output = args.output[index]
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".part")
        temporary.write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(output)
        print(
            f"completed seed {args.seed[index]} "
            f"({result['completed_rounds']} rounds)",
            flush=True,
        )

    run_simulations_reusing_optimizer(
        config,
        seeds=args.seed,
        run_ids=args.run_id,
        result_callback=write_result,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
