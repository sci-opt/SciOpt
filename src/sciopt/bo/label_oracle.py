"""Append-only audit log for label reveals in the LLM-ICBO arms.

WHAT THIS IS, AND IS NOT. With tools disabled the model has no filesystem and
no retrieval, so it cannot reach the target column no matter what it emits.
The label discipline is therefore enforced by construction, not by this
module -- this is **instrumentation, not a security boundary**, and it should
not be described as one.

What it buys is auditability. An auditor asking "how do you know the model
never saw an unmeasured label?" gets a concrete artifact: one line per reveal,
exactly ``n_iters`` lines per seed, each carrying the round and the committed
candidate ID. Cross-checking that against the run's trace (same ID, same
round) turns an assertion into a check someone else can rerun.

The two guards below (unknown ID, double reveal) exist to catch a harness bug
-- a round that reveals a label for a candidate it never committed, or twice
for one round -- not to constrain the model.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Optional


class LabelOracleError(RuntimeError):
    """Raised when a reveal violates the commit-then-reveal invariant."""


class LabelOracle:
    """Single chokepoint through which measured fitness values are recorded.

    Parameters
    ----------
    log_path : path-like or None
        Where to append the JSONL record. ``None`` disables logging entirely
        (the guards still run), which is what the unit tests use.
    run_id : str
        Identifier written on every line so logs from concurrent seeds stay
        separable if they are ever concatenated.
    """

    def __init__(self, log_path: Optional[os.PathLike] = None, run_id: str = ""):
        self.log_path = Path(log_path) if log_path else None
        self.run_id = run_id
        self._seen_rounds: set[int] = set()
        self._lock = threading.Lock()
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def reveal(self, round_n: int, committed_id: int, value: float,
               valid_ids: Optional[set] = None) -> float:
        """Record the label for the candidate committed this round.

        Returns ``value`` unchanged so call sites can wrap an existing lookup
        without restructuring. Raises rather than warning: a violation here
        means the harness is wrong, and a warning in a 100-round loop scrolls
        past unnoticed.
        """
        with self._lock:
            if valid_ids is not None and committed_id not in valid_ids:
                raise LabelOracleError(
                    f"round {round_n}: refusing to reveal a label for ID {committed_id}, "
                    f"which was not in this round's candidate pool")
            if round_n in self._seen_rounds:
                raise LabelOracleError(
                    f"round {round_n}: label already revealed once; a second reveal "
                    f"means the loop double-scored a round")
            self._seen_rounds.add(round_n)
            if self.log_path is not None:
                rec = {"run_id": self.run_id, "round": int(round_n),
                       "selected_id": int(committed_id), "value": float(value)}
                with self.log_path.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
        return value

    @property
    def n_reveals(self) -> int:
        return len(self._seen_rounds)


def verify_log(log_path: os.PathLike, expected_rounds: int) -> dict:
    """Post-hoc check of a completed run's oracle log.

    Returns a dict with ``ok`` plus the specific failures, so the caller can
    print them rather than getting a bare False.
    """
    p = Path(log_path)
    problems = []
    if not p.exists():
        return {"ok": False, "problems": [f"missing log: {p}"], "n": 0}
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    rounds = [r["round"] for r in rows]
    if len(rows) != expected_rounds:
        problems.append(f"{len(rows)} reveals, expected {expected_rounds}")
    if len(set(rounds)) != len(rounds):
        dupes = sorted({r for r in rounds if rounds.count(r) > 1})
        problems.append(f"duplicate rounds: {dupes}")
    return {"ok": not problems, "problems": problems, "n": len(rows)}
