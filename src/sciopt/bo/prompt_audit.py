"""Assertions that the rendered ICBO prompt leaks no unmeasured label.

This is the check that actually matters. Disabling tools removes the model's
ability to *fetch* a label; it does nothing about a prompt builder that
accidentally renders one. Only this audit covers that, and it can be rerun
against a saved prompt.

The invariant is narrow and deliberate:

    a fitness value may appear in the prompt only for a candidate that has
    already been selected in an earlier round

Values legitimately DO appear for measured points -- the Round-0 summary and
the ``## Selections`` table are the BO history, and stripping them would stop
this being BO at all. The Qwen arm renders the identical sections, so the
audit is about the boundary, not about the presence of numbers.

Everything here raises rather than warns. In a 100-round loop a warning
scrolls past; a raise stops the run while the prompt is still on disk.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Sequence

# `## Pool` rows are emitted by llm_optimizer as `<id>: <seq_or_tuple>`. A `|`
# would mean a markdown table crept in, which is how a value column would most
# plausibly arrive.
_POOL_ROW = re.compile(r"^\d+:\s*\S")


class PromptAuditError(AssertionError):
    """Raised when a rendered prompt violates the label boundary."""


def _value_variants(value: float) -> List[str]:
    """Render a float the several ways the prompt builder might format it.

    A single `f"{v}"` check would miss `.4g` rounding, which is what the
    Selections table actually uses -- so the audit has to look for the
    formatted forms, not just the repr.
    """
    out = set()
    for v in (value, -value):
        out.update({f"{v:.4g}", f"{v:.3f}", f"{v:.4f}", f"{v:.6g}", repr(float(v))})
    # Drop degenerate strings that would match everything.
    return [s for s in out if len(s.strip("-0.")) >= 2]


def assert_pool_section_unlabeled(prompt: str) -> None:
    """The `## Pool` block must be `<id>: <sequence>` rows and nothing else."""
    lines = prompt.splitlines()
    try:
        start = next(i for i, l in enumerate(lines) if l.startswith("## Pool"))
    except StopIteration:
        raise PromptAuditError("no '## Pool' section found -- prompt structure changed")
    body = []
    for l in lines[start + 1:]:
        if l.startswith("## "):
            break
        body.append(l)
    rows = [l for l in body if _POOL_ROW.match(l.strip())]
    if not rows:
        raise PromptAuditError("'## Pool' section contains no candidate rows")
    bad = [l for l in rows if "|" in l]
    if bad:
        raise PromptAuditError(
            f"{len(bad)} '## Pool' row(s) contain '|', which suggests a value column "
            f"was added to the candidate pool. First: {bad[0][:120]!r}")

    # The decisive check, and the one to trust: a fitness value is a signed
    # decimal, and the pool block must contain none. Unlike matching against
    # known values this cannot collide -- `.4g` rounding makes many distinct
    # dataset rows share one string, so value-matching over-reports while this
    # is exact. Sequence text (SMILES, amino acids, mutation tuples) carries no
    # signed decimals, so a hit here is a genuine regression.
    with_decimals = [l for l in rows
                     if re.search(r"(?<![\w.])-?\d+\.\d+(?![\w.])", l)]
    if with_decimals:
        raise PromptAuditError(
            f"{len(with_decimals)} '## Pool' row(s) contain a decimal number, i.e. a "
            f"fitness value reached the unmeasured candidate pool. "
            f"First: {with_decimals[0][:120]!r}")


def assert_no_unmeasured_labels(
    prompt: str,
    unmeasured_values: Iterable[float],
    *,
    sample_limit: Optional[int] = 400,
) -> None:
    """No unmeasured candidate's fitness may appear anywhere in the prompt.

    ``sample_limit`` bounds the scan on very large pools -- checking 10,000
    values against an 800 KB prompt is O(n*m) and would dominate round time.
    The sample is taken deterministically (evenly spaced) so a regression is
    reproducible rather than flaky; pass ``None`` in the smoke to check all.
    """
    vals = list(unmeasured_values)
    if sample_limit is not None and len(vals) > sample_limit:
        step = len(vals) / float(sample_limit)
        vals = [vals[int(i * step)] for i in range(sample_limit)]
    # Bare substring matching produces false positives: "-3.477" occurs inside
    # "-3.4771", and .4g collapses many distinct values onto one string. A
    # numeric-boundary match (not preceded/followed by a digit or dot) keeps
    # the check honest -- an audit that cries wolf is one people switch off.
    hits = []
    for v in vals:
        for s in _value_variants(v):
            if re.search(rf"(?<![\d.]){re.escape(s)}(?![\d.])", prompt):
                hits.append((v, s))
                break
    if hits:
        raise PromptAuditError(
            f"{len(hits)} unmeasured candidate value(s) appear in the prompt; "
            f"the pool must carry sequences only. First: value={hits[0][0]!r} "
            f"rendered as {hits[0][1]!r}")


def assert_no_dataset_paths(prompt: str, paths: Sequence[str]) -> None:
    """The prompt must not hand the model a path it could ask to be read.

    With tools off this cannot be acted on, but a path in the prompt is a
    latent hazard the moment someone enables a tool -- and its presence means
    the builder is passing filesystem state into the context.
    """
    found = [p for p in paths if p and p in prompt]
    if found:
        raise PromptAuditError(f"dataset path(s) leaked into the prompt: {found}")


def assert_tools_disabled(cmd: Sequence[str], *,
                          require_denied: Sequence[str] = ("WebSearch", "WebFetch",
                                                           "Bash", "Read")) -> None:
    """The resolved CLI invocation must grant the model no tools at all.

    Checks the actual argv rather than the config, so a flag renamed upstream
    fails here instead of silently running a tool-enabled comparison. Gate 1 of
    the smoke found exactly that: the installed CLI has no ``--max-turns``.

    Because there is no turn cap, the single-turn property rests entirely on
    granting zero tools -- with nothing to call, the model answers in one turn.
    That makes the deny-list load-bearing rather than belt-and-braces, so this
    additionally requires the retrieval and filesystem tools to be named
    explicitly instead of merely trusting an empty allow-list.
    """
    argv = list(cmd)
    allow_flags = ("--allowedTools", "--allowed-tools")
    deny_flags = ("--disallowedTools", "--disallowed-tools")

    def _values_after(flags) -> List[str]:
        """Collect variadic values following any of `flags` until the next flag."""
        out: List[str] = []
        i = 0
        while i < len(argv):
            if argv[i] in flags:
                j = i + 1
                while j < len(argv) and not argv[j].startswith("--"):
                    out.append(argv[j])
                    j += 1
                i = j
            else:
                i += 1
        return out

    granted = [a for a in _values_after(allow_flags) if a.strip()]
    if granted:
        raise PromptAuditError(f"tools granted to the model: {granted}")

    denied = set(_values_after(deny_flags))
    if not denied:
        raise PromptAuditError(
            "no --disallowedTools present; with no turn cap on this CLI the "
            "single-turn/no-retrieval property depends on the deny-list")
    missing = [t for t in require_denied if t not in denied]
    if missing:
        raise PromptAuditError(
            f"deny-list does not cover {missing}; retrieval/filesystem tools must be "
            f"named explicitly (denied: {sorted(denied)})")


def audit_round(
    *,
    prompt: str,
    unmeasured_values: Iterable[float],
    dataset_paths: Sequence[str] = (),
    cmd: Optional[Sequence[str]] = None,
    full_scan: bool = False,
) -> Dict[str, str]:
    """Run every check. Returns a summary dict for logging when all pass."""
    assert_pool_section_unlabeled(prompt)
    assert_no_unmeasured_labels(
        prompt, unmeasured_values, sample_limit=None if full_scan else 400)
    assert_no_dataset_paths(prompt, dataset_paths)
    if cmd is not None:
        assert_tools_disabled(cmd)
    return {"pool_unlabeled": "ok", "no_unmeasured_labels": "ok",
            "no_dataset_paths": "ok", "tools_disabled": "ok" if cmd else "skipped"}
