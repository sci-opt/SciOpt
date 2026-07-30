"""LLM In-Context Bayesian Optimization optimizer.

Replaces both surrogate and acquisition function with a single LLM call per
BO iteration. The LLM sees the full experimental history (with round
annotations) and the remaining candidate pool, then directly selects the next
candidate to evaluate.

See ``configs/production/qwen_vllm.yaml`` for the frozen local runtime.

No-leakage invariants
---------------------
This baseline is "in-context BO without tools": every BO round is a single
prompt → single response → parsed integer ID. The LLM has no file system,
no shell, no Python execution, no embedding tools, no surrogate scaffolding.
Inference path: render prompt → ``vllm.LLM.generate`` (or HF transformers
``generate``) → parse ``## selected_id ##``.

What the prompt RENDERS:
- The full sorted-by-ID candidate pool: ``(id, sequence)`` only — never any
  fitness/target/label column. Lives in ``self._pool_full`` (set once at
  init, never mutates).
- For OBSERVED rows (round 0 init + previously selected): ``(id, sequence,
  measured fitness)``. Round 0 is summarized to top-K + descriptive stats;
  selection rows 1..K are listed in full append-only order.
- A growing comma-separated ``## Tested IDs`` list so the LLM can
  trivially exclude already-evaluated candidates.
- ``## Progress`` (best-so-far, top-K of selections, spread, n_remaining).

What the prompt NEVER RENDERS:
- The fitness/target/label of any candidate the BO loop has not yet
  labeled.
- ``self._y_min`` / ``self._y_max``. They are used for internal ranking and
  trace diagnostics, and the scalars themselves are not in any prompt section.
- Sequences from outside the post-subsample pool (the LLM only sees the
  2 000 IDs from the active subsample).

Persistent state:
- ``$SCIOPT_RUN_DIR/llm_traces/<run_id>.jsonl`` — per-round prompt +
  response + parse status. The LLM cannot read this back; it's purely a
  post-hoc audit log.

Prefix-cache invariants (load-bearing for vLLM throughput):
- The ``## Pool`` section is rendered identically every round → fully
  stable prefix.
- ``## Initial Screen`` is identical every round → stable prefix.
- ``## Selections`` and ``## Tested IDs`` grow append-only → cache survives.
- ``## Progress`` and ``## Task`` are short and end-of-prompt; cache miss
  on these blocks per round is negligible.
- Normalization uses round-0 observed bounds set once in
  ``_initialize_state`` so observation re-normalization NEVER mutates
  earlier rows of the rendered history.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from sciopt.bo.optimizer import BotorchOptimizer


# Stamped into every trace record. Change this value whenever the rendered
# prompt or selection protocol changes so incompatible runs cannot be pooled.
PROMPT_VERSION = "v2"


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def _build_system_prompt(  # noqa: C901
    prompt_config: Dict[str, Any],
    n_iters: int,
    coverage_aware: bool = True,
    lower_is_better: bool = False,
) -> str:
    """Build the system prompt from task-specific config.

    With ``coverage_aware=True`` the goal is framed as a two-objective
    problem (best-so-far AND top-5 % coverage), which we found is needed to
    keep the LLM from mode-collapsing onto a single high-fitness cluster
    after the first promising round.
    """
    # For minimise tasks the data module negates the target internally, so the
    # optimiser always maximises. The prompt shows the TRUE assay value (see the
    # _sgn transform in the renderers), which means the model must be told the
    # direction explicitly rather than inferring it from the numbers.
    direction = (
        f"\n\n**Direction: LOWER {prompt_config['metric_name']} is better.** The values "
        f"shown below are the true assay measurements on the assay's own scale; "
        f"you are searching for the smallest ones."
        if lower_is_better else ""
    )
    if coverage_aware:
        goal_paragraph = (
            f"Your goal: discover high-performing {prompt_config['sequence_type']} "
            f"variants. We score you on TWO objectives, and both matter:\n"
            f"  1. **Best-so-far** — the single {'lowest' if lower_is_better else 'highest'} {prompt_config['metric_name']} "
            f"you find across all selections.\n"
            f"  2. **Coverage** — how many of the top 5% of the full library "
            f"you discover (top_5_count).\n\n"
            f"Both exploitation (refining within a known high-fitness region) "
            f"and exploration (probing a distinct cluster) can be productive. "
            f"Exploitation is most useful when a high-fitness pattern in your "
            f"selections hasn't been fully mapped yet; exploration is most useful "
            f"when your top selections cluster narrowly and other high-fitness "
            f"regions likely remain undiscovered. Balance the two based on what "
            f"the data suggests. After each selection you will receive the "
            f"measured fitness. You have a budget of {n_iters} rounds."
        )
    else:
        goal_paragraph = (
            f"Your goal: find the {prompt_config['sequence_type']} with the {'lowest' if lower_is_better else 'highest'} "
            f"{prompt_config['metric_name']} by selecting candidates to test one at "
            f"a time. After each selection, you will receive the measured fitness "
            f"value. You have a budget of {n_iters} rounds."
        )

    reasoning_budget = (
        "Reasoning budget guidance: keep your private reasoning concise and "
        "decision-oriented. **Never re-write a candidate's full sequence in "
        "your reasoning — refer to candidates ONLY by their integer ID number.** "
        "The pool is shown above; you can locate any ID instantly. Verbose "
        "sequence enumeration in `<think>` wastes the response budget and risks "
        "truncating before the final `## selected_id ##` block. Aim for ≤2-3 K "
        "tokens of reasoning before committing."
    )

    # Applied to every task so the no-memorization condition is an explicit,
    # auditable part of the protocol rather than something inferred from the
    # absence of dataset names.
    no_memorization = (
        "Ground your reasoning ONLY in the measurements shown below. Do not "
        "draw on memorized knowledge of specific named benchmarks, datasets, "
        "papers, assays, or leaderboards, and do not attempt to identify which "
        "published dataset this is. General domain knowledge about the "
        "chemistry or biology of the molecules involved is expected and "
        "appropriate; recall of this particular library's measured values is "
        "not."
    )

    return (
        f"You are an expert {prompt_config['expert_role']} performing iterative "
        f"experimental optimization.\n\n"
        f"{goal_paragraph}{direction}\n\n"
        f"About this experiment:\n{prompt_config['task_description']}\n\n"
        f"About the data format:\n{prompt_config['representation_guide']}\n\n"
        f"{no_memorization}\n\n"
        f"{reasoning_budget}"
    )


def _compute_mutation_tuple(
    seq: str,
    wt: str,
    variable_positions_0idx: List[int],
) -> str:
    """Encode ``seq`` as a comma-separated mutation tuple relative to ``wt``.

    Standard ProteinGym / FLIP / EvolvePro convention. Format per mutation:
    ``<wt_aa><pos_1idx><mut_aa>`` — e.g. ``V183N``. Only sites that
    DIFFER from WT are emitted; absent sites = WT. A variant identical
    to WT at every variable position returns ``""``; the caller renders
    that as ``(WT)``.

    Example output for a 4-site library at positions 183, 184, 227, 228
    (WT residues V, F, V, S) where the first 3 sites differ but site 4
    matches: ``"V183N,F184L,V227F"``.
    """
    muts: List[str] = []
    for p0 in variable_positions_0idx:
        wt_aa = wt[p0]
        var_aa = seq[p0]
        if var_aa != wt_aa:
            muts.append(f"{wt_aa}{p0 + 1}{var_aa}")
    return ",".join(muts)


def _render_entry_seq(entry: Dict, mutation_encoding: bool) -> str:
    """Render an observed/candidate entry's sequence field.

    With mutation encoding, returns the precomputed ``mutation_tuple`` (empty
    string is rendered as ``(WT)`` so the prompt is unambiguous). Without it,
    returns the raw ``sequence`` field.
    """
    if not mutation_encoding:
        return entry["sequence"]
    mt = entry.get("mutation_tuple", "")
    return mt if mt else "(WT)"


def _summarize_round_0(
    round_0: List[Dict],
    metric_name: str,
    seq_col_name: str,
    top_k: int = 20,
    mutation_encoding: bool = False,
    lower_is_better: bool = False,
) -> List[str]:
    """Render Round 0 (initial screen) as a top-K table + descriptive stats line.

    Round 0 is by construction the bottom-quantile of the library (BO init
    samples below the median). The LLM gains very little from seeing all 200
    low-fitness rows verbatim; it gains everything from the top end of round
    0 (which anchors "what 'good' looks like under the prior") plus a one-line
    distribution summary.

    This preserves the highest-valued initial examples while bounding prompt
    length; the complete initial set still contributes to the summary.

    With ``mutation_encoding=True`` each entry must carry a precomputed
    ``mutation_tuple`` field; the column header switches to "Mutations".
    """
    _sgn = -1.0 if lower_is_better else 1.0
    if not round_0:
        return []
    sorted_round_0 = sorted(round_0, key=lambda o: o["fitness_norm"], reverse=True)
    shown = sorted_round_0[:top_k]
    norms = _sgn * np.array([o["fitness"] for o in round_0], dtype=float)
    col_label = "Mutations" if mutation_encoding else seq_col_name
    out: List[str] = []
    if len(shown) >= len(round_0):
        header = (
            f"## Initial Screen (Round 0 — {len(round_0)} candidates from the "
            f"low-fitness region, sorted by {metric_name})\n"
        )
    else:
        header = (
            f"## Initial Screen (Round 0 — {len(round_0)} candidates from the "
            f"low-fitness region; top-{len(shown)} shown by {metric_name})\n"
        )
    out.append(header)
    out.append(f"| ID | {col_label} | {metric_name} |")
    out.append("|-----|" + "-" * 40 + "|---------|")
    for e in shown:
        out.append(
            f"| {e['id']} | {_render_entry_seq(e, mutation_encoding)} | "
            f"{_sgn * e['fitness']:.4g} |"
        )
    out.append(
        f"\nRound 0 distribution: mean={norms.mean():.3f}, median="
        f"{float(np.median(norms)):.3f}, min={norms.min():.3f}, "
        f"max={norms.max():.3f}, stdev={norms.std():.3f}.\n"
    )
    return out


def _build_library_structure_block(
    wt_sequence: str,
    variable_positions_1idx: List[int],
    wt_at_positions: List[str],
    seq_col_name: str = "Sequence",
) -> List[str]:
    """Render the ``## Library Structure`` block for mutation-encoding mode.

    Decoding-only — no curated structural / functional priors. Declares:
      - the WT parent sequence (shown once, with length)
      - the library-site → (absolute position, WT residue) mapping
      - the per-row mutation notation (``<site_idx><mut_aa>``), with an
        explicit example
      - the WT-identical rendering convention (``(WT)``)

    Reviewers can verify this block is symmetric to the structural metadata
    implicit in any pre-computed FM embedding — no information beyond the
    dataset's library design.
    """
    n_sites = len(variable_positions_1idx)

    # Single-WT DMS mode: every position is "variable", so enumerating the site
    # list would print hundreds of integers for no informational gain (the parent
    # sequence is already shown, and each row's mutation tuple names its own
    # positions). Render a compact description instead.
    if n_sites == len(wt_sequence) and n_sites > 24:
        return [
            "## Library Structure\n",
            f"Parent / wild-type sequence ({len(wt_sequence)} residues): "
            f"{wt_sequence}\n",
            "This is a deep-mutational-scanning library: each variant differs from "
            "the parent above at a small number of positions, and any position may "
            "vary.\n",
            "Mutation notation (standard ProteinGym/FLIP convention): each variant "
            "is encoded as a comma-separated list of `<WT_aa><pos><mut_aa>` entries "
            "— one per position that differs from the parent, with 1-based "
            "positions. Example: `A42G` means the parent's A at position 42 is "
            "replaced by G, and every other position matches the parent. A variant "
            "identical to the parent is rendered as `(WT)`.\n",
        ]

    parent_label = (
        f"{seq_col_name} (parent / WT, {len(wt_sequence)} residues)"
        if seq_col_name.lower().startswith("seq")
        else f"WT ({len(wt_sequence)} residues)"
    )

    # Build a partial-mutation example: first two variable positions
    # mutated, others WT.
    if n_sites >= 2:
        example_aa1 = "A" if wt_at_positions[0] != "A" else "L"
        example_aa2 = "A" if wt_at_positions[1] != "A" else "L"
        example = (
            f"{wt_at_positions[0]}{variable_positions_1idx[0]}{example_aa1},"
            f"{wt_at_positions[1]}{variable_positions_1idx[1]}{example_aa2}"
        )
        other_positions = ", ".join(
            str(p) for p in variable_positions_1idx[2:]
        )
        example_explanation = (
            f"means {wt_at_positions[0]}→{example_aa1} at position "
            f"{variable_positions_1idx[0]} and {wt_at_positions[1]}→"
            f"{example_aa2} at position {variable_positions_1idx[1]}; "
            f"position{'s' if n_sites > 3 else ''} {other_positions} "
            f"match{'es' if n_sites == 3 else ''} WT."
        )
    else:
        example_aa1 = "A" if wt_at_positions[0] != "A" else "L"
        example = f"{wt_at_positions[0]}{variable_positions_1idx[0]}{example_aa1}"
        example_explanation = (
            f"means {wt_at_positions[0]}→{example_aa1} at position "
            f"{variable_positions_1idx[0]}."
        )

    pos_str = ", ".join(str(p) for p in variable_positions_1idx)
    wt_str = ", ".join(wt_at_positions)
    block: List[str] = []
    block.append("## Library Structure\n")
    block.append(f"{parent_label}: {wt_sequence}\n")
    block.append(
        f"This is a {n_sites}-site combinatorial library. Variable "
        f"positions: {pos_str}. WT residues at those positions: {wt_str}.\n"
    )
    block.append(
        "Mutation notation (standard ProteinGym/FLIP convention): each "
        "variant is encoded as a comma-separated list of "
        "`<WT_aa><pos><mut_aa>` entries — ONE entry per site that "
        f"differs from WT. Sites that match WT are omitted. Example: "
        f"`{example}` {example_explanation} A variant identical to WT "
        "at every variable position is rendered as `(WT)`.\n"
    )
    return block


def _build_user_prompt(
    round_num: int,
    n_iters: int,
    observed: List[Dict],
    candidates: List[Dict],
    metric_name: str,
    seq_col_name: str = "Sequence",
    rng: Optional[np.random.RandomState] = None,  # ignored; pool is sorted-stable
    coverage_aware: bool = True,
    top_k_progress: int = 5,
    pool_full: Optional[List[Dict]] = None,
    tested_ids: Optional[set] = None,
    round_0_top_k: int = 20,
    mutation_encoding: bool = False,
    wt_sequence: Optional[str] = None,
    variable_positions_1idx: Optional[List[int]] = None,
    wt_at_positions: Optional[List[str]] = None,
    lower_is_better: bool = False,
) -> str:
    """Build the user prompt with a pool-stable structure for vLLM prefix caching.

    Section order (top → bottom):
      1. ``## Pool`` — the FULL post-subsample candidate pool, sorted by ID,
         shown as ``(id, sequence)``. Identical every round → fully stable
         prefix. Pulled from ``pool_full``; falls back to ``candidates`` for
         back-compat if ``pool_full`` is None.
      2. ``## Initial Screen`` — top-``round_0_top_k`` of the round-0 init
         by fitness + a one-line distribution summary. Stable after round 0.
      3. ``## Selections`` — single measured-value table grown 1 row per
         round; append-only.
      4. ``## Tested IDs`` — comma-separated list, append-only.
      5. ``## Progress`` — best-so-far, top-K of selections, spread, n_remaining.
         Recomputed per round but small.
      6. ``## Task`` — instruction with explicit "do not select tested IDs"
         constraint and the response format.

    ``rng`` is accepted for back-compat but ignored — the pool is rendered in
    sorted-by-ID order, which is what makes the prefix stable across rounds.
    """
    _sgn = -1.0 if lower_is_better else 1.0
    if pool_full is None:
        # Back-compat path: no full pool provided. Use ``candidates`` (the
        # current heldout pool). Section 4 (Tested IDs) is empty in this
        # mode because we can't distinguish tested-but-rendered from
        # never-existed.
        pool_full = list(candidates)
    if tested_ids is None:
        tested_ids = {o["id"] for o in observed if o.get("round", 0) > 0}

    parts: List[str] = []

    # Mutation-mode column label and entry rendering. With mutation
    # encoding the per-row sequence cost drops 10-20× because variants
    # show only the substituted sites relative to WT — standard
    # ProteinGym / FLIP / EvolvePro convention for combinatorial libraries.
    pool_col_label = "Mutations" if mutation_encoding else seq_col_name

    # ── Section 0 (mutation mode only): Library Structure ──
    if mutation_encoding:
        if not (wt_sequence and variable_positions_1idx and wt_at_positions):
            raise ValueError(
                "mutation_encoding=True requires wt_sequence, "
                "variable_positions_1idx, and wt_at_positions to be provided."
            )
        parts.extend(_build_library_structure_block(
            wt_sequence=wt_sequence,
            variable_positions_1idx=variable_positions_1idx,
            wt_at_positions=wt_at_positions,
            seq_col_name=seq_col_name,
        ))

    # ── Section 1: Pool (FULLY STABLE across rounds) ──
    # Pool rows use compact `<id>:<seq_or_tuple>` format (no `| ... |`
    # table delimiters) because the pool is the dominant token cost at
    # 9K-pool scale and table delimiters add ~3 tok/row × N_pool. The
    # information shown (ID + sequence/tuple) is identical to the table
    # form. History sections (Selections, Round 0, Top-K) keep table
    # formatting because they have ≤100 entries — overhead is negligible.
    parts.append(f"## Pool ({len(pool_full)} total candidates, sorted by ID)\n")
    parts.append(
        "All candidates ever shown for this task. Already-tested IDs are "
        "listed in `## Tested IDs` below — DO NOT pick from those.\n"
        f"Format: `<ID>: <{pool_col_label}>` per row.\n"
    )
    for c in pool_full:
        parts.append(f"{c['id']}: {_render_entry_seq(c, mutation_encoding)}")
    parts.append("")

    # ── Section 2: Initial Screen (Round 0 truncated to top-K + summary) ──
    round_0 = [o for o in observed if o.get("round", 0) == 0]
    selections = [o for o in observed if o.get("round", 0) > 0]
    if round_0:
        parts.extend(
            _summarize_round_0(  # lower_is_better forwarded below
                round_0, metric_name, seq_col_name,
                top_k=round_0_top_k,
                mutation_encoding=mutation_encoding,
                lower_is_better=lower_is_better,
)
        )

    # ── Section 3: Selections (Rounds 1..K, append-only) ──
    if selections:
        parts.append(f"## Selections (Rounds 1–{round_num})\n")
        parts.append(f"| Round | ID | {pool_col_label} | {metric_name} |")
        parts.append("|-------|-----|" + "-" * 40 + "|---------|")
        for e in sorted(selections, key=lambda o: o["round"]):
            parts.append(
                f"| {e['round']} | {e['id']} | "
                f"{_render_entry_seq(e, mutation_encoding)} | "
                f"{_sgn * e['fitness']:.4g} |"
            )
        parts.append("")

    # ── Section 4: Tested IDs (append-only) ──
    if tested_ids:
        sorted_tested = sorted(tested_ids)
        parts.append(
            f"## Tested IDs ({len(sorted_tested)} — exclude from your selection)\n"
        )
        parts.append(", ".join(str(i) for i in sorted_tested))
        parts.append("")

    # ── Section 5: Progress Summary ──
    if round_num > 0 and observed:
        best = max(observed, key=lambda o: o["fitness_norm"])
        sel_norms = [_sgn * s["fitness"] for s in selections]
        avg_sel = float(np.mean(sel_norms)) if sel_norms else 0.0
        std_sel = float(np.std(sel_norms)) if len(sel_norms) > 1 else 0.0
        n_remaining = len(pool_full) - len(tested_ids)
        parts.append("## Progress\n")
        parts.append(f"Round: {round_num} / {n_iters}")
        parts.append(f"Untested candidates remaining: {n_remaining}")
        parts.append(
            f"Best {metric_name} so far: {_sgn * best['fitness']:.4g} "
            f"(ID {best['id']}, Round {best['round']})"
        )
        if sel_norms:
            parts.append(
                f"Selections so far: n={len(sel_norms)}, mean={avg_sel:.3f}"
                + (f", stdev={std_sel:.3f}" if coverage_aware else "")
            )
        if coverage_aware and selections:
            top_selected = sorted(
                selections, key=lambda o: o["fitness_norm"], reverse=True
            )[:top_k_progress]
            parts.append(
                f"\nTop-{len(top_selected)} of your selections (sorted by "
                f"{metric_name}). Use these to inform either exploitation "
                f"(refining within these patterns) or exploration (a distinct "
                f"region):\n"
            )
            parts.append(f"| Rank | ID | {pool_col_label} | {metric_name} |")
            parts.append("|------|-----|" + "-" * 40 + "|---------|")
            for rank, e in enumerate(top_selected, 1):
                parts.append(
                    f"| {rank} | {e['id']} | "
                    f"{_render_entry_seq(e, mutation_encoding)} | "
                    f"{_sgn * e['fitness']:.4g} |"
                )
        parts.append("")

    # ── Section 6: Selection Instruction ──
    parts.append("## Task\n")
    if coverage_aware:
        parts.append(
            f"Analyze the patterns in your selections (and the top of Round 0). "
            f"Consider which {seq_col_name.lower()} features correlate with high "
            f"{metric_name}.\n\n"
            f"**Select ONE candidate ID from `## Pool` whose ID is NOT in "
            f"`## Tested IDs`.** That candidate should be:\n"
            f"  1. **Likely high-{metric_name}** — features consistent with your top "
            f"selections.\n"
            f"  2. **A deliberate strategic choice** — either exploitation "
            f"(reinforcing a productive pattern in your top-{top_k_progress} "
            f"selections to refine an under-mapped region) or exploration "
            f"(probing a sequence-distinct region of "
            f"{prompt_config_seq_type(seq_col_name)} space).\n\n"
            f"Choose exploitation when a clear high-fitness pattern is emerging "
            f"and there is room to refine it. Choose exploration when your top "
            f"selections cluster narrowly and additional similar picks would "
            f"yield diminishing returns. Both objectives — best-so-far AND "
            f"top_5_count — benefit from the right balance.\n\n"
            f"Respond in this exact format (the parser is strict — the "
            f"`## selected_id ##` delimiter MUST appear):\n"
            f"## reasoning ##\n"
            f"<your analysis of patterns and rationale for selection>\n"
            f"## diversity_check ##\n"
            f"<one or two sentences: is this pick exploitation (refining a "
            f"region similar to your top-{top_k_progress}) or exploration "
            f"(distinct from those clusters)? Briefly state which strategy "
            f"and why it fits this round.>\n"
            f"## selected_id ##\n"
            f"<integer ID of your chosen candidate (must be in `## Pool` and "
            f"NOT in `## Tested IDs`)>"
        )
    else:
        parts.append(
            f"Analyze the patterns in your selections (and the top of Round 0). "
            f"Consider which {seq_col_name.lower()} features correlate with high "
            f"{metric_name}.\n\n"
            f"**Select ONE candidate ID from `## Pool` whose ID is NOT in "
            f"`## Tested IDs`** that you believe will have the highest "
            f"{metric_name}. Balance exploitation of observed patterns with "
            f"exploration of under-tested regions.\n\n"
            f"Respond in this exact format (the parser is strict — the "
            f"`## selected_id ##` delimiter MUST appear):\n"
            f"## reasoning ##\n"
            f"<your analysis of patterns and rationale for selection>\n"
            f"## selected_id ##\n"
            f"<integer ID of your chosen candidate>"
        )

    return "\n".join(parts)


def prompt_config_seq_type(seq_col_name: str) -> str:
    """Turn ``seq_col_name`` ('Sequence', 'SMILES', 'UTR', 'Procedure') into
    a phrase that reads naturally in the diversity instruction."""
    sc = seq_col_name.lower()
    if "smiles" in sc or "molecule" in sc:
        return "molecular"
    if "procedure" in sc or "reaction" in sc:
        return "reaction"
    if "utr" in sc:
        return "regulatory-element"
    return "sequence"


# ---------------------------------------------------------------------------
# Finalist prompt (chunked tournament final round)
# ---------------------------------------------------------------------------

def _build_finalist_prompt(
    round_num: int,
    n_iters: int,
    observed: List[Dict],
    finalists: List[Dict],
    metric_name: str,
    seq_col_name: str = "Sequence",
    coverage_aware: bool = True,
    top_k_progress: int = 5,
    lower_is_better: bool = False,
) -> str:
    """DEPRECATED — finalist prompt for the chunked-tournament path.

    Kept for back-compat with ``_chunked_select`` (also deprecated). With
    FP8 KV the 2k-pool fits in one prompt at round 100, so the
    chunked-then-finalist tournament is unnecessary and is no longer in
    the active call graph. ``suggest_next_experiments`` routes everything
    to ``_single_select`` regardless of ``chunk_size``.
    """
    _sgn = -1.0 if lower_is_better else 1.0
    parts = []

    # ── Section 1: Experimental Results (same as standard prompt) ──
    parts.append("## Experimental Results\n")
    parts.append(
        f"Below are all tested candidates with their measured {metric_name}. "
        "Results are grouped by round.\n"
    )

    rounds: Dict[int, List[Dict]] = {}
    for obs in observed:
        r = obs["round"]
        rounds.setdefault(r, []).append(obs)

    for r in sorted(rounds.keys()):
        entries = rounds[r]
        if r == 0:
            parts.append(
                f"### Round 0 (Initial Screen — {len(entries)} candidates "
                f"from the low-fitness region)\n"
            )
        else:
            parts.append(f"### Round {r}\n")

        parts.append(f"| ID | {seq_col_name} | {metric_name} |")
        parts.append("|-----|" + "-" * 40 + "|---------|")
        for e in entries:
            parts.append(f"| {e['id']} | {e['sequence']} | {_sgn * e['fitness']:.4g} |")
        parts.append("")

    # ── Section 2: Progress Summary ──
    if round_num > 0:
        selections = [o for o in observed if o["round"] > 0]
        best = max(observed, key=lambda o: o["fitness_norm"])
        sel_norms = [_sgn * s["fitness"] for s in selections]
        avg_sel = float(np.mean(sel_norms)) if sel_norms else 0.0
        std_sel = float(np.std(sel_norms)) if len(sel_norms) > 1 else 0.0
        parts.append("## Progress\n")
        parts.append(f"Round: {round_num} / {n_iters}")
        parts.append(
            f"Best {metric_name} so far: {_sgn * best['fitness']:.4g} "
            f"(ID {best['id']}, Round {best['round']})"
        )
        parts.append(f"Average {metric_name} of your selections: {avg_sel:.4f}")
        if coverage_aware:
            parts.append(
                f"Spread (stdev) of your selections: {std_sel:.4f}  "
                f"— low spread means picks are clustered; high spread means diverse"
            )
            top_selected = sorted(
                selections, key=lambda o: o["fitness_norm"], reverse=True
            )[:top_k_progress]
            if top_selected:
                parts.append(
                    f"\nTop-{len(top_selected)} of your active selections (sorted by "
                    f"{metric_name}):\n"
                )
                parts.append(f"| Rank | ID | {seq_col_name} | {metric_name} |")
                parts.append("|------|-----|" + "-" * 40 + "|---------|")
                for rank, e in enumerate(top_selected, 1):
                    parts.append(
                        f"| {rank} | {e['id']} | {e['sequence']} | {_sgn * e['fitness']:.4g} |"
                    )
        parts.append("")

    # ── Section 3: Finalist Candidates ──
    parts.append(
        f"## Finalist Candidates ({len(finalists)} pre-selected from "
        f"independent evaluations)\n"
    )
    parts.append(f"| ID | {seq_col_name} |")
    parts.append("|-----|" + "-" * 40 + "|")
    for c in finalists:
        parts.append(f"| {c['id']} | {c['sequence']} |")
    parts.append("")

    # ── Section 4: Selection Instruction ──
    parts.append("## Task\n")
    if coverage_aware:
        parts.append(
            f"These {len(finalists)} candidates were each independently selected as "
            f"the most promising from different subsets of the candidate pool. "
            f"Choose ONE that:\n"
            f"  1. **Looks high-{metric_name}** — features consistent with your top selections.\n"
            f"  2. **Extends coverage** — is sequence-distinct from your top-{top_k_progress} "
            f"selections above, exploring a different region of "
            f"{prompt_config_seq_type(seq_col_name)} space rather than refining within an "
            f"already-mapped cluster.\n\n"
            f"The scoring rewards BOTH best-so-far AND top_5_count. If your top "
            f"selections look like one cluster, prefer a finalist from a different "
            f"region even at slightly lower expected fitness.\n\n"
            f"Respond in this exact format:\n"
            f"## reasoning ##\n"
            f"<your analysis>\n"
            f"## diversity_check ##\n"
            f"<one or two sentences: how does your pick differ from your top-"
            f"{top_k_progress} selections? If it doesn't, justify exploitation.>\n"
            f"## selected_id ##\n"
            f"<integer ID of your chosen candidate>"
        )
    else:
        parts.append(
            f"These {len(finalists)} candidates were each independently selected as "
            f"the most promising from different subsets of the candidate pool. "
            f"Carefully analyze each in the context of your experimental results. "
            f"Consider which {seq_col_name.lower()} features correlate with high "
            f"{metric_name}.\n\n"
            f"Select the ONE candidate most likely to have the highest {metric_name}. "
            f"Balance exploitation of observed patterns with exploration of novel "
            f"features.\n\n"
            f"First explain your reasoning in a ## reasoning ## block, "
            f"then output your choice as:\n\n"
            f"## selected_id ##\n"
            f"<integer ID of your chosen candidate>"
        )

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Response parser
# ---------------------------------------------------------------------------

def _parse_selected_id(
    response: str, valid_ids: set
) -> Tuple[Optional[int], str]:
    """Extract selected_id from LLM response, with a status flag.

    Strict parser (F4):
      1. Strip ``<think>...</think>`` blocks (Qwen3.5/3.6 thinking mode).
      2. Strip the ``## diversity_check ##`` block (if present) — its
         contents may legitimately mention IDs of past selections, and
         allowing them to match would silently corrupt the chosen ID.
      3. Require the ``## selected_id ##`` delimiter. Match the FIRST
         integer following it (more robust to trailing prose).
      4. JSON fallback: ``"selected_id": N``.
      5. **No "last integer" fallback.** That fallback caused silent
         random-grade picks when the model rambled.

    Returns
    -------
    (selected_id, status) : (Optional[int], str)
        ``status`` is one of:
        - ``"ok"`` — parsed cleanly and the ID is in ``valid_ids``.
        - ``"out_of_pool"`` — parsed an ID that isn't a current valid
          candidate (already tested, or never in the pool). selected_id
          will be None.
        - ``"no_delimiter"`` — neither ``## selected_id ##`` nor JSON
          format found. selected_id will be None.
        - ``"ambiguous"`` — delimiter found but no integer after it.
          selected_id will be None.
    """
    # Step 1: strip <think>...</think>
    cleaned = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL)
    # Step 2: strip the diversity_check block from end-of-marker up to
    # either ## selected_id ## or end-of-string.
    cleaned = re.sub(
        r"##\s*diversity_check\s*##.*?(?=##\s*selected_id\s*##|\Z)",
        "",
        cleaned,
        flags=re.DOTALL | re.IGNORECASE,
    )

    # Step 3: ## selected_id ## delimiter (preferred path).
    match = re.search(r"##\s*selected_id\s*##\s*(\d+)", cleaned, re.IGNORECASE)
    if match:
        sid = int(match.group(1))
        if sid in valid_ids:
            return sid, "ok"
        return None, "out_of_pool"

    # Step 4: JSON-style fallback.
    match = re.search(r'"selected_id"\s*:\s*(\d+)', cleaned)
    if match:
        sid = int(match.group(1))
        if sid in valid_ids:
            return sid, "ok"
        return None, "out_of_pool"

    # Did we at least see the delimiter (without an integer)? Distinguish
    # "no_delimiter" (model ignored the format) from "ambiguous" (model
    # wrote ## selected_id ## but no integer after it).
    if re.search(r"##\s*selected_id\s*##", cleaned, re.IGNORECASE):
        return None, "ambiguous"
    return None, "no_delimiter"


def _parse_retry_nudge(parse_status: str, valid_ids: set) -> str:
    """Suffix appended to the user prompt when a response failed to parse.

    Kept deliberately content-free: it restates the output contract and, for
    ``out_of_pool``, the eligibility constraint. It supplies no information
    about which candidates are promising, so a retried round carries exactly
    the same task information as a first-attempt round — only the formatting
    instruction is repeated. That is what makes retries fair to include
    alongside first-attempt rounds rather than a second bite at the apple.
    """
    common = (
        "\n\n---\n**RETRY — your previous response could not be parsed.** "
        "Keep your reasoning brief this time and make sure you finish it, "
        "then end your reply with the delimiter on its own line followed by "
        "the integer ID:\n"
        "## selected_id ##\n"
        "<integer ID>\n"
    )
    if parse_status == "out_of_pool":
        return common + (
            f"The ID you gave is not selectable. It must appear in `## Pool` "
            f"and must NOT appear in `## Tested IDs`. There are "
            f"{len(valid_ids)} eligible IDs remaining.\n"
        )
    return common


# ---------------------------------------------------------------------------
# LLM Optimizer
# ---------------------------------------------------------------------------

_MIN_VISIBLE_POOL = 200   # floor on the rendered pool before we force a pick


class _ContextOverflow(RuntimeError):
    """The rendered prompt exceeds the model's context window."""


class LLMOptimizer(BotorchOptimizer):
    """LLM-based In-Context Bayesian Optimization optimizer.

    Each BO iteration: build a fresh single-turn prompt with the full
    experimental history + remaining candidates, call the LLM, parse the
    selected candidate ID.

    Sequences are read directly from the data module's DataFrame — no FM
    tokenizer round-trip required.  Inference uses transformers with
    bfloat16 and device_map="auto".

    Parameters
    ----------
    llm_model_name : str
        HuggingFace model ID for the LLM. Default ``Qwen/Qwen3.6-35B-A3B-FP8``;
        configs may override.
    prompt_config : dict
        Task-specific metadata: ``expert_role``, ``sequence_type``,
        ``metric_name``, ``task_description``, ``representation_guide``.
    backend : {"transformers", "vllm"}
        Inference backend. ``vllm`` enables PagedAttention + continuous
        batching + automatic prefix caching, which is the only practical
        path for 2k-pool prompts at round 100.
    max_model_len : int
        Maximum context length for vLLM (used to size the KV cache).
    kv_cache_dtype : str
        ``"auto"`` (use weight precision), ``"fp8"``/``"fp8_e4m3"``/
        ``"fp8_e5m2"`` (~2× more KV ctx). Only used when ``backend="vllm"``.
    presence_penalty : float
        vLLM-only sampling knob. Qwen3.6 thinking-mode recommends 1.5.
    top_k, top_p : int, float
        Sampling knobs (defaults match Qwen3.6 thinking-mode general).
    tensor_parallel_size : int
        Number of GPUs used by the vLLM engine. The reported runs use one.
    gpu_memory_utilization : float
        Fraction of device memory available to vLLM. The reported runs use
        0.90.
    enable_prefix_caching : bool
        Whether vLLM reuses shared prompt-prefix KV state. Enabled in the
        reported runs.
    trust_remote_code : bool
        Passed explicitly to both supported local inference backends.
    batch_size : int
        Must be 1 (LLM selects one candidate per round).
    max_tokens : int
        Maximum tokens for LLM generation.
    temperature : float
        LLM generation temperature.
    design_space : Tensor, optional
        Passed by ``setup_bo_optimizer()`` but not used directly.
    """

    def __init__(
        self,
        llm_model_name: str = "Qwen/Qwen3.6-35B-A3B-FP8",
        llm_model_revision: str = "95a723d08a9490559dae23d0cff1d9466213d989",
        prompt_config: Optional[Dict[str, Any]] = None,
        backend: str = "transformers",
        max_model_len: int = 262144,
        kv_cache_dtype: str = "auto",
        presence_penalty: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.95,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.90,
        enable_prefix_caching: bool = True,
        trust_remote_code: bool = True,
        batch_size: int = 1,
        max_tokens: int = -1,  # Unlimited; model stops at EOS token
        temperature: float = 1.0,
        design_space: Optional[Tensor] = None,
        n_iters: int = 100,
        chunk_size: int = 0,  # DEPRECATED: chunked tournament; ignored at runtime.
        n_chunks: int = 6,    # DEPRECATED: chunked tournament fan-out.
        coverage_aware: bool = True,   # two-objective framing + top-K + diversity_check
        top_k_progress: int = 5,        # how many top selections to show in Progress section
        round_0_top_k: int = 96,         # how many round-0 init rows to render verbatim;
                                          # default == n_initial so every init candidate is shown
        mutation_encoding: bool = False,  # render variants as mutation tuples vs WT
        library_metadata: Optional[Dict[str, Any]] = None,  # required when mutation_encoding=True
        max_parse_retries: int = 3,  # re-prompts before the uniform-random fallback
        trace_payload_policy: str = "raw",
        state_payload_policy: str = "raw",
        **kwargs,  # absorb extra config keys (e.g. fm_tokenizer_name)
    ):
        self.llm_model_name = llm_model_name
        self.llm_model_revision = llm_model_revision
        self.prompt_config = prompt_config or {}
        self.backend = backend
        if tensor_parallel_size < 1:
            raise ValueError("tensor_parallel_size must be positive")
        if not 0.0 < gpu_memory_utilization <= 1.0:
            raise ValueError(
                "gpu_memory_utilization must be in the interval (0, 1]"
            )
        self.max_model_len = max_model_len
        self.kv_cache_dtype = kv_cache_dtype
        self.presence_penalty = presence_penalty
        self.top_k = top_k
        self.top_p = top_p
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.enable_prefix_caching = enable_prefix_caching
        self.trust_remote_code = trust_remote_code
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.n_iters = n_iters
        self.chunk_size = chunk_size
        self.n_chunks = n_chunks
        self.coverage_aware = coverage_aware
        self.top_k_progress = top_k_progress
        self.round_0_top_k = round_0_top_k
        self.mutation_encoding = mutation_encoding
        self.library_metadata = library_metadata or {}
        self.max_parse_retries = max_parse_retries
        if trace_payload_policy not in {"raw", "hash_only"}:
            raise ValueError(
                "trace_payload_policy must be 'raw' or 'hash_only'"
            )
        if state_payload_policy not in {"raw", "ids_only"}:
            raise ValueError(
                "state_payload_policy must be 'raw' or 'ids_only'"
            )
        self.trace_payload_policy = trace_payload_policy
        self.state_payload_policy = state_payload_policy
        if mutation_encoding and not self.library_metadata.get("auto_consensus"):
            # auto_consensus derives both from the pool at init time (single-WT
            # DMS libraries have no short variable-site list to declare), so the
            # explicit keys are required only for fixed-site combinatorial designs.
            required = ("variable_positions", "wt_at_positions")
            missing = [k for k in required if k not in self.library_metadata]
            if missing:
                raise ValueError(
                    f"mutation_encoding=True requires library_metadata keys "
                    f"{required} (or auto_consensus: true for a single-WT DMS "
                    f"library); missing: {missing}"
                )

        # Mutation-mode state — populated in _initialize_state when
        # mutation_encoding is True; otherwise unused.
        self._wt_sequence: Optional[str] = None
        self._variable_positions_1idx: List[int] = []
        self._wt_at_positions: List[str] = []
        self._mutation_tuples: Dict[int, str] = {}

        # State
        self._bo_iteration = 0
        self._observed: List[Dict] = []
        self._candidates: List[Dict] = []
        # F1: stable full-pool view (sorted by ID). Set once in
        # _initialize_state and NEVER mutated. Distinct from _candidates,
        # which still pops on selection so design_space[cand_idx] alignment
        # with the BO loop's shrinking heldout is preserved.
        self._pool_full: List[Dict] = []
        # F1: tested-ID set; grows append-only as BO labels new candidates.
        self._tested_ids: set = set()
        self._pending_selection: Optional[Dict] = None
        self._last_resolved: Optional[Dict] = None
        self._trace_path_cache: Optional[Path] = None
        self._initialized = False
        self._rng = np.random.RandomState(42)
        self._lower_is_better = False
        self._pool_cap = None   # visible-pool cap after a context overflow

        # Timing attributes retained for optional tracker exporters.
        self._last_train_time = 0.0
        self._last_acq_time = 0.0
        self._last_train_peak_memory = 0.0
        self._last_acq_peak_memory = 0.0
        self._last_update_type = "skip"
        self.surrogate_model = None  # So cli.py skips fit/ metrics

        # Lazy-loaded
        self._llm = None
        self._sampling_params = None  # vLLM only

        # Set by cli.py via set_data_source() before the BO loop starts
        self._data_module = None
        self._input_column = None

    def set_data_source(self, data_module, input_column: str):
        """Provide direct access to raw sequence strings from the DataFrame.

        Called by ``cli.py`` after ``setup_bo_optimizer()`` so the optimizer
        can read sequences directly instead of round-tripping through a
        domain FM tokenizer.
        """
        self._data_module = data_module
        self._input_column = input_column

    def reset_for_new_seed(self, seed: int):
        """Reset BO state for a new seed without reloading the LLM.

        Used by ``scripts/run_llm_multi_seed.py`` to run multiple seeds in
        a single Python process — vLLM weights stay resident on the GPU, so
        we skip 4× weight-load + 4× DeepGEMM warmup per job.

        Clears: BO iteration counter, observed/candidate lists, the stable
        ``_pool_full`` snapshot, ``_tested_ids``, the pending-selection
        bookkeeping, mutation-rendering state, any context-overflow pool cap,
        and the in-process RNG. Re-seeds the RNG so the random fallback
        (parser failure) is reproducible per seed.

        Calls ``self._llm.reset_prefix_cache()`` on the vLLM backend so the
        previous seed's prefix-cache entries don't squat on KV-cache pages.
        Keeps ``self._llm``, ``self._sampling_params``, ``self._llm_tokenizer``.
        """
        self._bo_iteration = 0
        self._observed = []
        self._candidates = []
        self._pool_full = []
        self._tested_ids = set()
        self._pending_selection = None
        self._last_resolved = None
        self._initialized = False
        self._pool_cap = None
        self._wt_sequence = None
        self._variable_positions_1idx = []
        self._wt_at_positions = []
        self._mutation_tuples = {}
        self._lower_is_better = False
        self._last_train_time = 0.0
        self._last_acq_time = 0.0
        self._last_train_peak_memory = 0.0
        self._last_acq_peak_memory = 0.0
        self._last_update_type = "skip"
        if hasattr(self, "_chunked_warned"):
            del self._chunked_warned
        # Must be cleared: a multi-seed runner rewrites ``$SCIOPT_RUN_ID`` per
        # seed, so a cached path from the previous seed
        # would funnel every seed's trace into the first seed's file.
        self._trace_path_cache = None
        self._rng = np.random.RandomState(seed)
        # Optimizer-level seed for any np.random.* sites we may have.
        try:
            np.random.seed(seed)
        except Exception:
            pass
        # Reset vLLM prefix cache so old seed's KV pages don't linger.
        if self.backend == "vllm" and self._llm is not None:
            try:
                self._llm.reset_prefix_cache()
            except Exception as exc:
                print(f"[LLM-ICBO] Warning: reset_prefix_cache failed ({exc}); continuing.")

    def _ensure_llm(self):
        if self._llm is not None:
            return

        if self.backend == "vllm":
            from vllm import LLM, SamplingParams
            print(
                f"[LLM-ICBO] Loading {self.llm_model_name} via vLLM "
                f"(max_model_len={self.max_model_len}, "
                f"kv_cache_dtype={self.kv_cache_dtype})"
            )
            self._llm = LLM(
                model=self.llm_model_name,
                revision=self.llm_model_revision,
                max_model_len=self.max_model_len,
                gpu_memory_utilization=self.gpu_memory_utilization,
                enable_prefix_caching=self.enable_prefix_caching,
                tensor_parallel_size=self.tensor_parallel_size,
                kv_cache_dtype=self.kv_cache_dtype,
                trust_remote_code=self.trust_remote_code,
            )
            self._llm_tokenizer = self._llm.get_tokenizer()
            self._sampling_params = SamplingParams(
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                presence_penalty=self.presence_penalty,
                max_tokens=4096 if self.max_tokens <= 0 else self.max_tokens,
            )
        elif self.backend == "transformers":
            from transformers import AutoModelForCausalLM, AutoTokenizer
            print(f"[LLM-ICBO] Loading {self.llm_model_name} via transformers")
            self._llm_tokenizer = AutoTokenizer.from_pretrained(
                self.llm_model_name,
                revision=self.llm_model_revision,
                trust_remote_code=self.trust_remote_code,
            )
            self._llm = AutoModelForCausalLM.from_pretrained(
                self.llm_model_name,
                revision=self.llm_model_revision,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=self.trust_remote_code,
            )
        else:
            raise ValueError(
                f"Unknown backend {self.backend!r}. Expected 'vllm' or "
                f"'transformers'."
            )

    def _render_chat(self, system_prompt: str, user_prompt: str) -> str:
        """Apply the model's chat template to (system, user) → flat string."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return self._llm_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )

    # Substrings that identify a context-length rejection across backends.
    _CTX_ERRORS = ("context length", "maximum context", "longer than the maximum",
                   "max_model_len", "token limit", "too long", "exceeds")

    def _is_context_error(self, exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(k in msg for k in self._CTX_ERRORS)

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        """Call the LLM and return the response text.

        Raises ``_ContextOverflow`` if the prompt does not fit. The caller
        degrades gracefully rather than letting the exception kill the run: a
        campaign that dies at round 70 loses 70 rounds of usable trajectory,
        which is far worse than one round decided by a forced pick.
        """
        self._ensure_llm()
        prompt = self._render_chat(system_prompt, user_prompt)

        if self.backend == "vllm":
            try:
                outputs = self._llm.generate([prompt], self._sampling_params)
            except Exception as exc:
                if self._is_context_error(exc):
                    raise _ContextOverflow(str(exc)) from exc
                raise
            if not outputs or not outputs[0].outputs:
                raise _ContextOverflow("backend returned no completion")
            return outputs[0].outputs[0].text

        # transformers fallback
        inputs = self._llm_tokenizer(prompt, return_tensors="pt").to(
            self._llm.device
        )
        max_tokens = 4096 if self.max_tokens <= 0 else self.max_tokens
        with torch.no_grad():
            out = self._llm.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=self.temperature,
                do_sample=True,
            )
        return self._llm_tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )

    def _call_llm_batch(self, system_prompt: str, user_prompts: List[str]) -> List[str]:
        """Run multiple prompts through the LLM.

        With ``backend="vllm"`` this is a single batched ``generate`` call so
        chunked-tournament rounds get continuous batching + prefix-cache
        sharing on the system+history prefix. With transformers, falls back
        to sequential calls.
        """
        self._ensure_llm()

        if self.backend == "vllm":
            prompts = [self._render_chat(system_prompt, up) for up in user_prompts]
            outputs = self._llm.generate(prompts, self._sampling_params)
            return [o.outputs[0].text for o in outputs]

        return [self._call_llm(system_prompt, up) for up in user_prompts]

    def _initialize_state(
        self,
        train_x: Tensor,
        train_y: Tensor,
        design_space: Tensor,
    ):
        """Initialize observed/candidate lists from the data module state."""
        # Read sequences directly from the DataFrame
        dm = self._data_module
        col = self._input_column

        # dm.train_indexes and dm.heldout_indices are original DataFrame indices;
        # dm.data uses those as its .loc index, so lookup is order-safe.
        train_indices = np.asarray(dm.train_indexes, dtype=np.int64)
        heldout_indices = np.asarray(dm.heldout_indices, dtype=np.int64)

        train_seqs = dm.data.loc[train_indices, col].tolist()
        heldout_seqs = dm.data.loc[heldout_indices, col].tolist()

        # Fitness normalization from the ROUND-0 INITIAL DESIGN only.
        #
        # These bounds drive internal ranking and normalized trace diagnostics,
        # so they must contain no information the optimiser has not
        # legitimately measured. Using the full pool's min/max would expose
        # the global range through those diagnostic values.
        #
        # The round-0 design is legitimately observed at t=0 and is fixed for
        # the whole run. Later normalized diagnostics may exceed 1.0.
        # dm.maximize=False means the module already negated the target, so the
        # optimiser maximises internally while the prompt shows the true assay value.
        self._lower_is_better = not bool(getattr(dm, "maximize", True))
        init_y = train_y.detach().cpu().reshape(-1).numpy().astype(float)
        self._y_min = float(init_y.min())
        self._y_max = float(init_y.max())
        if self._y_max == self._y_min:
            self._y_max = self._y_min + 1.0

        # Mutation-encoding setup: derive the WT sequence and precompute
        # mutation tuples for all entries before they enter _observed /
        # _candidates / _pool_full. Combinatorial libraries are constant at
        # non-variable positions, so WT is recovered by overwriting the
        # variable positions of any pool sequence with the WT residues from
        # library_metadata. This is robust whether or not the dataset
        # actually contains the WT row.
        if self.mutation_encoding and self.library_metadata.get("auto_consensus"):
            # Single-WT DMS mode. A deep-mutational-scan library is a cloud of
            # near-WT variants rather than a fixed-site combinatorial design, so
            # there is no short `variable_positions` list to declare. Instead we
            # recover WT as the per-position consensus over the pool and treat
            # EVERY position as variable; `_compute_mutation_tuple` then emits
            # only the sites that actually differ.
            #
            # This is what makes long DMS tasks tractable: measured mean distance
            # from consensus is ~1.0 substitutions for the protein DMS libraries,
            # so a row costs ~5 tokens instead of the 300-900 characters of a
            # full sequence -- a 100-500x reduction that brings tasks previously
            # dropped for context budget back into scope.
            all_seqs = train_seqs + heldout_seqs
            lengths = {len(s) for s in all_seqs}
            if len(lengths) != 1:
                raise ValueError(
                    f"auto_consensus mutation encoding requires a fixed sequence "
                    f"length (single-WT DMS); found {len(lengths)} distinct lengths "
                    f"{sorted(lengths)[:5]}. Use explicit library_metadata, or leave "
                    f"mutation_encoding off for mixed-length libraries."
                )
            arr = np.array([list(s) for s in all_seqs], dtype="<U1")
            wt_chars = []
            for j in range(arr.shape[1]):
                vals, counts = np.unique(arr[:, j], return_counts=True)
                wt_chars.append(str(vals[counts.argmax()]))
            self._wt_sequence = "".join(wt_chars)
            self._variable_positions_1idx = list(range(1, len(self._wt_sequence) + 1))
            self._wt_at_positions = wt_chars
            var_positions_0idx = list(range(len(self._wt_sequence)))
            n_mut = (arr != np.array(wt_chars, dtype="<U1")).sum(axis=1)
            print(
                f"[LLM-ICBO] mutation_encoding=auto_consensus: "
                f"WT length {len(self._wt_sequence)} (per-position consensus over "
                f"{len(all_seqs)} pool sequences); mean {n_mut.mean():.2f} "
                f"substitutions/variant (max {int(n_mut.max())})"
            )
        elif self.mutation_encoding:
            self._variable_positions_1idx = list(
                self.library_metadata["variable_positions"]
            )
            self._wt_at_positions = list(self.library_metadata["wt_at_positions"])
            assert len(self._variable_positions_1idx) == len(self._wt_at_positions), (
                "variable_positions and wt_at_positions must have the same length"
            )
            var_positions_0idx = [p - 1 for p in self._variable_positions_1idx]
            seed_seq = (heldout_seqs[0] if heldout_seqs else train_seqs[0])
            wt_chars = list(seed_seq)
            for p0, wt_aa in zip(var_positions_0idx, self._wt_at_positions):
                wt_chars[p0] = wt_aa
            self._wt_sequence = "".join(wt_chars)
            print(
                f"[LLM-ICBO] mutation_encoding=True: "
                f"WT length {len(self._wt_sequence)}, "
                f"{len(var_positions_0idx)} variable positions "
                f"(1-idx {self._variable_positions_1idx}), "
                f"WT residues at those: {self._wt_at_positions}"
            )
        else:
            var_positions_0idx = []

        def _maybe_tuple(seq: str) -> str:
            if not self.mutation_encoding:
                return ""
            return _compute_mutation_tuple(
                seq, self._wt_sequence, var_positions_0idx
            )

        for i, (seq, y) in enumerate(zip(train_seqs, train_y)):
            y_val = y.item()
            mt = _maybe_tuple(seq)
            entry = {
                "id": i,
                "sequence": seq,
                "fitness": y_val,
                "fitness_norm": (y_val - self._y_min) / (self._y_max - self._y_min),
                "round": 0,
            }
            if self.mutation_encoding:
                entry["mutation_tuple"] = mt
                self._mutation_tuples[i] = mt
            self._observed.append(entry)

        # BaseDataModule.setup() returns the heldout pool SORTED BY TRUE LABEL
        # (module.py: `sorted_indices = torch.argsort(self.heldout_y.squeeze())`).
        # The numeric surrogates are indifferent -- they consume heldout_x and
        # never see a row index -- but this optimiser shows the model an integer
        # ID per candidate, so a positional ID would be a monotone function of
        # fitness: an answer key. Permute the ID LABELS from the per-seed RNG.
        #
        # Only the labels move. `self._candidates` keeps its original order,
        # because suggest_next_experiments maps the chosen ID back via
        # `enumerate(self._candidates)` and then indexes `design_space[cand_idx]`,
        # with `.pop(cand_idx)` keeping the two aligned as the pool shrinks.
        # `_pool_full` is built below as sorted-by-ID, so it now renders in
        # permuted order too -- closing the ordering leak as well as the ID one.
        id_offset = len(train_seqs)
        shuffled_ids = id_offset + self._rng.permutation(len(heldout_seqs))
        for j, seq in enumerate(heldout_seqs):
            cid = int(shuffled_ids[j])
            mt = _maybe_tuple(seq)
            cand = {"id": cid, "sequence": seq}
            if self.mutation_encoding:
                cand["mutation_tuple"] = mt
                self._mutation_tuples[cid] = mt
            self._candidates.append(cand)

        # F1: snapshot the FULL pool, sorted by ID, into a stable list that
        # is rendered identically every round. This is the prefix-cache
        # win — never mutate ``_pool_full`` after this point.
        def _pool_entry(c: Dict) -> Dict:
            out = {"id": c["id"], "sequence": c["sequence"]}
            if self.mutation_encoding:
                out["mutation_tuple"] = c["mutation_tuple"]
            return out

        self._pool_full = sorted(
            (_pool_entry(c) for c in self._candidates),
            key=lambda c: c["id"],
        )

        self._initialized = True
        print(
            f"[LLM-ICBO] Initialized: {len(self._observed)} observed, "
            f"{len(self._candidates)} candidates "
            f"(pool_full={len(self._pool_full)}, sorted by ID)"
        )

    def _update_normalization(self):
        """Keep the round-0 normalization bounds fixed.

        ``_initialize_state`` sets ``self._y_min/_y_max`` from the measured
        initial design. Later observations outside those bounds produce
        ``fitness_norm`` outside [0, 1], while prior rows and the cached prompt
        prefix remain unchanged.
        """
        pass

    def suggest_next_experiments(
        self,
        train_x: Tensor,
        train_y: Tensor,
        design_space: Tensor,
        heldout_indices: Optional[Tensor] = None,
    ) -> List[Tensor]:
        """Select the next candidate via LLM in-context reasoning.

        Returns a list with one tensor ``[1, D]`` — the selected candidate.
        """
        self._bo_iteration += 1
        self._last_train_time = 0.0
        self._last_train_peak_memory = 0.0

        # Initialize state on first call
        if not self._initialized:
            self._initialize_state(train_x, train_y, design_space)

        # Resolve the PREVIOUS round's selection against the label the BO loop
        # has since appended to ``train_y``. This MUST happen before both
        # (a) ``_single_select`` renders the prompt, so the LLM sees the result
        # of its last pick, and (b) ``self._pending_selection`` is reassigned
        # below. Doing it after the reassignment pairs round R's candidate with
        # round R-1's fitness — a silent off-by-one that mislabels every row of
        # the rendered ``## Selections`` history. Regression test:
        # tests/test_llm_optimizer_ledger.py.
        resolved = self._resolve_pending_fitness(train_y)
        # Recorded verbatim in this round's trace entry so downstream analysis
        # reads the ledger directly instead of re-parsing the rendered prompt.
        self._last_resolved = (
            None if resolved is None
            else {
                "round": resolved["round"],
                "id": resolved["id"],
                "fitness": resolved["fitness"],
                "fitness_norm": resolved["fitness_norm"],
            }
        )

        acq_start = time.time()
        mem_before = (
            torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        )

        system_prompt = _build_system_prompt(
            self.prompt_config, self.n_iters,
            coverage_aware=self.coverage_aware,
            lower_is_better=self._lower_is_better,
        )
        seq_col = self.prompt_config.get("seq_col_name", "Sequence")
        metric_name = self.prompt_config.get("metric_name", "Fitness")

        # F6: chunked tournament is deprecated — FP8 KV gives ~2.8M-token
        # context, which fits any 2k-pool round-100 prompt. Warn and route
        # to single_select for back-compat.
        if self.chunk_size > 0:
            if not getattr(self, "_chunked_warned", False):
                print(
                    "[LLM-ICBO] WARNING: chunk_size > 0 (chunked tournament) "
                    "is deprecated; running single-prompt selection. With FP8 KV "
                    "the 2k-pool fits at round 100 with massive headroom."
                )
                self._chunked_warned = True

        selected_id = self._single_select(
            system_prompt, seq_col, metric_name,
        )

        # Find the selected candidate in design_space
        cand_idx = next(
            i for i, c in enumerate(self._candidates) if c["id"] == selected_id
        )
        selected_cand = self._candidates[cand_idx]
        selected_tensor = design_space[cand_idx].unsqueeze(0)

        # Remove from candidates (BO-loop alignment with shrinking heldout),
        # but ALSO record in _tested_ids so the prompt's `## Tested IDs`
        # block stays in sync.
        self._candidates.pop(cand_idx)
        self._tested_ids.add(selected_id)

        # Store pending selection (fitness is filled at the TOP of the next
        # call, once the BO loop has appended this candidate's label).
        self._pending_selection = {
            "id": selected_id,
            "sequence": selected_cand["sequence"],
            "round": self._bo_iteration,
        }
        if self.mutation_encoding:
            self._pending_selection["mutation_tuple"] = self._mutation_tuples.get(
                selected_id, ""
            )

        acq_time = time.time() - acq_start
        self._last_acq_time = acq_time
        mem_after = (
            torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        )
        self._last_acq_peak_memory = (mem_after - mem_before) / (1024 * 1024)

        mode_tag = "chunked" if self.chunk_size > 0 else "single"
        print(
            f"[LLM-ICBO] Round {self._bo_iteration}: selected ID {selected_id} "
            f"| pool={len(self._candidates)} | {mode_tag} | {acq_time:.1f}s"
        )

        self._save_state()
        return [selected_tensor]

    # ------------------------------------------------------------------
    # Single-prompt selection (standard LLM-ICBO)
    # ------------------------------------------------------------------

    def _render_user_prompt(self, seq_col: str, metric_name: str) -> str:
        """Render the user prompt, honouring any post-overflow pool cap.

        ``_pool_cap`` is None in the normal case, so the full stable pool is
        shown and vLLM's prefix cache is preserved. After a context overflow we
        show a seeded random subset of the UNTESTED candidates instead: the
        prefix changes (cache is lost for that run) but the trajectory
        continues, which is the trade we want.
        """
        pool = self._pool_full
        if self._pool_cap is not None and len(pool) > self._pool_cap:
            untested = [c for c in pool if c["id"] not in self._tested_ids]
            idx = self._rng.permutation(len(untested))[: self._pool_cap]
            pool = sorted((untested[i] for i in idx), key=lambda c: c["id"])
        return _build_user_prompt(
            round_num=self._bo_iteration,
            n_iters=self.n_iters,
            observed=self._observed,
            candidates=self._candidates,
            metric_name=metric_name,
            seq_col_name=seq_col,
            rng=self._rng,
            coverage_aware=self.coverage_aware,
            top_k_progress=self.top_k_progress,
            pool_full=pool,           # F1: stable full pool view
            tested_ids=self._tested_ids,          # F1: tested-ID set
            round_0_top_k=self.round_0_top_k,    # F3: Round-0 truncation
            mutation_encoding=self.mutation_encoding,
            wt_sequence=self._wt_sequence,
            variable_positions_1idx=self._variable_positions_1idx,
            wt_at_positions=self._wt_at_positions,
            lower_is_better=self._lower_is_better,
        )

    def _single_select(
        self, system_prompt: str, seq_col: str, metric_name: str,
    ) -> int:
        """Standard single-prompt selection over all candidates."""
        user_prompt = self._render_user_prompt(seq_col, metric_name)

        valid_ids = {c["id"] for c in self._candidates}

        # Bounded retries prevent a single malformed or out-of-pool response
        # from immediately turning the round into a uniform random draw.
        attempts: List[Dict[str, Any]] = []
        selected_id = None
        parse_status = "no_delimiter"
        response = ""
        for attempt in range(self.max_parse_retries + 1):
            prompt_i = (
                user_prompt if attempt == 0
                else user_prompt + _parse_retry_nudge(parse_status, valid_ids)
            )
            try:
                response = self._call_llm(system_prompt, prompt_i)
            except _ContextOverflow as exc:
                # Do NOT let this kill the campaign. Shrink the visible pool to
                # a random subset of the untested candidates and re-render; the
                # model still chooses, just from fewer options. Halve on each
                # successive overflow. Only if even a minimal pool overflows do
                # we force a pick, which costs one round instead of the run.
                self._pool_cap = max(
                    _MIN_VISIBLE_POOL,
                    (self._pool_cap or len(self._candidates)) // 2,
                )
                print(
                    f"[LLM-ICBO] round {self._bo_iteration}: context overflow "
                    f"({str(exc)[:70]}); retrying with a {self._pool_cap}-candidate "
                    f"visible pool"
                )
                parse_status = "context_overflow"
                attempts.append({"attempt": attempt, "parse_status": parse_status})
                if self._pool_cap <= _MIN_VISIBLE_POOL and attempt >= 1:
                    break                      # give up rendering; force a pick below
                user_prompt = self._render_user_prompt(seq_col, metric_name)
                continue
            selected_id, parse_status = _parse_selected_id(response, valid_ids)
            attempts.append({"attempt": attempt, "parse_status": parse_status})
            if selected_id is not None:
                break
            print(
                f"[LLM-ICBO] round {self._bo_iteration}: parse_status="
                f"{parse_status!r} on attempt {attempt + 1}/"
                f"{self.max_parse_retries + 1}"
            )

        fallback = selected_id is None
        if fallback:
            selected_id = int(self._rng.choice(sorted(valid_ids)))
            print(
                f"[LLM-ICBO] Warning: round {self._bo_iteration} exhausted "
                f"{self.max_parse_retries + 1} attempts "
                f"(last parse_status={parse_status!r}). "
                f"{'Forced pick after context overflow' if parse_status == 'context_overflow' else 'Random fallback'}"
                f": ID {selected_id}"
            )

        # F4: log parse_status alongside the trace so silent fallbacks are
        # visible in post-hoc analysis. ``random_fallback`` is the field that
        # matters for fairness accounting: ``parse_failure`` only says the first
        # attempt missed, whereas ``random_fallback`` says the round was decided
        # by coin flip rather than by the model.
        self._log_trace(
            self._bo_iteration, system_prompt, user_prompt, response,
            parse_status=parse_status,
            parse_failure=(attempts[0]["parse_status"] != "ok"),
            selected_id=selected_id,
            n_attempts=len(attempts),
            attempts=attempts,
            random_fallback=fallback,
        )

        return selected_id

    # ------------------------------------------------------------------
    # Chunked tournament selection (LLM-ICBO-Chunked)
    # ------------------------------------------------------------------

    def _chunked_select(
        self, system_prompt: str, seq_col: str, metric_name: str,
    ) -> int:
        """DEPRECATED — chunked tournament selection.

        Kept for back-compat / debugging. With FP8 KV the 2k-pool fits in
        one prompt at round 100 with massive headroom, so
        ``suggest_next_experiments`` now routes everything to
        ``_single_select`` regardless of ``chunk_size``. This function is
        only entered if a caller explicitly invokes it.
        """

        # 1. Shuffle candidates for fair chunk assignment this round
        shuffled = list(self._candidates)
        self._rng.shuffle(shuffled)

        # 2. Split into chunks of chunk_size (last chunk may be smaller)
        chunks: List[List[Dict]] = []
        for i in range(0, len(shuffled), self.chunk_size):
            chunks.append(shuffled[i : i + self.chunk_size])

        n_actual_chunks = len(chunks)
        print(
            f"[LLM-ICBO-Chunked] Round {self._bo_iteration}: "
            f"{len(self._candidates)} candidates → {n_actual_chunks} chunks "
            f"(sizes: {[len(c) for c in chunks]})"
        )

        # 3. Build chunk prompts (same structure as standard prompt)
        chunk_user_prompts = []
        for chunk in chunks:
            prompt = _build_user_prompt(
                round_num=self._bo_iteration,
                n_iters=self.n_iters,
                observed=self._observed,
                candidates=chunk,
                metric_name=metric_name,
                seq_col_name=seq_col,
                rng=self._rng,
                coverage_aware=self.coverage_aware,
                top_k_progress=self.top_k_progress,
            )
            chunk_user_prompts.append(prompt)

        # 4. Batch all chunk prompts through vLLM
        chunk_responses = self._call_llm_batch(system_prompt, chunk_user_prompts)

        # 5. Parse each chunk response → chunk winners
        chunk_results = []
        finalists = []
        for ci, (chunk, response) in enumerate(zip(chunks, chunk_responses)):
            valid_ids = {c["id"] for c in chunk}
            winner_id, parse_status = _parse_selected_id(response, valid_ids)

            if winner_id is None:
                winner_id = int(self._rng.choice(list(valid_ids)))
                print(
                    f"[LLM-ICBO-Chunked] Chunk {ci}: parse_status="
                    f"{parse_status!r}, random fallback → ID {winner_id}"
                )

            # Find winner candidate dict
            winner_cand = next(c for c in chunk if c["id"] == winner_id)
            finalists.append(winner_cand)
            chunk_results.append({
                "chunk_id": ci,
                "n_candidates": len(chunk),
                "candidate_ids": [c["id"] for c in chunk],
                "user_prompt": chunk_user_prompts[ci],
                "response": response,
                "parsed_id": winner_id,
            })

        # 6. Build finalist prompt
        finalist_prompt = _build_finalist_prompt(
            round_num=self._bo_iteration,
            n_iters=self.n_iters,
            observed=self._observed,
            finalists=finalists,
            metric_name=metric_name,
            seq_col_name=seq_col,
            coverage_aware=self.coverage_aware,
            top_k_progress=self.top_k_progress,
        )

        # 7. Final LLM call on chunk winners
        final_response = self._call_llm(system_prompt, finalist_prompt)

        finalist_ids = {c["id"] for c in finalists}
        selected_id, parse_status = _parse_selected_id(final_response, finalist_ids)

        if selected_id is None:
            selected_id = int(self._rng.choice(list(finalist_ids)))
            print(
                f"[LLM-ICBO-Chunked] Finalist parse_status={parse_status!r}, "
                f"random fallback → ID {selected_id}"
            )

        # 8. Log full chunked trace
        self._log_chunked_trace(
            round_num=self._bo_iteration,
            system_prompt=system_prompt,
            chunk_results=chunk_results,
            finalist_prompt=finalist_prompt,
            final_response=final_response,
            selected_id=selected_id,
        )

        return selected_id

    def _resolve_pending_fitness(self, train_y: Tensor):
        """Attach the BO loop's label to the PREVIOUS round's selection.

        Called at the top of ``suggest_next_experiments``, before the prompt is
        rendered and before ``_pending_selection`` is reassigned. By then the BO
        loop has appended exactly one label — the one for the candidate this
        optimizer returned last round — so ``train_y[-1]`` belongs to
        ``self._pending_selection``.

        Ordering is load-bearing. Resolving *after* the pending slot is
        reassigned pairs round R's candidate with round R-1's fitness, which
        mislabels every row of the rendered ``## Selections`` table and feeds
        the LLM a shifted history. Guarded by
        ``tests/test_llm_optimizer_ledger.py``.

        On the first call there is no pending selection (round 0 is the initial
        screen, handled in ``_initialize_state``). The final round's selection
        is never resolved — no subsequent call exists to carry its label — so
        downstream consumers see ``n_iters - 1`` resolved selections.

        Returns the resolved entry (or ``None``) so the caller can record it.
        """
        pending = getattr(self, "_pending_selection", None)
        if pending is None:
            return None

        expected = len(self._observed) + 1
        if len(train_y) != expected:
            # Never observed in practice; a mismatch means the BO loop appended
            # a different number of labels than selections we handed it, so the
            # pairing below cannot be trusted. Drop the entry rather than
            # silently mislabel it.
            print(
                f"[LLM-ICBO] WARNING: cannot resolve round {pending['round']} "
                f"selection (ID {pending['id']}): len(train_y)={len(train_y)}, "
                f"expected {expected}. Dropping this observation."
            )
            self._pending_selection = None
            return None

        fitness = train_y[-1].item()
        pending["fitness"] = fitness
        pending["fitness_norm"] = (
            (fitness - self._y_min) / (self._y_max - self._y_min)
        )
        self._observed.append(pending)
        self._update_normalization()
        self._pending_selection = None
        return pending

    def _log_trace(
        self,
        round_num: int,
        system_prompt: str,
        user_prompt: str,
        response: str,
        parse_status: str = "ok",
        parse_failure: bool = False,
        selected_id: Optional[int] = None,
        n_attempts: int = 1,
        attempts: Optional[List[Dict[str, Any]]] = None,
        random_fallback: bool = False,
    ):
        """Append the LLM reasoning trace for this round to a JSONL file.

        F4: ``parse_status`` / ``parse_failure`` / ``random_fallback`` are
        recorded so fallback rounds (out_of_pool / no_delimiter / ambiguous)
        are visible in post-hoc analysis instead of vanishing.

        ``resolved_prev`` carries the PREVIOUS round's (id, fitness) pairing
        straight from the ledger, so analysis never has to recover it by
        re-parsing the rendered ``## Selections`` table.

        Trace path resolution (in priority order):
            1. ``$LLM_ICBO_TRACE_DIR`` if set.
            2. ``$SCIOPT_RUN_DIR/llm_traces``.
            3. ``./.sciopt_runs/llm_traces``.

        The file is opened append-only, so a re-run of an existing
        (task, seed) would concatenate into the previous run's trace and
        produce a file with >n_iters records. ``_trace_path`` moves any
        pre-existing file aside once per process to keep each run's trace
        self-contained.
        """
        trace_path = self._trace_path()
        entry = {
            "round": round_num,
            "parse_status": parse_status,
            "parse_failure": parse_failure,
            "selected_id": selected_id,
            "n_attempts": n_attempts,
            "attempts": attempts or [],
            "random_fallback": random_fallback,
            "resolved_prev": getattr(self, "_last_resolved", None),
            "prompt_version": PROMPT_VERSION,
            "runtime": self._trace_metadata(),
        }
        if self.trace_payload_policy == "raw":
            entry.update(
                {
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "response": response,
                }
            )
        else:
            entry.update(
                {
                    "system_prompt_sha256": hashlib.sha256(
                        system_prompt.encode("utf-8")
                    ).hexdigest(),
                    "system_prompt_bytes": len(
                        system_prompt.encode("utf-8")
                    ),
                    "user_prompt_sha256": hashlib.sha256(
                        user_prompt.encode("utf-8")
                    ).hexdigest(),
                    "user_prompt_bytes": len(user_prompt.encode("utf-8")),
                    "response_sha256": hashlib.sha256(
                        response.encode("utf-8")
                    ).hexdigest(),
                    "response_bytes": len(response.encode("utf-8")),
                    "payload_policy": "hash_only",
                }
            )
        with open(trace_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def _trace_metadata(self) -> Dict[str, Any]:
        """Return local runtime metadata safe to serialize in a trace."""
        return {
            "surface": self.backend,
            "model": self.llm_model_name,
            "model_revision": self.llm_model_revision,
        }

    def _trace_path(self) -> Path:
        """Resolve this run's trace file, rotating any stale file aside once.

        Traces are append-only within a run (one line per round). Without
        rotation, re-running an existing (task, seed) silently concatenates
        into the prior run's file and violates the exact-round-count contract.
        """
        cached = getattr(self, "_trace_path_cache", None)
        if cached is not None:
            return cached

        trace_dir = self._local_trace_dir()
        trace_dir.mkdir(parents=True, exist_ok=True)

        run_name = os.environ.get("SCIOPT_RUN_ID", "local")
        trace_path = trace_dir / f"{run_name}.jsonl"

        if trace_path.exists():
            archive_dir = trace_dir / "superseded"
            archive_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            dest = archive_dir / f"{run_name}.{stamp}.jsonl"
            trace_path.rename(dest)
            print(
                f"[LLM-ICBO] Existing trace moved aside: {trace_path} -> {dest}"
            )

        self._trace_path_cache = trace_path
        return trace_path

    @staticmethod
    def _local_trace_dir() -> Path:
        explicit = os.environ.get("LLM_ICBO_TRACE_DIR")
        if explicit:
            return Path(explicit)
        run_dir = Path(os.environ.get("SCIOPT_RUN_DIR", ".sciopt_runs"))
        return run_dir / "llm_traces"

    def _log_chunked_trace(
        self,
        round_num: int,
        system_prompt: str,
        chunk_results: List[Dict],
        finalist_prompt: str,
        final_response: str,
        selected_id: int,
    ):
        """Append the full chunked tournament trace for this round."""
        trace_dir = self._local_trace_dir()
        trace_dir.mkdir(parents=True, exist_ok=True)

        run_name = os.environ.get("SCIOPT_RUN_ID", "local")
        trace_path = trace_dir / f"{run_name}.jsonl"

        entry = {
            "round": round_num,
            "mode": "chunked",
            "system_prompt": system_prompt,
            "chunks": chunk_results,
            "finalist": {
                "finalist_ids": [cr["parsed_id"] for cr in chunk_results],
                "user_prompt": finalist_prompt,
                "response": final_response,
                "parsed_id": selected_id,
            },
        }
        with open(trace_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def _save_state(self):
        """Write observed.csv and candidates.csv for transparency.

        Filenames are namespaced by ``$SCIOPT_RUN_ID``; a shared
        ``llm_icbo_observed.csv`` was overwritten by every concurrent run
        sharing a run directory, so only the last writer's state survived.
        """
        run_dir = Path(os.environ.get("SCIOPT_RUN_DIR", ".sciopt_runs"))
        out_dir = run_dir / "llm_state"
        out_dir.mkdir(parents=True, exist_ok=True)
        run_name = os.environ.get("SCIOPT_RUN_ID", "local")

        # ID-only state is sufficient for deterministic resume/audit while
        # avoiding a second local copy of the candidate strings.
        obs_fields = ["id", "fitness", "fitness_norm", "round"]
        if self.state_payload_policy == "raw":
            obs_fields.insert(1, "sequence")
            if self.mutation_encoding:
                obs_fields.append("mutation_tuple")
        obs_path = out_dir / f"{run_name}.observed.csv"
        with open(obs_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=obs_fields, extrasaction="ignore")
            writer.writeheader()
            for o in self._observed:
                writer.writerow(o)

        cand_fields = ["id"]
        if self.state_payload_policy == "raw":
            cand_fields.append("sequence")
            if self.mutation_encoding:
                cand_fields.append("mutation_tuple")
        cand_path = out_dir / f"{run_name}.candidates.csv"
        with open(cand_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cand_fields, extrasaction="ignore")
            writer.writeheader()
            for c in self._candidates:
                writer.writerow(c)
