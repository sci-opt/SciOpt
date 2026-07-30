#!/usr/bin/env python3
"""Rebuild the claim-scoped offline evidence from shipped primary results."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ROOT / "results" / "primary"
TABLES = ROOT / "evidence" / "tables"
NBSF = "bo/normalized_best_so_far"
TOP5 = "bo/top_5%_count"
SEEDS = (1, 2, 3, 4, 5)
MODALITIES = ("protein", "chemistry", "rna", "dna")
SCOPES = ("aggregate", *MODALITIES)
NEURAL = ("vbll", "mlp_ensemble", "mlp_argmax")
NEURAL_PAIRS = (
    ("vbll", "mlp_ensemble"),
    ("vbll", "mlp_argmax"),
    ("mlp_ensemble", "mlp_argmax"),
)
COMPARATORS = (
    "gp",
    "linear_argmax",
    "rf_argmax",
    "rf_logei",
    "random",
    "zero_shot",
)
METHOD_MAP = {
    "random": "random",
    "zero_shot": "zero_shot",
    "rf_greedy": "rf_argmax",
    "linear_greedy": "linear_argmax",
    "mlp_greedy": "mlp_argmax",
    "rf_logei": "rf_logei",
    "gp_logei": "gp",
    "mlp_ensemble": "mlp_ensemble",
    "vbll": "vbll",
}
DISPLAY = {
    "vbll": "VBLL",
    "mlp_ensemble": "MLP Ensemble",
    "mlp_argmax": "MLP Greedy",
    "gp": "GP",
    "linear_argmax": "Linear Greedy",
    "rf_argmax": "RF Greedy",
    "rf_logei": "RF LogEI",
    "random": "Random",
    "zero_shot": "Zero-Shot",
}
RECOVERY_DISPLAY_METHODS = (
    "mlp_ensemble",
    "mlp_argmax",
    "vbll",
    "linear_argmax",
    "gp",
    "rf_argmax",
    "zero_shot",
    "random",
)
N_PERMUTATIONS = 200_000
SIGN_SEED = 28_279
N_BOOTSTRAPS = 50_000
BOOTSTRAP_SEED = 26_282_79
SECONDARY_BOOTSTRAP_SEED = 911_28279
N_HIERARCHICAL_BOOTSTRAPS = 50_000
HIERARCHICAL_BOOTSTRAP_SEED = 7_211_529


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(frame: pd.DataFrame, name: str) -> Path:
    path = TABLES / name
    frame.to_csv(path, index=False, float_format="%.15g")
    return path


def _pool_hash(frame: pd.DataFrame, input_columns: list[str]) -> str:
    values = frame[input_columns].astype("string").fillna("<NA>")
    records = sorted(
        "\x1f".join(str(value) for value in row)
        for row in values.itertuples(index=False, name=None)
    )
    digest = hashlib.sha256()
    for record in records:
        encoded = record.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def rebuild_task_pool_metadata() -> Path:
    cohort = yaml.safe_load(
        (ROOT / "configs/paper/cohort.yaml").read_text(encoding="utf-8")
    )
    rows = []
    for task in cohort["tasks"]:
        name = task["name"]
        modality = task["modality"]
        config_path = (
            ROOT / "configs/paper/tasks" / modality / f"{name}.yaml"
        )
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        args = config["data"]["init_args"]
        data_path = ROOT / args["data_path"]
        input_value = args.get("input_column", "input")
        input_columns = (
            list(input_value)
            if isinstance(input_value, list)
            else [input_value]
        )
        target = args.get("target_column", "target")
        frame = pd.read_csv(data_path, low_memory=False)
        required = [*input_columns, target]
        absent = [column for column in required if column not in frame.columns]
        if absent:
            raise ValueError(f"{name}: bundled pool lacks columns {absent}")
        raw_rows = len(frame)
        clean = frame.dropna(subset=required).copy()
        nan_rows_removed = raw_rows - len(clean)
        clean = clean.drop_duplicates(
            subset=input_columns, keep="first"
        ).reset_index(drop=True)
        duplicate_rows_removed = raw_rows - nan_rows_removed - len(clean)
        objective = pd.to_numeric(clean[target], errors="raise").to_numpy()
        values = torch.as_tensor(objective, dtype=torch.float32)
        maximize = bool(args.get("maximize", True))
        if not maximize:
            values = -values
        threshold = torch.quantile(values, 0.95)
        rows.append(
            {
                "task": name,
                "modality": modality,
                "source_config": str(config_path.relative_to(ROOT)),
                "data_path": str(data_path.relative_to(ROOT)),
                "input_column": "|".join(input_columns),
                "target_column": target,
                "maximize": maximize,
                "raw_rows": raw_rows,
                "nan_rows_removed": nan_rows_removed,
                "duplicate_rows_removed": duplicate_rows_removed,
                "n_pool": len(clean),
                "quantile_method": "torch.float32.linear",
                "q95_threshold_transformed": float(threshold.item()),
                "top5_available": int((values >= threshold).sum().item()),
                "top5_nominal_round": max(1, round(0.05 * len(clean))),
                "pool_sha256": _pool_hash(clean, input_columns),
                "config_sha256": sha256(config_path),
                "data_sha256": sha256(data_path),
            }
        )
    result = pd.DataFrame(rows).sort_values(["modality", "task"])
    if result["task"].nunique() != 61:
        raise ValueError("task-pool metadata must cover exactly 61 tasks")
    return write_csv(result, "task_pool_metadata.csv")


def endpoints(name: str, *, map_methods: bool = False) -> pd.DataFrame:
    frame = pd.read_parquet(PRIMARY / name)
    keys = ["task", "modality", "method", "representation", "seed", "batch_size"]
    pieces = []
    for metric in ("normalized_best_so_far", "top5_count"):
        pieces.append(
            frame.dropna(subset=[metric])
            .sort_values("round", kind="stable")
            .groupby(keys, dropna=False, as_index=False)
            .tail(1)[keys + [metric]]
        )
    values = pieces[0].merge(
        pieces[1],
        on=keys,
        how="inner",
        validate="one_to_one",
    ).rename(
        columns={
            "normalized_best_so_far": NBSF,
            "top5_count": TOP5,
        }
    )
    if map_methods:
        values["method"] = values["method"].map(METHOD_MAP)
        if values["method"].isna().any():
            raise ValueError(f"{name}: unknown method identifier")
    return values


def require_seed_coverage(
    frame: pd.DataFrame,
    keys: list[str],
    *,
    allow_four: bool = False,
) -> None:
    counts = frame.groupby(keys, dropna=False)["seed"].nunique()
    accepted = {4, 5} if allow_four else {5}
    if not set(counts.unique()).issubset(accepted):
        raise ValueError(
            f"invalid seed coverage for {keys}: {counts.value_counts().to_dict()}"
        )


def holm(values: Iterable[float]) -> np.ndarray:
    raw = np.asarray(list(values), dtype=float)
    result = np.full(raw.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(raw))
    if not len(valid):
        return result
    order = valid[np.argsort(raw[valid], kind="stable")]
    adjusted = np.maximum.accumulate(
        raw[order] * (len(order) - np.arange(len(order)))
    )
    result[order] = np.minimum(1.0, adjusted)
    return result


def paired_p(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if not np.any(values != 0):
        return 1.0
    return float(
        wilcoxon(values, alternative="two-sided", method="auto").pvalue
    )


def bootstrap_ci(
    values: np.ndarray,
    offset: int,
    *,
    base_seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(base_seed + offset)
    samples = []
    remaining = N_BOOTSTRAPS
    while remaining:
        size = min(5_000, remaining)
        indices = rng.integers(0, len(values), size=(size, len(values)))
        samples.append(values[indices].mean(axis=1))
        remaining -= size
    low, high = np.quantile(np.concatenate(samples), [0.025, 0.975])
    return float(low), float(high)


def hotelling_t2(difference: np.ndarray) -> float:
    difference = np.asarray(difference, dtype=float)
    mean = difference.mean(axis=0)
    covariance = np.cov(difference, rowvar=False, ddof=1)
    inverse = np.linalg.pinv(np.atleast_2d(covariance), hermitian=True)
    return float(len(difference) * mean @ inverse @ mean)


def _signed_t2(sums: np.ndarray, difference: np.ndarray) -> np.ndarray:
    n = len(difference)
    means = sums / n
    mx, my = means[:, 0], means[:, 1]
    qxx = float(np.dot(difference[:, 0], difference[:, 0]))
    qyy = float(np.dot(difference[:, 1], difference[:, 1]))
    qxy = float(np.dot(difference[:, 0], difference[:, 1]))
    sxx = (qxx - n * mx * mx) / (n - 1)
    syy = (qyy - n * my * my) / (n - 1)
    sxy = (qxy - n * mx * my) / (n - 1)
    determinant = sxx * syy - sxy * sxy
    scale = np.maximum(1.0, np.abs(sxx * syy))
    regular = np.abs(determinant) > 1e-12 * scale
    result = np.empty(len(sums), dtype=float)
    numerator = syy * mx * mx - 2.0 * sxy * mx * my + sxx * my * my
    result[regular] = (
        n * numerator[regular] / determinant[regular]
    )
    for index in np.flatnonzero(~regular):
        covariance = np.array(
            [[sxx[index], sxy[index]], [sxy[index], syy[index]]]
        )
        result[index] = float(
            n
            * means[index]
            @ np.linalg.pinv(covariance, hermitian=True)
            @ means[index]
        )
    return result


def sign_flip_p(
    difference: np.ndarray, *, exhaustive: bool
) -> tuple[float, float, str]:
    difference = np.asarray(difference, dtype=float)
    n = len(difference)
    observed = hotelling_t2(difference)
    if exhaustive:
        assignments = np.arange(1 << n, dtype=np.uint32)[:, None]
        bits = (assignments >> np.arange(n, dtype=np.uint32)) & 1
        signs = bits.astype(np.int8) * 2 - 1
        calibration = f"exhaustive {len(signs)}"
    else:
        rng = np.random.default_rng(SIGN_SEED)
        signs = (
            rng.integers(
                0, 2, size=(N_PERMUTATIONS, n), dtype=np.int8
            )
            * 2
            - 1
        )
        calibration = f"fixed {N_PERMUTATIONS} sample"
    exceedances = 0
    for start in range(0, len(signs), 65_536):
        sums = signs[start : start + 65_536].astype(float) @ difference
        exceedances += int(
            np.count_nonzero(_signed_t2(sums, difference) >= observed - 1e-12)
        )
    p_value = (
        exceedances / len(signs)
        if exhaustive
        else (exceedances + 1) / (len(signs) + 1)
    )
    return observed, float(p_value), calibration


def _task_means(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby(
        ["task", "modality", "method"], as_index=False
    )[[NBSF, TOP5]].mean()


def _paired(
    means: pd.DataFrame, method: str, comparator: str, scope: str
) -> tuple[list[str], np.ndarray]:
    subset = (
        means if scope == "aggregate" else means[means.modality == scope]
    )
    left = subset[subset.method == method].set_index("task")[[NBSF, TOP5]]
    right = subset[subset.method == comparator].set_index("task")[
        [NBSF, TOP5]
    ]
    joined = left.join(
        right,
        how="inner",
        lsuffix="_method",
        rsuffix="_comparator",
        validate="one_to_one",
    ).dropna()
    tasks = sorted(joined.index)
    joined = joined.loc[tasks]
    difference = np.column_stack(
        [
            joined[f"{NBSF}_method"] - joined[f"{NBSF}_comparator"],
            joined[f"{TOP5}_method"] - joined[f"{TOP5}_comparator"],
        ]
    )
    return tasks, difference


def _comparison_rows(
    means: pd.DataFrame,
    pairs: tuple[tuple[str, str], ...],
    family: str,
) -> pd.DataFrame:
    rows = []
    offset = 0
    for scope in SCOPES:
        for method, comparator in pairs:
            tasks, difference = _paired(means, method, comparator, scope)
            nbsf_ci = bootstrap_ci(difference[:, 0], offset)
            offset += 1
            top5_ci = bootstrap_ci(difference[:, 1], offset)
            offset += 1
            t2, p_joint, calibration = sign_flip_p(
                difference, exhaustive=scope != "aggregate"
            )
            rows.append(
                {
                    "family": family,
                    "scope": scope,
                    "comparison": (
                        f"{DISPLAY[method]} - {DISPLAY[comparator]}"
                    ),
                    "method": method,
                    "comparator": comparator,
                    "n_tasks": len(tasks),
                    "seed_coverage": "5/5",
                    "d_nbsf": float(difference[:, 0].mean()),
                    "ci_nbsf_low": nbsf_ci[0],
                    "ci_nbsf_high": nbsf_ci[1],
                    "p_nbsf_raw": paired_p(difference[:, 0]),
                    "d_top5": float(difference[:, 1].mean()),
                    "ci_top5_low": top5_ci[0],
                    "ci_top5_high": top5_ci[1],
                    "p_top5_raw": paired_p(difference[:, 1]),
                    "hotelling_t2": t2,
                    "p_joint_raw": p_joint,
                    "sign_calibration": calibration,
                    "tasks": ",".join(tasks),
                }
            )
    return pd.DataFrame(rows)


def _adjust_comparisons(frame: pd.DataFrame, *, gp: bool) -> pd.DataFrame:
    result = frame.copy()
    for metric in ("p_nbsf", "p_top5", "p_joint"):
        result[f"{metric}_holm_scope"] = np.nan
        result[f"{metric}_holm_global"] = np.nan
    for scope in SCOPES:
        index = result.index[result.scope == scope]
        if gp:
            result.loc[index, "p_joint_holm_scope"] = holm(
                result.loc[index, "p_joint_raw"]
            )
            marginal = np.concatenate(
                [
                    result.loc[index, "p_nbsf_raw"],
                    result.loc[index, "p_top5_raw"],
                ]
            )
            adjusted = holm(marginal)
            result.loc[index, "p_nbsf_holm_scope"] = adjusted[: len(index)]
            result.loc[index, "p_top5_holm_scope"] = adjusted[len(index) :]
        else:
            for metric in ("p_nbsf", "p_top5", "p_joint"):
                result.loc[index, f"{metric}_holm_scope"] = holm(
                    result.loc[index, f"{metric}_raw"]
                )
    modality = result.index[result.scope != "aggregate"]
    if gp:
        result.loc[modality, "p_joint_holm_global"] = holm(
            result.loc[modality, "p_joint_raw"]
        )
        marginal = np.concatenate(
            [
                result.loc[modality, "p_nbsf_raw"],
                result.loc[modality, "p_top5_raw"],
            ]
        )
        adjusted = holm(marginal)
        result.loc[modality, "p_nbsf_holm_global"] = adjusted[
            : len(modality)
        ]
        result.loc[modality, "p_top5_holm_global"] = adjusted[
            len(modality) :
        ]
    else:
        for metric in ("p_nbsf", "p_top5", "p_joint"):
            result.loc[modality, f"{metric}_holm_global"] = holm(
                result.loc[modality, f"{metric}_raw"]
            )
    return result


def rebuild_headline(primary: pd.DataFrame) -> list[Path]:
    selected = primary[primary.method.isin((*NEURAL, "gp"))].copy()
    require_seed_coverage(selected, ["task", "method"])
    endpoint_table = selected[
        ["task", "method", "seed", NBSF, TOP5, "modality"]
    ].sort_values(["task", "method", "seed"])
    outputs = [write_csv(endpoint_table, "headline_endpoints.csv")]
    means = _task_means(selected)
    gp_rows = _adjust_comparisons(
        _comparison_rows(
            means,
            tuple((method, "gp") for method in NEURAL),
            "neural_vs_gp",
        ),
        gp=True,
    )
    within = _adjust_comparisons(
        _comparison_rows(means, NEURAL_PAIRS, "within_neural"),
        gp=False,
    )
    outputs.extend(
        [
            write_csv(
                gp_rows[gp_rows.scope == "aggregate"],
                "headline_aggregate.csv",
            ),
            write_csv(
                gp_rows[gp_rows.scope != "aggregate"],
                "headline_modality.csv",
            ),
            write_csv(within, "within_neural.csv"),
        ]
    )
    return outputs


def rebuild_llm() -> list[Path]:
    llm = endpoints("llm_v2.parquet")
    matched = endpoints("llm_v2_matched_fmbo.parquet")
    llm_task = llm.groupby("task")[[NBSF, TOP5]].mean()
    fm_task = matched.groupby(["task", "method"])[[NBSF, TOP5]].mean()
    # The frozen bootstrap offsets depend on this exact method order.
    methods = ("vbll", "mlp_greedy", "gp_logei")
    labels = {
        "mlp_greedy": "MLP Greedy",
        "vbll": "VBLL",
        "gp_logei": "GP",
    }
    rows = []
    offset = 0
    for method in methods:
        values = fm_task.xs(method, level="method")
        joined = values.join(
            llm_task,
            how="inner",
            lsuffix="_method",
            rsuffix="_llm",
            validate="one_to_one",
        ).dropna()
        difference = np.column_stack(
            [
                joined[f"{NBSF}_method"] - joined[f"{NBSF}_llm"],
                joined[f"{TOP5}_method"] - joined[f"{TOP5}_llm"],
            ]
        )
        nbsf_ci = bootstrap_ci(
            difference[:, 0],
            offset,
            base_seed=SECONDARY_BOOTSTRAP_SEED,
        )
        offset += 1
        top5_ci = bootstrap_ci(
            difference[:, 1],
            offset,
            base_seed=SECONDARY_BOOTSTRAP_SEED,
        )
        offset += 1
        t2, p_joint, calibration = sign_flip_p(
            difference, exhaustive=False
        )
        rows.append(
            {
                "method": method,
                "method_display": labels[method],
                "n_tasks": len(joined),
                "seed_coverage": "5/5",
                "llm_nbsf_mean": float(joined[f"{NBSF}_llm"].mean()),
                "method_nbsf_mean": float(joined[f"{NBSF}_method"].mean()),
                "difference_nbsf_method_minus_llm": float(
                    difference[:, 0].mean()
                ),
                "ci_nbsf_low": nbsf_ci[0],
                "ci_nbsf_high": nbsf_ci[1],
                "method_nbsf_wins": int((difference[:, 0] > 0).sum()),
                "p_nbsf_raw": paired_p(difference[:, 0]),
                "llm_top5_mean": float(joined[f"{TOP5}_llm"].mean()),
                "method_top5_mean": float(joined[f"{TOP5}_method"].mean()),
                "difference_top5_method_minus_llm": float(
                    difference[:, 1].mean()
                ),
                "ci_top5_low": top5_ci[0],
                "ci_top5_high": top5_ci[1],
                "method_top5_wins": int((difference[:, 1] > 0).sum()),
                "p_top5_raw": paired_p(difference[:, 1]),
                "hotelling_t2": t2,
                "p_joint_raw": p_joint,
                "sign_calibration": calibration,
            }
        )
    comparison = pd.DataFrame(rows)
    marginal = holm(
        comparison[["p_nbsf_raw", "p_top5_raw"]].to_numpy().reshape(-1)
    ).reshape(len(comparison), 2)
    comparison["p_nbsf_holm"] = marginal[:, 0]
    comparison["p_top5_holm"] = marginal[:, 1]
    comparison["p_joint_holm"] = holm(comparison.p_joint_raw)
    outputs = [write_csv(comparison, "llm_matched_comparison.csv")]

    matched_raw = pd.read_parquet(
        PRIMARY / "llm_v2_matched_fmbo.parquet",
        columns=["task", "pool_source"],
    )
    sources = (
        matched_raw[["task", "pool_source"]]
        .drop_duplicates()
        .sort_values("task")
    )
    sources["pool_match"] = np.where(
        sources.pool_source.str.contains("drops"),
        "within_1.24_percent",
        "exact",
    )
    outputs.append(write_csv(sources, "llm_pool_matching.csv"))
    gb1 = llm[llm.task == "gb1"]
    gb1_seed = gb1.groupby("seed")[[NBSF, TOP5]].max()
    outputs.append(
        write_csv(
            pd.DataFrame(
                [
                    {
                        "task": "gb1",
                        "n_seeds": len(gb1_seed),
                        "nbsf_mean": float(gb1_seed[NBSF].mean()),
                        "nbsf_median": float(gb1_seed[NBSF].median()),
                        "top5_mean": float(gb1_seed[TOP5].mean()),
                        "top5_median": float(gb1_seed[TOP5].median()),
                        "global_optimum_hits": int(
                            np.isclose(gb1_seed[NBSF], 1.0).sum()
                        ),
                        "global_optimum_hit_rate": float(
                            np.isclose(gb1_seed[NBSF], 1.0).mean()
                        ),
                    }
                ]
            ),
            "llm_gb1_summary.csv",
        )
    )
    audit = pd.read_csv(PRIMARY / "llm_v2_trace_audit.csv")
    if len(audit) != 1 or audit.experiment_id.iloc[0] != "llm_v2":
        raise ValueError("active LLM trace audit must contain only LLM-v2")
    audit_table = pd.DataFrame(
        [
            {
                "cohort": "clean_llm_icbo_v2",
                "n_runs": int(audit.n_runs.iloc[0]),
                "n_rounds": int(audit.n_rounds.iloc[0]),
                "random_fallback_rounds": int(
                    audit.random_fallback_rounds.iloc[0]
                ),
                "random_fallback_rate": float(
                    audit.random_fallback_rate.iloc[0]
                ),
                "identifier_status": audit.identifier_status.iloc[0],
                "mean_selected_id_fitness_rho": np.nan,
                "status": "usable",
            }
        ]
    )
    outputs.append(write_csv(audit_table, "llm_audit.csv"))
    return outputs


def rebuild_representation(primary: pd.DataFrame) -> list[Path]:
    correction_arms = ("llm_t5base", "ae_pool", "dae_pool")
    displayed_arms = ("ae_pool", "dae_pool")
    alternatives = endpoints("representation_bo.parquet")
    alternatives = alternatives[
        (alternatives.method == "vbll")
        & alternatives.representation.isin(correction_arms)
    ]
    require_seed_coverage(
        alternatives, ["task", "representation", "method"]
    )
    fm = primary[primary.method == "vbll"].groupby("task")[[NBSF, TOP5]].mean()
    alternative = alternatives.groupby(["task", "representation"])[
        [NBSF, TOP5]
    ].mean()
    rows = []
    offset = 100
    for metric, label in ((TOP5, "top5_count"), (NBSF, "nbsf")):
        for arm in correction_arms:
            values = alternative.xs(arm, level="representation")[metric]
            joined = pd.concat(
                [fm[metric].rename("fm"), values.rename("alternative")],
                axis=1,
            ).dropna()
            difference = (joined.fm - joined.alternative).to_numpy()
            interval = bootstrap_ci(
                difference,
                offset,
                base_seed=SECONDARY_BOOTSTRAP_SEED,
            )
            offset += 1
            rows.append(
                {
                    "metric": label,
                    "alternative": arm,
                    "n_tasks": len(joined),
                    "seed_coverage": "5/5",
                    "fm_mean": float(joined.fm.mean()),
                    "alternative_mean": float(joined.alternative.mean()),
                    "difference_fm_minus_alternative": float(
                        difference.mean()
                    ),
                    "ci_low": interval[0],
                    "ci_high": interval[1],
                    "fm_wins": int((difference > 0).sum()),
                    "p_raw": paired_p(difference),
                }
            )
    comparison = pd.DataFrame(rows)
    comparison["p_holm"] = holm(comparison.p_raw)
    comparison = comparison[
        comparison["alternative"].isin(displayed_arms)
    ].copy()
    comparison["holm_family"] = (
        "2 metrics x 3 controls: ae_pool, dae_pool, llm_t5base"
    )
    return [write_csv(comparison, "representation_bo_comparison.csv")]


def rebuild_calibration() -> list[Path]:
    cells = pd.read_parquet(
        PRIMARY / "rebuttal_calibration_cells.parquet"
    )
    methods = ("gp", "vbll", "mlp_ensemble")
    displays = {
        "gp": "GP",
        "vbll": "VBLL",
        "mlp_ensemble": "MLP Ensemble",
    }
    metrics = (
        "ece_pool",
        "ece_true_top5",
        "ece_pred_topk",
        "ece_acq_topk",
    )
    if set(cells["method"].unique()) != set(methods):
        raise ValueError("calibration primary has an unexpected method cohort")
    if cells["task"].nunique() != 61:
        raise ValueError("calibration primary does not cover 61 tasks")
    if cells["record_id"].duplicated().any():
        raise ValueError("calibration primary contains duplicate record IDs")

    task = (
        cells.groupby(["task", "method"], as_index=False)[list(metrics)]
        .mean()
    )
    summary = (
        task.groupby("method", as_index=False)
        .agg(
            n_tasks=("task", "nunique"),
            ece_pool=("ece_pool", "mean"),
            ece_true_top5=("ece_true_top5", "mean"),
            ece_pred_topk=("ece_pred_topk", "mean"),
            ece_acq_topk=("ece_acq_topk", "mean"),
        )
        .set_index("method")
        .loc[list(methods)]
        .reset_index()
    )
    summary.insert(1, "method_display", summary["method"].map(displays))
    summary["difference_true_top5_minus_pool"] = (
        summary["ece_true_top5"] - summary["ece_pool"]
    )

    cell_coverage = (
        cells.groupby(["task", "method"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_iterations=("iter", "nunique"),
            n_records=("record_id", "size"),
            repeated_records=(
                "source_occurrence",
                lambda values: int((values > 0).sum()),
            ),
        )
    )
    coverage = (
        cell_coverage.groupby("method", as_index=False)
        .agg(
            n_tasks=("task", "nunique"),
            task_cells_with_5_seeds=(
                "n_seeds",
                lambda values: int((values == 5).sum()),
            ),
            task_cells_with_4_seeds=(
                "n_seeds",
                lambda values: int((values == 4).sum()),
            ),
            min_iterations=("n_iterations", "min"),
            max_iterations=("n_iterations", "max"),
            records=("n_records", "sum"),
            repeated_records=("repeated_records", "sum"),
        )
        .set_index("method")
        .loc[list(methods)]
        .reset_index()
    )
    coverage.insert(1, "method_display", coverage["method"].map(displays))
    coverage["coverage_status"] = "published_incomplete_seed_dumps_disclosed"
    direction_rows = []
    direction_metrics = (
        "ece_pool",
        "ece_true_top5",
        "zbias_pool",
        "zbias_true_top5",
    )
    direction_task = cells.groupby(
        ["task", "method"], as_index=False
    )[list(direction_metrics)].mean()
    for method in methods:
        values = direction_task[direction_task["method"] == method]
        difference = (
            values["ece_true_top5"] - values["ece_pool"]
        ).to_numpy()
        direction_rows.append(
            {
                "method": method,
                "method_display": displays[method],
                "n_tasks": len(values),
                "elite_minus_pool_ece": float(difference.mean()),
                "tasks_elite_ece_worse": int((difference > 0).sum()),
                "p_raw": paired_p(difference),
                "median_zbias_pool": float(values["zbias_pool"].median()),
                "median_zbias_true_top5": float(
                    values["zbias_true_top5"].median()
                ),
            }
        )
    direction = pd.DataFrame(direction_rows)
    direction["p_holm"] = holm(direction["p_raw"])
    return [
        write_csv(summary, "calibration_elite_summary.csv"),
        write_csv(coverage, "calibration_elite_coverage.csv"),
        write_csv(direction, "calibration_elite_direction.csv"),
    ]


def _pareto_membership(frame: pd.DataFrame) -> pd.Series:
    membership = {}
    for method, row in frame.iterrows():
        dominated = (
            (frame[NBSF] >= row[NBSF])
            & (frame[TOP5] >= row[TOP5])
            & (
                (frame[NBSF] > row[NBSF])
                | (frame[TOP5] > row[TOP5])
            )
        ).any()
        membership[method] = not bool(dominated)
    return pd.Series(membership)


def _track_means(frame: pd.DataFrame) -> pd.DataFrame:
    return _task_means(frame).groupby("method")[[NBSF, TOP5]].mean()


def rebuild_alternative(
    primary: pd.DataFrame, alternative: pd.DataFrame
) -> list[Path]:
    require_seed_coverage(
        alternative, ["task", "method"], allow_four=True
    )
    outputs = []
    tracks = {
        "primary": _track_means(primary),
        "alternative": _track_means(alternative),
    }
    # Random has no representation, so the frozen comparison shares its
    # primary trajectory across both backbone tracks.
    tracks["alternative"].loc["random"] = tracks["primary"].loc["random"]
    rows = []
    for method in METHOD_MAP.values():
        rows.append(
            {
                "method": method,
                "primary_nbsf": tracks["primary"].loc[method, NBSF],
                "primary_nbsf_rank": tracks["primary"][NBSF].rank(
                    ascending=False, method="min"
                )[method],
                "alternative_nbsf": tracks["alternative"].loc[method, NBSF],
                "alternative_nbsf_rank": tracks["alternative"][NBSF].rank(
                    ascending=False, method="min"
                )[method],
                "primary_top5_count": tracks["primary"].loc[method, TOP5],
                "primary_top5_count_rank": tracks["primary"][TOP5].rank(
                    ascending=False, method="min"
                )[method],
                "alternative_top5_count": tracks["alternative"].loc[
                    method, TOP5
                ],
                "alternative_top5_count_rank": tracks["alternative"][
                    TOP5
                ].rank(ascending=False, method="min")[method],
                "primary_pareto": bool(
                    _pareto_membership(tracks["primary"])[method]
                ),
                "alternative_pareto": bool(
                    _pareto_membership(tracks["alternative"])[method]
                ),
            }
        )
    outputs.append(
        write_csv(
            pd.DataFrame(rows), "alt_backbone_aggregate_pareto.csv"
        )
    )
    rank_rows = []
    for metric, label in ((NBSF, "NBSF"), (TOP5, "Top-5% count")):
        left = tracks["primary"][metric]
        right = tracks["alternative"][metric]
        rho, p_value = spearmanr(left, right)
        rank_rows.append(
            {
                "metric": label,
                "primary_order": " > ".join(
                    DISPLAY[index]
                    for index in left.sort_values(ascending=False).index
                ),
                "alternative_order": " > ".join(
                    DISPLAY[index]
                    for index in right.sort_values(ascending=False).index
                ),
                "rank_spearman": float(rho),
                "p_raw": float(p_value),
            }
        )
    ranks = pd.DataFrame(rank_rows)
    ranks["p_holm"] = holm(ranks.p_raw)
    outputs.append(write_csv(ranks, "alt_backbone_metric_ranks.csv"))

    return outputs


def _family_differences(
    tracks: dict[str, pd.DataFrame]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    family_rows = []
    individual_rows = []
    for track, frame in tracks.items():
        means = _task_means(frame)
        neural = (
            means[means.method.isin(NEURAL)]
            .groupby("task")[[NBSF, TOP5]]
            .mean()
        )
        other = (
            means[means.method.isin(COMPARATORS[:4])]
            .groupby("task")[[NBSF, TOP5]]
            .mean()
        )
        joined = neural.join(
            other,
            lsuffix="_neural",
            rsuffix="_other",
            validate="one_to_one",
        )
        for task, row in joined.iterrows():
            family_rows.append(
                {
                    "fm_track": track,
                    "task": task,
                    "neural_nbsf": row[f"{NBSF}_neural"],
                    "other_nbsf": row[f"{NBSF}_other"],
                    "delta_nbsf": (
                        row[f"{NBSF}_neural"] - row[f"{NBSF}_other"]
                    ),
                    "neural_top5_count": row[f"{TOP5}_neural"],
                    "other_top5_count": row[f"{TOP5}_other"],
                    "delta_top5_count": (
                        row[f"{TOP5}_neural"] - row[f"{TOP5}_other"]
                    ),
                }
            )
        for comparator in COMPARATORS:
            other_method = means[means.method == comparator].set_index(
                "task"
            )[[NBSF, TOP5]]
            comparison = neural.join(
                other_method,
                lsuffix="_neural",
                rsuffix="_comparator",
                validate="one_to_one",
            )
            for task, row in comparison.iterrows():
                individual_rows.append(
                    {
                        "fm_track": track,
                        "comparator": comparator,
                        "comparator_display": DISPLAY[comparator],
                        "task": task,
                        "neural_nbsf": row[f"{NBSF}_neural"],
                        "comparator_nbsf": row[f"{NBSF}_comparator"],
                        "delta_nbsf": (
                            row[f"{NBSF}_neural"]
                            - row[f"{NBSF}_comparator"]
                        ),
                        "neural_top5_count": row[f"{TOP5}_neural"],
                        "comparator_top5_count": row[
                            f"{TOP5}_comparator"
                        ],
                        "delta_top5_count": (
                            row[f"{TOP5}_neural"]
                            - row[f"{TOP5}_comparator"]
                        ),
                    }
                )
    return pd.DataFrame(family_rows), pd.DataFrame(individual_rows)


def _summarize_family(
    differences: pd.DataFrame, *, individual: bool
) -> pd.DataFrame:
    groups = (
        ["fm_track", "comparator", "comparator_display"]
        if individual
        else ["fm_track"]
    )
    rows = []
    offset = 0
    for keys, frame in differences.groupby(groups, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        vector = frame[["delta_nbsf", "delta_top5_count"]].to_numpy()
        t2, p_joint, _ = sign_flip_p(vector, exhaustive=False)
        nbsf_ci = bootstrap_ci(vector[:, 0], offset)
        offset += 1
        top5_ci = bootstrap_ci(vector[:, 1], offset)
        offset += 1
        row = {
            "fm_track": keys[0],
            "n_tasks": len(frame),
            "delta_nbsf": float(vector[:, 0].mean()),
            "ci_nbsf_low": nbsf_ci[0],
            "ci_nbsf_high": nbsf_ci[1],
            "p_nbsf_raw": paired_p(vector[:, 0]),
            "delta_top5_count": float(vector[:, 1].mean()),
            "ci_top5_count_low": top5_ci[0],
            "ci_top5_count_high": top5_ci[1],
            "p_top5_count_raw": paired_p(vector[:, 1]),
            "hotelling_t2": t2,
            "p_joint_raw": p_joint,
            "tasks_neural_higher_nbsf": int((vector[:, 0] > 0).sum()),
            "tasks_neural_higher_top5_count": int(
                (vector[:, 1] > 0).sum()
            ),
        }
        if individual:
            row.update(
                {
                    "comparator": keys[1],
                    "comparator_display": keys[2],
                }
            )
        else:
            row.update(
                {
                    "neural_methods": (
                        "VBLL | MLP Ensemble | MLP Greedy"
                    ),
                    "other_surrogates": (
                        "GP | Linear Greedy | RF Greedy | RF LogEI"
                    ),
                }
            )
        rows.append(row)
    result = pd.DataFrame(rows)
    result["p_joint_holm"] = holm(result.p_joint_raw)
    adjusted = holm(
        np.concatenate([result.p_nbsf_raw, result.p_top5_count_raw])
    )
    result["p_nbsf_holm"] = adjusted[: len(result)]
    result["p_top5_count_holm"] = adjusted[len(result) :]
    return result


def rebuild_q3(
    primary: pd.DataFrame, alternative: pd.DataFrame
) -> list[Path]:
    family, individual = _family_differences(
        {"primary": primary, "alternative": alternative}
    )
    return [
        write_csv(
            _summarize_family(family, individual=False),
            "q3_neural_family_significance.csv",
        ),
        write_csv(
            _summarize_family(individual, individual=True),
            "q3_neural_vs_individual_significance.csv",
        ),
    ]


def rebuild_recovery(primary: pd.DataFrame) -> list[Path]:
    pools = pd.read_csv(TABLES / "task_pool_metadata.csv")
    if pools.task.nunique() != 61:
        raise ValueError("task-pool metadata must contain 61 tasks")
    task = _task_means(primary).merge(
        pools[["task", "n_pool", "top5_available", "pool_sha256"]],
        on="task",
        validate="many_to_one",
    )
    task["recovery"] = task[TOP5] / task.top5_available
    methods = RECOVERY_DISPLAY_METHODS
    rows = []
    for scope in SCOPES:
        subset = task if scope == "aggregate" else task[task.modality == scope]
        for method in methods:
            values = subset[subset.method == method]
            rows.append(
                {
                    "scope": scope,
                    "n_tasks": values.task.nunique(),
                    "method": method,
                    "method_display": DISPLAY[method],
                    "top5_count_mean": values[TOP5].mean(),
                    "top5_recovery_mean": values.recovery.mean(),
                    "nbsf_mean": values[NBSF].mean(),
                    "count_rank": np.nan,
                    "recovery_rank": np.nan,
                }
            )
    summary = pd.DataFrame(rows)
    for _, indices in summary.groupby("scope").groups.items():
        summary.loc[indices, "count_rank"] = summary.loc[
            indices, "top5_count_mean"
        ].rank(ascending=False, method="min")
        summary.loc[indices, "recovery_rank"] = summary.loc[
            indices, "top5_recovery_mean"
        ].rank(ascending=False, method="min")
    outputs = [write_csv(summary, "recovery_by_scope_method.csv")]
    neural = (
        task[task.method.isin(NEURAL)]
        .groupby(["task", "pool_sha256", "n_pool"], as_index=False)[
            [TOP5, "recovery"]
        ]
        .mean()
    )
    pools_equal = neural.groupby(
        ["pool_sha256", "n_pool"], as_index=False
    )[[TOP5, "recovery"]].mean()
    relation_rows = []
    for role, frame, unit in (
        (
            "primary",
            pools_equal,
            "distinct candidate pool after averaging methods and shared-pool tasks",
        ),
        (
            "task_weighted_sensitivity",
            neural,
            "task after averaging three neural methods",
        ),
    ):
        for metric, label in ((TOP5, "top5_count"), ("recovery", "top5_recovery")):
            rho, p_value = spearmanr(frame.n_pool, frame[metric])
            relation_rows.append(
                {
                    "role": role,
                    "analysis_unit": unit,
                    "n_units": len(frame),
                    "n_tasks": len(neural),
                    "n_pool_clusters": len(pools_equal),
                    "relationship": f"pool_size_vs_{label}",
                    "spearman_rho": rho,
                    "p_raw": p_value,
                }
            )
    relations = pd.DataFrame(relation_rows)
    relations["p_holm"] = np.nan
    for _, indices in relations.groupby("role").groups.items():
        relations.loc[indices, "p_holm"] = holm(
            relations.loc[indices, "p_raw"]
        )
    outputs.append(
        write_csv(relations, "recovery_pool_relationships.csv")
    )
    ranks = []
    for scope, frame in summary.groupby("scope", sort=False):
        rho, p_value = spearmanr(
            frame.top5_count_mean, frame.top5_recovery_mean
        )
        ranks.append(
            {
                "scope": scope,
                "n_methods": len(frame),
                "rank_spearman": rho,
                "p_raw": p_value,
            }
        )
    rank_frame = pd.DataFrame(ranks)
    rank_frame["p_holm"] = holm(rank_frame.p_raw)
    outputs.append(
        write_csv(rank_frame, "recovery_rank_stability.csv")
    )
    return outputs


def _hierarchical_ci(
    differences: np.ndarray, offset: int
) -> tuple[float, float]:
    differences = np.asarray(differences, dtype=float)
    if differences.ndim != 2 or differences.shape[1] != len(SEEDS):
        raise ValueError(
            "hierarchical sensitivity requires task-by-five-seed differences"
        )
    rng = np.random.default_rng(HIERARCHICAL_BOOTSTRAP_SEED + offset)
    draws = []
    remaining = N_HIERARCHICAL_BOOTSTRAPS
    while remaining:
        size = min(1_000, remaining)
        tasks = rng.integers(
            0, len(differences), size=(size, len(differences))
        )
        seeds = rng.integers(
            0,
            len(SEEDS),
            size=(size, len(differences), len(SEEDS)),
        )
        resampled = differences[tasks[:, :, None], seeds]
        draws.append(resampled.mean(axis=(1, 2)))
        remaining -= size
    low, high = np.quantile(
        np.concatenate(draws), [0.025, 0.975]
    )
    return float(low), float(high)


def rebuild_sensitivity(primary: pd.DataFrame) -> list[Path]:
    pools = pd.read_csv(TABLES / "task_pool_metadata.csv")
    means = primary.groupby(["task", "method"], as_index=False)[
        [NBSF, TOP5]
    ].mean()
    means = means.merge(
        pools[["task", "pool_sha256"]],
        on="task",
        validate="many_to_one",
    )
    cluster_rows = []
    for offset, method in enumerate(NEURAL):
        neural = means[means.method == method].set_index("task")
        gp = means[means.method == "gp"].set_index("task")
        joined = neural[[NBSF, TOP5, "pool_sha256"]].join(
            gp[[NBSF, TOP5]],
            lsuffix="_method",
            rsuffix="_gp",
            validate="one_to_one",
        )
        difference = pd.DataFrame(
            {
                NBSF: joined[f"{NBSF}_method"] - joined[f"{NBSF}_gp"],
                TOP5: joined[f"{TOP5}_method"] - joined[f"{TOP5}_gp"],
                "pool_sha256": joined.pool_sha256,
            }
        ).groupby("pool_sha256")[[NBSF, TOP5]].mean()
        if len(difference) != 54:
            raise ValueError(
                f"expected 54 candidate-pool clusters, found {len(difference)}"
            )
        vector = difference[[NBSF, TOP5]].to_numpy()
        t2, p_joint, _ = sign_flip_p(vector, exhaustive=False)
        nbsf_ci = bootstrap_ci(vector[:, 0], 20_000 + 2 * offset)
        top5_ci = bootstrap_ci(vector[:, 1], 20_001 + 2 * offset)
        cluster_rows.append(
            {
                "scope": "aggregate_pool_cluster_sensitivity",
                "analysis_unit": "distinct candidate pool",
                "n_pool_clusters": len(difference),
                "n_tasks": pools.task.nunique(),
                "method": method,
                "method_display": DISPLAY[method],
                "comparator": "gp",
                "difference_nbsf": vector[:, 0].mean(),
                "ci_nbsf_low": nbsf_ci[0],
                "ci_nbsf_high": nbsf_ci[1],
                "p_nbsf_raw": paired_p(vector[:, 0]),
                "difference_top5": vector[:, 1].mean(),
                "ci_top5_low": top5_ci[0],
                "ci_top5_high": top5_ci[1],
                "p_top5_raw": paired_p(vector[:, 1]),
                "hotelling_t2": t2,
                "p_joint_raw": p_joint,
            }
        )
    clusters = pd.DataFrame(cluster_rows)
    clusters["p_joint_holm"] = holm(clusters.p_joint_raw)
    marginal = holm(
        np.concatenate([clusters.p_nbsf_raw, clusters.p_top5_raw])
    )
    clusters["p_nbsf_holm"] = marginal[: len(clusters)]
    clusters["p_top5_holm"] = marginal[len(clusters) :]
    outputs = [
        write_csv(clusters, "headline_pool_cluster_sensitivity.csv")
    ]

    rng = np.random.default_rng(SIGN_SEED)
    signs = (
        rng.integers(
            0,
            2,
            size=(N_PERMUTATIONS, means.task.nunique()),
            dtype=np.int8,
        ).astype(float)
        * 2
        - 1
    )
    sign_rows = []
    for method in NEURAL:
        neural = means[means.method == method].set_index("task")
        gp = means[means.method == "gp"].set_index("task")
        joined = neural[[NBSF, TOP5]].join(
            gp[[NBSF, TOP5]],
            lsuffix="_method",
            rsuffix="_gp",
            validate="one_to_one",
        )
        for metric, outcome in ((NBSF, "nbsf"), (TOP5, "top5_count")):
            difference = (
                joined[f"{metric}_method"] - joined[f"{metric}_gp"]
            ).to_numpy()
            observed = abs(float(difference.mean()))
            permuted = np.abs(signs @ difference / len(difference))
            p_value = (
                np.count_nonzero(permuted >= observed - 1e-15) + 1
            ) / (len(permuted) + 1)
            sign_rows.append(
                {
                    "scope": "aggregate",
                    "method": method,
                    "method_display": DISPLAY[method],
                    "comparator": "gp",
                    "outcome": outcome,
                    "n_tasks": len(difference),
                    "difference_mean": difference.mean(),
                    "p_raw": p_value,
                }
            )
    sign_frame = pd.DataFrame(sign_rows)
    sign_frame["p_holm_6_marginals"] = holm(sign_frame.p_raw)
    outputs.append(
        write_csv(sign_frame, "headline_mean_signflip_sensitivity.csv")
    )

    headline = pd.concat(
        [
            pd.read_csv(TABLES / "headline_aggregate.csv"),
            pd.read_csv(TABLES / "headline_modality.csv"),
        ],
        ignore_index=True,
    )
    endpoint_table = primary[
        ["task", "modality", "method", "seed", NBSF, TOP5]
    ]
    hierarchical_rows = []
    offset = 0
    for row in headline.itertuples(index=False):
        subset = (
            endpoint_table
            if row.scope == "aggregate"
            else endpoint_table[endpoint_table.modality == row.scope]
        )
        for metric, outcome, task_low, task_high in (
            (NBSF, "nbsf", row.ci_nbsf_low, row.ci_nbsf_high),
            (TOP5, "top5_count", row.ci_top5_low, row.ci_top5_high),
        ):
            method = subset[subset.method == row.method].pivot(
                index="task", columns="seed", values=metric
            )
            comparator = subset[
                subset.method == row.comparator
            ].pivot(index="task", columns="seed", values=metric)
            joined = method.loc[:, list(SEEDS)].join(
                comparator.loc[:, list(SEEDS)],
                lsuffix="_method",
                rsuffix="_comparator",
                validate="one_to_one",
            ).dropna()
            difference = np.column_stack(
                [
                    joined[f"{seed}_method"]
                    - joined[f"{seed}_comparator"]
                    for seed in SEEDS
                ]
            )
            interval = _hierarchical_ci(difference, offset)
            offset += 1
            hierarchical_rows.append(
                {
                    "scope": row.scope,
                    "method": row.method,
                    "method_display": DISPLAY[row.method],
                    "comparator": row.comparator,
                    "outcome": outcome,
                    "n_tasks": len(difference),
                    "seeds_per_task": len(SEEDS),
                    "difference": difference.mean(),
                    "task_bootstrap_ci_low": task_low,
                    "task_bootstrap_ci_high": task_high,
                    "hierarchical_bootstrap_ci_low": interval[0],
                    "hierarchical_bootstrap_ci_high": interval[1],
                    "task_ci_excludes_zero": bool(
                        task_low > 0 or task_high < 0
                    ),
                    "hierarchical_ci_excludes_zero": bool(
                        interval[0] > 0 or interval[1] < 0
                    ),
                }
            )
    outputs.append(
        write_csv(
            pd.DataFrame(hierarchical_rows),
            "headline_hierarchical_ci_sensitivity.csv",
        )
    )
    return outputs


def rebuild_sgpo() -> Path:
    frame = pd.read_parquet(PRIMARY / "sgpo.parquet")
    final = frame.sort_values("round").groupby(
        ["task", "method", "seed"], as_index=False
    ).tail(1)
    summary = (
        final.groupby(["task", "method"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            final_round=("round", "mean"),
            unique_candidates=("n_unique", "mean"),
            measured_unique_candidates=("n_measured_unique", "mean"),
            nbsf=("normalized_best_so_far", "mean"),
            top5_count=("top5_count", "mean"),
        )
        .sort_values(["task", "method"])
    )
    return write_csv(summary, "sgpo_summary.csv")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="skip permutation-heavy inferential tables; useful for development",
    )
    args = parser.parse_args()
    TABLES.mkdir(parents=True, exist_ok=True)
    outputs = [rebuild_task_pool_metadata()]
    primary = endpoints("fmbo_sequential.parquet", map_methods=True)
    alternative = endpoints(
        "fmbo_alternative_backbone.parquet", map_methods=True
    )
    if not args.quick:
        outputs.extend(rebuild_headline(primary))
        outputs.extend(rebuild_q3(primary, alternative))
        outputs.extend(rebuild_sensitivity(primary))
    outputs.append(rebuild_sgpo())
    outputs.extend(rebuild_llm())
    outputs.extend(rebuild_representation(primary))
    outputs.extend(rebuild_calibration())
    outputs.extend(rebuild_alternative(primary, alternative))
    outputs.extend(rebuild_recovery(primary))

    receipt = {
        "schema_version": "1.0",
        "generator": "analysis/rebuild_evidence.py",
        "quick": args.quick,
        "outputs": [
            {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256(path),
            }
            for path in sorted(set(outputs))
        ],
        "human_promotion": "not_performed",
    }
    path = ROOT / "evidence" / "rebuild_receipt.json"
    path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"rebuilt {len(outputs)} active table transformations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
