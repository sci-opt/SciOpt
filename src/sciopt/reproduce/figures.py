"""Rebuild every active paper visual from sanitized primary trajectories."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import repo_root


METHOD_ORDER = (
    "random",
    "zero_shot",
    "rf_greedy",
    "linear_greedy",
    "mlp_greedy",
    "rf_logei",
    "gp_logei",
    "mlp_ensemble",
    "vbll",
)
LABELS = {
    "random": "Random",
    "zero_shot": "Zero-Shot",
    "rf_greedy": "RF Greedy",
    "linear_greedy": "Linear Greedy",
    "mlp_greedy": "MLP Greedy",
    "rf_logei": "RF LogEI",
    "gp_logei": "GP",
    "mlp_ensemble": "MLP Ensemble",
    "vbll": "VBLL",
    "llm_v2": "LLM-v2",
    "vbll_thompson": "VBLL (Thompson)",
    "sgpo": "SGPO",
}
COLORS = {
    "random": "#7f7f7f",
    "zero_shot": "#8c6d31",
    "rf_greedy": "#17becf",
    "linear_greedy": "#9467bd",
    "mlp_greedy": "#2ca02c",
    "rf_logei": "#bcbd22",
    "gp_logei": "#1f77b4",
    "mlp_ensemble": "#ff7f0e",
    "vbll": "#d62728",
    "llm_v2": "#4d4d4d",
    "vbll_thompson": "#d62728",
    "sgpo": "#000000",
}
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "<", ">")
PDF_METADATA = {
    "Author": "SciOpt",
    "Creator": "SciOpt reproduction artifact",
    "Producer": "Matplotlib",
    "CreationDate": datetime(2026, 7, 29, tzinfo=timezone.utc),
}


def _matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "pdf.fonttype": 42,
        }
    )
    return plt


def _save(fig, root: Path, stem: str) -> list[Path]:
    output = root / "figures/paper"
    output.mkdir(parents=True, exist_ok=True)
    png = output / f"{stem}.png"
    pdf = output / f"{stem}.pdf"
    fig.savefig(
        png,
        dpi=220,
        bbox_inches="tight",
        metadata={"Author": "SciOpt", "Description": stem},
    )
    fig.savefig(pdf, bbox_inches="tight", metadata={**PDF_METADATA, "Title": stem})
    return [png, pdf]


def _read(root: Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(root / "results/primary" / name)


def _endpoints(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["task", "modality", "method", "representation", "seed", "batch_size"]
    metrics = [
        "normalized_best_so_far",
        "best_so_far",
        "top1_count",
        "top5_count",
        "top10_count",
        "n_unique",
        "n_measured_unique",
    ]
    result = frame[keys].drop_duplicates().copy()
    for metric in metrics:
        selected = (
            frame.dropna(subset=[metric])
            .sort_values("round", kind="stable")
            .groupby(keys, dropna=False, as_index=False)
            .tail(1)[keys + [metric]]
        )
        result = result.merge(
            selected,
            on=keys,
            how="left",
            validate="one_to_one",
        )
    return result


def _write_csv(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.15g")
    return path


def build_schematic(root: Path) -> tuple[list[Path], list[Path]]:
    plt = _matplotlib()
    fig, axis = plt.subplots(figsize=(10.5, 3.2))
    axis.set_axis_off()
    boxes = [
        (0.02, "Candidate\nlibrary", "#dceaf7"),
        (0.22, "Frozen FM\nrepresentation", "#e5f5e0"),
        (0.44, "Nine reported\nmethods", "#fff2cc"),
        (0.66, "Measured\nselection", "#fce0dd"),
        (0.84, "Local trajectory\nledger", "#e7e1ef"),
    ]
    for x, label, color in boxes:
        axis.text(
            x,
            0.55,
            label,
            ha="left",
            va="center",
            transform=axis.transAxes,
            bbox={"boxstyle": "round,pad=0.55", "facecolor": color, "edgecolor": "#333333"},
            fontsize=12,
        )
    for start, stop in zip((0.15, 0.36, 0.58, 0.78), (0.215, 0.435, 0.655, 0.835)):
        axis.annotate(
            "",
            xy=(stop, 0.55),
            xytext=(start, 0.55),
            xycoords=axis.transAxes,
            arrowprops={"arrowstyle": "->", "lw": 1.8, "color": "#333333"},
        )
    axis.annotate(
        "update with observed value",
        xy=(0.53, 0.34),
        xytext=(0.70, 0.18),
        xycoords=axis.transAxes,
        ha="center",
        arrowprops={"arrowstyle": "->", "connectionstyle": "arc3,rad=.3"},
    )
    axis.set_title("SciOpt finite-pool optimization and local evidence flow", fontsize=14)
    outputs = _save(fig, root, "figure1_schematic")
    plt.close(fig)
    return outputs, []


def build_sequential(root: Path) -> tuple[list[Path], list[Path]]:
    plt = _matplotlib()
    endpoints = _endpoints(_read(root, "fmbo_sequential.parquet"))
    task_means = (
        endpoints.groupby(["modality", "task", "method"], as_index=False)[
            ["normalized_best_so_far", "top5_count"]
        ]
        .mean()
    )
    summary = (
        task_means.groupby(["modality", "method"], as_index=False)
        .agg(
            n_tasks=("task", "nunique"),
            normalized_best_so_far=("normalized_best_so_far", "mean"),
            top5_count=("top5_count", "mean"),
        )
    )
    derived = _write_csv(
        summary.sort_values(["modality", "method"]),
        root / "results/derived/fmbo_sequential_by_modality.csv",
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.2))
    for axis, modality in zip(axes.flat, ("protein", "chemistry", "rna", "dna")):
        subset = summary[summary["modality"] == modality].set_index("method")
        for index, method in enumerate(METHOD_ORDER):
            row = subset.loc[method]
            axis.scatter(
                row["normalized_best_so_far"],
                row["top5_count"],
                s=62,
                color=COLORS[method],
                marker=MARKERS[index],
                edgecolor="white",
                linewidth=0.6,
                label=LABELS[method],
                zorder=3,
            )
        axis.set_title(f"{modality.capitalize()} ({int(subset.n_tasks.max())} tasks)")
        axis.set_xlabel("Normalized best-so-far")
        axis.set_ylabel("Top-5% discoveries")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("Sequential optimization: modality-level method tradeoffs", y=0.99)
    fig.subplots_adjust(bottom=0.15, hspace=0.35, wspace=0.28)
    outputs = _save(fig, root, "figure2_sequential_pareto")
    plt.close(fig)
    return outputs, [derived]


def build_batch(root: Path) -> tuple[list[Path], list[Path]]:
    plt = _matplotlib()
    endpoints = _endpoints(_read(root, "fmbo_batch.parquet"))
    task_means = endpoints.groupby(
        ["task", "method", "batch_size"], as_index=False
    )[["normalized_best_so_far", "top5_count"]].mean()
    summary = (
        task_means.groupby(["method", "batch_size"], as_index=False)
        .agg(
            n_tasks=("task", "nunique"),
            normalized_best_so_far=("normalized_best_so_far", "mean"),
            top5_count=("top5_count", "mean"),
        )
        .sort_values(["method", "batch_size"])
    )
    derived = _write_csv(summary, root / "results/derived/fmbo_batch_scaling.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    for index, method in enumerate(METHOD_ORDER):
        subset = summary[summary.method == method]
        for axis, metric, ylabel in (
            (axes[0], "normalized_best_so_far", "Normalized best-so-far"),
            (axes[1], "top5_count", "Top-5% discoveries"),
        ):
            axis.plot(
                subset.batch_size,
                subset[metric],
                color=COLORS[method],
                marker=MARKERS[index],
                linewidth=1.8,
                label=LABELS[method],
            )
            axis.set_xscale("log", base=2)
            axis.set_xticks([24, 48, 96, 192, 384])
            axis.set_xticklabels(["24", "48", "96", "192", "384"])
            axis.set_xlabel("Batch size")
            axis.set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("Batch-size scaling over the frozen published cells")
    fig.subplots_adjust(bottom=0.25, wspace=0.28)
    outputs = _save(fig, root, "figure3_batch_scaling")
    plt.close(fig)
    return outputs, [derived]


def build_llm(root: Path) -> tuple[list[Path], list[Path]]:
    plt = _matplotlib()
    llm = _endpoints(_read(root, "llm_v2.parquet"))
    matched = _endpoints(_read(root, "llm_v2_matched_fmbo.parquet"))
    data = pd.concat([llm, matched], ignore_index=True)
    methods = ("llm_v2", "gp_logei", "vbll", "mlp_greedy")
    task_seed = data[data.method.isin(methods)].groupby(
        ["task", "method", "seed"], as_index=False
    )[["normalized_best_so_far", "top5_count"]].mean()
    task = task_seed.groupby(["task", "method"], as_index=False)[
        ["normalized_best_so_far", "top5_count"]
    ].mean()
    summary = (
        task.groupby("method", as_index=False)
        .agg(
            n_tasks=("task", "nunique"),
            normalized_best_so_far=("normalized_best_so_far", "mean"),
            nbsf_sem=("normalized_best_so_far", "sem"),
            top5_count=("top5_count", "mean"),
            top5_sem=("top5_count", "sem"),
        )
        .set_index("method")
        .loc[list(methods)]
        .reset_index()
    )
    derived = _write_csv(summary, root / "results/derived/llm_v2_matched_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    x = np.arange(len(methods))
    for axis, metric, sem, ylabel in (
        (axes[0], "normalized_best_so_far", "nbsf_sem", "Normalized best-so-far"),
        (axes[1], "top5_count", "top5_sem", "Top-5% discoveries"),
    ):
        axis.bar(
            x,
            summary[metric],
            yerr=summary[sem],
            color=[COLORS[m] for m in methods],
            capsize=3,
        )
        axis.set_xticks(x, [LABELS[m] for m in methods], rotation=20, ha="right")
        axis.set_ylabel(ylabel)
    fig.suptitle("Clean 49-task LLM-v2 comparison (five paired seeds)")
    fig.subplots_adjust(bottom=0.24, wspace=0.3)
    outputs = _save(fig, root, "figure4_llm_v2")
    plt.close(fig)
    return outputs, [derived]


def build_sgpo(root: Path) -> tuple[list[Path], list[Path]]:
    plt = _matplotlib()
    data = _read(root, "sgpo.parquet")
    summary = (
        data.groupby(["task", "method", "round"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_unique=("n_unique", "mean"),
            nbsf=("normalized_best_so_far", "mean"),
            nbsf_std=("normalized_best_so_far", "std"),
            top5_count=("top5_count", "mean"),
            top5_std=("top5_count", "std"),
        )
    )
    derived = _write_csv(summary, root / "results/derived/sgpo_figure_data.csv")
    tasks = ("gb1_4site", "phoq", "trpb_4site")
    task_labels = {"gb1_4site": "GB1", "phoq": "PhoQ", "trpb_4site": "TrpB"}
    methods = ("random", "mlp_greedy", "vbll_thompson", "sgpo")
    styles = {"random": "-", "mlp_greedy": "-", "vbll_thompson": "-", "sgpo": "--"}
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.6))
    for column, task in enumerate(tasks):
        for row, (metric, std, ylabel) in enumerate(
            (
                ("nbsf", "nbsf_std", "Normalized best-so-far"),
                ("top5_count", "top5_std", "Top-5% discoveries"),
            )
        ):
            axis = axes[row, column]
            for index, method in enumerate(methods):
                subset = summary[
                    (summary.task == task) & (summary.method == method)
                ].sort_values("round")
                x = subset.n_unique.to_numpy()
                mean = subset[metric].to_numpy()
                spread = subset[std].fillna(0).to_numpy()
                axis.plot(
                    x,
                    mean,
                    color=COLORS[method],
                    marker=MARKERS[index],
                    linestyle=styles[method],
                    markevery=2,
                    label=LABELS[method],
                )
                axis.fill_between(
                    x,
                    np.maximum(0, mean - spread),
                    (
                        np.minimum(1, mean + spread)
                        if metric == "nbsf"
                        else mean + spread
                    ),
                    color=COLORS[method],
                    alpha=0.10,
                )
            if row == 0:
                axis.set_title(task_labels[task])
            else:
                axis.set_xlabel("Unique proposed candidates")
            if column == 0:
                axis.set_ylabel(ylabel)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("SciOpt and SGPO on three densely measured landscapes")
    fig.subplots_adjust(bottom=0.13, hspace=0.25, wspace=0.25)
    outputs = _save(fig, root, "figure5_sgpo")
    plt.close(fig)
    return outputs, [derived]


BUILDERS = {
    "paper_figure_1": build_schematic,
    "paper_figure_2": build_sequential,
    "paper_figure_3": build_batch,
    "paper_figure_4": build_llm,
    "paper_figure_5": build_sgpo,
}


def rebuild_all(root: str | Path | None = None) -> dict[str, object]:
    root = repo_root(root)
    records = []
    for figure_id, builder in BUILDERS.items():
        outputs, derived = builder(root)
        records.append(
            {
                "id": figure_id,
                "outputs": [
                    {
                        "path": str(path.relative_to(root)),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                    for path in outputs
                ],
                "derived": [
                    {
                        "path": str(path.relative_to(root)),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                    for path in derived
                ],
            }
        )
    receipt = {
        "schema_version": "1.0",
        "generator": "sciopt.reproduce.figures",
        "figures": records,
    }
    path = root / "figures/rebuild_receipt.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt
