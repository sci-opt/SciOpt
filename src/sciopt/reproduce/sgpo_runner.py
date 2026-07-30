"""Isolated launcher for the vendored paper-final SGPO baseline."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .artifacts import RunRecorder
from .sgpo_tasks import get_task


@dataclass(frozen=True)
class SGPOBaselineConfig:
    task: str
    seed: int
    output_dir: Path
    artifact_root: Path
    repo_root: Path
    n_initial: int = 100
    n_per_round: int = 100
    n_rounds: int = 9


def vendor_root() -> Path:
    root = Path(__file__).resolve().parents[1] / "_vendor" / "sgpo"
    if not (root / "iterativeBO.py").exists():
        raise FileNotFoundError("the minimal SGPO snapshot is not installed")
    return root


def run_sgpo(config: SGPOBaselineConfig) -> Path:
    spec = get_task(config.task)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    work = config.output_dir / "_sgpo_work"
    work.mkdir(exist_ok=True)
    checkpoint = config.artifact_root / "checkpoints" / spec.sgpo_checkpoint / "best_model.ckpt"
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"missing {checkpoint}; stage the checksum-pinned asset with "
            "`sciopt-assets stage --asset <id> --from <path>`"
        )
    pool = spec.load_pool(config.repo_root)
    pool_csv = work / "fitness.csv"
    pool.loc[:, ["Combo", "Fitness"]].rename(columns={"Fitness": "fitness"}).to_csv(pool_csv, index=False)
    checkpoint_dest = work / "checkpoints" / spec.sgpo_checkpoint / "best_model.ckpt"
    checkpoint_dest.parent.mkdir(parents=True, exist_ok=True)
    if not checkpoint_dest.exists():
        checkpoint_dest.symlink_to(checkpoint)

    fasta = (
        config.repo_root
        / "configs"
        / "paper"
        / "sgpo_comparison"
        / "initialization"
        / config.task
        / f"seed_{config.seed}.fasta"
    )
    if not fasta.exists():
        raise FileNotFoundError(fasta)
    exp_dir = (config.output_dir / "raw").resolve()
    exp_name = f"sciopt_{config.task}_s{config.seed}"
    overrides = [
        f"data={spec.sgpo_data_config}",
        f"seed={config.seed}",
        f"exp_name={exp_name}",
        f"problem.exp_dir={exp_dir}",
        f"pretrained_ckpt={spec.sgpo_checkpoint}",
        "model=mdlm",
        "problem=protein_classifier_discrete",
        "algorithm=daps_discrete",
        f"num_rounds={config.n_rounds}",
        f"num_samples={config.n_per_round}",
        "n_repeats=1",
        "random_init=true",
        f"problem.data.from_fasta={fasta.resolve()}",
        f"data.data_path={pool_csv.resolve()}",
        "algorithm.method.alpha=128",
        "algorithm.method.num_steps=50",
        "algorithm.method.ode_steps=20",
        "algorithm.method.mh_steps=1000",
        "algorithm.method.max_dist=1",
        "problem.train.wandb=false",
    ]
    bootstrap = (
        "from sciopt.reproduce import sgpo_flash_attn,sgpo_compat; "
        "import runpy,sys,types; "
        "tracker=types.ModuleType('wandb'); "
        "tracker.init=lambda *a,**k: None; "
        "tracker.log=lambda *a,**k: None; "
        "tracker.finish=lambda *a,**k: None; "
        "sys.modules.setdefault('wandb',tracker); "
        "sys.argv=['iterativeBO.py',*sys.argv[1:]]; "
        f"runpy.run_path({str(vendor_root() / 'iterativeBO.py')!r},run_name='__main__')"
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(vendor_root()), environment.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    environment["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"
    environment["SCIOPT_SGPO_SHIMS"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", bootstrap, *overrides],
        cwd=work,
        env=environment,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"SGPO exited with status {result.returncode}")
    matches = list((exp_dir / spec.sgpo_data_config / "mdlm" / exp_name).glob("*/BO_summary.csv"))
    if len(matches) != 1:
        raise RuntimeError(f"expected one SGPO output under {exp_dir}, found {matches}")
    destination = config.output_dir / "BO_summary.csv"
    shutil.copyfile(matches[0], destination)
    summary = pd.read_csv(destination).sort_values("round", kind="stable")
    recorder = RunRecorder(
        config.output_dir,
        task=config.task,
        method="sgpo",
        seed=config.seed,
        config={
            "n_initial": config.n_initial,
            "n_per_round": config.n_per_round,
            "n_rounds": config.n_rounds,
            "checkpoint": spec.sgpo_checkpoint,
        },
        candidate_id_column="Combo",
    )
    for round_number, proposals in summary.groupby("round", sort=True):
        recorder.record_proposals(
            proposals,
            pool,
            round_number=int(round_number),
            candidate_id_fn=spec.candidate_id,
            requested=config.n_initial if int(round_number) == 0 else config.n_per_round,
            is_initial=int(round_number) == 0,
        )
    recorder.complete()
    return destination
