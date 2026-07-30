# SciOpt reproduction artifact

SciOpt is a reproduction package for 61 finite-pool scientific
optimization tasks. It ships sanitized primary trajectories, exact experiment
manifests, statistical evidence, and every active paper/rebuttal figure.

The archive is self-contained for offline result verification, all registered
table and figure rebuilds, and CPU smoke checks. Exact experiment reruns use
the bundled task pools but additionally require the immutable model revisions
and checksum-pinned derived assets listed in
[`manifests/assets.yaml`](manifests/assets.yaml),
[`manifests/feature_assets.csv`](manifests/feature_assets.csv),
[`manifests/representation_assets.csv`](manifests/representation_assets.csv),
and
[`manifests/saprot_structure_assets.csv`](manifests/saprot_structure_assets.csv).

The paper roster contains **nine reported methods**, not nine learned
surrogates: Random and Zero-Shot are baselines, and the random forest appears
with Greedy and LogEI acquisition strategies.

Three status labels are used deliberately:

- **offline verified**: shipped primary trajectories reproduce a result;
- **independently rerun**: the declared experiment matrix was executed again;
- **externally blocked**: a rerun still requires a rights-gated dataset,
  checkpoint, embedding, or model.

Automated checks never promote scientific claims. All active claims remain
`verified_pending_human_promotion` in
[`manifests/claims.yaml`](manifests/claims.yaml).

## Exact reported method contract

[`configs/paper/method_contract.yaml`](configs/paper/method_contract.yaml) is
the machine-readable crosswalk between the nine release IDs, their exact
method YAMLs, and the relevant draft locations. The offline verifier checks
every listed setting and config hash.

| Release method | Exact configuration | Draft locator |
|---|---|---|
| `random` | uniform sampling without replacement | Table `tab:methods`; Appendix “Random” |
| `zero_shot` | cached pseudo-likelihood + ArgMax; no fitted surrogate | Table `tab:methods`; Appendix “Zero-Shot” |
| `rf_greedy` | 100-tree RF, `random_state=42`, standardized targets + ArgMax | Table `tab:methods`; Appendix “Random Forest” |
| `linear_greedy` | **full AdamW/SGD-trained** `DeterministicHead(num_layers=0)`, 3,000 epochs, patience 100, batch 32, LR `3e-4`, WD `1e-3` + ArgMax | Table `tab:methods`; Appendix “Linear ArgMax”; Table `tab:method-hparams` |
| `mlp_greedy` | one 128-unit ELU hidden layer with the same optimizer budget as Linear + ArgMax | Table `tab:methods`; Appendix “MLP ArgMax”; Table `tab:method-hparams` |
| `rf_logei` | the same 100-tree RF with tree variance + LogEI | Table `tab:methods`; Appendix “Random Forest” |
| `gp_logei` | exact scaled Matérn-5/2 GP, constant mean, standardized targets, normalized inputs + LogEI | Table `tab:methods`; Appendix GP paragraph |
| `mlp_ensemble` | **five-head MLP Ensemble + pick-one-head Thompson sampling**; a fresh head draw is made for each batch member | Table `tab:methods`; “Acquisition functions”; Appendix “MLP Ensemble” |
| `vbll` | 128-unit ELU projection, dense posterior, prior scale 1, Wishart scale/DoF 10, linear `1/N` regularization, LR `1e-3`, batch 64 + Thompson sampling | Table `tab:methods`; Appendix `app:vbll`; Table `tab:method-hparams` |

The contract fixes MLP Ensemble to pick-one-head Thompson sampling and Linear
to the fully trained `DeterministicHead(num_layers=0)` configuration. Release
seed labels are always `1..5`; exact MLP-Ensemble reruns use execution seeds
`0..4`, as declared in the experiment manifests.

## Install from a clean clone

Python 3.11 or 3.12 and
[`uv`](https://docs.astral.sh/uv/getting-started/installation/) are supported.
Use a cache inside the checkout so a read-only shared cache cannot break
installation:

```bash
git clone <release-url> sciopt
cd sciopt

export UV_CACHE_DIR="$PWD/.uv-cache"
uv sync --frozen --group dev
```

The frozen lock covers both Python versions. Python 3.12 is recommended for
ESM-C feature production. A CPU verification container recipe is provided at
[`containers/reproduce.Dockerfile`](containers/reproduce.Dockerfile).

If installation inherits an unwritable cache, set `UV_CACHE_DIR` as above and
retry. If model extras conflict with a host CUDA stack, keep the core
environment for verification. Exact Qwen runs use the isolated source-built
runtime below; SGPO and embedding production use their respective extras.

## Verify the published artifact offline

```bash
export UV_CACHE_DIR="$PWD/.uv-cache"
uv run --no-sync sciopt-reproduce verify --offline
```

This gate requires no network, credentials, external tracker, model weights,
GPU, or undistributed raw dataset. It validates:

- experiment matrices, seeds, the exact nine-method contract, configuration
  receipts, and declared gaps;
- primary trajectory schemas, hashes, unique cells, and monotone budgets;
- evidence and figure/claim mappings with rebuild receipts;
- task-level rights and release-archive decisions;
- source, result, figure, metadata, and archive release-safety checks.

Warnings identify declared published gaps and assets needed for independent
reruns; they are not silently treated as completed reruns.

## Rebuild all tables and figures

```bash
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
uv run --no-sync sciopt-reproduce figures --all
```

The command first rebuilds every distributed-primary statistical table, then
all five active paper figures as PNG and PDF. Outputs and hashes are recorded
in:

- [`evidence/rebuild_receipt.json`](evidence/rebuild_receipt.json);
- [`figures/rebuild_receipt.json`](figures/rebuild_receipt.json);
- [`manifests/evidence.yaml`](manifests/evidence.yaml); and
- [`manifests/figures.yaml`](manifests/figures.yaml).

Every active evidence table rebuilds from shipped sanitized primary results or
the shipped cohort metadata, and every table is mapped to at least one active
paper or rebuttal claim.

## Paper and rebuttal result crosswalk

The locators below use the labels in the submitted `paper.tex` and the
headings in the final submitted responses.

| Draft or response location | Authoritative artifact output | Status |
|---|---|---|
| Paper Figure 2, `fig:pareto_sequential`; Reviewer gwxJ Q1; statistical appendix “Neural methods versus GP” and “Full within-neural matrix” | `results/derived/fmbo_sequential_by_modality.csv`; `evidence/tables/headline_aggregate.csv`; `headline_modality.csv`; `within_neural.csv` | Rebuilt from the 61-task, five-seed primary trajectories; reported numerical fields match the clean rebuttal |
| Paper Figure 3, `fig:batch_scaling`; Reviewer 4qCZ W1; Reviewer YbYw consolidated findings | `results/derived/fmbo_batch_scaling.csv`; `manifests/gaps/fmbo_batch_missing_cells.csv` | Rebuilt from the published batch subset; all 180 absent cells are exact, enumerated MLP-Ensemble Thompson cells |
| Paper Figure 4, `fig:llm_icl`; Reviewer gwxJ Q2 | `results/derived/llm_v2_matched_summary.csv`; `evidence/tables/llm_matched_comparison.csv`; `llm_gb1_summary.csv`; `llm_pool_matching.csv` | The 49-task LLM-v2 endpoints, GB1 median/recovery summary, and pool-matching receipt rebuild exactly. Arms use the same initialization policy and aligned seed labels; candidate-level start equality is not claimed because sanitized trajectories omit candidate identities |
| Paper Figure 5, `fig:sgpo_baseline`; Reviewer YbYw §1 | `results/derived/sgpo_figure_data.csv`; `evidence/tables/sgpo_summary.csv` | Exact offline rebuild of the three-task, four-method, five-seed comparison |
| Reviewer gwxJ Q3; statistical appendix Q3 | `evidence/tables/alt_backbone_aggregate_pareto.csv`; `alt_backbone_metric_ranks.csv`; `q3_neural_family_significance.csv`; `q3_neural_vs_individual_significance.csv`; `manifests/gaps/fmbo_alternative_backbone_missing_cells.csv` | All 61 tasks and the exact nine-method roster; the exact two missing MLP-Ensemble cells are disclosed. Random reuses its representation-independent primary trajectory |
| Reviewer 4qCZ W1 “Representation control”; Reviewer YbYw “Representations/backbones” | `evidence/tables/representation_bo_comparison.csv` | Exact submitted +8.74 and +11.20 elite differences under the fixed VBLL optimizer. The T5 VBLL cells are multiplicity-only support for the submitted six-test Holm values |
| Reviewer YbYw §3 “Calibration analysis” | `evidence/tables/calibration_elite_summary.csv`; `calibration_elite_direction.csv`; `calibration_elite_coverage.csv` | Exact ECE levels, elite-minus-pool differences, worse-task counts, adjusted tests, and standardized-residual medians from sanitized cells |
| Reviewer 4qCZ W2; Reviewer YbYw “Audits” | `configs/paper/cohort.yaml#objective_provenance`; `manifests/assets.yaml` | Exact 58 measured / 3 computed classification and the three computed task identities |
| Reviewer 4qCZ W3 | `evidence/tables/recovery_by_scope_method.csv`; `recovery_pool_relationships.csv`; `recovery_rank_stability.csv` | Exact submitted eight-method display (RF means RF Greedy; RF LogEI was not displayed), including rho 0.976 and the 54-pool diagnostics |

The reported Linear method everywhere in the active result graph is the fully
trained `DeterministicHead(num_layers=0)`.

## Fast family smoke checks

These are bounded local checks with visible output:

```bash
uv run --no-sync sciopt-reproduce smoke --family fmbo
uv run --no-sync sciopt-reproduce smoke --family llm
uv run --no-sync sciopt-reproduce smoke --family sgpo
```

- FMBO executes two synthetic CPU selection rounds.
- LLM uses a mocked provider path to check all 49 clean configs, the frozen
  model revision, prompt-label hygiene, and parser behavior.
- SGPO validates its 60-cell contract, upstream commit, task mapping, and
  frozen initializations without loading a checkpoint.

## Run one FMBO task

Compose a low-level task/method configuration:

```bash
uv run --no-sync python scripts/compose_paper_config.py aav vbll \
  --foundation-model primary --batch-size 1 --seed 1

uv run --no-sync sciopt-bo \
  --config .sciopt_artifacts/configs/aav__vbll__primary__b1.yaml
```

This needs the task CSV and the exact cached embedding declared by the
configuration. Stage assets first when they are not in the checkout.

To exercise the exact manifest executor on one cell:

```bash
uv run --no-sync sciopt-reproduce run \
  --manifest fmbo_sequential --profile full --backend local --max-cells 1
```

Completed cells receive local checksum receipts below `runs/`; rerunning the
same command skips matching completed cells.

## Run clean LLM-v2

The full clean comparison is 49 tasks × five seeds = 245 runs and 24,500
declared model calls:

```bash
bash scripts/build_qwen_vllm_env.sh \
  --prefix .qwen-vllm --source-dir .qwen-vllm-source

export HF_HOME="$PWD/.sciopt_assets/huggingface"
mkdir -p "$HF_HOME/hub"
PYTHONPATH=src .qwen-vllm/bin/python scripts/prefetch_paper_models.py \
  --set primary --additional-model qwen --cache-dir "$HF_HOME/hub"

export VLLM_USE_V1=1
export TOKENIZERS_PARALLELISM=false
uv run --no-sync sciopt-reproduce status --manifest llm_v2
PYTHONPATH=src .qwen-vllm/bin/python -m sciopt.reproduce.cli run \
  --manifest llm_v2 --profile full --backend local
```

[`configs/production/qwen_vllm.yaml`](configs/production/qwen_vllm.yaml)
freezes Python 3.12.11, CUDA 12.9.1, GCC 13.2.0, CMake 3.31.6, PyTorch
2.11.0, Transformers 4.57.6, the exact vLLM source commit, the SciOpt runtime
packages, and every engine flag. The CUDA environment is intentionally
separate from the CPU verification lock. The exact engine uses one GPU with
at least 80 GB memory and tensor parallelism 1; it loads the model once per
task, runs seeds 1–5 sequentially, and clears state and the prefix cache
between seeds.

The experiment manifest additionally freezes the prompt implementation hash,
inference runtime, model ID and revision, per-task output-token caps, parser
version, initialization, and budget. Local inference uses the prefetched
pinned model snapshot and requires no hosted model service.

Authoritative service output is the local append-only ledger below
`$SCIOPT_RUN_DIR`. Prompts and raw responses are excluded from release
trajectories.

The matched FMBO manifest composes the same task/method settings while copying
each LLM task’s frozen `subsample_path`; GB1 disables embedding-space
deduplication to preserve the identical full pool. The remaining full-pool
tasks use the submitted pool policy, including the nine disclosed
small embedding-dedup differences.

## Run SGPO

SGPO verification and CPU smoke are self-contained:

```bash
uv run --no-sync sciopt-reproduce status --manifest sgpo_comparison
uv run --no-sync sciopt-reproduce smoke --family sgpo
```

The three full measured landscapes are bundled. A full rerun currently fails
closed until the three MDLM checkpoints and three checksum-pinned embedding
tables pass their declared asset gates:

```bash
uv sync --frozen --extra sgpo
uv run --no-sync sciopt-assets status
uv run --no-sync sciopt-assets stage --asset mdlm-gb1 --from /authorized/checkpoint
uv run --no-sync sciopt-assets verify --asset mdlm-gb1
uv run --no-sync sciopt-reproduce run \
  --manifest sgpo_comparison --profile full --backend local
```

Staging checks immutable identity; it does not accept upstream terms for the
user. SGPO’s upstream commit, Apache-2.0 license, third-party notice,
initialization files, and checkpoint receipts are under
[`src/sciopt/_vendor/sgpo`](src/sciopt/_vendor/sgpo) and
[`artifacts/sgpo_comparison`](artifacts/sgpo_comparison).
Tracking is disabled in the compatibility launcher; local files are
authoritative.

## Launch or plan a complete matrix

Available manifests:

```text
fmbo_sequential
fmbo_batch
fmbo_alternative_backbone
llm_v2
llm_v2_matched_fmbo
sgpo_comparison
rebuttal_representation_bo
rebuttal_analyses
```

Local execution:

```bash
uv run --no-sync sciopt-reproduce run \
  --manifest fmbo_sequential --profile full --backend local
```

Generic Slurm plan:

```bash
uv run --no-sync sciopt-reproduce run \
  --manifest fmbo_sequential --profile full --backend slurm
```

The Slurm backend writes a cell JSONL and generic array script under the
manifest output directory. It does **not** submit a job and contains no
account, partition, hostname, or institutional filesystem. Review its resource
requests, add settings appropriate to your system, then submit it yourself.

Approximate full-profile envelopes are frozen per manifest:

| Family | CPU/GPU | Memory | Disk | Additional requirement |
|---|---:|---:|---:|---|
| FMBO | 1 GPU, 8 CPU | 64 GB | 80–300 GB | cached FM embeddings |
| LLM-v2 | 1 GPU (≥80 GB), 16 CPU | 256 GB | 120 GB | pinned local model; 24,500 calls |
| SGPO | 1 GPU, 8 CPU | 64 GB | 15 GB | checkpoints, pools, embeddings |

These are planning estimates, not performance guarantees. Inspect the selected
manifest for its specific runtime envelope.

## Assets and rights

The reviewed paper/source/rights record is
[`manifests/dataset_sources.yaml`](manifests/dataset_sources.yaml);
[`manifests/assets.yaml`](manifests/assets.yaml) is its generated task-level
operational ledger. Together they separately record software, raw-data,
processed-data, model-weight, paper, and derived-result rights, with source
revision or DOI, license URL, retrieval date, hashes, attribution, archive
decision, and review status. The distribution-level determinations are
summarized in [`DATA.md`](DATA.md).

The exact-rerun inventory is split by artifact type:

| Artifact family | Included in archive | Exact rerun contract |
|---|---|---|
| 61 FMBO task pools and 3 SGPO measured landscapes | yes | hashes and task-level rights in `manifests/assets.yaml` |
| sanitized primary trajectories and published derived evidence | yes | hashes and schemas in `manifests/results.yaml` and `manifests/evidence.yaml` |
| 8 scientific FM snapshots, Qwen, and T5 | no | immutable model IDs/revisions in `manifests/assets.yaml` |
| isolated Qwen/vLLM runtime | recipe included | exact source/toolchain/engine pins in `configs/production/qwen_vllm.yaml` and `scripts/build_qwen_vllm_env.sh` |
| 122 primary/alternative FM feature tables | no | per-file SHA-256, row count, dimension, and producer in `manifests/feature_assets.csv` |
| 60 representation-control tables | no | per-file SHA-256 and exact training recipe in `manifests/representation_assets.csv` and `configs/production/representation_controls.yaml` |
| 18 SaProt 3Di tables | no | per-file SHA-256 and row-alignment contract in `manifests/saprot_structure_assets.csv` |
| 3 SGPO checkpoints and 3 ESM-C tables | no | immutable receipts in `manifests/assets.yaml` |

```bash
uv run --no-sync sciopt-assets status
uv run --no-sync sciopt-assets verify --asset feature:primary:aav
```

`status` computes family counts and availability from all four asset
manifests. `verify` checks a selected staged file against its immutable hash;
`verify --asset all` is intentionally strict and fails while any declared
external file is absent. All 61 processed task pools are
`verified-redistributable` and enter the release archive.

## Build the release archive

```bash
uv run --no-sync python scripts/build_release_archive.py
```

The deterministic builder includes only files declared by
`manifests/release.yaml`, applies the task-level rights filter, validates the
resulting source and archive, and writes a file/hash receipt beside the
archive.

## Outputs, resume, and failure recovery

- Local runs: `runs/<manifest>/cells/`
- Sanitized primary results: `results/primary/`
- Figure-ready tables: `results/derived/`
- Statistical evidence: `evidence/tables/`
- Rendered visuals: `figures/paper/`

The manifest resume key is authoritative. A cell is complete only when its
result and checksum receipt exist. Failed cells do not receive a completion
marker and are retried. Existing inconsistent staged assets are never
overwritten. Seeds are exactly 1–5 in the release schema; execution offsets
needed for exact reruns are explicit in each manifest.

## Which manifest should I inspect?

| Question | Manifest |
|---|---|
| What is in the release archive? | `manifests/release.yaml` |
| What paper, source, and license supports a task? | `manifests/dataset_sources.yaml` |
| May an asset be bundled or staged? | `manifests/assets.yaml` |
| Which exact FM feature, representation, or SaProt input file is required? | `manifests/feature_assets.csv`, `manifests/representation_assets.csv`, `manifests/saprot_structure_assets.csv` |
| Which exact local Qwen toolchain and engine settings are required? | `configs/production/qwen_vllm.yaml` |
| What exact cells and command define a run? | `manifests/experiments/*.yaml` |
| Which exact method configuration and acquisition is reported? | `configs/paper/method_contract.yaml` |
| Which sanitized result shard is complete? | `manifests/results.yaml` |
| How does a table or figure map to a claim? | `manifests/evidence.yaml`, `manifests/figures.yaml`, `manifests/claims.yaml` |

The source code is MIT licensed. Dataset, model, and vendored-code terms remain
separate; see [`DATA_LICENSES.yaml`](DATA_LICENSES.yaml) and
[`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES).
