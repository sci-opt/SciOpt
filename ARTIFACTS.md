# Artifact contents and boundaries

The authoritative inventory is
[`manifests/release.yaml`](manifests/release.yaml). It distinguishes five
manifest roles: release, asset/license, experiment, result, and
figure/claim/evidence. Within the asset/license role,
[`manifests/dataset_sources.yaml`](manifests/dataset_sources.yaml) is the
reviewed paper/source/rights record and
[`manifests/assets.yaml`](manifests/assets.yaml) is its generated operational
ledger. The exact nine-method roster, acquisition rules, training
hyperparameters, and execution-seed normalization are independently pinned in
[`configs/paper/method_contract.yaml`](configs/paper/method_contract.yaml).

Included in the release archive:

- runtime, exact configurations, and frozen dependency lock;
- sanitized per-run/per-step primary trajectories and aggregate calibration
  cells (without per-candidate predictions or labels);
- mechanically generated derived/statistical tables;
- rendered paper/rebuttal figures and rebuild receipts;
- clean LLM-v2 and SGPO execution surfaces;
- all 61 FMBO task pools plus the three full SGPO measured landscapes; and
- tests, rights receipts, release validation, and practitioner documentation.

Self-containment boundary:

- Offline verification, registered evidence-table rebuilds, figure rebuilds,
  and CPU smoke checks require only archive contents.
- Exact experiment reruns additionally require the immutable model weights,
  checkpoints, and embeddings declared in `manifests/assets.yaml`,
  `manifests/feature_assets.csv`, `manifests/representation_assets.csv`, and
  `manifests/saprot_structure_assets.csv`.
- The exact local Qwen source-build and engine contract is included at
  `configs/production/qwen_vllm.yaml`; model weights remain checksum-pinned
  external assets.
- The release contains sanitized trajectories rather than prompts, responses,
  service identifiers, per-candidate prediction dumps, or unselected labels.

Build and inspect the release:

```bash
uv run --no-sync sciopt-reproduce verify --offline
uv run --no-sync python scripts/build_release_archive.py
```
