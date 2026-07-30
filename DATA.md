# Data, paper, license, and staging contract

The release bundles all 61 processed task pools. It also bundles the three
measured landscapes used by the SGPO comparison: GB1 and TrpB under their
reviewed FLIP2 receipts and PhoQ under its CLADE/Zenodo receipt.

This is an evidence-backed release decision, not legal advice. It follows the
license or rights statement attached to each exact immutable distribution,
with source and processed-file hashes recorded in
[`manifests/dataset_sources.yaml`](manifests/dataset_sources.yaml).

## Authoritative records

The files have distinct roles:

- [`configs/paper/cohort.yaml`](configs/paper/cohort.yaml) freezes task names,
  paths, schemas, row counts, and processed SHA-256 hashes. Its `source` field
  is the benchmark *import family*, not necessarily the primary origin.
- [`manifests/dataset_sources.yaml`](manifests/dataset_sources.yaml) is the
  reviewed human source: exact primary papers, actual data distributions,
  revisions/DOIs, file receipts, licenses, caveats, and all 61 task mappings.
- [`manifests/assets.yaml`](manifests/assets.yaml) is mechanically generated
  from that source manifest. It drives staging, verification, and the release
  archive rights filter.
- [`manifests/feature_assets.csv`](manifests/feature_assets.csv) freezes every
  primary and alternative FM feature table by model, path, SHA-256, row count,
  byte count, and embedding dimension.
- [`manifests/representation_assets.csv`](manifests/representation_assets.csv)
  and
  [`manifests/saprot_structure_assets.csv`](manifests/saprot_structure_assets.csv)
  freeze the representation-control and SaProt structural inputs separately.
- [`configs/production/qwen_vllm.yaml`](configs/production/qwen_vllm.yaml)
  freezes the isolated local Qwen toolchain, vLLM source commit, model
  revision, engine flags, and runtime package versions.
- [`DATA_LICENSES.yaml`](DATA_LICENSES.yaml) is a compatibility pointer; it
  intentionally does not duplicate counts or legal conclusions.

The source manifest identifies 39 distinct primary papers and 13 processed
data distributions. Several task names share a paper or distribution; they
are not treated as independent source claims.

## Audit result by actual distribution

| Actual data distribution | Tasks | Data terms used for release | Decision |
|---|---:|---|---|
| MoleculeACE snapshot plus ChEMBL | 9 | ChEMBL CC BY-SA 3.0; MoleculeACE code MIT separately | bundled |
| MolPAL publication-tag Enamine10k files | 1 | repository-level MIT grant co-distributed with the exact files | bundled |
| Organic-laser Zenodo 10909257 | 1 | CC BY 4.0 | bundled |
| Harvard Clean Energy Project Figshare 9640427 | 1 | CC BY 4.0 | bundled |
| PARM/GEO GSE301246 v2_MH4 folds | 5 | NCBI GEO explicitly places no restrictions on use or distribution | bundled |
| DeepSTARR Zenodo 5502060 | 2 | CC BY 4.0 | bundled |
| Random Promoter DREAM Zenodo 10633252 | 1 | CC BY 4.0 | bundled |
| Gosai evaluator Zenodo 14757152 | 3 | CC BY 4.0 | bundled |
| FLIP2 Zenodo 18433203 and task receipts | 8 | versioned CC BY 4.0 distribution; upstream task terms retained | bundled |
| ProteinGym Zenodo 15293562 substitutions | 8 | distribution-level MIT | bundled |
| SaProtHub AsCas12f pinned dataset | 1 | MIT | bundled |
| CLADE v1.0.0 PhoQ Zenodo archive | 1 | immutable Zenodo deposit marked Other (Open) | bundled |
| RNAGym pinned dataset | 20 | CC BY 4.0 | bundled |

Paper licenses, software licenses, and data licenses are never collapsed. For
example, MoleculeACE software is MIT while its ChEMBL-derived data are handled
under CC BY-SA 3.0. The PARM software agreement and article license are
separate from the GSE301246 data distribution; the release decision follows
GEO's data terms.

## Source identities

- `enamine10k` is the Enamine Discovery Diversity Set used by Graff,
  Shakhnovich, and Coley's MolPAL study
  ([doi:10.1039/D0SC06805E](https://doi.org/10.1039/D0SC06805E)).
- `laser_multi10k` comes from Strieth-Kalthoff et al.'s organic-laser study
  ([doi:10.1126/science.adk9227](https://doi.org/10.1126/science.adk9227))
  and its CC BY 4.0 Zenodo deposit.
- `photovoltaics_pce10k` is the 2.3-million-molecule Harvard Clean Energy
  Project dataset described by Hachmann et al. in 2014
  ([doi:10.1039/C3EE42756K](https://doi.org/10.1039/C3EE42756K)).
- `hydro` maps to Escobedo et al.'s hydrophobic-core landscape
  ([doi:10.1101/2024.05.11.593672](https://doi.org/10.1101/2024.05.11.593672)).
- `dream` maps to Rafi et al.'s Random Promoter DREAM study and the later
  standalone CC BY 4.0 Zenodo distribution.
- `cas12f` maps to Hino et al.'s AsCas12f deep-mutational scan
  ([doi:10.1016/j.cell.2023.08.031](https://doi.org/10.1016/j.cell.2023.08.031))
  and the independently licensed pinned SaProtHub table.

Every ProteinGym and RNAGym task also has its assay-level paper mapping in the
source manifest. Shared studies are explicit: one Roberts paper supplies four
RNA tasks, one McRae paper supplies two, and one Zhang paper supplies three.

## Distribution receipts

`enamine10k` uses MolPAL's exact `publication` tag
(`fc0b913c87200e28bfc2e36028f559961f2f438b`). That immutable release
co-distributes `Enamine10k_scores.csv.gz`, `Enamine10k.csv.gz`, and the MIT
license. The audited files are byte-identical to the later pinned repository
snapshot. The 10,000-row task pool is a deterministic subset of the 10,449
scored rows.

The five Barbadilla tasks all trace to the same five public v2_MH4 normalized
folds in GEO GSE301246. NCBI states that it places no restrictions on use or
distribution of GEO data. Each source fold now has an exact byte count and
SHA-256 receipt; the five task pools share the same selected DNA rows and
differ only in their basal or treatment-minus-control target.

The original 2015 PhoQ paper reports the 160,000-member four-site experiment,
but the full 140,517-row processed fitness workbook was later supplied by the
Laub lab to the CLADE study. CLADE's authors deposited that workbook in the
immutable v1.0.0 Zenodo archive
([doi:10.5281/zenodo.5585394](https://doi.org/10.5281/zenodo.5585394)),
marked `Other (Open)`. The archived workbook is byte-identical to its first
public GitHub deposit from 26 May 2021 and to the later CLADE copy.

## Inspect and stage assets

```bash
uv run --no-sync sciopt-assets status
uv run --no-sync sciopt-assets verify --asset feature:primary:aav
uv run --no-sync sciopt-assets stage \
  --asset feature:primary:aav --from /path/to/authorized/file
```

The status command computes counts from the generated ledger. All 61 task
pools are present in the release. Staging remains available for alternate
asset roots and verifies that:

1. requires a known immutable hash;
2. verifies the source before copying;
3. never replaces a tracked/bundled file through the asset CLI; and
4. never records or implies acceptance of upstream terms.

An external tree can be selected with `SCIOPT_ASSET_ROOT`. Status enumerates
122 FM feature tables, 60 representation-control tables, 18 SaProt structural
tables, the model snapshots, and the SGPO checkpoint/embedding inputs. Every
file-like rerun input has an exact logical path and, where a frozen file
exists, a SHA-256 receipt.

The compatibility staging command remains available for complete authorized
asset trees:

```bash
uv run --no-sync python scripts/stage_paper_data.py stage \
  --source-root /authorized/assets --dry-run
```

## Feature parquets

There are 61 tasks and two declared backbone tracks, defining 122 canonical
feature outputs. Model IDs and immutable revisions are in the cohort; adapters
and batching constraints are in
[`configs/paper/parquet_production.yaml`](configs/paper/parquet_production.yaml).

Canonical Arrow columns:

| Column | Type | Meaning |
|---|---|---|
| `row_id` | `int64` | source row |
| `sequence` | `string` | exact model input |
| `target` | `float32` | measured objective |
| `pll` | `float32` | declared model score |
| `ppl` | `float32` | `exp(-pll)` |
| `emb` | fixed-size `float16` list | pooled representation |

An offline, explicitly non-scientific writer smoke:

```bash
uv run --no-sync python scripts/produce_paper_parquets.py \
  --task nelfe_aptamer --foundation-model primary \
  --backend deterministic --smoke-n 4
```

Real production installs only the appropriate locked extra, resolves the
pinned model revision, validates row order/schema, writes atomically, and
records a portable sidecar receipt. It never substitutes a different model or
representation when an asset is unavailable.

The exact full production command is:

```bash
uv run --no-sync python scripts/prefetch_paper_models.py \
  --set all --additional-model all
uv run --no-sync python scripts/produce_paper_parquets.py \
  --all --foundation-model both --offline
```

The 122 expected output identities and hashes are in
[`manifests/feature_assets.csv`](manifests/feature_assets.csv). The alternative
protein track additionally requires the 18 row-aligned structural-alphabet
tables in
[`manifests/saprot_structure_assets.csv`](manifests/saprot_structure_assets.csv).
Their schema, pLDDT threshold, token fusion, and task-specific threading
strategies are frozen in
[`configs/production/saprot_structures.yaml`](configs/production/saprot_structures.yaml).
Live structure lookup and sequence-only substitution are disabled for exact
reruns.

## Representation-control parquets

The representation rebuttal uses exactly 20 tasks and three representation
families: the one-hot pool autoencoder, pool-trained denoising Transformer,
and frozen T5-base control. The complete training, pooling, seed, optimizer,
epoch, batch, vocabulary, and model-revision contract is in
[`configs/production/representation_controls.yaml`](configs/production/representation_controls.yaml).

```bash
uv run --no-sync python scripts/produce_representation_controls.py \
  --all --representation all --device auto --offline
```

The producer validates every output against the 60-file receipt matrix in
[`manifests/representation_assets.csv`](manifests/representation_assets.csv);
an existing mismatched file is never silently reused.

## Local Qwen runtime

The clean LLM-v2 rerun does not install vLLM into the core CPU environment.
Its source-built CUDA contract is
[`configs/production/qwen_vllm.yaml`](configs/production/qwen_vllm.yaml), and
the fail-fast builder is
[`scripts/build_qwen_vllm_env.sh`](scripts/build_qwen_vllm_env.sh). The
builder pins Python 3.12.11, the CUDA 12.9 compiler family, GCC 13.2.0,
CMake 3.31.6, PyTorch 2.11.0, Transformers 4.57.6, and vLLM source commit
`e9f331d72e90f34614363101528afe6c6fcdf7c5`. It refuses to overwrite an
existing environment or source tree.

The Qwen snapshot remains an external immutable model asset. Prefetch it into
a user-selected Hugging Face cache, set `HF_HOME` to that cache root, and run
from the release root with `PYTHONPATH=src`. No authentication value, cache
path, prompt, or raw response is serialized into released configurations or
results.

## Release rule

Only processed assets marked `verified-redistributable` and
`include-in-release-archive` are copied by
`scripts/build_release_archive.py`. All 61 FMBO task pools and all three SGPO
measured landscapes currently pass that gate. Large upstream source tables,
model weights, checkpoints, and embeddings remain separately staged and
hash-checked.
