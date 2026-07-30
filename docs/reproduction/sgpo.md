# Reproducing the SciOpt–SGPO comparison

The reported contract is three landscapes × four methods × five paired
initializations = 60 cells. Offline verification uses the sanitized primary
trajectory and does not contact a tracker or load a model:

```bash
sciopt-reproduce status --manifest sgpo_comparison
sciopt-reproduce smoke --family sgpo
sciopt-reproduce figures --all
```

The full comparison uses the three bundled, rights-reviewed measured pools
plus three pinned MDLM checkpoints, three checksum-pinned ESM-C embedding
tables, Linux, and an NVIDIA GPU. Missing files or unresolved checkpoint
sources fail closed:

```bash
sciopt-assets status
sciopt-assets stage --asset <asset-id> --from <authorized-file>
sciopt-assets verify --asset <asset-id>
sciopt-reproduce run \
  --manifest sgpo_comparison --profile full --backend local
```

The frozen protocol uses 100 paired lower-half initialization candidates,
nine acquisition rounds of 100 requested candidates, MDLM+DAPS with α=128,
50 annealing steps, 20 Euler steps, 1,000 MH steps, maximum mutation distance
1, and a 5× generation cap.

The upstream commit, Apache-2.0 license, and third-party modification notice
are vendored with the compatibility layer.
The compatibility launcher disables tracker logging; local trajectory, round,
and metadata files are authoritative. Generated proposals that are duplicate
or absent from the measured landscape remain visible in local ledgers but are
excluded from measured-fitness metrics.
