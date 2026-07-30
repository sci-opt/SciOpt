# Evidence boundary

Active numerical evidence is split into:

- `results/primary/`: sanitized per-run/per-step trajectories;
- `results/primary/rebuttal_calibration_cells.parquet`: sanitized
  per-seed/per-iteration diagnostics for the final elite-calibration table;
- `results/derived/`: figure-ready tables rebuilt mechanically;
- `evidence/tables/`: statistical outputs and sanitized metadata;
- `evidence/rebuild_receipt.json`: hashes from the active transform;
- `manifests/evidence.yaml`: status, inputs, and command for every table.

`python analysis/rebuild_evidence.py` rebuilds every active table. The
evidence manifest requires every active table to map to at least one paper or
submitted-response claim.
