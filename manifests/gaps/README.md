# Published result gaps

These are completeness ledgers, not additional scientific results. Rebuild
them with:

```bash
python scripts/build_result_gap_ledgers.py
```

## FMBO batch

All 180 missing cells are `mlp_ensemble` with pick-one-head Thompson sampling.
There are 8 missing cells at batch size 24, 50 at 48, none at 96, 58 at 192,
and 64 at 384. By release seed, the counts are 32, 34, 34, 37, and 43 for
seeds 1 through 5.

The task counts are:

| Task | Missing cells |
|---|---:|
| `barbadilla_hepg2` | 2 |
| `cpeb3_ribozyme` | 6 |
| `deepstarr_dev` | 1 |
| `delta_opioid` | 16 |
| `enamine10k` | 16 |
| `f2_thrombin` | 14 |
| `fx_factor_x` | 14 |
| `gosai_k562` | 1 |
| `gosai_sknsh` | 1 |
| `hrh3_histamine` | 13 |
| `kappa_opioid` | 16 |
| `laser_multi10k` | 17 |
| `meltome_human` | 1 |
| `mor_mu_opioid` | 15 |
| `photovoltaics_pce10k` | 17 |
| `pparg` | 16 |
| `serotonin_5ht1a` | 14 |

The authoritative row-level enumeration is
[`fmbo_batch_missing_cells.csv`](fmbo_batch_missing_cells.csv).

## Alternative foundation models

The two missing cells are both `mlp_ensemble` Thompson cells at release seed
5: `cpeb3_ribozyme` and `zhang_line1_full_ribozyme`. The authoritative ledger
is
[`fmbo_alternative_backbone_missing_cells.csv`](fmbo_alternative_backbone_missing_cells.csv).
