# 03 — Results and figures

All numbers in this folder come from completed computations; each row or caption names its source. **Never combine rows from different splits, metrics or denominators.**

| File | Contents | Split and denominator |
|---|---|---|
| `master_metrics.csv` | One row per (split, method). Columns flag `in_final_model` and `uses_truth_for_selection` (ORACLE rows). | Internal Validation 473 / Training 800 OOF / official test 352: each row says which |
| `ablation_results.csv` | Full Validation ablation, with verification notes and paired comparisons | Internal Validation 473 |
| `test_aggregate_metrics.csv` | Official-test aggregate metrics | Test 352. One local evaluation; **not formally authorised** (the organisers have not replied about test-answer access) |
| `error_distribution.csv` | Cartesian RMSD bins on the test set | 352 (the `unregistered` bin is included) |
| `failure_statistics.csv` | IX-F post-test failure-mechanism counts | 31 failures **selected non-randomly** + 10 controls; diagnostic labels |
| `dataset_statistics.csv`, `physical_constraints.csv` | Dataset facts (Training 3155); constraint inventory A–M with in-final-model flags | — |
| `figures/` | Figures 1–13 as PNG (300 dpi; Fig 13 at 150 dpi) and PDF | — |
| `figure_captions/` | One Markdown caption per figure, with provenance | — |
| `source_data/` | Data behind each figure, plus `scripts/` that regenerate them | — |

## Units and metrics
- **JARVIS StructureMatcher distance** is normalised by (V/N)^(1/3), so it is **dimensionless**. Write 0.0389, never "0.0389 Å". It is averaged only over matched pairs (343 of 352).
- **Cartesian RMSD** (Å) is our local metric (`cartesian.py`). Mean, pooled and median values cover **registered samples only** (343 on test), so they are not an error over all 352.
- **Strict hit** = Cartesian-matched (c error < 5 %, max site displacement ≤ 0.25 Å) and RMSD < 0.1 Å. Its denominator is all N.
- **ORACLE** rows choose candidates using the truth. They are diagnostic upper bounds, not achievable predictions.

## Public-material rule
None of these figures shows official test ground truth. Figures 8–11 show only test **aggregate** statistics. Figure 13 uses internal Validation cases; Figures 1, 3, 5 and 12 use Training samples.
