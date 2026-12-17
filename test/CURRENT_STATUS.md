# Current status

Updated: 2026-12-17

## Frozen baseline

The current retained model is B3+H3 with Chuhui's LightGBM 2209 candidate ranker. Results are local Validation proxy results under the known reduced-formula condition.

| Metric | Result |
|---|---:|
| Lattice a MAE | 0.1734 Å |
| Lattice c MAE | 0.2179 Å |
| Comparable mean Cartesian RMSD | 0.1853 Å |
| Atom-weighted pooled RMSD | 0.3243 Å |
| In-plane RMSD | 0.0565 Å |
| Out-of-plane RMSD | 0.1517 Å |
| RMSD > 1 Å | 12 |
| Unmatched structures | 11 |
| Strict RMSD < 0.1 Å coverage | 48.84% |
| Complete valid prediction rate | 100% |

## Phase IX findings

The expanded candidate pool contains useful lower-error structures. Its diagnostic Oracle is 0.0998 Å over 468 comparable samples, with 5 unresolved samples. This is an Oracle diagnostic and is not an actual prediction score.

The tested Wyckoff-constrained height residual refinement increased the number of strict hits by two, but increased total and mean Cartesian error. It is therefore retained as an experiment and not promoted.

## Current decision

Keep B3+H3 + LightGBM as the fallback and primary model. Continue only with leakage-audited, Training-selected ranking or refinement changes.

## Limitations

The official scoring implementation and allowed inference inputs remain to be confirmed. All reported results are local proxy evaluations.
