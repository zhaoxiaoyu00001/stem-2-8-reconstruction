# Image front-end benchmark (Training split, 2,209 images)

Front end = frozen `starter/05_Candidate_Generation/blind.solve` (lattice candidates ranked by `loss`, plane-group refinement, column fit).
Labels = reference structures parsed from the HF `answer` field. Training split only; no Validation or Internal data used.

Reproduce (from `/home/chenchuhuihu/hackthon`):

    .venv/bin/python -I bench/restore_data.py                     # images + structures, SHA-256 checked against the manifest
    .venv/bin/python bench/run_frontend.py bench/out/frontend_train train 2209 128   # ~2 min on 128 workers, ~4 s/image
    .venv/bin/python -I bench/score_frontend.py bench/out/frontend_train bench/out/frontend_train_scores.csv
    .venv/bin/python -I bench/plot_frontend.py

## Two lattice targets
* **3D reference cell**: the c2db cell from the answer.
* **Projected primitive cell**: the smallest cell under which the projected column pattern (xy position + element multiset) is invariant.
  Atoms merge into one column when they are < 0.3 Å apart in projection.
  This cell is the most a (001) image can determine, because the simulator ignores z.
  For **485/2209 (22%)** images the 3D cell is 2× or 4× larger than the projected cell (rect 62%, square 41%, hex 1%).

| Lattice (Gram rel. err < 0.045, integer basis change) | vs 3D cell | vs projected cell |
|---|---:|---:|
| Top-1 | 75.3% | **91.8%** |
| Top-3 | — | 97.1% |
| Top-10 | 99.0% | 99.1% |
| detect.py autocorrelation period alone | — | 87.6% |

Top-1 failures against the projected cell (181):
* 112 pick a 2–4× supercell. In 50 of these, that supercell is the 3D cell, so the image may still carry subtle (< 0.15 Å) symmetry breaking.
* 34 pick a sub-period cell.
* 35 pick a wrong lattice.
* Only **20 images (0.9%) have no correct candidate in the top 10**: a generation miss rather than a ranking miss. These include Janus MXY cells with a ≈ 6.5–7.5 Å and γ ≈ 118°, and M4X3 MXenes.

## Columns (best projected-exact candidate, 2,189 images)
* Precision 99.5%, recall 93.4%, mean position error 0.008 Å. All columns found with no extras: 85.4%.
* Recall depends on relative weight (ΣZ^1.7 / strongest column):
  * < 0.05 → 31%;
  * 0.05–0.10 → 53%;
  * 0.10–0.15 → 90%;
  * ≥ 0.15 → ~98–99%.
* Hardest column types: O (29%), F (48%), H–O (68%), C (75%), N (79%), S (80%). These are light anions next to heavy metals.
* Errors are almost all misses: 287 images under-count columns and only 30 over-count.

![columns](out/frontend_columns.png)

## Where image processing can help (by impact)
1. **Weak-column recovery (largest lever).** 786 columns with weight < 0.1 are found only 42% of the time.
   Options: a matched filter on the residual after subtracting the strong columns, a symmetry-averaged residual, or a model-selection test that adds a column.
   Downstream, a wrong column count breaks the stoichiometry and prototype match.
2. **Lattice ranking (7.3% of images).** The correct cell is usually rank 2. Supercell versus sub-period selection depends on the `loss` weights in `blind.py`.
   A small learned ranker trained on grouped training folds could fix most of these.
3. **Candidate generation (0.9%).** Large near-hexagonal oblique cells and some MXenes never get the correct lattice.
4. **Not fixable from the image:** the 22% where the 3D cell is larger than the projected cell. The formula/prototype stage must choose the supercell.
