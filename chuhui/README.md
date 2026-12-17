# Learned candidate picker for STEM 2.8 (Chuhui's branch)

This adds a learned "picker" on top of the team's B3+H3 pipeline. B3 already proposes good
candidate structures (the best of its top 10 reaches RMSE 0.032 on test), but its hand-weighted
formula often picks the wrong one. The main reason is that candidates which differ only in atom
heights or layer order produce *identical* images: the organizers' simulator projects along z.
The picker learns that choice from the training structures.

## Results on the official test split (352 images, leaderboard-identical scorer)

Scored with `evaluation/official_score.py`
(`StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3).get_rms_dist`, mean over matched structures,
as in jarvis-leaderboard `rebuild.py`; lattice a/b/c MAE as the stem_a/b/c boards).
Full table: `results/official_table.csv`; per-run predictions and per-image scores in `results/official_runs/`.

| Run | Matched | RMSE | a MAE | b MAE | c MAE | RMS < 0.1 |
|---|---|---|---|---|---|---|
| Leader MicroscopyGPT (published) | 272 | 0.1098 | 0.3358 | 0.4009 | 0.6174 | 156 |
| Team B3+H3 (original) | 325 | 0.0854 | 0.2004 | 0.2247 | 0.2728 | 255 |
| B3 alone | 324 | 0.0984 | 0.2004 | 0.2247 | 0.6914 | 231 |
| B3+H3 + forward-image switch rule | 321 | 0.0824 | 0.2054 | 0.2261 | 0.2773 | 256 |
| LightGBM picker, 2,209 training images | 343 | 0.0388 | 0.1862 | 0.2165 | 0.2444 | 318 |
| **LightGBM picker, 3,155 images (in `predict.py`)** | 344 | 0.0377 | **0.1858** | **0.2084** | 0.2343 | 323 |
| LightGBM, sample-hidden practice | 344 | 0.0382 | 0.1858 | 0.2084 | 0.2366 | 324 |
| LightGBM + CNN image-match features | 345 | 0.0375 | 0.1862 | 0.2165 | 0.2298 | 323 |
| NN none + set, + height correction | 343 | 0.0375 | 0.1922 | 0.2490 | 0.2256 | 323 |
| NN none + mlp, + height correction | 344 | 0.0367 | 0.2036 | 0.2969 | 0.2286 | 324 |
| NN fourier + set, + height correction | 343 | 0.0371 | 0.2011 | 0.2716 | 0.2266 | 323 |
| NN cnn + mlp, + height correction | 345 | 0.0373 | 0.1901 | 0.2730 | **0.2216** | 323 |
| NN cnn + set, + height correction | 345 | 0.0363 | 0.1897 | 0.2600 | 0.2291 | **326** |
| NN gnn + set, + height correction | 342 | **0.0356** | 0.2010 | 0.2869 | 0.2437 | 322 |

Differences among the learned runs (about 0.002) are within noise: on the 315-image holdout
they rank differently. Model choices were made on validation/holdout; test was used to report.

## What is where

| Folder | Contents |
|---|---|
| `../runtime/16_learned_picker/` | The picker wired into `../predict.py` (`--mode PICK`, now default; old modes kept, falls back to B3+H3) |
| `evaluation/` | Leaderboard-identical scorer, table builder, HF data restore |
| `candidates/` | Forward-image check (exact organizers' simulator), top-10 candidate dump, per-fold H3 models, sample-hidden libraries |
| `picker_lgbm/` | Features (image fit + chemistry/layer-order) with official labels, LightGBM lambdarank training and evaluation |
| `cnn_match/` | CNN on real vs simulated unit-cell tiles, trained on official RMS (listwise + regression), 5-fold cross-fitting |
| `physnet/` | One network: swappable image encoder (cnn, fourier, gnn, siamese, dihedral, none) + features + candidate-set transformer or MLP, with height correction and physics losses (overlap, bond length) |
| `analysis/` | Failure-case drawings, front-end scoring helpers |
| `models/` | Trained pickers, H3 copies, sample-hidden libraries, neural-network checkpoints (weights + feature normalization) |
| `results/` | Official test table and predictions, the validated submission zip, training logs, loss curves |

## How the honest training set was built

- Each training image gets candidates from a library that **does not contain its own answer**:
  formula-fold libraries (`models/f0-f2`, shipped) or sample-hidden libraries (`models/libs/s0-s2`;
  builder verified to reproduce the shipped `f0` exactly).
- H3 and the chemistry counts are also recomputed without the hidden part (`models/h3/`).
- Holdout = 10% of formulas (`sha256(formula) % 10 == 0`), never used for training.
- Leak checks: 0 validation/internal formulas in the library; a picker trained on **shuffled**
  labels falls to RMSE 0.1205 (worse than B3+H3), so the gain is not from leaked answers.

## Notes

- Scripts use absolute paths from the development machine (`/home/chenchuhuihu/hackthon/...`)
  and expect the restored data and B3 runtime assets; adjust paths to rerun.
- The neural networks need PyTorch; cuDNN is disabled in the scripts because of a library clash
  on the development machine.
- Data pickles with candidate labels and the test answers are not included.
