# STEM 2.8: learned candidate picker (Chuhui's branch)

**In one line:** we kept the team's B3+H3 pipeline for making candidate structures, and replaced its
final "which candidate is right?" step with a learned picker. That cuts the official test RMSE from
**0.0854 to 0.036–0.038** (leader MicroscopyGPT: 0.1098) and raises matched structures from 325 to 342–345 of 352.

## Chosen models

| | Model 1: LightGBM picker | Model 2: GNN + set neural network |
|---|---|---|
| Official test RMSE | 0.0377 | **0.0356** (best) |
| Matched / 352 | 344 | 342 |
| Lattice a / b / c MAE | **0.1858 / 0.2084** / 0.2343 | 0.2010 / 0.2869 / 0.2437 |
| RMS < 0.1 | 323 | 322 |
| Holdout RMSE (315 unseen formulas) | 0.0417 | 0.0420 |
| Where | `runtime/16_learned_picker/`, default in `predict.py` | `chuhui/physnet/`, checkpoint `chuhui/models/physnet/ckpt_final_gnn_set.pt` |
| Needs | CPU only (LightGBM) | PyTorch (GPU for training) |
| Use it for | **all four leaderboards** (RMSE, a, b, c); the submission default | the main RMSE leaderboard |

Both pick from the same B3+H3 top-10 candidates. Their holdout scores are equal (0.0417 vs 0.0420), so
the RMSE gap on test (0.002) is within noise. Model 1 is clearly better on lattice a and b, simpler, and
already wired in, so it is the default. Model 2 adds a learned height correction and gives the lowest RMSE.

## Results for every run (official test split, 352 images)

Scored with `chuhui/evaluation/official_score.py`, identical to the leaderboard:
`StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3).get_rms_dist`, averaged over matched structures
(jarvis-leaderboard `rebuild.py`), plus lattice a/b/c MAE (the stem_a/b/c boards). The test split is exactly
the Hugging Face `knc6/microscopygpt-c2db-stem` test split (all 352 IDs and structures checked against the
leaderboard file; our scorer reproduces the leader's published RMSE: 0.1101 vs 0.1098).

| Run | Matched | RMSE | a MAE | b MAE | c MAE | RMS < 0.1 |
|---|---|---|---|---|---|---|
| Leader MicroscopyGPT (published) | 272 | 0.1098 | 0.3358 | 0.4009 | 0.6174 | 156 |
| Team B3+H3 (original) | 325 | 0.0854 | 0.2004 | 0.2247 | 0.2728 | 255 |
| B3 alone | 324 | 0.0984 | 0.2004 | 0.2247 | 0.6914 | 231 |
| B3+H3 + forward-image switch rule | 321 | 0.0824 | 0.2054 | 0.2261 | 0.2773 | 256 |
| LightGBM picker, 2,209 training images | 343 | 0.0388 | 0.1862 | 0.2165 | 0.2444 | 318 |
| **Model 1: LightGBM picker, 3,155 images** | 344 | 0.0377 | **0.1858** | **0.2084** | 0.2343 | 323 |
| LightGBM, sample-hidden practice | 344 | 0.0382 | 0.1858 | 0.2084 | 0.2366 | 324 |
| LightGBM + CNN image-match features | 345 | 0.0375 | 0.1862 | 0.2165 | 0.2298 | 323 |
| NN none + set, + height correction | 343 | 0.0375 | 0.1922 | 0.2490 | 0.2256 | 323 |
| NN none + mlp, + height correction | 344 | 0.0367 | 0.2036 | 0.2969 | 0.2286 | 324 |
| NN fourier + set, + height correction | 343 | 0.0371 | 0.2011 | 0.2716 | 0.2266 | 323 |
| NN cnn + mlp, + height correction | 345 | 0.0373 | 0.1901 | 0.2730 | **0.2216** | 323 |
| NN cnn + set, + height correction | 345 | 0.0363 | 0.1897 | 0.2600 | 0.2291 | **326** |
| **Model 2: NN gnn + set, + height correction** | 342 | **0.0356** | 0.2010 | 0.2869 | 0.2437 | 322 |
| *Best possible pick from the top 10 (uses answers)* | *349* | *0.0321* | | | | |

Files: `results/official_table.csv`; each run's 352 predictions (`.jsonl`) and per-image scores (`.csv`) in
`results/official_runs/`; Model 1's validated submission archive `results/picker_test_predictions.csv.zip`.

## What we did, step by step

### Steps at a glance

| # | Step | Code | Result (official test RMSE unless noted) |
|---|---|---|---|
| 1 | Rebuild the leaderboard scorer, measure team B3+H3 | `evaluation/` | Scorer reproduces leader (0.1101 vs 0.1098); B3+H3 = **0.0854** |
| 2 | Analyse failures | `analysis/` | 65 of 78 bad answers differ only in heights / layer order, invisible in the image |
| 3 | Forward-image check with the exact simulator | `candidates/forward_check.py` | Selection rule: 0.0854 to 0.0824 (small) |
| 4 | Honest practice data: top-10 candidates per training image, answer hidden | `candidates/` | 22,090 labelled training candidates |
| 5 | LightGBM picker, 55 image + chemistry features | `picker_lgbm/` | **0.0377** (Model 1) |
| 6 | Leak checks | `picker_lgbm/` | Holdout 0.0939 to 0.0417; shuffled labels to 0.1205 |
| 7 | Wire Model 1 into `predict.py` | `../runtime/16_learned_picker/` | End to end 0.0377; format validator passes |
| 8 | CNN image-match features | `cnn_match/` | 0.0375 (no clear gain) |
| 9 | Neural picker + height correction + physics losses, 6 encoders on 8 GPUs | `physnet/` | 0.0356 to 0.0375; **GNN + set 0.0356** (Model 2) |
| 10 | Practice that matches the test's formula overlap | `candidates/build_sample_libs.py` | 0.0382 (no gain) |

### Details

**1. Measured the starting point with the official metric.**
We rebuilt the leaderboard scorer and checked it against the leader's published number. Team B3+H3 scored
0.0854 on the official test split. No one had measured it with the official metric before.

**2. Found where the errors are.**
Of 78 bad test answers (no match, or RMS > 0.2), 65 (83%) render exactly the same image as the truth: they
differ only in atom heights or layer order (for example Cl outside vs Se outside, or a flat sheet vs a double layer).
The organizers' simulator projects along z, so **height cannot be read from the image**: changing heights
changes 0 pixels. Height has to be learned from the training structures.

**3. Tested the forward image as a checker** (`candidates/forward_check.py`).
We render every candidate with the exact simulator (correlation 0.99+ with the real image for true
structures) and compare. As a selection rule it gave only a small gain (0.0854 to 0.0824), for the reason in step 2.

**4. Built honest practice data from all training images.**
For each training image, B3 proposes its top 10 candidates using a library that **does not contain that
image's answer** (formula-hidden folds, `f0-f2`), with H3 heights from a model that never saw it
(`candidates/h3_folds.py`). Every candidate is labelled with the official RMS. Validation and internal
images use the full library, which never contains them.

**5. Trained the LightGBM picker (Model 1)** (`picker_lgbm/`).
55 features per candidate: image fit (B3 fit error, brightness agreement, forward-image match, each also
relative to the #1 candidate) and chemistry of the vertical arrangement (which element is outermost, flat
or layered, thickness, how common this layer order is in training for similar chemistry). LightGBM
lambdarank picks the best of the 10. Trained on all 3,155 Hugging Face training images.

**6. Checked that nothing leaks.**
A 10% formula holdout never used in training (0.0939 to 0.0417); 0 validation formulas in the library; a
picker trained on shuffled labels collapses to 0.1205. So the gain is real signal, not leaked answers.

**7. Wired Model 1 into `predict.py`.**
`--mode PICK` (now default; falls back to B3+H3 if anything fails). End to end on all 352 test images it
reproduces RMSE 0.0377, and the repo's format validator passes.

**8. Tried learned image features** (`cnn_match/`).
A CNN on the real vs simulated unit-cell tile, trained on the official RMS (listwise + regression,
5-fold cross-fitting). It learns (holdout 0.094 to 0.083 on its own) but adds nothing on top of Model 1,
because the hand-made features already carry the same information.

**9. Built one neural network and raced image encoders on 8 GPUs (Model 2)** (`physnet/`).
Image encoder (CNN, dihedral-averaged CNN, Fourier, column-graph GNN, siamese, or none) + the 55 features +
a head over the 10 candidates (transformer "set" or independent MLP). Besides picking, it predicts a
height-scale correction. Loss: listwise official RMS + official RMS after the height correction
(interpolated over 9 measured scales) + physics penalties for atom overlap and unrealistic bond lengths.
All variants end within noise of each other; GNN + set has the lowest test RMSE.

**10. Matched practice to the real test.**
55% of test images share a formula with training (other structures of the same compound). We rebuilt
libraries that hide only each image's own structure (`candidates/build_sample_libs.py`, verified against
the shipped builder). This did not change the result (0.0382), so Model 1 keeps the formula-hidden setup.

## Remaining room and next steps

Of Model 2's 14 bad test answers, 10 need better *candidates*, not better picking:
- **wrong cell size (4):** light atoms break a pattern the heavy atoms suggest, so the lattice finder picks a cell that is too small;
- **template slightly off (5):** the best available candidate still has RMS 0.16–0.27; atom-position relaxation (for example with a machine-learned interatomic potential) could help;
- **flat vs layered (5):** mostly a picking issue; extra column-stacking features did not help on the holdout.

## Folder guide

| Folder | Contents |
|---|---|
| `../runtime/16_learned_picker/` | Model 1 as used by `../predict.py` |
| `evaluation/` | Leaderboard-identical scorer, results-table builder, Hugging Face data restore |
| `candidates/` | Forward-image check, top-10 candidate dump, per-fold H3, sample-hidden libraries |
| `picker_lgbm/` | Feature building with official labels, LightGBM training and evaluation |
| `cnn_match/` | CNN image-match network |
| `physnet/` | Neural picker with height correction and physics losses (Model 2 and the other encoders) |
| `analysis/` | Failure-case drawings, scoring helpers |
| `models/` | LightGBM pickers, H3 copies, sample-hidden libraries, neural-network checkpoints (weights + feature normalization) |
| `results/` | Official table, per-run test predictions and scores, submission archive, training logs, loss curves |

**Notes:** scripts use absolute paths from the development machine (`/home/chenchuhuihu/hackthon/...`) and
expect the restored data and B3 runtime assets (`python restore.py`); adjust paths to rerun. Neural networks
need PyTorch (cuDNN is disabled in the scripts because of a library clash on the development machine).
Data pickles containing candidate labels and the test answers are not included.
