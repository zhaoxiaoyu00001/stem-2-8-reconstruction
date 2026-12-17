# Figure_13_column_overlap

Column-overlap case where the learned ranking helps: Validation sample 110 (F2N2Ti3, 7 atoms; several elements share projected columns). LightGBM 2209 picks B3 rank 2, with Cartesian RMSD 0.084 Å (a strict hit). B3 rank 1 had 0.234 Å. The picked candidate is the best of the 90-candidate pool. See also Figure 6.

All panels use the internal Validation split (473 samples, formula-grouped; reused during development, so it is not a blind test). Truth is Validation truth from the training data, never official test truth. The prediction is the frozen LightGBM 2209 pick, regenerated bit-identically to the frozen Validation output. Cartesian RMSD is the local Cartesian metric (frozen cartesian.py), not the JARVIS StructureMatcher distance. Panels: (1) observed image, (2) simulated image of the prediction, (3) simulated image of the truth, (4) difference, (5) residual, (6) XY top view, (7–8) side views, (9) 3D cell, (10) truth→prediction displacements.

**Source data / provenance:** _figsrc/val_work/val_110.json; source_data/Figure_13_validation_cases.csv; script _figsrc/fig13.py (derived from the IX-F figure code).
