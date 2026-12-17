# Figure_13_high_accuracy

Successful case: Validation sample 38 (N1Si3, 8 atoms). The picked candidate is B3 rank 1. Cartesian RMSD is 0.0076 Å, a strict hit. Lattice error: a 0.008 Å, b 0.012 Å, c 0.15 Å.

All panels use the internal Validation split (473 samples, formula-grouped; reused during development, so it is not a blind test). Truth is Validation truth from the training data, never official test truth. The prediction is the frozen LightGBM 2209 pick, regenerated bit-identically to the frozen Validation output. Cartesian RMSD is the local Cartesian metric (frozen cartesian.py), not the JARVIS StructureMatcher distance. Panels: (1) observed image, (2) simulated image of the prediction, (3) simulated image of the truth, (4) difference, (5) residual, (6) XY top view, (7–8) side views, (9) 3D cell, (10) truth→prediction displacements.

**Source data / provenance:** _figsrc/val_work/val_38.json; source_data/Figure_13_validation_cases.csv; script _figsrc/fig13.py (derived from the IX-F figure code).
