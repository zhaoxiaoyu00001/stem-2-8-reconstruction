# Figure_13_primitive_supercell

Evaluator-correspondence case: Validation sample 839 (CuI2). The prediction is a 3-atom primitive cell; the reference cell has 6 atoms (b differs by 2.73 Å). The local Cartesian metric requires a one-to-one atom assignment, so this pick is reported as 'not registered' even though it is the same reduced composition and, by our inspection, crystallographically equivalent. Another Top-10 candidate in a matching cell registers at 0.026 Å. This shows how cell-choice conventions affect the denominator of Cartesian metrics.

All panels use the internal Validation split (473 samples, formula-grouped; reused during development, so it is not a blind test). Truth is Validation truth from the training data, never official test truth. The prediction is the frozen LightGBM 2209 pick, regenerated bit-identically to the frozen Validation output. Cartesian RMSD is the local Cartesian metric (frozen cartesian.py), not the JARVIS StructureMatcher distance. Panels: (1) observed image, (2) simulated image of the prediction, (3) simulated image of the truth, (4) difference, (5) residual, (6) XY top view, (7–8) side views, (9) 3D cell, (10) truth→prediction displacements.

**Source data / provenance:** _figsrc/val_work/val_839.json; source_data/Figure_13_validation_cases.csv; script _figsrc/fig13.py (derived from the IX-F figure code).
