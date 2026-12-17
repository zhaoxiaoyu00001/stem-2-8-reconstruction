# Figure_13_layer_order_roles

Layer-order / element-role failure: Validation sample 147 (C2F2Se2V3, 9 atoms). The lattice is accurate (a, b < 0.003 Å; c 0.10 Å), but the stacking order and Wyckoff roles of the picked candidate (B3 rank 1) differ from the truth, giving Cartesian RMSD 2.02 Å. The best candidate in the whole pool of 198 is still 0.87 Å away. The correct layer order was therefore not generated, so this is a generation failure rather than a ranking failure.

All panels use the internal Validation split (473 samples, formula-grouped; reused during development, so it is not a blind test). Truth is Validation truth from the training data, never official test truth. The prediction is the frozen LightGBM 2209 pick, regenerated bit-identically to the frozen Validation output. Cartesian RMSD is the local Cartesian metric (frozen cartesian.py), not the JARVIS StructureMatcher distance. Panels: (1) observed image, (2) simulated image of the prediction, (3) simulated image of the truth, (4) difference, (5) residual, (6) XY top view, (7–8) side views, (9) 3D cell, (10) truth→prediction displacements.

**Source data / provenance:** _figsrc/val_work/val_147.json; source_data/Figure_13_validation_cases.csv; script _figsrc/fig13.py (derived from the IX-F figure code).
