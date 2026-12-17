# Figure_13_out_of_plane

Out-of-plane error: Validation sample 186 (TeTi, 4 atoms). In-plane lattice errors are below 0.003 Å, but c is off by 0.39 Å and the picked structure (B3 rank 2) has Cartesian RMSD 0.356 Å. The best Top-10 candidate reaches 0.132 Å, so the remaining error comes mainly from the continuous out-of-plane parameters (h, v, c), which the simulator image does not constrain.

All panels use the internal Validation split (473 samples, formula-grouped; reused during development, so it is not a blind test). Truth is Validation truth from the training data, never official test truth. The prediction is the frozen LightGBM 2209 pick, regenerated bit-identically to the frozen Validation output. Cartesian RMSD is the local Cartesian metric (frozen cartesian.py), not the JARVIS StructureMatcher distance. Panels: (1) observed image, (2) simulated image of the prediction, (3) simulated image of the truth, (4) difference, (5) residual, (6) XY top view, (7–8) side views, (9) 3D cell, (10) truth→prediction displacements.

**Source data / provenance:** _figsrc/val_work/val_186.json; source_data/Figure_13_validation_cases.csv; script _figsrc/fig13.py (derived from the IX-F figure code).
