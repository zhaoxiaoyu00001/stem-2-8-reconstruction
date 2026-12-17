# Figure_02_pipeline

The PhysSTEM-Recon pipeline as frozen for the competition. Blue: physics and crystallography (lattice periods, column detection, scattering-weight element assignment under the formula constraint, template/Wyckoff candidates, forward-image consistency features). Orange: learned components (H3 ExtraTrees for thickness h, vacuum v and c; the LightGBM 2209 LambdaRank picker over 55 features on the B3 Top-10).

**Source data / provenance:** Final_Competition_Frozen/inference/infer_2209.py; _facts/B3_H3_F2_facts.md; _facts/constraints_inventory.md
