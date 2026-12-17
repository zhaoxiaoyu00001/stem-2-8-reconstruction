# Figure_06_candidate_ranking

Candidate generation and learned ranking on internal Validation sample 110 (F2N2Ti3). B3 produced 90 3D candidates; the 10 best by the physics score are scored by LightGBM 2209 from 55 physical/crystallographic features. Here the picker overrides the B3 rank-1 candidate (0.234 Å) and selects B3 rank 2 (0.084 Å, strict hit). Orange = picked candidate. (c) Gain share of the 15 most important features in the frozen booster (four features are constant in the 2209 training data).

**Source data / provenance:** Phase_X_Final_Submission/_figsrc/val_work/val_110.json (frozen pipeline re-run, bit-identical to the frozen Validation set); _facts/feature_importance_2209_booster.csv
