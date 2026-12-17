# Leakage audit

- Official test labels were not used.
- Official test data are not included in this directory.
- Validation ground-truth labels were used only for local evaluation and diagnostics.
- The sample ID was not used as a hidden full-cell stoichiometry feature.
- Large candidate databases and model weights are excluded.
- The frozen LightGBM audit found the historical training cache is insufficient to certify every original fold-out provenance claim. New promotion decisions therefore require a separately verified fold-out training cache.
- Oracle values are diagnostics selected with ground-truth evaluation and must not be described as prediction performance.

Last reviewed: 2026-12-17
