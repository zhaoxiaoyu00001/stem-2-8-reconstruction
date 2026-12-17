# Physics-Informed Crystallographic Reconstruction from Single-Projection STEM Images

Task 2.8 · frozen B3 + H3 · **b3-h3-v1.0.0** · local evaluation only

[Two-page report](project_summary.pdf) · [Mirror experiment](final_audit/interpretation.md) · [Comparison](training/comparison.csv) · [Historical ML2 release](https://github.com/zhaoxiaoyu00001/stem-2-8-reconstruction/releases/tag/ml2-v2)

![Inference pipeline](figures/Figure_1.png)

### Reproduce the synthetic example

Use Python 3.13 with requirements.txt or the supplied Conda specification. On macOS XGBoost needs an OpenMP runtime. A fresh Conda installation has not been verified. Run from this directory.

```bash
conda env create -f environment.yml
conda activate stem28-audit
curl -fL -o ml2.zip https://github.com/zhaoxiaoyu00001/stem-2-8-reconstruction/releases/download/ml2-v2/Hackathon_2.8_ML_Baseline_v2.zip
python restore.py ml2.zip
bash reproduce.sh examples/input.csv run_demo --formula
```

The loader checks the historical archive and extracts only required weights and reference assets. Load only trusted models. The [synthetic example](examples/input.csv) uses an artificial NiO2 cell. Compare lattice, species and fractional coordinates to [output.json](examples/output.json). IDs are opaque join keys. Use a fresh output directory for a changed model or manifest. Same-input runs resume automatically.

For multiple images list one per row using id,image,formula and untouched 256 × 256 uint8 grayscale PNGs. Omit the formula column and flag for the experimental image-only control. It estimates composition from a nearby template and has no validated accuracy claim. H3 adjusts height and vacuum, falling back to B3. Unresolved failures stop export. The emitted CSV.ZIP uses provisional id,prediction with escaped POSCAR. No official test submission is included.

### Validation

The reduced-formula experiment used 473 Validation images. Original lattice a MAE was 0.1987 Å. The 266 strict matches averaged 0.0690 Å. All 458 alignable structures averaged 0.4354 Å. Fifteen had no valid alignment. Strict precision coverage was 200/473. Complete valid output was 473/473. The 800-image ranker lost 89 hits net and remains research only. Formula permission, failure penalties and final file format are unresolved.

Evaluation requires separately held predictions and reference structures. Use python evaluate.py predictions.json --references validation_evaluation_only.jsonl.gz with sample_id, lattice, elements, frac predictions and reference JSON lines containing raw.sid, raw.frac, raw.Z and raw.L_A. Research scripts assume the original project layout. Competition images and reference labels are excluded from this release source tree. See LICENSE and the NIST notice.
