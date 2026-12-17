# Frozen competition release (Final_Competition_Frozen)

- Model: B3 physical candidates + H3 heights + LightGBM 2209 picker (55 features, Top-10, argmax).
- Frozen at 2026-12-17T09:29:52-0600 (local machine time), before any official test answer was read in this pipeline.
- Archive: Final_Competition_Frozen.zip, 37,857,586 bytes, sha256 6170c6c7fee494f2160fb55fff8840ed21a053497b1d0e681c0252a49357e607.
  `unzip -t` OK; extracted copy passes SHA256SUMS (143 files) and reproduces frozen picks/scores on 5 Validation images exactly;
  submission ZIP built from the existing 352 predictions passes the frozen format validator (352 rows).
- LightGBM 2209 booster sha256 be8e882607591ccff5382ba421a3b676bade05382278736f573a5abdb215a8ac (identical to the chuhui original).
- Source: GitHub main 30cf30b (tag b3-h3-v1.0.0), chuhui branch b36f23f; dataset HF knc6/microscopygpt-c2db-stem @0db756fb.
- Contents exclude test answers, per-sample test scores and credentials. Weights and core configuration are read-only.
- Correction log: the timezone label in SOURCE_VERSION.json/README.md was corrected from +08:00 to the machine zone (-06:00)
  before first use; earlier status files on this branch labelled times as Asia/Shanghai, which was wrong (times are machine local, -06:00).
- Historical test-feedback risk (not removed by freezing): chuhui scored 13 runs including this picker on the official test
  before the competition model was chosen; test-informed selection cannot be excluded. Details: Final_Competition_Frozen/audit.
