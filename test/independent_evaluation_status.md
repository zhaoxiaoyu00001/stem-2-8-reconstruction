# Independent test evaluation status (2026-12-17 10:13, machine time -06:00)

## Blind inference (frozen_model, inputs: id, image, question formula)
- 352/352 succeeded, 0 errors, mean 11.5 s/sample, 2 processes, BLAS threads 1.
- Frozen predictions: independent_run_352.jsonl sha256 63c044add3b72251e1cd351e7ce64a6100cc315cc1c6be498629552f0b4f0ea9.
- Submission ZIP (frozen packaging/validator, 352 rows): submission_independent_run.csv.zip sha256 2ec71f7c51ec39ef89eef68b07d3090de9520a980325d321e5643a866decadb5.

## Consistency with the existing chuhui-server predictions (no truth used)
- Identical structures 335; identical up to atom order 2 -> 337/352 equivalent.
- 15 differ. In 3 the chuhui structure is among our Top-10 (different pick); in the rest the lattice (incl. c) equals one of
  our candidates but atomic arrangement differs and the chuhui structure is not among our rebuilt Top-10, indicating a
  candidate-generation difference between the chuhui server runtime and the frozen local runtime. Root cause not resolved.
- The independent run is fully reproducible from Final_Competition_Frozen; the chuhui run cannot be reproduced locally.

## Final scoring
- Official answers remain sealed (eval_only/, read-only, not read). Scoring config and evaluator frozen; parser validated on Train.
- Waiting for explicit confirmation that local final evaluation with test answers is permitted.
