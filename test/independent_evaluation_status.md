# Independent test evaluation status (2026-12-17 09:38, machine time -06:00)

- Independent_Test_Evaluation/frozen_model: byte-identical copy of Final_Competition_Frozen (SHA256SUMS OK, booster identical).
- Independent blind inference of the 352 official test samples (inputs: id, image, question formula): RUNNING, 2 processes.
- Existing chuhui-server predictions: 352/352 ids equal to the official test list, 0 invalid structures.
- Official answers: sealed in eval_only/ (read-only), NOT read. Final scoring waits for explicit confirmation that local
  final evaluation with test answers is permitted by the competition rules.
