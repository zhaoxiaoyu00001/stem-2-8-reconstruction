# STEM 2.8 · Single-image crystal reconstruction

[**Download ML Baseline v2 / 下载机器学习交接包（163 MiB）**](https://github.com/zhaoxiaoyu00001/stem-2-8-reconstruction/releases/download/ml2-v2/Hackathon_2.8_ML_Baseline_v2.zip)

[Download code and summary tables only / 仅下载代码与汇总表](https://github.com/zhaoxiaoyu00001/stem-2-8-reconstruction/releases/download/ml2-v2/Hackathon_2.8_Public_Code.zip)

Both downloads are public and require no password. For models and per-sample records, choose ML Baseline v2 and start with `16_ML2_handoff/README.md`. Keep validation labels out of training. The archived ML2 checkpoint predates completion of the 800-image experiment.

Known reduced formula, 473 validation images, local proxy only. The B3 + H3 prediction passed the 0.1 Å criterion on 200/473 images. The main candidate pool covered 337/473 and adding the extra height control brought oracle coverage to 341/473. Oracle coverage requires reference labels and cannot be obtained by blind selection alone.
