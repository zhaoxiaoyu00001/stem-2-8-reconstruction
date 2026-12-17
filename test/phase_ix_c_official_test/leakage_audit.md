# Phase IX-C 泄漏与合规审计（2026-12-17）

- 冻结模型：B3 + H3 + LightGBM 2209。所有文件 SHA256 见 frozen_model_manifest.json。本阶段未修改任何模型、阈值或特征。
- 本地不存在官方 352 测试图像或测试真值结构（已检索全部明文、jsonl.gz、zip 目录）。没有读取任何测试真值。
- 已有预测：chuhui 服务器上的 `04 LightGBM picker 2209.jsonl`（352 个唯一 ID，结构全部有效）。按 official_table.py，它是冻结 2209 权重对测试图像 Top-10 候选的 argmax 选择。本地无法用测试图像复现验证。
- 输入：候选生成使用题目给出的约简化学式。该输入的合规性仍未确认（Final_Submission/submission_checklist.md 未勾选）。
- 查看记录：为确认文件结构，显示过同目录 CSV（chuhui 计算的逐样本 SM rms 与晶格误差）的表头和前 3 行。没有据此做任何决定，也没有汇总。
- 诊断：预测元素计数与 HF ID 中晶胞化学式相同 184、不同 168。这只是评价阶段的检查，不用于推理或修改。
- 本阶段的任何结果都不会用于后续训练、阈值调整或模型选择。
