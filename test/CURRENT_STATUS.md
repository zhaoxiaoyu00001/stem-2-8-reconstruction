# Phase IX 当前状态（2026-12-17 09:35 CST）

## Phase IX-C 官方测试评价（当前优先）
- 冻结 B3+H3+LightGBM 2209，SHA256 见 phase_ix_c_official_test/frozen_model_manifest.json。
- 已有 352 个预测结构（chuhui 服务器运行的冻结 2209，352 个唯一 ID，0 个无效结构）。
- **阻塞**：本地没有官方测试图像和测试真值结构，无法独立重跑盲推理，也无法计算 Cartesian/SM/晶格指标。需要确认：(1) 比赛是否允许读取测试真值；(2) 测试图像和真值的来源。
- 评分程序和参数已固定（scoring_config.json）。

## Phase IX-B 候选范围（运行中，低优先）
- 第一轮结果已冻结（08_training_readiness/frozen_round1，SHA256SUMS）。
- 800 样本完整 B3 排序候选池（全部秩，B3+H3，Top-100 正向渲染，全部候选 Cartesian+SM 标签）复用中：135/800，0 错误，2 进程。
- 三个库的资源均已与原始文件核对一致：库 2 重建 f2/priors2 一致，H3 bank0/1/2 与 chuhui h3_fold0/1/2 预测差 0。
- 剩余 1359 个非对照 Training 样本的生成：**按指示暂停，未启动**。

## 约束
未读取测试真值。冻结模型未改动。未用 Validation 调参。
