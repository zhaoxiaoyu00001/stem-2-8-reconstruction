# Phase IX 当前状态（2026-12-17 09:55 CST）

## Phase IX-D 冻结与独立推理
- 冻结版 Final_Competition_Frozen.zip（sha256 6170c6c7…）；独立推理 352/352 完成；与 chuhui 预测 337/352 等价；答案仍封存。

## Phase IX-C 官方测试评价
- 官方数据集：HF knc6/microscopygpt-c2db-stem @0db756fb（Train 3155 / Test 352；字段 id, image, question, answer, messages；数据集卡无许可声明）。
- Test 输入已隔离：只抽取 id/question/image。answer/messages 未载入。question 本身给出约简化学式（官方输入）。
- 已有 352 个冻结 2209 预测：与官方 ID 完全一致（缺失、多余、重复均为 0），约简式 352/352 一致，结构全部有效。
- JARVIS 评价已核实：RMSE = StructureMatcher 归一化距离，只对匹配成功的样本求平均，失败跳过，不是 Å。晶格 a 为单独的 MAE 基准。
- 评分程序已冻结。答案解析器在 Train 上验证一致（2209/2209）。
- **等待确认**：比赛是否允许本地读取 Test 答案做最终评价。确认前不读取。

## Phase IX-B
- 800 样本完整候选池复用：443/800，0 错误（后台 2 进程）。
- 剩余 Training 样本生成：未启动。
