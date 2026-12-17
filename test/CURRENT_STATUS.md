# Phase IX 当前状态（2026-12-17，机器时区 -06:00）

## Phase IX-F 测试后失效机制分析（详见 phase_ix_f_post_test_analysis/）
- 主办方尚未确认测试答案访问权限，本分析未获正式授权，只用于测试后解释；冻结模型和正式预测未改动。
- 31 个失败样本：
  - 候选生成失败 26（连续参数 12、原型或轨道角色 9、层序 3、晶格 2）；
  - 选择失败 2；
  - 评价器对应失败 3（原胞对超胞）。
- 投影可辨识性：单投影信息缺失 14；图像有信息但模型或候选不足 12；不确定 3；无法建立坐标系 2。
- ORACLE（仅诊断）：完整候选池中有严格命中的只有 4/31，且都已在 Top-10 内。

## Phase IX-E 官方测试一次性评价（详见 phase_ix_e_official_test/）
- 冻结预测：independent_run_352.jsonl / submission_independent_run.csv.zip。选择依据是可复现性，不是测试成绩。
- **主办方尚未回复测试答案访问权限，本次评价未获正式授权。** 预注册后只运行了一次。
- 有效预测 352/352。
- 晶格 a MAE 0.186 Å（分母 352）：**达到 < 0.3 Å**。
- Cartesian RMSD：**未达到 < 0.1 Å**。
  - 配准 343/352；配准子集均值 0.173 Å，中位数 0.115 Å；
  - 严格 0.1 Å 命中 160/352。
- JARVIS 归一化 RMSE 0.0389：无量纲，343 个匹配样本，匹配率 97.4%。
- 不进行任何测试反馈；后续只用 Training OOF。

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
