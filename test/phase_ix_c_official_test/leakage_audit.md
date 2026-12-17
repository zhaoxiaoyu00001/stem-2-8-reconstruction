# Phase IX-C 数据使用与泄漏审计（2026-12-17）

## 官方数据
- HF knc6/microscopygpt-c2db-stem，revision 0db756fb10712364f3f870e17dea2ae18442ee37，公开、非 gated。Train 3155，Test 352。数据集卡**未声明许可或使用规则**。
- Test parquet（sha256 201cf764…）存放在 data/official_hf_c2db_stem/sealed_test_with_answers/，只读。推理输入 test_inputs/ 只从中按列抽取 id、question、image。answer 和 messages 列从未载入内存。
- question 文本本身给出约简化学式，属于官方 (image, question) 输入对；answer 和 messages 中的助手回复不作为输入。
- 没有通过 ID 查询 C2DB，也没有从 ID 中提取晶胞信息用于推理。

## 已有预测
- chuhui 的 04 LightGBM picker 2209.jsonl（sha256 3837ad49…）：与官方 Test ID 完全一致（缺失、多余、重复均为 0），352 个约简式与 question 一致，结构全部有效。冻结 booster 与 chuhui 原件哈希相同。服务器上实际加载的模型文件无法在本地哈希核对。

## 评价代码
- JARVIS rebuild.py：RMSE 为 StructureMatcher 归一化距离，只对匹配成功的样本求平均，失败直接跳过，**不是 Å**。
- 本地 Cartesian 评分与 SM 分开报告。答案解析器只在 Train 上验证（2209/2209 一致）。

## 尚未做的事
- 没有读取 Test 答案，等待确认比赛是否允许本地使用测试答案做最终评价。
- 之前在核对文件结构时，曾显示过 chuhui 测试结果 CSV 的表头和前 3 行，已如实记录，没有使用。
- 不会根据测试结果修改模型、参数或候选策略。
