# 推箱子 · 实验索引

本系列使用 Gym-Sokoban 的 TinyWorld 观测，研究局部动作效果、箱体推动和搜索。它与宝可梦实验共用研究仓库。

## 推箱子实验 · SYASokoban 默认第 1 关

![TinyWorld 第 1 关 97 推回放](results/tinyworld/syasokoban-01.gif)

地图取自 [SYASokoban 默认 90 关](https://github.com/davidjoffe/sokoban/blob/8719493ee18ade34ef047ed343ad97eb7e3d9b6a/data/sokoban/levels/default.txt)。广度优先搜索按推动次数计步，6 个箱子共 97 推归位。回放保留初始画面和每次推动后的画面，省略中间的行走过程。蓝圈标出智能体，黄框标出刚推动的箱子。

## 后续实验与论文

| 研究主题 | 结果与数据 |
|---|---|
| 单步预测、多地图训练 | [单步逐关统计](results/tinyworld/scores.csv) · [十地图对照](results/tinyworld/maps.json) · [交互量与训练轮次](results/tinyworld/long.json) |
| 动作表征与经验检索 | [四维动作表征](results/tinyworld/profiles4_summary.csv) · [可靠性估计对照](results/tinyworld/reuse_summary.csv) |
| 连续动作、视野与空间记忆 | [逐步推演与直接两步](results/tinyworld/rollout7.json) · [一至五步结果](results/tinyworld/horizons.json) · [视野宽度对照](results/tinyworld/memory_width.json) · [大地图复核](results/tinyworld/large_rooms.csv) |
| 箱体中心视角与局部推动条件 | [接触反馈](results/tinyworld/box_contacts.json) · [精确匹配与候选空间条件](results/tinyworld/object_hash_audit.json) · [目标表征距离](results/classic90/distance.csv) |
| 推动搜索、关卡复核与状态图 | [剪枝对照](results/tinyworld/bfs_trials.json) · [扩展关卡验证](results/ai_gallery/push_combined.csv) · [状态图规模](results/push_graph/benchmark_10000.csv) · [双向搜索复核](results/graph_retry/all_levels.csv) |
| 目标引导的短程推理 | [不同步长达成率](results/inverse/summary.csv) · [正反向搜索对照](results/inverse/paired_search.csv) · [局部编辑组合](results/inverse/composition.csv) |
| 逐帧反馈修正空间条件｜实验 44 | [实验记录](results/tinyworld/online_conditions.md) · [原始统计](results/tinyworld/online_conditions.json) · [曲线](results/tinyworld/online_conditions.png) |
| 同预算强基线对照｜实验 45 | [实验记录](results/tinyworld/online_condition_baselines.md) · [逐种子统计](results/tinyworld/online_condition_baselines.json) · [曲线](results/tinyworld/online_condition_baselines.png) |
| 布局、色表与推动机制变化｜实验 46 | [实验记录](results/tinyworld/isolated_transfer.md) · [逐种子统计](results/tinyworld/isolated_transfer.json) · [曲线](results/tinyworld/isolated_transfer.png) |

实验 44–46 使用保存的交互轨迹和单步探针。完整设计和证据范围见[论文第 55–57 页](paper/monograph/EWM.pdf#page=55)与[网页版实验 44](https://graffia.github.io/spatial-experience-learning/paper/monograph/read.html#p55)。

[返回仓库总入口](README.md)
