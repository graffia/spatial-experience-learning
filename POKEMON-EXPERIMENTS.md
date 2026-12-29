# 宝可梦红版与火红版 · 实验索引

[在线 UI](https://graffia.github.io/spatial-experience-learning/) · [离线页面](index.html) · [实验设计与复现](SPATIAL.md) · [历史实验文档](HISTORICAL.md)

## 后续实验与论文

| 实验 | 结果与数据 |
|---|---|
| 红版、火红版双向迁移 | [各区域与方法统计](results/ewm/transfer.csv) · [完整结果](results/ewm/transfer.json) |
| 方向地形下的旋转对照与聚类 | [旋转统计](results/entry/rotation.csv) · [视觉与动作效果重合数据](results/entry/overlap.json) |
| 动作效果对齐与经验复用机制 | [四维动作表征](results/ewm/profiles4_summary.csv) · [可靠性估计对照](results/ewm/reuse_summary.csv) |
| 图块分辨率、色度与边缘消融｜实验 47 | [实验记录](results/ewm/tile_inputs.md) · [逐种子结果](results/ewm/tile_inputs.csv) · [对比图](results/ewm/tile_inputs.png) |
| 实时探索、空间条件修正与旧地图回测｜实验 48 | [实验记录](results/condition_coverage/README.md) · [配对汇总](results/condition_coverage/paired.csv) · [逐地图记录](results/condition_coverage/summary.json) · [探索与回测曲线](results/condition_coverage/curves.png) |

实验 48 的两组轨迹在六张静态地图上完全一致，均未触发条件切换。旧地图回测验证了追加反馈后的保持性。对应章节见[论文第 58–59 页](paper/monograph/EWM.pdf#page=58)和[网页版实验 47](https://graffia.github.io/spatial-experience-learning/paper/monograph/read.html#p58)。

## 单向跳台与三种聚类

[打开方向地形实验](https://graffia.github.io/spatial-experience-learning/#probes) · [红版逐格结果](results/entry/poke_directional.csv) · [火红版逐格结果](results/entry/firered_directional.csv)

选择「三种聚类」里的「方向地形 · 重训」，点击跳台可看起跳方向、落点和每个动作的三项概率。切换「跳台反向误判」可查找模型把逆向碰撞判为可移动的位置。旧静态基线可在同页切换。

每版在尼比市随机交互 2,000 次。在三张测试地图的内部格，红版命中 113/123 次跳跃，火红版命中 78/144 次。反向实测均受阻，红版误判 0 次，火红版误判 139 次。单种子结果，仅代表本地步行地形模拟。其他历史面板仍使用原采集记录。

## 训练与迁移

在离线页面切换目标版本，比较同版训练和另一版本零样本迁移。以尼比市随机采集的 2,000 次动作作为学习预算，分 12 个阶段评估全图。只有确信度严格超过 80% 的格子计入预测覆盖率。实测进度、覆盖格准确率与未实测上色格准确率分别报告。

![视觉相似模型的同版与跨版预测覆盖变化](results/generalization.gif)

[完整统计 CSV](results/generalization.csv) · [训练采集轨迹](results/training_coverage.gif)

## 小视野导航对比

![红版与火红版的 5×5 视野导航同步回放，展示估计轨迹、实际位置和累计碰撞](results/navigation.gif)

模型种子 42，两个版本按动作步数同步回放。红版用 241 步到达，碰撞 46 次。火红版用 257 步到达，碰撞 40 次。先到达的一方停在终点等待另一方。图中的通行底图只用于展示，局部视野用每格平均 RGB 表示。

连续路线从 1 号道路南端经常青市，到 2 号道路最北可达格。五个模型均到达终点，红版平均碰撞 55.4 次，火红版 57.0 次。[打开交互回放](https://graffia.github.io/spatial-experience-learning/) · [查看原图](results/navigation.gif) · [实验统计](results/navigation.csv) · [逐步记录](results/navigation.json)

## 动作注意力与遮挡

动作注意力页展示四个匿名动作的 5×5 注意力与遮挡热图。切换红版、火红版和单张测试地图，可对照固定位置与随视觉内容变化的动态注意力。点击格子查看两种模型的权重和替换影响。选择单个初始化可检查平均热图是否掩盖了训练失败。

五个初始化的位移准确率均值，红版固定 87.09%、动态 84.22%，火红版固定 82.56%、动态 82.49%。两个版本的动态平均权重峰值都与对应动作的相邻目标格吻合。动态机制没有带来平均准确率提升。详见[训练对照 CSV](results/attention.csv) 和[逐动作热图数据](results/attention.json)。

## 全图覆盖

全图覆盖页比较完全匹配、视觉相似、视觉加环境三种策略。可切换版本、学习地点、步数和距离上限。点击布局方格查看逐格误判，勾选“只标出新增格”查看超出完全匹配范围的预测。[全部结果 CSV](results/world_comparison.csv)

以火红版常青市的单次万步轨迹为例，距离上限为 20 时，三种策略在 309 个布局的覆盖率依次为 14.85%、55.82%、33.31%，覆盖格准确率依次为 98.39%、81.39%、92.48%。两种扩展方法在共同新增格上的准确率分别为 86.71% 和 87.67%。红版只统计 29 个有标定数据的区域。

下载仓库后直接打开 index.html 即可离线查看。切换到多种子对照页可查看另一项探索实验。选择单图或六图平均，点击曲线选择步数。阴影是逐点 95% 置信区间，勾选“只看反馈增益”可查看配对差值。反馈实验页保留基础种子 42 的逐步轨迹。

## 10 个种子的结果

同图同起点，每种策略 10,000 步。第 1,000 步覆盖率平均提升 1.71 个百分点，配对 95% 区间为 −1.26 至 4.67。第 10,000 步共同未探索格准确率平均提升 0.286 个百分点，区间为 0.267 至 0.305。主要增益来自火红常青市。六图固定，仅估计起点和探索随机性，无法据此推断对新地图的稳定性。

[配对结果 CSV](results/paired.csv) 中增益和区间以比例为单位。[逐种子数据](results/seeds.json) 按地图、种子、策略、步数、指标排列。策略依次为主动和反馈，指标依次为覆盖率、共同未探索准确率和各自未探索准确率。

## 复现实验所需的本地数据

已有本地实验可直接阅读。新环境使用 Python 3.11，准备好 ../poke 项目。CUDA 用户可先安装与本机对应的 PyTorch 2.8.0。

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m spatial --paired --transfer
.\.venv\Scripts\python -m spatial.report
.\.venv\Scripts\python -m spatial.longrun
.\.venv\Scripts\python -m spatial.feedback
.\.venv\Scripts\python -m spatial.seeds
.\.venv\Scripts\python -m spatial.seed_report
.\.venv\Scripts\python -m spatial.world_eval
.\.venv\Scripts\python -m spatial.world_report
.\.venv\Scripts\python -m spatial.attention
.\.venv\Scripts\python -m spatial.navigation
.\.venv\Scripts\python -m spatial.training_coverage
.\.venv\Scripts\python -m spatial.generalization
.\.venv\Scripts\python -m spatial.generalization_gif
.\.venv\Scripts\python -m spatial.dashboard
.\.venv\Scripts\python -m unittest test_spatial test_effects test_world test_attention test_navigation test_generalization
node test_dashboard.cjs
```

启动本机预览可执行 `python -m spatial.preview`，打开 http://127.0.0.1:8765/ 。已有服务时直接刷新。首次运行须联网读取火红数据。默认写入 out/versions，重复运行覆盖同名文件。
