# Spatial Experience Learning

以交互经验学习局部动作效果，并检验经验在新地图上的复用。本仓库目前展示两组环境实验。

| 实验环境 | 研究问题 | 公开入口 |
|---|---|---|
| 宝可梦红版与火红版 | 局部定位、探索覆盖率、方向地形与跨版本迁移 | [实验索引](POKEMON-EXPERIMENTS.md) · [在线界面](https://graffia.github.io/spatial-experience-learning/) |
| 推箱子 TinyWorld | 箱体推动、连续推演与目标搜索 | [实验索引与 97 推回放](SOKOBAN-EXPERIMENTS.md) |

## 论文与研究资料

《从视觉交互中学习可复用的动作经验》中文研究长稿，共 67 页，含 48 项实验与复核。

[在线阅读](https://graffia.github.io/spatial-experience-learning/paper/monograph/read.html) · [下载 PDF](paper/monograph/EWM.pdf) · [研究资料包](paper/monograph/EWM-research.zip) · [矢量图集](paper/monograph/EWM-figures.zip)

## 代码、数据与复现

- 宝可梦实验的代码主要位于 [spatial/](spatial/)，实验口径见 [SPATIAL.md](SPATIAL.md)。[历史实验记录](HISTORICAL.md) 保留早期方法及复现说明。
- GitHub Pages 展示宝可梦界面。克隆仓库后也可直接打开 index.html。
- 宝可梦复现需要本地相邻目录的地图和通行数据。详细依赖及公开文件见各自实验索引。
- 公开结果包括论文、统计表和复核曲线。训练缓存、原始游戏素材及大体积关卡回放保存在本地。

宝可梦与推箱子的统计分别记录，引用结果时请标明实验环境及评估协议。
