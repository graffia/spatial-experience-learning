# Spatial Experience Learning

以交互经验学习局部动作效果，并检验经验在新地图上的复用。本仓库目前展示两组环境实验。

| 实验环境 | 研究问题 | 公开入口 |
|---|---|---|
| 宝可梦红版与火红版 | 局部定位、探索覆盖率、方向地形与跨版本迁移 | [实验索引](POKEMON-EXPERIMENTS.md) · [在线界面](https://graffia.github.io/spatial-experience-learning/) |
| 推箱子 TinyWorld | 箱体推动与搜索 | [实验索引与 97 推回放](SOKOBAN-EXPERIMENTS.md) |

## 代码、数据与复现

- 宝可梦实验的代码主要位于 [spatial/](spatial/)，实验口径见 [SPATIAL.md](SPATIAL.md)。[历史实验记录](HISTORICAL.md) 保留早期方法及复现说明。
- GitHub Pages 展示宝可梦界面。克隆仓库后也可直接打开 index.html。
- 宝可梦复现需要本地相邻目录的地图和通行数据。详细依赖及公开文件见各自实验索引。
- 论文长稿、训练缓存及后续实验的完整项目保存在研究工作区。

宝可梦与推箱子的统计分别记录，引用结果时请标明实验环境及评估协议。
