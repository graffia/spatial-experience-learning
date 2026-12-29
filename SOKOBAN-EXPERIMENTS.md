# 推箱子 · 实验索引

本系列使用 Gym-Sokoban 的 TinyWorld 观测，研究局部动作效果、箱体推动和搜索。它与宝可梦实验共用研究仓库。

## 推箱子实验 · SYASokoban 默认第 1 关

![TinyWorld 第 1 关 97 推回放](results/tinyworld/syasokoban-01.gif)

地图取自 [SYASokoban 默认 90 关](https://github.com/davidjoffe/sokoban/blob/8719493ee18ade34ef047ed343ad97eb7e3d9b6a/data/sokoban/levels/default.txt)。广度优先搜索按推动次数计步，6 个箱子共 97 推归位。回放保留初始画面和每次推动后的画面，省略中间的行走过程。蓝圈标出智能体，黄框标出刚推动的箱子。

## 公开版本的范围

当前公开版本包含上方的回放。后续单步预测、多步推演、关卡批量搜索与在线空间条件实验保存在项目工作区。重跑 97 推的搜索需要本地实验代码和关卡数据。

[返回仓库总入口](README.md)
