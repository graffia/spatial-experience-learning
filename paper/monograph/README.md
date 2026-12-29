# 从视觉交互中学习可复用的动作经验

本目录是中文研究长稿修订版。建议先读 read.html，按问题串联各章，数据来源可以展开查阅。EWM.pdf 和 EWM.html 可独立阅读。EWM.md 是便于修改的文字稿，保留 HTML 表格和图形片段，完整布局以 PDF 为准。目录在第 2 至 3 页，正文页眉可跳回目录。实验编号为分析单元，部分共享模型、样本或评测条件。

## 建议阅读顺序

- 第 4 至 10 页介绍假设、接口和直接文献先例。
- 第 11 至 28 页介绍地形模拟、探索覆盖、跨版本迁移及学习型案例评分。
- 第 29 至 38 页讨论固定坐标的差分学习、两步直接对照和五步空间记忆。
- 第 39 至 50 页讨论视觉距离、对象中心、推理搜索与目标反推。
- 第 51 至 59 页介绍条件选择、逐帧修正、等预算对照、受控迁移、图块编码消融和实时探索。第 60 至 63 页讨论集成边界与后续实验。
- 第 64 至 67 页为复核索引及论文与资料来源。

## 复核与排版

1. 稿件仅以项目中已存在的记录和模型输出为基础。未重新训练，不含游戏素材或模型权重。附带 study.json、audit.json 和 robust.json 聚合快照，足够重新排版。
2. 已验证环境为 Windows、Python 3.11、Microsoft Edge、微软雅黑和宋体。在 Python 环境安装 playwright，运行 python printbook.py。可用 BROWSER_EXE 指定 Chromium 系可执行文件。book.py 含正文和图表函数。printbook.py 控制目录、样式、少量交叉引用和 PDF 输出。运行 python editable.py 可由已生成的 HTML 另存文字稿。运行 python reader.py 可重建带章节导读的连续阅读版。修改文字稿不会自动改写 PDF。
3. 如需从历史文件重建快照，把脚本放回原项目 paper/monograph。准备 results、out、paper/ieee/pairs.tex 和 NumPy，运行 python collect.py，然后运行 python robust.py。后者会调用 audit.py 重建另外两个快照。audit.py 在训练端每个控制枚举空集、九个单格和三十六对双格，选择完毕再加载留出对象记录。robust.py 复算固定物体提取方式下的前缀及均匀掩码对照。仅运行排版不需要这些原始文件。
4. 正文中的历史参数、部分统计及解释是按原始表和代码写入的，替换数据后需要同步校对。原始动作对级复核见原项目 paper/ieee/exhibits.py。稿件未做正式学位申请或投稿所需的作者、单位和伦理审查声明。


## 架构图与实验图解

第 6 页包含框架总图。figures/architecture.svg 和 figures/exp-01.svg 至 exp-48.svg 可独立使用。图中的方格与过程示例用于解释实验设计，未标注为实测的图案不代表真实地图或模型输出。统计图数值采用正文所报告的结果。重新分析数据时应同步核对 figures.py 中的图注和数值。

修改 figures.py 后依次执行 python printbook.py、python reader.py 和 python editable.py，可重新生成矢量图、PDF、两种 HTML 及 Markdown。连续阅读版已内嵌所有图形，小屏幕下可在图内横向滚动。

## 新增实验的复核材料

实验 44 至 48 的结果源文件和详细曲线随研究资料包保存在 results/，执行脚本保存在 experiments/。重跑需从完整项目运行并访问原实验缓存或环境适配器。PDF 和 HTML 可独立阅读。
