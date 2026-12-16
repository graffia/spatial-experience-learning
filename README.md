# Spatial Experience Learning · 宝可梦红 × 火红

[打开版本对比 UI](index.html) · [实验设计与复现](SPATIAL.md) · [历史实验文档](HISTORICAL.md)

下载仓库后直接打开 index.html 即可离线查看多种子对照。选择单图或六图平均，点击曲线选择步数。阴影是逐点 95% 置信区间，勾选“只看反馈增益”可查看配对差值。反馈实验页保留基础种子 42 的逐步轨迹。

## 10 个种子的结果

同图同起点，每种策略 10,000 步。第 1,000 步覆盖率平均提升 1.71 个百分点，配对 95% 区间为 −1.26 至 4.67。第 10,000 步共同未探索格准确率平均提升 0.286 个百分点，区间为 0.267 至 0.305。主要增益来自火红常青市。六图固定，仅估计起点和探索随机性，无法据此推断对新地图的稳定性。

[配对结果 CSV](results/paired.csv) 中增益和区间以比例为单位。[逐种子数据](results/seeds.json) 按地图、种子、策略、步数、指标排列。策略依次为主动和反馈，指标依次为覆盖率、共同未探索准确率和各自未探索准确率。

## 快速运行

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
.\.venv\Scripts\python -m spatial.dashboard
.\.venv\Scripts\python -m unittest test_spatial
node test_dashboard.cjs
```

启动本机预览可执行 `python -m spatial.preview`，打开 http://127.0.0.1:8765/ 。已有服务时直接刷新。首次运行须联网读取火红数据。默认写入 out/versions，重复运行覆盖同名文件。
