# Sokoban Experience Learning

从固定地图的随机交互中检索相似经验，预测新地图上一次动作产生的 RGB 差分。无策略优化、奖励训练、JEPA 或人工结果分类。

## 在当前 Windows 工作区运行

PowerShell 在本目录执行。项目使用 Python 3.11、NumPy 1.26.4 及 PyTorch 2.8.0。已训练的 GPU 权重和实验结果在 out/gpu，原先的 CPU 输出仍在 out。实时窗口的绿框表示执行动作前的局部范围，空格暂停或继续，暂停后按右箭头前进一步。

```powershell
.\.venv\Scripts\python.exe main.py --out out/gpu --reuse --model metric --mode online --maps 1 --live
.\.venv\Scripts\python.exe -m unittest -v
```

在新机器上可独立安装（Python 3.11，包含 Tk，首次运行需要网络）。下面第二行用于有兼容驱动的 NVIDIA 机器，CPU 环境跳过该行。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --model rgb --out rgb_run
.\.venv\Scripts\python.exe main.py
```

默认 seed 42，采集 4000 步，神经网络各训练 20 轮，3 张测试地图各 200 步。可用 --seed、--count、--epochs、--maps、--steps 修改。--model 选 rgb、cnn、metric、all，--mode 选 zero、online、both。--device auto 在 PyTorch 支持时选择 CUDA，亦可指定 cpu 或 cuda。GPU 需先按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 安装匹配驱动的 CUDA 版。神经网络训练和编码可用 GPU，KNN 与绘图使用 CPU。不同硬件间数值可能有差异。

--out 指定独立实验目录，重复运行会覆盖同名文件。--reuse 读取该目录的 train.npz 和所选网络权重，忽略采集量和训练轮数，校验训练样本摘要。更换训练数据后应重新训练。--live 每步显示动作前全图、局部输入、最近经验前后图、预测与实际局部结果、绝对差、相似度、误差和当前地图累计准确率。--delay 控制间隔秒数。关窗后继续后台评估。

## 数据和方法

- world.py 自动下载 [Boxoban Levels](https://github.com/google-deepmind/boxoban-levels) 的 unfiltered/train/000.txt 和 unfiltered/test/000.txt 到 data，检查 SHA-256。离线时保留 data/train.txt 和 data/test.txt。训练固定为 train 第 2 号（从 0 开始），测试从 test 第 0 号顺取，并检查地图内容无重复于训练图。
- 使用 gym-sokoban 0.0.6 的 BoxobanEnv 地图解析和 SokobanEnv 动力学。直接封装旧四元组 step，绕开 Gym 0.26 默认包装器和随机选图，禁用奖励计算。动作 0–3 对应上下左右，映射到原生 1–4。达到 120 步或完成地图后原图重置，终止帧在重置前保存。
- TinyWorld 每格一个 RGB 像素。只用执行前位置裁剪两帧，边缘补零。模型只接收 5×5×3 原始色值和方向，不做输入归一化。全图有符号差分为 after − before。坐标仅用于裁剪。
- memory.py 先筛同方向经验，按欧氏距离取最近 5 条，以 1/(1+距离) 对相同的差分数组加权投票。窗口展示最邻近单条经验，预测取投票结果。相似度随特征尺度变化，不宜跨模型比较。
- models.py 的 CNN 用自编码重建输入学习 32 维特征。metric 使用共享卷积层和四个方向对应的输出头，最小化批内样本对的嵌入距离与真实差分距离之间的均方误差。两者都在推断时使用 KNN。
- main.py 对每张图、每种模式重建独立经验库。同一测试图各模型及模式共享随机动作序列。zero 冻结经验库，online 在每次预测、执行和评分后追加经验，网络权重固定。测试经验不回写训练集。
- display.py 在固定坐标差分计算完毕后，仅为聚类分析将各动作朝向旋转至上方。对不同差分模式按出现频次加权拟合 K-means，按不同模式的轮廓系数选择簇数（最多 8 个，且少于模式数，只有 1–2 种模式时直接分组）。训练特征 PCA 图按差分簇着色。模型训练和检索均不接收簇编号。簇的语义尚未验证。

## 输出与本机结果

加载时按记录动作在固定训练地图逐步回放并校验所有帧、坐标和差分。每次运行会保存各模型各模式的 *_trace.npz（predicted、actual、action），与 CSV 相同步序。*_loss.csv 保存每轮损失。聚类 NPZ 的 centers 和 counts 保存差分中心与各簇样本量。报告中的 changed_accuracy 只统计实际差分非零的步骤，always_static_accuracy 表示始终预测零差分能得到的准确率。

本机 RTX 4060 运行命令为 ` .\.venv\Scripts\python.exe main.py --device cuda --out out/gpu `。每组共 600 步，其中 410 步画面变化，始终预测无变化的准确率为 31.67%。在线模式仅追加经验，不微调网络。

| 模型 | 零样本 | 在线 | 零样本（有变化） | 在线（有变化） |
|---|---:|---:|---:|---:|
| RGB | 58.00% | 77.17% | 49.02% | 70.98% |
| CNN | 57.00% | 76.00% | 47.80% | 69.27% |
| 动作条件度量 | 75.33% | 86.83% | 67.07% | 82.68% |

### 早期 CPU 实验（PyTorch 2.15.0，out/verified）

out/train.npz 与各 test NPZ 包含 before、pos、action、after、delta，可用 world.load 读取。相同测试轨迹只保留一份，按顺序追加到训练库即可重建在线库。cnn.pt、metric.pt 保存权重。*_loss.png、*_clusters.png 和 *_clusters.npz 分别保存训练曲线、投影图和投影坐标与簇编号。*_steps.csv 保存逐步检索与评分，*_results.json 保存配置及逐图汇总。

准确率要求 5×5 差分全部 75 个通道值完全一致，MAE 为原始有符号差分的平均绝对误差。显示图像会裁剪到 0–255，评分使用未裁剪差分。默认 CPU 实验每列每个模型共 600 步。

| 模型 | 零样本 | 持续更新 |
|---|---:|---:|
| RGB | 58.00% | 77.17% |
| CNN | 59.17% | 77.33% |
| 动作条件度量 | 76.00% | 86.50% |

单一随机种子、少量地图和重复访问限制了外推能力。无视觉变化的动作也计入准确率，结果不代表解谜成功率。
