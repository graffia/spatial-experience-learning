# 从视觉交互中学习可复用的动作经验

从局部功能表征到跨地图预测与目标引导的状态推理


## 摘要

<!-- PDF 4 -->
### 摘要

本文研究局部交互经验跨场景复用的条件，重点考察视觉差异、动作效果与空间约束之间的关系。

跨地图迁移中，完整观测的重复率通常较低，局部动作产生的变化却可能在不同场景中反复出现。本文以局部观测、匿名动作及其可观测后果构成的单步转移为研究对象，考察两种经验复用方式。其一，按纹理聚合交互记录，构建四维动作效果表征。其二，保存动作引起的局部空间变化，通过更新中间状态实现连续推演。

实验采用宝可梦红版与火红版地形模拟器，以及 Gym-Sokoban 的 TinyWorld 视觉观测。静态地形用于区分定位、预测与探索的作用，方向性地形用于检验单向跳跃下的旋转假设，推箱子用于分析邻域变化对同一纹理所对应动作效果的影响。模型训练不使用任务回报，动作集合、观测配准、目标构造及搜索约束由实验接口或程序给定。

在已知对象中心的离线分析中，每个动作分别比较 46 种位置集合。四个控制各自对应唯一的零冲突双格组合。所选组合在留出集上检出全部 429 次推动且无误报，均匀选取两格时的期望命中数为 25.06 次。

四维表征提高了推箱子单头模型的平均准确率，但跨版本迁移收益不稳定。在十张地图上完成十万次随机交互后，递归模型在另外八十张地图的 10,160 个动作对上取得 99.90% 的终态准确率，直接预测两步的准确率为 93.68%。排除直接分类器词表未覆盖的变化后，二者仍相差 6.17 个百分点。

多步推演的性能受初始空间信息制约。在五张大地图上，对于越出初始 5×5 视野的轨迹，将初始记忆边长由 5 扩大至 9 后，五步终态准确率由 0.35% 提高至 96.86%。从交互记录中提取的 37 条局部编辑规则还可用于目标推理。在五步限制下，正向与反向搜索均完成 1,883 个短程目标中的 1,872 个。

逐帧回放进一步表明，源经验不足时，利用新反例重新选择空间条件，可将推动命中由 301/429 提高至 422/429。受控换色与禁推也分别暴露了颜色失配与动作规则失效。本文将局部预测、适用条件诊断和目标达成验证纳入统一的经验分析框架。现有结果支持在所测环境中按动作及相关空间条件复用经验，其对强化学习策略回报的影响仍有待独立评估。

<div class="eq">关键词　视觉交互　·　可供性　·　动作条件注意力　·　经验迁移　·　空间记忆</div>



## 1　研究问题与框架

<!-- PDF 5 -->
### 单步动作效果的跨环境复用问题

目标变化可能改变动作价值，同时保留局部环境的转移规律。两者的差异为研究任务无关的经验复用提供了切入点。

#### 1.1　问题的来源

在城市导航中，动作价值同时取决于地形、目标位置与后续绕行代价。目标改变后，原有路径可能失去优势，而沿途地形的通行属性仍保持稳定。DQN 通过回报估计动作价值 [1]。本文将研究范围限定在目标尚未给定的阶段，考察仅依据交互经验能够预测哪些局部变化。

记局部图像为 V，控制编号为 a，视觉反馈为 Y。本文估计条件分布 P(Y | V,a)，在短程目标评价阶段再引入目标画面 G。局部转移分布可供多个任务调用，但其本身不编码任务偏好。若转移还取决于不可见的物品或历史事件，单帧观测可能不足以确定结果。


<table><thead><tr><th>研究问题</th><th>控制条件</th><th>能够推翻假设的观察</th></tr></thead><tbody><tr><td>外观能否代替功能</td><td>固定动作，改变地图</td><td>同纹理在不同邻域的反馈分化</td></tr><tr><td>四维表征能否辅助迁移</td><td>同一训练轨迹与测试入口</td><td>换种子或骨干后优势消失</td></tr><tr><td>短经验能否组合</td><td>同一起点、动作对与终点</td><td>直接两步在同一子集更准</td></tr><tr><td>短记忆是否足够</td><td>固定网络，仅变初始记忆</td><td>扩大空间后误差明显下降</td></tr><tr><td>经验是否可供任务使用</td><td>搜索后在引擎中执行</td><td>内部命中而真实状态不符</td></tr></tbody></table>

#### 1.2　输入复现与效果复现的区别

以完整 7×7 画面与动作对作为检索键时，留出集的 10,160 次查询中仅有两条输入在训练库中精确出现。以净变化为比较单位时，已有记录覆盖其中 10,153 个目标变化。两种重复率的差异表明，结果片段的可用性与其适用条件的可识别性需要分别检验。第三至五章考察地形之间的功能对应关系，第六、七章分析动态环境中的单步预测与连续推演，第八、九章引入任务目标并验证动作序列。第十章进一步检验交互反馈能否支持空间条件的选择。

数据与实现　证据　paper/ieee/exhibits.py　·　out/tinyworld/chains7/test_2.npz



<!-- PDF 6 -->
### 经验世界模型的架构与数据流

经验世界模型（EWM）以交互记录为共享接口，将学习、检索与规划划分为可独立替换和评价的模块。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="242" viewBox="0 0 660 242" role="img" aria-label="图 1-1　经验世界模型的共享记录、推理分支与独立评价。目标仅在任务推理阶段引入。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>图 1-1　经验世界模型的共享记录、推理分支与独立评价。目标仅在任务推理阶段引入。</title><rect x="2" y="2" width="200" height="47" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="102.0" y="21" fill="#416895" text-anchor="middle" style="font-size:15px;font-weight:700">环境适配</text><text x="102.0" y="39" fill="#17394d" text-anchor="middle" style="font-size:13px;font-weight:400">地形模拟器 / TinyWorld</text><rect x="230" y="2" width="200" height="47" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="330.0" y="21" fill="#416895" text-anchor="middle" style="font-size:15px;font-weight:700">观测配准与效果编码</text><text x="330.0" y="39" fill="#17394d" text-anchor="middle" style="font-size:13px;font-weight:400">位移后验 / 固定坐标差分</text><rect x="458" y="2" width="200" height="47" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="558.0" y="21" fill="#416895" text-anchor="middle" style="font-size:15px;font-weight:700">共享交互经验库</text><text x="558.0" y="39" fill="#17394d" text-anchor="middle" style="font-size:13px;font-weight:400">前帧 · 动作 · 后帧 · 效果</text><path d="M204 25 L227 25" stroke="#416895" stroke-width="1.8" fill="none"></path><path d="M227 25 L221.7930849219341 27.98128082706242" stroke="#416895" stroke-width="1.8" fill="none"></path><path d="M227 25 L221.7930849219341 22.01871917293758" stroke="#416895" stroke-width="1.8" fill="none"></path><path d="M432 25 L455 25" stroke="#416895" stroke-width="1.8" fill="none"></path><path d="M455 25 L449.7930849219341 27.98128082706242" stroke="#416895" stroke-width="1.8" fill="none"></path><path d="M455 25 L449.7930849219341 22.01871917293758" stroke="#416895" stroke-width="1.8" fill="none"></path><path d="M558 49 L558 66" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M102 66 L558 66" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M102 66 L102 79" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M102 79 L99.01871917293758 73.7930849219341" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M102 79 L104.98128082706242 73.7930849219341" stroke="#506777" stroke-width="1.6" fill="none"></path><rect x="2" y="81" width="200" height="47" rx="4" fill="#daf0eb" stroke="none"></rect><text x="102.0" y="100" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">动作条件网络</text><text x="102.0" y="118" fill="#17394d" text-anchor="middle" style="font-size:13px;font-weight:400">视觉编码 · 四向效果对齐</text><path d="M102 128 L102 148" stroke="#00766f" stroke-width="1.6" fill="none"></path><path d="M102 148 L99.01871917293758 142.7930849219341" stroke="#00766f" stroke-width="1.6" fill="none"></path><path d="M102 148 L104.98128082706242 142.7930849219341" stroke="#00766f" stroke-width="1.6" fill="none"></path><rect x="2" y="150" width="200" height="47" rx="4" fill="#fbe6d7" stroke="none"></rect><text x="102.0" y="169" fill="#b34c21" text-anchor="middle" style="font-size:15px;font-weight:700">单步与递归预测</text><text x="102.0" y="187" fill="#17394d" text-anchor="middle" style="font-size:13px;font-weight:400">预测差分更新内部状态</text><path d="M102 197 L102 211" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M102 211 L99.01871917293758 205.7930849219341" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M102 211 L104.98128082706242 205.7930849219341" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M330 66 L330 79" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M330 79 L327.01871917293755 73.7930849219341" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M330 79 L332.9812808270624 73.7930849219341" stroke="#506777" stroke-width="1.6" fill="none"></path><rect x="230" y="81" width="200" height="47" rx="4" fill="#daf0eb" stroke="none"></rect><text x="330.0" y="100" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">相似经验检索</text><text x="330.0" y="118" fill="#17394d" text-anchor="middle" style="font-size:13px;font-weight:400">近邻投票 · 可靠性估计</text><path d="M330 128 L330 148" stroke="#00766f" stroke-width="1.6" fill="none"></path><path d="M330 148 L327.01871917293755 142.7930849219341" stroke="#00766f" stroke-width="1.6" fill="none"></path><path d="M330 148 L332.9812808270624 142.7930849219341" stroke="#00766f" stroke-width="1.6" fill="none"></path><rect x="230" y="150" width="200" height="47" rx="4" fill="#fbe6d7" stroke="none"></rect><text x="330.0" y="169" fill="#b34c21" text-anchor="middle" style="font-size:15px;font-weight:700">候选序列验证</text><text x="330.0" y="187" fill="#17394d" text-anchor="middle" style="font-size:13px;font-weight:400">检索片段经正向模型评分</text><path d="M330 197 L330 211" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M330 211 L327.01871917293755 205.7930849219341" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M330 211 L332.9812808270624 205.7930849219341" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M558 66 L558 79" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M558 79 L555.0187191729376 73.7930849219341" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M558 79 L560.9812808270624 73.7930849219341" stroke="#506777" stroke-width="1.6" fill="none"></path><rect x="458" y="81" width="200" height="47" rx="4" fill="#daf0eb" stroke="none"></rect><text x="558.0" y="100" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">显式局部编辑</text><text x="558.0" y="118" fill="#17394d" text-anchor="middle" style="font-size:13px;font-weight:400">前置颜色 · 位移 · 新颜色</text><path d="M558 128 L558 148" stroke="#00766f" stroke-width="1.6" fill="none"></path><path d="M558 148 L555.0187191729376 142.7930849219341" stroke="#00766f" stroke-width="1.6" fill="none"></path><path d="M558 148 L560.9812808270624 142.7930849219341" stroke="#00766f" stroke-width="1.6" fill="none"></path><rect x="458" y="150" width="200" height="47" rx="4" fill="#fbe6d7" stroke="none"></rect><text x="558.0" y="169" fill="#b34c21" text-anchor="middle" style="font-size:15px;font-weight:700">目标引导搜索</text><text x="558.0" y="187" fill="#17394d" text-anchor="middle" style="font-size:13px;font-weight:400">正向展开 / 反向追溯</text><path d="M558 197 L558 211" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M558 211 L555.0187191729376 205.7930849219341" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M558 211 L560.9812808270624 205.7930849219341" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M204 105 L227 105" stroke="#00766f" stroke-width="1.6" fill="none"></path><path d="M227 105 L221.7930849219341 107.98128082706242" stroke="#00766f" stroke-width="1.6" fill="none"></path><path d="M227 105 L221.7930849219341 102.01871917293758" stroke="#00766f" stroke-width="1.6" fill="none"></path><path d="M204 173 L227 173" stroke="#b34c21" stroke-width="1.6" fill="none"></path><path d="M227 173 L221.7930849219341 175.98128082706242" stroke="#b34c21" stroke-width="1.6" fill="none"></path><path d="M227 173 L221.7930849219341 170.01871917293758" stroke="#b34c21" stroke-width="1.6" fill="none"></path><rect x="2" y="213" width="656" height="29" rx="4" fill="#17394d" stroke="none"></rect><text x="330" y="233" fill="white" text-anchor="middle" style="font-size:14px;font-weight:700">独立评价　　真实动作反馈核对预测误差　·　环境回放核验目标达成</text></svg>

<figcaption><b>图 1-1</b>　经验世界模型的共享记录、推理分支与独立评价。目标仅在任务推理阶段引入。</figcaption></figure>#### 1.3　采集与学习

环境适配器通过 reset 和 step 返回观测与终止信息。采集器记录动作前后的快照、动作编号、回合边界及效果分布。视角随智能体移动时先进行图块配准，固定坐标下则直接计算帧间差分。两类适配器共享记录格式，分别定义输出空间。跨版本迁移还要求动作编号及效果坐标相容。

训练阶段，图块编码器将各格观测映射为特征向量，动作查询决定各位置的预测权重。检索模块依据同一视觉表征对历史同动作记录进行加权投票。后续交互可在冻结参数的条件下追加记忆，也可按指定批次合并新旧记录并重新拟合。两种更新方式对模型参数的影响不同，需分别报告。


<table><thead><tr><th>层次</th><th>实际实现</th><th>明确提供的结构</th></tr></thead><tbody><tr><td>环境</td><td>environments/pokemon、sokoban</td><td>网格、动作接口、裁剪方式</td></tr><tr><td>观察与反馈</td><td>ewm/spatial、effects、pixels</td><td>有限位移与 RGB 差分</td></tr><tr><td>表征学习</td><td>ewm/network、profiles</td><td>动作条件注意力、辅助对齐</td></tr><tr><td>复用</td><td>ewm/memory、reuse、symmetry</td><td>近邻数、旋转候选与门控</td></tr><tr><td>多步应用</td><td>ewm/rollout、inverse、composition</td><td>坐标合成、候选预算与搜索</td></tr><tr><td>独立检验</td><td>experiments、spatial</td><td>真实位移、标签与引擎重放</td></tr></tbody></table>

#### 1.4　预测、推演与搜索接口

单步接口返回效果分布、注意力权重及近邻索引。连续推演仅使用内部生成的画面更新后续输入。目标搜索依据起始与目标状态生成候选序列，最终由环境引擎核验。显式编辑与神经模型共享数据来源，但推理过程独立，短程搜索的达成率不能直接归因于注意力模型。

数据与实现　实现　FRAMEWORK.md　·　ewm/contracts.py　·　ewm/session.py　·　ewm/model.py



<!-- PDF 7 -->
### 视觉配准、效果编码与经验检索

为防止后验信息进入预测过程，实验区分动作前的可用观测、动作后的交互反馈与评价阶段专用的环境真值。

#### 1.5　移动视角下的反馈

宝可梦实验的 5×5 观测由 16×16 像素图块组成。对于候选位移 δ，比较相邻观测窗口的重叠区域。定位器依据动作先验传播位置分布，再以新观测与地图的一致性进行修正。静态转移核包含九个候选位移，方向性转移核另含四个轴向两格位移。重复纹理可能对应多个有效偏移，故以位移后验作为软监督。历史定位实现对完全相同的两帧赋予静止偏好，仅在后验峰值达到 0.90 时写入局部地图。重复草地仍可能引起定位漂移。

#### 1.6　固定视角下的反馈

推箱子实验以动作前的位置为共同中心裁剪两帧图像，转换为有符号整数后计算差分，以避免无符号溢出。对完整差分数组去重，为每种变化分配训练索引，并保留零变化。推演时将预测差分叠加至原图，再依据估计位移更新视角。固定裁剪中心可避免将相机平移产生的背景变化计入动作效果。

<div class="eq">Dₜ(u) = V′ₜ(u) − Vₜ(u)　　V̂ₜ₊₁ = Vₜ + D̂ₜ</div>
#### 1.7　检索与网络融合

RGB 缩略图保留 0 至 255 的原始强度。共享编码器输出特征 z，动作与图块内容共同决定查询权重 w。对于同一动作的历史特征 h，按下式计算距离。分母用于稳定特征距离的尺度，输入像素未除以 255。

<div class="eq">d² = Σᵢ wᵢ ‖zᵢ−hᵢ‖² / max{ ε, Σᵢ wᵢ (‖zᵢ‖² + ‖hᵢ‖²) }</div>
选取距离最小的七条记录，按 exp(−d/0.2) 归一化加权投票，以最近邻相似度的一半作为记忆分布的混合权重。缺少同动作记录时采用网络输出。相似度衡量特征空间中的接近程度，未经过成功概率校准。

数据与实现　实现　ewm/memory.py　·　ewm/pixels.py　·　ewm/spatial.py　·　ewm/network.py




## 2　相关研究与方法边界

<!-- PDF 8 -->
### 情景记忆与功能表征

局部经验的等价性取决于比较对象。动作价值、后继状态分布与单步视觉效果分别对应不同的判定准则。

#### 2.1　任务价值与动作后果

Mnih 等在 Atari 上利用经验回放训练动作价值函数 [1]，Pritzel 等通过近邻记忆查询情景价值 [2]。本文将相似性检索的输出定义为位移或画面变化的分布。当目标位置改变而环境机制保持稳定时，该分布仍可用于估计局部转移。若地形机制发生变化，则存在负迁移风险。本文未在相同交互预算下复现上述强化学习基线。

Zhang 等依据奖励和后继状态分布约束表征，减少与控制无关的视觉干扰 [3]。该等价关系具有递归含义。本文仅考察给定反馈指标下的单步效果相似性。例如，两处地面均允许进入，但其中一处可能通往死路。此时局部转移相同，长期任务价值仍可能不同。

#### 2.2　从交互形成类别

Griffith 等依据物体的共同运动模式研究机器人对容器类别的识别 [4]。Uğur 等先对交互效果聚类，再学习感知特征到动作效果的映射，并将预测用于规划 [5]。本文同样以实际反馈界定功能相似性，同时独立保留视觉、模型预测与实测效果三组结果，使分类差异能够追溯至具体入口、纹理及动作。

Andries 等对可供性等价关系进行了形式化描述 [6]。行为的等价性依赖所选效果准则。本文依次考察是否前进、位移长度及局部变化的空间分布。同一对经验在二值通行指标下可能等价，在完整视觉差分下却可能不同。因此，功能等价的判定需要同时指明动作集合与反馈粒度。

<div class="eq">同样能前进　≠　位移相同　≠　完整画面变化相同　≠　任务价值相同</div>


<!-- PDF 9 -->
### 预测失配与功能类别修正

预测与实测反馈之间的冲突为规则修正提供了线索。识别可重复验证的空间条件，是从个别失配过渡到规则细化的关键步骤。

#### 2.3　预测失配与规则拆分

Ranasinghe 与 Shen 的惊讶学习方法比较同一规则在成功与失效前的环境状态，据此提出新条件并拆分规则 [7]。两次观测之间的差异也可能来自偶然背景。本文保留按动作分组的经验库，在多条历史记录上考察候选条件与反馈的一致性，以降低对单个反例的依赖。

Uğur 与 Piater 研究机器人堆叠操作中形成的复合实体 [8]。该方法依据已有规则和作用效果确定候选类别，再与对象外观核对，必要时派生新类别，从而实现同化与顺应。本文的实证范围限于根据观测结果识别功能差异，并在独立样本上检验候选条件，尚未实现聚类的在线自动拆分。

#### 2.4　联合表征与干预

Nagarajan 与 Grauman 通过交互估计图像区域支持的动作，并利用成功交互奖励促进探索 [9]。本文依据视觉后验估计四个控制编号的物理方向，从相邻帧提取局部变化。该过程无需成功奖励接口，但依赖观测配准的准确性与运动的可见性。


<table><thead><tr><th>前人提出的问题</th><th>本文具体检验</th><th>当前完成程度</th></tr></thead><tbody><tr><td>规则失效后找条件 [7]</td><td>箱子视角中删除智能体再预测</td><td>完成受控输入消融</td></tr><tr><td>由交互调整类别 [8]</td><td>视觉簇与实测簇逐入口核对</td><td>完成诊断，未自动改簇</td></tr><tr><td>哪里可以执行动作 [9]</td><td>四维概率、遮挡与邻居投票</td><td>已实现，跨版收益不稳</td></tr><tr><td>何时可以视为等价 [6]</td><td>按可观测维度比较格子对</td><td>有限动作集合上的证据</td></tr></tbody></table>

各项研究采用的传感器、目标及环境存在差异，方法比较仅用于界定研究范围。



<!-- PDF 10 -->
### 局部转移建模与目标规划

将局部视觉变化表示为具有适用条件的编辑规则，可使单步预测结果进入显式状态搜索过程。

#### 2.5　从图像到可执行规则

Xie 等依据动作前后的变化掩码提取视觉重写规则，并将广度优先搜索用于推箱子等环境 [10]。本文的编辑库沿用这一思路，以原始颜色为适用条件，同时记录位移和更新后的颜色。该表示支持在固定编辑集合上分别开展正向与反向搜索，逐任务核对达成结果和状态扩展数。

Dittadi 等在单一推箱子关卡中学习局部差分，并将所学动力学用于新关卡规划 [23]。本文进一步比较相同交互预算下的单图与十图采样，并在五步推演中控制初始记忆宽度，以分析布局多样性与空间信息范围的影响。

Asai 与 Fukunaga 将起始图像和目标图像映射至离散潜在空间，再调用经典规划器 [11]。本文直接在配准后的 RGB 空间核验前驱与后继状态。该实现无需额外训练离散状态编码器，但依赖颜色稳定性，光照变化可能使同一对象无法通过精确匹配。

#### 2.6　递归预测与直接预测

想象增强智能体利用模型生成的未来轨迹辅助策略决策 [12]。Asadi 等研究直接预测多步结果以缓解误差累积的方法 [13]。在有限变化词表中，动作组合会增加净效果的种类。分解为单步预测有望降低输出稀疏性，同时引入额外推理开销及误差传播风险。第七章采用相同动作对和终态评价准则比较两种方法。

#### 2.7　经验复用的层次

Pairet 等的经验驱动随机树利用历史路径辅助机械臂求解新的规划问题 [14]。Botea 等提出的 Macro-FF 从动作序列构建宏操作，以提高经典规划效率 [15]。本文以净视觉效果、先决颜色和位移表示已求得的动作序列。由于复合经验尚未作为后续查询的搜索边，其对规划效率的影响仍未得到验证。

<div class="eq">比较原则　同一输入、同一目标、同一评分器，分别报告计算量与经验量</div>



## 3　空间认知与探索

<!-- PDF 11 -->
**实验 01**

### 历史观测对位置歧义的消解

重复纹理使不同位置产生相同的局部观测，进而影响交互反馈的空间归属。为区分观测历史与运动先验对定位的贡献，本实验选取初始画面完全相同的位置对，考察连续观测能否消除初始歧义。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="124" viewBox="0 0 660 124" role="img" aria-label="实验 01 · 图解　相同初始观测下，连续动作产生的局部差异可用于排除候选位置。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 01 · 图解　相同初始观测下，连续动作产生的局部差异可用于排除候选位置。</title><text x="82.5" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">候选位置甲</text><rect x="49.0" y="28.5" width="21" height="21" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="72.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="95.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="49.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="72.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="82.5" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="95.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="49.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="72.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="95.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="82.5" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">初始观测相同</text><path d="M165.0 12 L165.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="247.5" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">候选位置乙</text><rect x="214.0" y="28.5" width="21" height="21" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="237.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="260.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="214.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="237.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="247.5" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="260.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="214.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="237.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="260.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="247.5" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">执行相同控制</text><path d="M330.0 12 L330.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="412.5" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">移步后甲</text><rect x="379.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="402.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="425.0" y="28.5" width="21" height="21" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="379.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="402.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="412.5" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="425.0" y="51.5" width="21" height="21" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="379.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="402.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="425.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="412.5" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">与新观测一致</text><path d="M495.0 12 L495.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="577.5" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">移步后乙</text><rect x="544.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="567.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="590.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="544.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="567.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="577.5" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="590.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="544.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="567.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="590.0" y="74.5" width="21" height="21" rx="1.5" fill="#17394d" stroke="none"></rect><text x="577.5" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">排除不一致位置</text></svg>

<figcaption><b>实验 01 · 图解</b>　相同初始观测下，连续动作产生的局部差异可用于排除候选位置。</figcaption></figure>#### 相同初始观测下的配对定位设计

红版与火红版分别以尼比市的 2,000 步交互构建经验库。测试区域包括 2 号道路、常青市和 1 号道路。每区选取五对坐标不同、初始画面相同的起点。每对轨迹执行相同的 30 步动作序列，每版共 30 条轨迹。第 0 帧单独记录。

单帧基线依据当前观测匹配地图。历史模型先根据运动先验更新位置分布，再结合当前观测与相邻帧的配准结果筛选候选位置。均匀先验与学习先验共享观测序列。定位命中要求最大后验估计与真实位置完全一致。


<table><thead><tr><th>第 30 步</th><th>仅看当前帧</th><th>均匀先验＋历史</th><th>学习先验＋历史</th></tr></thead><tbody><tr><td>红版</td><td>73.33%</td><td>93.33%</td><td>93.33%</td></tr><tr><td>火红版</td><td>90.00%</td><td>93.33%</td><td>96.67%</td></tr></tbody></table>

<small>下表改为所有动作后帧的平均值，因而不能直接与最后一步相减。</small>

<table><thead><tr><th>全程</th><th>帧数</th><th>单帧定位</th><th>历史定位</th><th>位移命中</th></tr></thead><tbody><tr><td>火红</td><td>900</td><td>82.33%</td><td>92.11%</td><td>76.11%</td></tr><tr><td>红</td><td>900</td><td>73.33%</td><td>84.67%</td><td>95.56%</td></tr></tbody></table>

#### 历史观测对定位准确率的影响

相较于单帧基线，红版历史模型在末步多定位正确 6 条轨迹，采用均匀先验时也获得相同增益。这表明历史一致性与帧间配准已能解释该组样本的改善。火红版中，学习先验较均匀先验仅多命中 1 条轨迹，其优势仍需更大样本验证。

多个候选位置可能对同一动作给出一致预测。因此，绝对位置的不确定性未必导致动作预测错误。

> 实验提供初始 RGB 地图，结论限于已知地图上的定位，未涉及未知地图的自主重建。

数据与实现　out/versions/{poke,firered}/paired_accuracy.csv · out/versions/metrics.csv · spatial/belief.py



<!-- PDF 12 -->
**实验 02**

### 冻结经验与在线记忆更新的对比

定位与动作预测依赖的空间信息并不完全相同。本实验在相同测试轨迹上改变经验来源和更新方式，通过两项指标的联合变化，考察新增反馈对局部动作判断的贡献。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="104" viewBox="0 0 660 104" role="img" aria-label="实验 02 · 图解　相对同版冻结模型，在线追加记忆带来的动作预测准确率增量。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 02 · 图解　相对同版冻结模型，在线追加记忆带来的动作预测准确率增量。</title><text x="151" y="31.0" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">红版</text><rect x="168" y="19.0" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="19.0" width="64.0" height="14" rx="1" fill="#416895" stroke="none"></rect><text x="556" y="31.0" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">2.56百分点</text><text x="151" y="83.0" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">火红版</text><rect x="168" y="71.0" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="71.0" width="311.0" height="14" rx="1" fill="#00766f" stroke="none"></rect><text x="556" y="83.0" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">12.44百分点</text></svg>

<figcaption><b>实验 02 · 图解</b>　相对同版冻结模型，在线追加记忆带来的动作预测准确率增量。</figcaption></figure>#### 同轨迹下的记忆更新对照

每版在三个测试区各执行 300 次随机动作，每 30 步重置。比较同版冻结、同版追加记忆和跨版零样本迁移。各组共享目标版本的观测序列。追加组在预测、执行和评分完成后将当前经验写入区域记忆，切换区域时清除新增记录。网络参数始终冻结。

动作基线采用各控制对应的训练后验众数。由于该基线在本组数据中始终预测移动，其准确率等于实际移动比例。另以预测视野与真实下一帧完全一致的比例衡量视觉预测性能。


<table><thead><tr><th>目标</th><th>记忆来源</th><th>动作命中</th><th>下一帧全对</th><th>定位命中</th><th>移动比例</th></tr></thead><tbody><tr><td>红</td><td>同版冻结</td><td>92.56%</td><td>91.89%</td><td>98.67%</td><td>80.11%</td></tr><tr><td>红</td><td>同版追加</td><td>95.11%</td><td>93.89%</td><td>97.78%</td><td>80.11%</td></tr><tr><td>红</td><td>另一版本</td><td>82.44%</td><td>81.56%</td><td>97.78%</td><td>80.11%</td></tr><tr><td>火红</td><td>同版冻结</td><td>79.44%</td><td>81.00%</td><td>97.22%</td><td>87.11%</td></tr><tr><td>火红</td><td>同版追加</td><td>91.89%</td><td>90.78%</td><td>96.89%</td><td>87.11%</td></tr><tr><td>火红</td><td>另一版本</td><td>59.89%</td><td>61.11%</td><td>97.22%</td><td>87.11%</td></tr></tbody></table>

#### 定位精度与位移预测精度的差异

追加记忆使红版与火红版的动作预测准确率分别提高 2.56 和 12.44 个百分点，定位准确率未同步提高。该结果支持新增反馈主要改善局部通行判断的解释。

火红版冻结模型准确率为 79.44%，低于始终预测移动的基线（87.11%），跨版迁入时进一步下降。红版跨版模型的总体准确率虽高于移动比例，但在 179 次受阻事件中仅识别约 12.29%。结果分布的不均衡限制了总体准确率对受阻识别能力的反映。

> 本实验采用静态通行地图。引入方向性跳台后碰撞定义发生变化，两组总准确率之差无法单独衡量跳台的影响。

数据与实现　out/versions/metrics.csv · out/versions/motion_controls.csv · SPATIAL.md



<!-- PDF 13 -->
**实验 03**

### 随机探索与主动探索的覆盖率及泛化性能

在线反馈的价值还取决于采样位置。主动探索会改变剩余区域的样本构成，因此本实验同时比较尝试覆盖率和两种策略共同未尝试区域的预测准确率，以区分覆盖扩张与预测能力的变化。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="104" viewBox="0 0 660 104" role="img" aria-label="实验 03 · 图解　一万步后主动探索相对随机探索的增量。共同未尝试区域采用相同评价位置。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 03 · 图解　一万步后主动探索相对随机探索的增量。共同未尝试区域采用相同评价位置。</title><text x="151" y="31.0" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">尝试覆盖率</text><rect x="168" y="19.0" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="19.0" width="344.5" height="14" rx="1" fill="#416895" stroke="none"></rect><text x="556" y="31.0" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">13.78百分点</text><text x="151" y="83.0" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">共同未尝试区准确率</text><rect x="168" y="71.0" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="71.0" width="67.00000000000001" height="14" rx="1" fill="#00766f" stroke="none"></rect><text x="556" y="83.0" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">2.68百分点</text></svg>

<figcaption><b>实验 03 · 图解</b>　一万步后主动探索相对随机探索的增量。共同未尝试区域采用相同评价位置。</figcaption></figure>#### 固定起点与交互预算的策略对照

在六张测试地图的最大连通区内各固定一个起点。两种策略均从该点连续执行一万步，期间无传送或重置。连续视野与地图唯一匹配时才写入经验。随机策略均匀采样动作。主动策略沿已知通路选择最近的未尝试格，距离相同时优先选择不确定性较高的位置。停滞 60 步后执行 40 步随机动作。

两组共用在线预测器。历史距离中目标外观占 55%，周围 5×5 相对反差占 45%。至多七个近邻按距离倒数投票，相同纹理的权重乘以五。各检查点先逐图计算指标，再取六图均值。


<table><thead><tr><th>动作数</th><th>随机尝试率</th><th>主动尝试率</th><th>随机共同集命中</th><th>主动共同集命中</th></tr></thead><tbody><tr><td>100</td><td>3.22%</td><td>7.56%</td><td>66.29%</td><td>84.05%</td></tr><tr><td>500</td><td>11.25%</td><td>29.75%</td><td>75.88%</td><td>85.67%</td></tr><tr><td>1,000</td><td>14.83%</td><td>42.53%</td><td>78.89%</td><td>82.51%</td></tr><tr><td>2,000</td><td>19.70%</td><td>53.85%</td><td>76.41%</td><td>80.41%</td></tr><tr><td>5,000</td><td>29.48%</td><td>53.85%</td><td>77.63%</td><td>80.36%</td></tr><tr><td>10,000</td><td>40.07%</td><td>53.85%</td><td>77.68%</td><td>80.36%</td></tr></tbody></table>

<small>共同集是同一时刻两种策略均未尝试的目标格。尝试不要求实际进入，碰撞也提供反馈。</small>
<svg viewBox="0 0 645 211" role="img"><path d="M50 169.0H613" stroke="#d7dfe6"></path><text x="42" y="173.0" text-anchor="end">0</text><path d="M50 135.5H613" stroke="#d7dfe6"></path><text x="42" y="139.5" text-anchor="end">15</text><path d="M50 102.0H613" stroke="#d7dfe6"></path><text x="42" y="106.0" text-anchor="end">30</text><path d="M50 68.5H613" stroke="#d7dfe6"></path><text x="42" y="72.5" text-anchor="end">45</text><path d="M50 35.0H613" stroke="#d7dfe6"></path><text x="42" y="39.0" text-anchor="end">60</text><text x="53.0" y="192" text-anchor="middle">100</text><text x="163.2" y="192" text-anchor="middle">500</text><text x="273.4" y="192" text-anchor="middle">1000</text><text x="383.6" y="192" text-anchor="middle">2000</text><text x="493.8" y="192" text-anchor="middle">5000</text><text x="604.0" y="192" text-anchor="middle">10000</text><text x="55" y="19" fill="#007673" font-weight="bold">━ 随机尝试率</text><polyline points="53.0,161.81404320987653 163.2,143.86853780864197 273.4,135.88773148148147 383.6,125.0054012345679 493.8,103.15027006172839 604.0,79.5180362654321" fill="none" stroke="#007673" stroke-width="2.4"></polyline><circle cx="53.0" cy="161.81404320987653" r="3" fill="#007673"></circle><circle cx="163.2" cy="143.86853780864197" r="3" fill="#007673"></circle><circle cx="273.4" cy="135.88773148148147" r="3" fill="#007673"></circle><circle cx="383.6" cy="125.0054012345679" r="3" fill="#007673"></circle><circle cx="493.8" cy="103.15027006172839" r="3" fill="#007673"></circle><circle cx="604.0" cy="79.5180362654321" r="3" fill="#007673"></circle><text x="200" y="19" fill="#c2582a" font-weight="bold">━ 主动尝试率</text><polyline points="53.0,152.11429398148147 163.2,102.5492862654321 273.4,74.01871141975309 383.6,48.73215663580247 493.8,48.73215663580247 604.0,48.73215663580247" fill="none" stroke="#c2582a" stroke-width="2.4"></polyline><circle cx="53.0" cy="152.11429398148147" r="3" fill="#c2582a"></circle><circle cx="163.2" cy="102.5492862654321" r="3" fill="#c2582a"></circle><circle cx="273.4" cy="74.01871141975309" r="3" fill="#c2582a"></circle><circle cx="383.6" cy="48.73215663580247" r="3" fill="#c2582a"></circle><circle cx="493.8" cy="48.73215663580247" r="3" fill="#c2582a"></circle><circle cx="604.0" cy="48.73215663580247" r="3" fill="#c2582a"></circle></svg>

#### 尝试覆盖率与共同未探索区域的预测精度

一万步后，主动策略的尝试覆盖率较随机策略高约 13.78 个百分点，在共同未尝试区域的准确率高约 2.68 个百分点。后者以相同位置为评价对象，减少了两组剩余区域难度差异对比较的影响。

> 横轴按检查点等距排列。每图仅包含一对轨迹，后续十种子实验的区间估计不适用于本组结果。

数据与实现　spatial/longrun.py · out/versions/long/curves.csv



<!-- PDF 14 -->
**实验 04**

### 功能反馈对探索策略的影响

在距离相同的探索目标之间，同类纹理的历史反馈可能具有不同程度的一致性。本实验将反馈分布引入通行估计与采样排序，检验其相对于原主动策略的增量收益。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="88" viewBox="0 0 660 88" role="img" aria-label="实验 04 · 图解　功能反馈同时影响估计和排序。两条路径共享同一批交互记录。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 04 · 图解　功能反馈同时影响估计和排序。两条路径共享同一批交互记录。</title><text x="50" y="27" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:700">纹理反馈</text><rect x="108" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="195" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">同纹理前进率</text><path d="M283 22 L293 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="295" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="382" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">同簇经验补充</text><path d="M470 22 L480 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="482" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="569" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">融合近邻估计</text><text x="50" y="71" fill="#416895" text-anchor="middle" style="font-size:14px;font-weight:700">策略评价</text><rect x="108" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="195" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">通行概率更新</text><path d="M283 66 L293 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="295" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="382" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">等距目标再排序</text><path d="M470 66 L480 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="482" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="569" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">十种子配对差值</text></svg>

<figcaption><b>实验 04 · 图解</b>　功能反馈同时影响估计和排序。两条路径共享同一批交互记录。</figcaption></figure>#### 功能反馈的融合与目标排序

按初始地图中的纹理去重，簇数取纹理种类数平方根的四舍五入值。每个已定位目标格贡献一票，按控制对应的参考方向累计位移。同纹理已有 n 格时，经验前进率的权重为 n/(n+1)。未见纹理采用同簇 m 种已见纹理的平均分布，权重为 0.5m/(m+2)。其余权重分配给原近邻估计。

融合估计同时用于预测通行概率和排序等距目标。每个种子先计算六图均值，再求反馈组与原主动组的配对差值。依据十个差值构造自由度为 9 的双侧 t 区间。

<div class="eq">Δ̄ ± t₀.₉₇₅,₉ · s(Δ) / √10</div>

<table><thead><tr><th>一万步指标</th><th>原主动</th><th>加入反馈</th><th>差值 / 点</th><th>95% 区间 / 点</th><th>胜平负</th></tr></thead><tbody><tr><td>尝试覆盖</td><td>53.78%</td><td>53.97%</td><td>0.192</td><td>-1.094 ～ 1.479</td><td>7 / 1 / 2</td></tr><tr><td>共同未探</td><td>80.26%</td><td>80.55%</td><td>0.286</td><td>0.267 ～ 0.305</td><td>10 / 0 / 0</td></tr><tr><td>各自未探</td><td>80.74%</td><td>80.82%</td><td>0.077</td><td>-0.707 ～ 0.861</td><td>5 / 0 / 5</td></tr></tbody></table>

#### 配对收益及其不确定性

在共同未尝试区域，反馈组在十次重复中均优于原策略，平均增幅约为 0.286 个百分点。尝试覆盖率与各自未尝试区域准确率的差值区间均包含零。五张地图的末期共同集差值在重复间保持不变，因而总体区间较窄，独立地图数量仍为六张。

估计与排序同时发生变化，二者的独立贡献有待通过固定轨迹和固定预测器的对照分别识别。

> 区间反映单一时点的种子间变异，未经多重检验校正，不能外推至地图总体。

数据与实现　spatial/feedback.py · results/paired.csv · results/seeds.json



<!-- PDF 15 -->
**实验 05**

### 局部观测下的定位误差与碰撞分析

主动探索中的碰撞可能源于定位偏差、通行判断错误或不确定条件下的试探。本实验将定位与预测纳入同一导航过程，根据动作前的置信度和历史尝试记录区分上述情形。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="88" viewBox="0 0 660 88" role="img" aria-label="实验 05 · 图解　定位与动作预测使用不同的参照量。高置信度受阻才计为意外碰撞。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 05 · 图解　定位与动作预测使用不同的参照量。高置信度受阻才计为意外碰撞。</title><text x="50" y="27" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:700">位置判断</text><rect x="108" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="195" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">局部视野配准</text><path d="M283 22 L293 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="295" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="382" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">估计位置与真值</text><path d="M470 22 L480 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="482" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="569" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">曼哈顿距离</text><text x="50" y="71" fill="#416895" text-anchor="middle" style="font-size:14px;font-weight:700">动作判断</text><rect x="108" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="195" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">预测前进概率</text><path d="M283 66 L293 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="295" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="382" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">概率 ≥ 0.8 且受阻</text><path d="M470 66 L480 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="482" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="569" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">记为意外碰撞</text></svg>

<figcaption><b>实验 05 · 图解</b>　定位与动作预测使用不同的参照量。高置信度受阻才计为意外碰撞。</figcaption></figure>#### 导航过程中的定位、预测与行为指标

在静态拼接路线及三张独立地图上，初始提供未标注 RGB 地图与目标格，隐藏实时坐标。每步仅输入 5×5 画面。经运动传播和视觉筛选后，若候选位置不唯一则随机试探。定位后结合尝试记忆、同纹理反馈及冻结模型预测更新路径代价，执行 A* 路径的首个动作。到达目标或执行 2,000 步后终止。

定位误差采用曼哈顿距离。前进概率达到 0.5 时预测移动，达到 0.8 但未发生位移时记为意外碰撞。首次尝试起点以外的目标格且前进概率介于 0.3 与 0.7 之间时记为试探。


<table><thead><tr><th>种子 42</th><th>最短</th><th>实际</th><th>碰撞</th><th>定位误差</th><th>动作错率</th><th>意外</th><th>试探</th></tr></thead><tbody><tr><td>红 0</td><td>133</td><td>241</td><td>46</td><td>0.0</td><td>9.96%</td><td>0</td><td>0</td></tr><tr><td>红 3</td><td>53</td><td>71</td><td>10</td><td>0.0</td><td>23.94%</td><td>0</td><td>0</td></tr><tr><td>红 2</td><td>38</td><td>43</td><td>3</td><td>0.0</td><td>2.33%</td><td>0</td><td>0</td></tr><tr><td>红 1</td><td>42</td><td>73</td><td>13</td><td>0.0</td><td>9.59%</td><td>0</td><td>0</td></tr><tr><td>火红 0</td><td>145</td><td>257</td><td>40</td><td>0.0</td><td>7.39%</td><td>6</td><td>45</td></tr><tr><td>火红 3</td><td>59</td><td>94</td><td>17</td><td>0.0</td><td>9.57%</td><td>1</td><td>23</td></tr><tr><td>火红 2</td><td>42</td><td>47</td><td>1</td><td>0.0</td><td>2.13%</td><td>0</td><td>5</td></tr><tr><td>火红 1</td><td>44</td><td>56</td><td>8</td><td>0.0</td><td>8.93%</td><td>2</td><td>13</td></tr></tbody></table>

<small>0 是拼接路线，1 至 3 依次是 2 号道路、常青市、1 号道路。最短路线只供评分。</small>
#### 定位误差与碰撞事件的区分

两个版本的 40 条导航轨迹均抵达目标。红版拼接路线的定位误差为零，241 次动作中仍有 46 次未发生位移，均未达到意外碰撞的置信度标准。火红版相同编号的路线记录到 6 次意外碰撞。由此可见，准确定位与碰撞可以同时出现，单独统计碰撞次数无法识别高置信度误判。

> 试探次数是根据预测概率与首次尝试条件构造的行为代理指标。静态拼接路线未模拟实际游戏的区域切换事件。

数据与实现　spatial/navigation.py · results/navigation.csv




## 4　全图迁移与功能表征

<!-- PDF 16 -->
**实验 06**

### 训练轨迹的观测、尝试与到访覆盖率

导航达成率反映特定路径的可行性，其评价范围未涵盖路径以外的区域。为确定全图预测中有多少位置具备直接交互证据，本实验首先量化训练期间观测、尝试和到访的空间范围。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="124" viewBox="0 0 660 124" role="img" aria-label="实验 06 · 图解　覆盖集合的区别。圆点为当前位置，深色为障碍，绿色为各自覆盖范围。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 06 · 图解　覆盖集合的区别。圆点为当前位置，深色为障碍，绿色为各自覆盖范围。</title><text x="110.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">视野覆盖</text><rect x="73.0" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="88.2" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="103.4" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="118.6" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="133.8" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="73.0" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="88.2" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="103.4" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="118.6" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="133.8" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="73.0" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="88.2" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="103.4" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="110.0" cy="62.0" r="5.168" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="118.6" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="133.8" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="73.0" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="88.2" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="103.4" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="118.6" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="133.8" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="73.0" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="88.2" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="103.4" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="118.6" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="133.8" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><text x="110.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">观测窗口的并集</text><path d="M220.0 12 L220.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="330.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">尝试覆盖</text><rect x="293.0" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="323.4" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="338.6" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="353.8" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="323.4" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="338.6" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="353.8" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="323.4" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="330.0" cy="62.0" r="5.168" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="338.6" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="353.8" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="323.4" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="338.6" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="353.8" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="323.4" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="338.6" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="353.8" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="330.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">包含受阻的目标格</text><path d="M440.0 12 L440.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="550.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">到访覆盖</text><rect x="513.0" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="528.2" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="543.4" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="558.6" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="573.8" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="513.0" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="528.2" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="543.4" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="558.6" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="573.8" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="513.0" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="528.2" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="543.4" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="550.0" cy="62.0" r="5.168" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="558.6" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="573.8" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="513.0" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="528.2" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="543.4" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="558.6" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="573.8" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="513.0" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="528.2" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="543.4" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="558.6" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="573.8" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="550.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">仅统计实际站位</text></svg>

<figcaption><b>实验 06 · 图解</b>　覆盖集合的区别。圆点为当前位置，深色为障碍，绿色为各自覆盖范围。</figcaption></figure>#### 观测、尝试与到访集合的构造

回放尼比市训练阶段的随机动作序列，逐帧核对观测与动作。每 30 步重新采样起点并保留已有经验。观测范围、尝试范围与到访范围分别定义为历次视野、动作指向位置和智能体实际位置的并集。三项覆盖率均以相应城市的全部格子为分母。

将经验迁移至其他地图时，预测覆盖率的分母变为目标地图集合的总格数。同一条经验可以支持多个纹理相同的位置，因而推断范围可能超出实际交互范围。


<table><thead><tr><th>版本</th><th>城市格数</th><th>看到</th><th>尝试</th><th>到访</th><th>碰撞</th><th>尝试比例</th></tr></thead><tbody><tr><td>红</td><td>1440</td><td>1097</td><td>652</td><td>542</td><td>238</td><td>45.28%</td></tr><tr><td>火红</td><td>1920</td><td>1395</td><td>727</td><td>631</td><td>191</td><td>37.86%</td></tr></tbody></table>

<svg viewBox="0 0 645 211" role="img"><path d="M50 169.0H613" stroke="#d7dfe6"></path><text x="42" y="173.0" text-anchor="end">0</text><path d="M50 135.5H613" stroke="#d7dfe6"></path><text x="42" y="139.5" text-anchor="end">25</text><path d="M50 102.0H613" stroke="#d7dfe6"></path><text x="42" y="106.0" text-anchor="end">50</text><path d="M50 68.5H613" stroke="#d7dfe6"></path><text x="42" y="72.5" text-anchor="end">75</text><path d="M50 35.0H613" stroke="#d7dfe6"></path><text x="42" y="39.0" text-anchor="end">100</text><text x="53.0" y="192" text-anchor="middle">0</text><text x="163.2" y="192" text-anchor="middle">400</text><text x="273.4" y="192" text-anchor="middle">800</text><text x="383.6" y="192" text-anchor="middle">1200</text><text x="493.8" y="192" text-anchor="middle">1600</text><text x="604.0" y="192" text-anchor="middle">2000</text><text x="55" y="19" fill="#007673" font-weight="bold">━ 红看到</text><polyline points="53.0,166.67361111111111 163.2,106.93194444444444 273.4,76.13055555555555 383.6,70.45416666666667 493.8,68.1277777777778 604.0,66.91805555555555" fill="none" stroke="#007673" stroke-width="2.4"></polyline><circle cx="53.0" cy="166.67361111111111" r="3" fill="#007673"></circle><circle cx="163.2" cy="106.93194444444444" r="3" fill="#007673"></circle><circle cx="273.4" cy="76.13055555555555" r="3" fill="#007673"></circle><circle cx="383.6" cy="70.45416666666667" r="3" fill="#007673"></circle><circle cx="493.8" cy="68.1277777777778" r="3" fill="#007673"></circle><circle cx="604.0" cy="66.91805555555555" r="3" fill="#007673"></circle><text x="200" y="19" fill="#c2582a" font-weight="bold">━ 红尝试</text><polyline points="53.0,169.0 163.2,151.31944444444446 273.4,135.40694444444443 383.6,122.47222222222223 493.8,115.12083333333334 604.0,108.32777777777778" fill="none" stroke="#c2582a" stroke-width="2.4"></polyline><circle cx="53.0" cy="169.0" r="3" fill="#c2582a"></circle><circle cx="163.2" cy="151.31944444444446" r="3" fill="#c2582a"></circle><circle cx="273.4" cy="135.40694444444443" r="3" fill="#c2582a"></circle><circle cx="383.6" cy="122.47222222222223" r="3" fill="#c2582a"></circle><circle cx="493.8" cy="115.12083333333334" r="3" fill="#c2582a"></circle><circle cx="604.0" cy="108.32777777777778" r="3" fill="#c2582a"></circle><text x="345" y="19" fill="#344d92" font-weight="bold">━ 火红看到</text><polyline points="53.0,167.25520833333334 163.2,114.5625 273.4,88.11145833333333 383.6,80.15520833333333 493.8,76.31666666666666 604.0,71.640625" fill="none" stroke="#344d92" stroke-width="2.4"></polyline><circle cx="53.0" cy="167.25520833333334" r="3" fill="#344d92"></circle><circle cx="163.2" cy="114.5625" r="3" fill="#344d92"></circle><circle cx="273.4" cy="88.11145833333333" r="3" fill="#344d92"></circle><circle cx="383.6" cy="80.15520833333333" r="3" fill="#344d92"></circle><circle cx="493.8" cy="76.31666666666666" r="3" fill="#344d92"></circle><circle cx="604.0" cy="71.640625" r="3" fill="#344d92"></circle><text x="490" y="19" fill="#914971" font-weight="bold">━ 火红尝试</text><polyline points="53.0,169.0 163.2,154.69270833333334 273.4,142.2 383.6,133.12708333333333 493.8,125.72916666666667 604.0,118.26145833333334" fill="none" stroke="#914971" stroke-width="2.4"></polyline><circle cx="53.0" cy="169.0" r="3" fill="#914971"></circle><circle cx="163.2" cy="154.69270833333334" r="3" fill="#914971"></circle><circle cx="273.4" cy="142.2" r="3" fill="#914971"></circle><circle cx="383.6" cy="133.12708333333333" r="3" fill="#914971"></circle><circle cx="493.8" cy="125.72916666666667" r="3" fill="#914971"></circle><circle cx="604.0" cy="118.26145833333334" r="3" fill="#914971"></circle></svg>

<small>横轴为累计动作，纵轴为占本训练区域总格数的百分比。重置出生点会扩张视野并集。</small>
#### 训练区域内三种覆盖率的差异

红版共观测 1,097 格，其中仅 652 格曾成为动作目标。视野边缘的部分位置虽可见，却缺少直接反馈。火红版共尝试 727 格，全图评测则涵盖 219,659 格。两类统计量对应不同的空间总体，混用会高估训练期间的探索程度。

> 同一位置可发生多次碰撞，尝试覆盖按位置去重。全图分母包含不可达区域。

数据与实现　spatial/training_coverage.py · results/training_coverage.csv



<!-- PDF 17 -->
**实验 07**

### 视觉与环境相似性对全图预测覆盖率的影响

训练经验仅覆盖少量位置，纹理重复为跨位置推断提供了依据。本实验逐步放宽精确匹配条件，考察视觉近邻带来的覆盖增量，以及邻域信息对新增位置误判的影响。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="124" viewBox="0 0 660 124" role="img" aria-label="实验 07 · 图解　匹配范围由中心图块扩展到周围八格。深绿为中心，浅绿为邻域。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 07 · 图解　匹配范围由中心图块扩展到周围八格。深绿为中心，浅绿为邻域。</title><text x="110.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">精确匹配</text><rect x="76.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="99.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="122.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="76.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="99.5" y="51.5" width="21" height="21" rx="1.5" fill="#00766f" stroke="none"></rect><rect x="122.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="76.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="99.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="122.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="110.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">中心 RGB 完全一致</text><path d="M220.0 12 L220.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="330.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">视觉近邻</text><rect x="296.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="319.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="342.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="296.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="319.5" y="51.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="342.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="296.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="319.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="342.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="330.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">比较缩略图距离</text><path d="M440.0 12 L440.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="550.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">环境近邻</text><rect x="516.5" y="28.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="539.5" y="28.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="562.5" y="28.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="516.5" y="51.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="539.5" y="51.5" width="21" height="21" rx="1.5" fill="#00766f" stroke="none"></rect><rect x="562.5" y="51.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="516.5" y="74.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="539.5" y="74.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="562.5" y="74.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><text x="550.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">中心 70% · 邻域 30%</text></svg>

<figcaption><b>实验 07 · 图解</b>　匹配范围由中心图块扩展到周围八格。深绿为中心，浅绿为邻域。</figcaption></figure>#### 精确匹配与两种近邻回退机制

每版仅使用尼比市的 2,000 次交互，从唯一对齐的观测中提取目标图块和位移。精确匹配依据相同 RGB 图块的前进票数是否过半判定通行。其余位置采用近邻估计，视觉距离为 4×4 缩略图的 48 个分量之间的平均绝对差。

环境基线采用以目标格为中心的 3×3 窗口，中心权重为 70%，外围八格均分 30%。该设计便于合并不同方向的进入记录，但未保留动作前的智能体视角。仅当距离不超过阈值时接受最近邻，此处报告阈值为 20 的结果。


<table><thead><tr><th>版本</th><th>依据</th><th>覆盖格</th><th>覆盖率</th><th>覆盖内准确</th><th>新增准确</th><th>全图正确</th></tr></thead><tbody><tr><td>红</td><td>精确</td><td>1,500</td><td>9.42%</td><td>90.13%</td><td>—</td><td>8.49%</td></tr><tr><td>红</td><td>视觉</td><td>9,246</td><td>58.09%</td><td>94.54%</td><td>95.39%</td><td>54.92%</td></tr><tr><td>红</td><td>环境</td><td>6,890</td><td>43.29%</td><td>95.21%</td><td>96.62%</td><td>41.22%</td></tr><tr><td>火红</td><td>精确</td><td>24,164</td><td>11.00%</td><td>99.38%</td><td>—</td><td>10.93%</td></tr><tr><td>火红</td><td>视觉</td><td>73,211</td><td>33.33%</td><td>79.80%</td><td>70.16%</td><td>26.60%</td></tr><tr><td>火红</td><td>环境</td><td>44,734</td><td>20.37%</td><td>93.66%</td><td>86.95%</td><td>19.08%</td></tr></tbody></table>

<div class="eq">全图正确占比 = 有预测的格数 / 全图格数 × 覆盖内准确率</div>
#### 预测覆盖范围与条件准确率的权衡

红版环境法在自身覆盖范围内准确率较高，视觉法则正确识别了更多位置。在两种方法共同新增的位置上，准确率均为 96.62%。因此，环境法的总体准确率优势可能与其筛选的样本构成有关。火红版中环境法的覆盖范围同样较小。

> 距离阈值分别为 10、20、35。后续全图实验采用概率阈值和独立投票实现，精确匹配的分母定义也有所调整。

数据与实现　spatial/world_eval.py · results/world_comparison.csv



<!-- PDF 18 -->
**实验 08**

### 跨版本全图预测的覆盖率与误判风险

同版迁移可利用重复纹理，跨版本迁移则同时面临外观与地图结构变化。为评估模型在缺乏目标域反馈时的适用范围，本实验联合报告高置信度预测的覆盖率及其条件准确率。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="104" viewBox="0 0 660 104" role="img" aria-label="实验 08 · 图解　火红版迁移至红版的纹理近邻结果。两项指标的分母分别为全图与已覆盖位置。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 08 · 图解　火红版迁移至红版的纹理近邻结果。两项指标的分母分别为全图与已覆盖位置。</title><text x="151" y="31.0" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">全图覆盖率</text><rect x="168" y="19.0" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="19.0" width="9.7875" height="14" rx="1" fill="#416895" stroke="none"></rect><text x="556" y="31.0" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">2.61%</text><text x="151" y="83.0" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">覆盖内准确率</text><rect x="168" y="71.0" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="71.0" width="375.0" height="14" rx="1" fill="#00766f" stroke="none"></rect><text x="556" y="83.0" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">100%</text></svg>

<figcaption><b>实验 08 · 图解</b>　火红版迁移至红版的纹理近邻结果。两项指标的分母分别为全图与已覆盖位置。</figcaption></figure>#### 置信阈值与误放行判据

红版评测 29 个标定区域，火红版按布局去重后评测 309 个布局。各模型在源版本的随机交互序列上训练，随后冻结并在目标全图推断。精确法复用相同纹理的接触证据，纹理法比较局部边缘与颜色，注意力法从多个邻接视角估计进入概率。仅接受概率严格高于 0.8 或低于 0.2 的预测。无预测时准确率未定义。

各单元依次列示全图覆盖率及覆盖范围内的准确率。跨版评测期间不引入目标域实测反馈。


<table><thead><tr><th>训练 → 目标</th><th>精确匹配</th><th>纹理相似</th><th>注意力</th></tr></thead><tbody><tr><td>红 → 红</td><td>8.46% / 89.01%</td><td>30.88% / 91.76%</td><td>96.44% / 78.87%</td></tr><tr><td>红 → 火红</td><td>0.00% / —</td><td>2.05% / 77.32%</td><td>95.74% / 51.19%</td></tr><tr><td>火红 → 红</td><td>0.00% / —</td><td>2.61% / 100.00%</td><td>92.01% / 54.12%</td></tr><tr><td>火红 → 火红</td><td>9.50% / 99.72%</td><td>14.59% / 97.90%</td><td>70.64% / 50.61%</td></tr></tbody></table>

<small>同版含训练区域。红版总格数 15,916，火红版 219,659。预测弃权仍保留在覆盖率分母。</small>

<table><thead><tr><th>跨版本方向</th><th>已上色格</th><th>其中误判可走</th><th>未实测且上色</th></tr></thead><tbody><tr><td>红 → 火红</td><td>210,294</td><td>38,001</td><td>210,294</td></tr><tr><td>火红 → 红</td><td>14,644</td><td>6,719</td><td>14,644</td></tr></tbody></table>

#### 跨版本高置信预测的误判风险

两个迁移方向均无精确匹配结果通过阈值。由火红版迁移至红版时，纹理法正确识别全部 416 个已覆盖位置，但覆盖率仅为 2.61%。注意力法覆盖超过九成位置，准确率却接近 50%。这表明源域模型的高置信度在目标域中未必对应较低的错误风险。

> 静态红版使用校准遮罩，火红版使用布局字段。跨版差异同时涉及外观、地点与碰撞定义，无法单独归因于纹理变化。

数据与实现　spatial/generalization.py · results/generalization.csv



<!-- PDF 19 -->
**实验 09**

### 动作条件注意力的空间分布

跨版误判既可能与外观差异有关，也可能源于模型对空间位置的选择。为单独考察后一因素，本实验在同一版本内比较固定位置键与内容相关位置键，评估场景信息对注意力分配及预测性能的影响。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="124" viewBox="0 0 660 124" role="img" aria-label="实验 09 · 图解　动作查询与空间键的关系。高亮位置表示参与比较的区域，非实测权重。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 09 · 图解　动作查询与空间键的关系。高亮位置表示参与比较的区域，非实测权重。</title><text x="110.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">局部观测</text><rect x="73.0" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="88.2" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="103.4" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="118.6" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="133.8" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="88.2" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="103.4" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="118.6" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="133.8" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="88.2" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="103.4" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="110.0" cy="62.0" r="5.168" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="118.6" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="133.8" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="88.2" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="103.4" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="118.6" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="133.8" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="88.2" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="103.4" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="118.6" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="133.8" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="110.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">25 个位置</text><path d="M220.0 12 L220.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="330.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">固定位置键</text><rect x="293.0" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="323.4" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="338.6" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="353.8" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="323.4" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#00766f" stroke="none"></rect><rect x="338.6" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="353.8" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="323.4" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="330.0" cy="62.0" r="5.168" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="338.6" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="353.8" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="323.4" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="338.6" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="353.8" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="323.4" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="338.6" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="353.8" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="330.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">权重依赖控制编号</text><path d="M440.0 12 L440.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="550.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">内容相关键</text><rect x="513.0" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="528.2" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="543.4" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="558.6" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="573.8" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="513.0" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="528.2" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="543.4" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#00766f" stroke="none"></rect><rect x="558.6" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="573.8" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="513.0" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="528.2" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="543.4" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="550.0" cy="62.0" r="5.168" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="558.6" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="573.8" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="513.0" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="528.2" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="543.4" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="558.6" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="573.8" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="513.0" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="528.2" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="543.4" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="558.6" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="573.8" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="550.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">另引入各格视觉特征</text></svg>

<figcaption><b>实验 09 · 图解</b>　动作查询与空间键的关系。高亮位置表示参与比较的区域，非实测权重。</figcaption></figure>#### 固定位置键与内容相关键的配对训练

固定键模型分别编码 25 个位置，以动作嵌入作为查询向量。内容模型在位置键上叠加由该格 RGB 特征生成的向量，新增分支的末层采用零初始化。共享参数初值相同时，两个网络的初始注意力函数一致。位置和内容向量均参与梯度更新。

采用尼比市同一批 2,000 步数据，以 Adam 训练 30 轮，学习率 0.004，批量 128。使用 42、137、271、509、881 五个种子，配对初始化及批次顺序。在同版三个留出区的 900 个动作上独立评估网络，排除近邻混合的影响。


<table><thead><tr><th>版本</th><th>键</th><th>平均准确率</th><th>种子标准差</th><th>实际移动命中</th><th>实际静止命中</th></tr></thead><tbody><tr><td>红</td><td>fixed</td><td>87.09%</td><td>5.27%</td><td>98.53%</td><td>41.01%</td></tr><tr><td>红</td><td>scene</td><td>84.22%</td><td>11.64%</td><td>93.18%</td><td>48.16%</td></tr><tr><td>火红</td><td>fixed</td><td>82.56%</td><td>5.15%</td><td>85.28%</td><td>64.14%</td></tr><tr><td>火红</td><td>scene</td><td>82.49%</td><td>10.65%</td><td>84.64%</td><td>67.93%</td></tr></tbody></table>

<div class="grids"><div><b>红 · A</b><div class="grid"><i style="background:rgba(0,113,113,0.00014099081117719894)"></i><i style="background:rgba(0,113,113,0.00012121754448806079)"></i><i style="background:rgba(0,113,113,0.00010754386572837379)"></i><i style="background:rgba(0,113,113,0.0007327086133320955)"></i><i style="background:rgba(0,113,113,0.0017528206657095844)"></i><i style="background:rgba(0,113,113,0.00014608179632442944)"></i><i style="background:rgba(0,113,113,0.00010048517685830765)"></i><i style="background:rgba(0,113,113,0.00011948768802617036)"></i><i style="background:rgba(0,113,113,0.000970983737378015)"></i><i style="background:rgba(0,113,113,0.0026391618023867574)"></i><i style="background:rgba(0,113,113,5.6294068986894403e-05)"></i><i style="background:rgba(0,113,113,1.4789454279959572e-05)"></i><i style="background:rgba(0,113,113,7.434543026808221e-05)">＋</i><i style="background:rgba(0,113,113,1.0)"></i><i style="background:rgba(0,113,113,0.0015840483348820863)"></i><i style="background:rgba(0,113,113,6.090888129802239e-05)"></i><i style="background:rgba(0,113,113,5.087548275650009e-05)"></i><i style="background:rgba(0,113,113,4.624543429804869e-05)"></i><i style="background:rgba(0,113,113,0.0007955169502735762)"></i><i style="background:rgba(0,113,113,0.0011310150157954717)"></i><i style="background:rgba(0,113,113,6.0899771251953145e-05)"></i><i style="background:rgba(0,113,113,4.247861789475982e-05)"></i><i style="background:rgba(0,113,113,5.722689575990823e-05)"></i><i style="background:rgba(0,113,113,0.0003694405077009895)"></i><i style="background:rgba(0,113,113,0.00019358210635445606)"></i></div>
</div>
<div><b>红 · B</b><div class="grid"><i style="background:rgba(0,113,113,0.00019553310252145968)"></i><i style="background:rgba(0,113,113,0.00019684236507601474)"></i><i style="background:rgba(0,113,113,4.9062682807901697e-05)"></i><i style="background:rgba(0,113,113,6.537081370732188e-05)"></i><i style="background:rgba(0,113,113,0.00010168736792725182)"></i><i style="background:rgba(0,113,113,0.0016286085416335966)"></i><i style="background:rgba(0,113,113,0.0019394678713764652)"></i><i style="background:rgba(0,113,113,0.0001473986330905837)"></i><i style="background:rgba(0,113,113,0.00021567627137679196)"></i><i style="background:rgba(0,113,113,0.00010603670892027963)"></i><i style="background:rgba(0,113,113,0.001177795574210988)"></i><i style="background:rgba(0,113,113,1.0)"></i><i style="background:rgba(0,113,113,0.000146512208773763)">＋</i><i style="background:rgba(0,113,113,5.059267637475361e-05)"></i><i style="background:rgba(0,113,113,8.443827056598984e-05)"></i><i style="background:rgba(0,113,113,0.0014306922442328576)"></i><i style="background:rgba(0,113,113,0.006144433960400819)"></i><i style="background:rgba(0,113,113,0.0001588136113744956)"></i><i style="background:rgba(0,113,113,7.887127950840577e-05)"></i><i style="background:rgba(0,113,113,0.00010262956760574924)"></i><i style="background:rgba(0,113,113,0.0003450664262584159)"></i><i style="background:rgba(0,113,113,0.0002523143554554224)"></i><i style="background:rgba(0,113,113,9.168024306956792e-05)"></i><i style="background:rgba(0,113,113,8.870484573700358e-05)"></i><i style="background:rgba(0,113,113,0.00012367092433558145)"></i></div>
</div>
<div><b>红 · C</b><div class="grid"><i style="background:rgba(0,113,113,0.0005163657719831053)"></i><i style="background:rgba(0,113,113,0.0003781229556642507)"></i><i style="background:rgba(0,113,113,0.0005615904722873259)"></i><i style="background:rgba(0,113,113,0.00026230265127669415)"></i><i style="background:rgba(0,113,113,0.00023630149223557968)"></i><i style="background:rgba(0,113,113,8.383502227455786e-05)"></i><i style="background:rgba(0,113,113,0.00012110182352485338)"></i><i style="background:rgba(0,113,113,7.396412452612247e-05)"></i><i style="background:rgba(0,113,113,0.00030995788542502)"></i><i style="background:rgba(0,113,113,0.00010980490849188209)"></i><i style="background:rgba(0,113,113,0.00014340218653601162)"></i><i style="background:rgba(0,113,113,4.5672766786702844e-05)"></i><i style="background:rgba(0,113,113,0.000362477533204224)">＋</i><i style="background:rgba(0,113,113,0.00010274957747248154)"></i><i style="background:rgba(0,113,113,6.772791108958837e-05)"></i><i style="background:rgba(0,113,113,0.0007121515526383682)"></i><i style="background:rgba(0,113,113,3.301274332765779e-05)"></i><i style="background:rgba(0,113,113,1.0)"></i><i style="background:rgba(0,113,113,0.002963937214851487)"></i><i style="background:rgba(0,113,113,0.0008473864545503753)"></i><i style="background:rgba(0,113,113,0.0001012711844450515)"></i><i style="background:rgba(0,113,113,0.00021710486526568397)"></i><i style="background:rgba(0,113,113,5.450277185545143e-05)"></i><i style="background:rgba(0,113,113,6.503585073550367e-05)"></i><i style="background:rgba(0,113,113,0.00010143817339949038)"></i></div>
</div>
<div><b>红 · D</b><div class="grid"><i style="background:rgba(0,113,113,8.087337946394855e-05)"></i><i style="background:rgba(0,113,113,7.414845190774519e-05)"></i><i style="background:rgba(0,113,113,6.365878809035627e-05)"></i><i style="background:rgba(0,113,113,4.732043664978293e-05)"></i><i style="background:rgba(0,113,113,6.711432509128058e-05)"></i><i style="background:rgba(0,113,113,0.0013960897189298869)"></i><i style="background:rgba(0,113,113,0.0041059705161138)"></i><i style="background:rgba(0,113,113,1.0)"></i><i style="background:rgba(0,113,113,0.0007292793191982698)"></i><i style="background:rgba(0,113,113,0.0005757428995263787)"></i><i style="background:rgba(0,113,113,0.00016823362299349403)"></i><i style="background:rgba(0,113,113,0.0003312561167461571)"></i><i style="background:rgba(0,113,113,0.0004585544153393132)">＋</i><i style="background:rgba(0,113,113,0.0010690368226253882)"></i><i style="background:rgba(0,113,113,8.760346487850193e-05)"></i><i style="background:rgba(0,113,113,0.000247665965998309)"></i><i style="background:rgba(0,113,113,7.752920364152303e-05)"></i><i style="background:rgba(0,113,113,4.038702787044289e-05)"></i><i style="background:rgba(0,113,113,0.00048206977583786206)"></i><i style="background:rgba(0,113,113,5.201912052307337e-05)"></i><i style="background:rgba(0,113,113,0.0003013405971788682)"></i><i style="background:rgba(0,113,113,0.00038510913183233396)"></i><i style="background:rgba(0,113,113,4.6259540237332576e-05)"></i><i style="background:rgba(0,113,113,0.0002857202181490469)"></i><i style="background:rgba(0,113,113,8.353598219838601e-05)"></i></div>
</div>
</div>
<small>红版种子 42，内容注意力按控制分别平均。中心十字表示观察原点，深色为该动作图中的相对高值。</small>
#### 方向选择性与跨种子稳定性

引入内容分支后，红版平均准确率由 87.09% 降至 84.22%，火红版由 82.56% 变为 82.49%。红版种子 42 下，四个动作的注意力峰值分别位于中心的四个相邻位置。单次训练形成的方向结构尚未转化为跨种子稳定的准确率增益。

> 控制编号 A 至 D 仅用于展示。各图按自身最大值缩放，颜色深浅不支持跨图比较绝对置信度。

数据与实现　spatial/attention.py · results/attention.csv · results/attention.json



<!-- PDF 20 -->
**实验 10**

### 局部视觉干预下的预测敏感性

注意力峰值描述权重分配，预测对相应位置的敏感性仍需独立检验。本实验比较平均图块替换与样本间置换造成的准确率降幅，考察峰值位置与最大干预效应是否一致。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="124" viewBox="0 0 660 124" role="img" aria-label="实验 10 · 图解　对同一位置实施两种替换，其余 24 格保持不变，重新计算预测。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 10 · 图解　对同一位置实施两种替换，其余 24 格保持不变，重新计算预测。</title><text x="110.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">原始观测</text><rect x="73.0" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="88.2" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="103.4" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="118.6" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="133.8" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="88.2" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="103.4" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="118.6" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="133.8" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="88.2" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="103.4" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="110.0" cy="62.0" r="5.168" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="118.6" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="133.8" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="88.2" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="103.4" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="118.6" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="133.8" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="88.2" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="103.4" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="118.6" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="133.8" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="110.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">记录基准准确率</text><path d="M220.0 12 L220.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="330.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">均值遮挡</text><rect x="293.0" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="323.4" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="338.6" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="353.8" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="323.4" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#e18c57" stroke="none"></rect><rect x="338.6" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="353.8" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="323.4" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="330.0" cy="62.0" r="5.168" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="338.6" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="353.8" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="323.4" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="338.6" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="353.8" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="323.4" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="338.6" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="353.8" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="330.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">替换为训练均值</text><path d="M440.0 12 L440.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="550.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">样本间置换</text><rect x="513.0" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="528.2" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="543.4" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="558.6" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="573.8" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="513.0" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="528.2" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="543.4" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#7299c4" stroke="none"></rect><rect x="558.6" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="573.8" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="513.0" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="528.2" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="543.4" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="550.0" cy="62.0" r="5.168" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="558.6" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="573.8" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="513.0" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="528.2" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="543.4" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="558.6" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="573.8" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="513.0" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="528.2" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="543.4" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="558.6" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="573.8" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="550.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">替换为同组真实图块</text></svg>

<figcaption><b>实验 10 · 图解</b>　对同一位置实施两种替换，其余 24 格保持不变，重新计算预测。</figcaption></figure>#### 单格均值遮挡与随机置换

针对每个动作和相对位置分别实施干预，其余 24 格保持不变。均值遮挡以训练图块均值替换指定位置。置换干预在同版、同区、同动作的样本间循环置换对应图块，固定种子 131 重复八次。每次干预后重新计算所有注意力权重。

准确率降幅定义为原始准确率减去干预后准确率。格子按行优先从 0 编号至 24，中心编号为 12。选取种子 42 的内容模型，比较注意力峰值及两种干预下最大降幅所在的位置。


<table><thead><tr><th>版本</th><th>动作</th><th>最高权重</th><th>均值遮挡峰</th><th>随机置换峰</th><th>三者同格</th></tr></thead><tbody><tr><td>红</td><td>A</td><td>13</td><td>13</td><td>13</td><td>是</td></tr><tr><td>红</td><td>B</td><td>11</td><td>11</td><td>11</td><td>是</td></tr><tr><td>红</td><td>C</td><td>17</td><td>17</td><td>17</td><td>是</td></tr><tr><td>红</td><td>D</td><td>7</td><td>7</td><td>7</td><td>是</td></tr><tr><td>火红</td><td>A</td><td>4</td><td>0</td><td>14</td><td>否</td></tr><tr><td>火红</td><td>B</td><td>11</td><td>11</td><td>11</td><td>是</td></tr><tr><td>火红</td><td>C</td><td>17</td><td>17</td><td>17</td><td>是</td></tr><tr><td>火红</td><td>D</td><td>2</td><td>3</td><td>8</td><td>否</td></tr></tbody></table>

<div class="grids"><div><b>火红 · A</b><div class="grid"><i style="background:rgba(0,113,113,0.031933997692578646)"></i><i style="background:rgba(0,113,113,0.019122544529043755)"></i><i style="background:rgba(0,113,113,0.009843740637826177)"></i><i style="background:rgba(0,113,113,0.6289671257173789)"></i><i style="background:rgba(0,113,113,1.0)"></i><i style="background:rgba(0,113,113,0.02860453145210479)"></i><i style="background:rgba(0,113,113,0.014929020088352743)"></i><i style="background:rgba(0,113,113,0.005696358420699079)"></i><i style="background:rgba(0,113,113,0.0265438329161379)"></i><i style="background:rgba(0,113,113,0.2100843446420152)"></i><i style="background:rgba(0,113,113,0.004324153181833849)"></i><i style="background:rgba(0,113,113,0.005852978272012489)"></i><i style="background:rgba(0,113,113,0.0035459256074032944)">＋</i><i style="background:rgba(0,113,113,0.007229943846772155)"></i><i style="background:rgba(0,113,113,0.30873900571750684)"></i><i style="background:rgba(0,113,113,0.00974939742140646)"></i><i style="background:rgba(0,113,113,0.005977807635032723)"></i><i style="background:rgba(0,113,113,0.000798709317991633)"></i><i style="background:rgba(0,113,113,0.003067575902506285)"></i><i style="background:rgba(0,113,113,0.04247917761647126)"></i><i style="background:rgba(0,113,113,0.01015931293060546)"></i><i style="background:rgba(0,113,113,0.027222667778880796)"></i><i style="background:rgba(0,113,113,0.007534574666990204)"></i><i style="background:rgba(0,113,113,0.011191564174193007)"></i><i style="background:rgba(0,113,113,0.016343066234089394)"></i></div>
</div>
<div><b>火红 · B</b><div class="grid"><i style="background:rgba(0,113,113,0.013695053759118087)"></i><i style="background:rgba(0,113,113,0.0016700549926240214)"></i><i style="background:rgba(0,113,113,0.00038859215354715036)"></i><i style="background:rgba(0,113,113,0.0005130770640616839)"></i><i style="background:rgba(0,113,113,0.001071463117375708)"></i><i style="background:rgba(0,113,113,0.008572189728025852)"></i><i style="background:rgba(0,113,113,0.001687245139157525)"></i><i style="background:rgba(0,113,113,0.00025886427424905004)"></i><i style="background:rgba(0,113,113,0.00037925640240016485)"></i><i style="background:rgba(0,113,113,0.0014267723743789818)"></i><i style="background:rgba(0,113,113,0.0031017881059554144)"></i><i style="background:rgba(0,113,113,1.0)"></i><i style="background:rgba(0,113,113,0.0029448560849557083)">＋</i><i style="background:rgba(0,113,113,0.002180391156293069)"></i><i style="background:rgba(0,113,113,0.002100798385564587)"></i><i style="background:rgba(0,113,113,0.002700295569762563)"></i><i style="background:rgba(0,113,113,0.18050567589603014)"></i><i style="background:rgba(0,113,113,0.00030278017878208397)"></i><i style="background:rgba(0,113,113,0.0009267657577573428)"></i><i style="background:rgba(0,113,113,0.0008826570819371102)"></i><i style="background:rgba(0,113,113,0.0018638522822383916)"></i><i style="background:rgba(0,113,113,0.0023091790731508263)"></i><i style="background:rgba(0,113,113,0.0017764255915503867)"></i><i style="background:rgba(0,113,113,0.0005058483746937976)"></i><i style="background:rgba(0,113,113,0.004668476809756794)"></i></div>
</div>
<div><b>火红 · C</b><div class="grid"><i style="background:rgba(0,113,113,0.0018614401613178397)"></i><i style="background:rgba(0,113,113,0.0003857298915886686)"></i><i style="background:rgba(0,113,113,0.00229563274614615)"></i><i style="background:rgba(0,113,113,0.0018700995993263586)"></i><i style="background:rgba(0,113,113,0.0011796006427943094)"></i><i style="background:rgba(0,113,113,0.004024153418704508)"></i><i style="background:rgba(0,113,113,0.002030859247852566)"></i><i style="background:rgba(0,113,113,0.0053099337569807266)"></i><i style="background:rgba(0,113,113,0.007978911015427644)"></i><i style="background:rgba(0,113,113,0.0004637328206829002)"></i><i style="background:rgba(0,113,113,0.0011894552469592626)"></i><i style="background:rgba(0,113,113,4.6677725837235944e-05)"></i><i style="background:rgba(0,113,113,0.0005743426131002585)">＋</i><i style="background:rgba(0,113,113,0.004091123404726485)"></i><i style="background:rgba(0,113,113,0.000887813800557745)"></i><i style="background:rgba(0,113,113,0.000739480736506421)"></i><i style="background:rgba(0,113,113,0.00012613850030251868)"></i><i style="background:rgba(0,113,113,1.0)"></i><i style="background:rgba(0,113,113,0.023124276475132332)"></i><i style="background:rgba(0,113,113,0.00037373175476481025)"></i><i style="background:rgba(0,113,113,0.00011089356733166759)"></i><i style="background:rgba(0,113,113,3.2756320730956336e-05)"></i><i style="background:rgba(0,113,113,2.3881811370640837e-05)"></i><i style="background:rgba(0,113,113,6.729386433909915e-05)"></i><i style="background:rgba(0,113,113,0.00014997826666467794)"></i></div>
</div>
<div><b>火红 · D</b><div class="grid"><i style="background:rgba(0,113,113,0.019612146942275605)"></i><i style="background:rgba(0,113,113,0.027683846696752112)"></i><i style="background:rgba(0,113,113,1.0)"></i><i style="background:rgba(0,113,113,0.5001809800292901)"></i><i style="background:rgba(0,113,113,0.02904323361963115)"></i><i style="background:rgba(0,113,113,0.1314568483168463)"></i><i style="background:rgba(0,113,113,0.5720884227701373)"></i><i style="background:rgba(0,113,113,0.17497423832353431)"></i><i style="background:rgba(0,113,113,0.7899062443582396)"></i><i style="background:rgba(0,113,113,0.014632381419133873)"></i><i style="background:rgba(0,113,113,0.004932089413205656)"></i><i style="background:rgba(0,113,113,0.0011549494687156472)"></i><i style="background:rgba(0,113,113,0.0013907698886317132)">＋</i><i style="background:rgba(0,113,113,0.0010055334283449729)"></i><i style="background:rgba(0,113,113,0.003107325244641024)"></i><i style="background:rgba(0,113,113,0.002657716657399924)"></i><i style="background:rgba(0,113,113,0.0007916775699102534)"></i><i style="background:rgba(0,113,113,0.0013172659132273969)"></i><i style="background:rgba(0,113,113,0.0020782840323183695)"></i><i style="background:rgba(0,113,113,0.0013245473775310953)"></i><i style="background:rgba(0,113,113,0.014140380480068878)"></i><i style="background:rgba(0,113,113,0.007420064883879447)"></i><i style="background:rgba(0,113,113,0.004425642825435961)"></i><i style="background:rgba(0,113,113,0.0017438651079328216)"></i><i style="background:rgba(0,113,113,0.0013940216616973983)"></i></div>
</div>
</div>
<small>火红版平均注意力。格号 4 是右上角，格号 2 是第一行的中间。</small>
#### 注意力峰值与预测敏感位置的对应关系

红版四个动作的三类峰值均重合。火红版仅动作 B 和 C 呈现相同结果，动作 A 和 D 存在偏离。例如，动作 A 的注意力峰值位于右上角，该位置并非预测最敏感的区域。两种干预所得的敏感位置也可能不同。

> 干预图像可能偏离合法地图的分布。该实验衡量模型对输入的依赖，无法据此推断游戏机制中的因果关系。

数据与实现　spatial/attention.py · results/attention.json → 42 / rows[0] / scene / actions



<!-- PDF 21 -->
**实验 11**

### 视觉、预测与实测效果的聚类一致性

输入干预揭示了模型依赖的视觉区域，但预测相似也可能源于共同的判断偏差。本实验分别构建视觉、预测效果和实测效果三组表征，以真实交互反馈检验外观相似性与功能相似性的对应关系。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="132" viewBox="0 0 660 132" role="img" aria-label="实验 11 · 图解　同一图块的三个独立证据来源。实测向量不参与预测模型的训练。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 11 · 图解　同一图块的三个独立证据来源。实测向量不参与预测模型的训练。</title><text x="50" y="27" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:700">视觉空间</text><rect x="108" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="195" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">图块 RGB</text><path d="M283 22 L293 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="295" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="382" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">PCA 降至 32 维</text><path d="M470 22 L480 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="482" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="569" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">视觉簇</text><text x="50" y="71" fill="#416895" text-anchor="middle" style="font-size:14px;font-weight:700">预测空间</text><rect x="108" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="195" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">四个假想站位</text><path d="M283 66 L293 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="295" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="382" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">四向前进概率</text><path d="M470 66 L480 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="482" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="569" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">预测簇</text><text x="50" y="115" fill="#b34c21" text-anchor="middle" style="font-size:14px;font-weight:700">实测空间</text><rect x="108" y="93" width="174" height="34" rx="4" fill="#fbe6d7" stroke="none"></rect><text x="195" y="115" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">合法入口探针</text><path d="M283 110 L293 110" stroke="#b34c21" stroke-width="1.4" fill="none"></path><path d="M293 110 L287.7930849219341 112.98128082706242" stroke="#b34c21" stroke-width="1.4" fill="none"></path><path d="M293 110 L287.7930849219341 107.01871917293758" stroke="#b34c21" stroke-width="1.4" fill="none"></path><rect x="295" y="93" width="174" height="34" rx="4" fill="#fbe6d7" stroke="none"></rect><text x="382" y="115" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">四向实际反馈</text><path d="M470 110 L480 110" stroke="#b34c21" stroke-width="1.4" fill="none"></path><path d="M480 110 L474.7930849219341 112.98128082706242" stroke="#b34c21" stroke-width="1.4" fill="none"></path><path d="M480 110 L474.7930849219341 107.01871917293758" stroke="#b34c21" stroke-width="1.4" fill="none"></path><rect x="482" y="93" width="174" height="34" rx="4" fill="#fbe6d7" stroke="none"></rect><text x="569" y="115" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">实测组</text></svg>

<figcaption><b>实验 11 · 图解</b>　同一图块的三个独立证据来源。实测向量不参与预测模型的训练。</figcaption></figure>#### 视觉聚类、预测聚类与实测分组

选取三张静态测试地图的内部格。将完整 RGB 特征经 PCA 降至 32 维后聚类。另从四个假想相邻位置分别输入 5×5 画面及对应控制，将四维预测向量独立聚类。两组均在 K=2 至 10 之间依据轮廓系数选择 K。预测模型采用早期种子 42 的冻结参数。

依次重置至所有合法站位，每个控制执行一次。按目标格汇总四个方向的反馈，非法站位对应的入口记为缺失。完整实测向量按取值分组。静态模拟器仅检查目标格的通行属性，因此完整向量仅可能为全 0 或全 1。


<table><thead><tr><th>静态地形</th><th>内部格</th><th>视觉簇</th><th>预测簇</th><th>视觉预测 ARI</th><th>四向可测</th><th>全 1 / 全 0</th></tr></thead><tbody><tr><td>红版</td><td>3,164</td><td>10</td><td>2</td><td>0.176</td><td>825</td><td>823 / 2</td></tr><tr><td>火红版</td><td>4,300</td><td>10</td><td>5</td><td>0.255</td><td>1,228</td><td>1,224 / 4</td></tr></tbody></table>

调整兰德指数 ARI 比较两种分组对样本对的同簇判断，并扣除随机一致的期望。调整互信息 AMI 衡量两个簇标签共享的信息并校正机会效应。两者都允许簇号任意重排。

#### 完整观测筛选引入的样本偏差

视觉簇与预测簇存在一定关联，但未形成一一对应关系。四向反馈完整的格子大多可通行，原因之一是四个相邻位置均可站立的筛选条件排除了大量障碍边缘。

这一结果涉及两项限制。入口缺测影响样本代表性，静态通行规则则限制了可观察的效果类型。前者可通过调整配对方法缓解，后者需要引入方向性机制。

> 预测允许假想起点，实测仅允许合法起点。视觉簇在评价集上离线拟合，未用作零样本模型的训练标签。

数据与实现　spatial/entry_clusters.py · spatial/entry_probes.py · results/entry/scores.csv



<!-- PDF 22 -->
**实验 12**

### 部分观测条件下的图块间动作效果一致性分析

四向观测完整性要求会系统性排除障碍边缘的图块。本实验将比较单位调整为图块对在同一动作下的实测反馈，分别估计同簇图块的效果冲突和跨簇图块的效果一致性。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="88" viewBox="0 0 660 88" role="img" aria-label="实验 12 · 图解　配对规则示例。问号表示缺测，只有双方均有记录的动作进入统计。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 12 · 图解　配对规则示例。问号表示缺测，只有双方均有记录的动作进入统计。</title><text x="50" y="27" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:700">实测记录</text><rect x="108" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="195" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">甲　1　0　?　1</text><rect x="295" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="382" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">乙　0　0　1　?</text><rect x="482" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="569" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">共同控制 0、1</text><text x="50" y="71" fill="#416895" text-anchor="middle" style="font-size:14px;font-weight:700">配对结果</text><rect x="108" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="195" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">控制 0 结果冲突</text><rect x="295" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="382" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">控制 1 结果相同</text><rect x="482" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="569" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">其余动作不计入</text></svg>

<figcaption><b>实验 12 · 图解</b>　配对规则示例。问号表示缺测，只有双方均有记录的动作进入统计。</figcaption></figure>#### 基于共同可观测动作的图块配对方法

沿用实验 11 的静态入口记录。对每个动作 a，仅纳入两个图块均有该动作实测反馈的无序图块对。图块可来自不同区域，每对在同一动作下仅计一次。分别汇总四个动作的分子和分母后计算比率，缺测项不计为受阻。

含 n 个格子的组内共有 n(n−1)/2 对。按簇汇总的配对数减去按簇与结果联合分组的配对数，得到簇内冲突数。按结果汇总的配对数减去联合配对数，得到跨簇同效果对数。


<table><thead><tr><th>版本与分组</th><th>簇内冲突 / 总对数</th><th>冲突率</th><th>跨簇同效 / 总对数</th><th>同效率</th></tr></thead><tbody><tr><td>红 视觉</td><td>27,773 / 1,283,865</td><td>2.16%</td><td>3,060,344 / 4,580,279</td><td>66.82%</td></tr><tr><td>红 预测</td><td>235,471 / 3,679,755</td><td>6.40%</td><td>872,152 / 2,184,389</td><td>39.93%</td></tr><tr><td>火红 视觉</td><td>81,535 / 2,304,458</td><td>3.54%</td><td>5,346,950 / 7,599,033</td><td>70.36%</td></tr><tr><td>火红 预测</td><td>762,618 / 8,023,782</td><td>9.50%</td><td>308,709 / 1,879,709</td><td>16.42%</td></tr></tbody></table>

#### 簇内效果冲突与跨簇效果一致性

红版同一视觉簇内共有 27,773 对图块产生不同反馈。跨视觉簇的可比动作中，约三分之二产生相同结果。仅以视觉簇划定复用范围，既可能引入错误匹配，也可能遗漏跨簇的可复用经验。

簇内冲突可用于追查遗漏条件，跨簇一致可用于筛选功能合并候选。单一动作上的一致性仍需在其他动作及独立地图上验证。

> 同一格可参与多次配对，高频结果也更易偶然一致。配对数不能视为独立样本量，分母不同的两项比率不宜直接用于聚类方法排名。

数据与实现　collect.py · results/entry/poke_probes.csv · results/entry/firered_probes.csv



<!-- PDF 23 -->
**实验 13**

### 单向跳跃机制下的四维动作效果表征

配对统计缓解了入口缺测造成的选择偏差，但静态地图中同一目标格的通行属性与进入方向无关。引入单向跳台后，不同方向可能产生不同位移，由此可以检验四向表征保留了哪些功能差异。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="124" viewBox="0 0 660 124" role="img" aria-label="实验 13 · 图解　沿同一轴线的三种真实位移。圆点为起点，空圈为落点，箭头为跳台。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 13 · 图解　沿同一轴线的三种真实位移。圆点为起点，空圈为落点，箭头为跳台。</title><text x="110.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">受阻</text><rect x="65.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="75.5" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="88.0" y="51.5" width="21" height="21" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="111.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="134.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="110.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">位移 0</text><path d="M220.0 12 L220.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="330.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">普通移动</text><rect x="285.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="295.5" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="308.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="318.5" cy="62.0" r="6.44" fill="none" stroke="#b34c21" stroke-width="1.6"></circle><rect x="331.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="354.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="330.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">位移 1</text><path d="M440.0 12 L440.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="550.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">单向跨越</text><rect x="505.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="515.5" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="528.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="538.5" y="67.52" fill="#b34c21" text-anchor="middle" style="font-size:14px;font-weight:700">→</text><rect x="551.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="561.5" cy="62.0" r="6.44" fill="none" stroke="#b34c21" stroke-width="1.6"></circle><rect x="574.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="550.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">位移 2</text></svg>

<figcaption><b>实验 13 · 图解</b>　沿同一轴线的三种真实位移。圆点为起点，空圈为落点，箭头为跳台。</figcaption></figure>#### 方向地形的重建与位移分类

红版适配器依据原图块通行表与跳台组合 [18]确定边界，火红版解析方向属性 [19]以确定通行条件。两版分别重新训练。加入四个轴向两格位移后，位移后验扩展至十三维。评价时在停留、沿当前方向移动一步及两步三种结果上计算条件分布，以最大概率项判定效果。四维聚类则采用一步与两步的概率之和。

在三个测试区中，按实测位移记录 0、1、2，无法发起的动作记为缺失。跳跃与受阻并存时按可跳方向组合分组，仅观测到步行或受阻时分别归入相应组。上述映射仅用于评价。


<table><thead><tr><th>版本</th><th>训练停 / 走 / 跳</th><th>合法探针</th><th>实测跳</th><th>命中跳</th><th>预测跳</th><th>三类错误</th></tr></thead><tbody><tr><td>红</td><td>277 / 1719 / 4</td><td>7585</td><td>123</td><td>113</td><td>146</td><td>2605</td></tr><tr><td>火红</td><td>190 / 1805 / 5</td><td>8903</td><td>144</td><td>78</td><td>86</td><td>1758</td></tr></tbody></table>


<table><thead><tr><th>含部分观测的 AMI</th><th>视觉与预测</th><th>视觉与实测</th><th>预测与实测</th></tr></thead><tbody><tr><td>红版</td><td>0.204</td><td>0.454</td><td>0.210</td></tr><tr><td>火红版</td><td>0.416</td><td>0.384</td><td>0.152</td></tr></tbody></table>

#### 二值前进指标对跳跃信息的损失

红版和火红版的训练轨迹分别仅包含 4 次和 5 次跳跃。部分入口的评价结果随模型和筛选条件变化明显。三张测试地图的跳台均缺少合法横向入口，若要求四向观测完整，所有此类样本均会被排除。

将跨越与进入统一编码为成功会掩盖两种结果之间一格的位移差异。四向前进概率可描述粗粒度通行功能，而轨迹推演还需保留位移信息。

> 本实验在三个区域进行条件三分类。后续四区 EWM 实验预测完整效果，跳跃命中数不宜直接比较。

数据与实现　spatial/directional.py · results/entry/directional.json · SPATIAL.md



<!-- PDF 24 -->
**实验 14**

### 空间旋转增强对方向性动作预测的影响

训练轨迹中的跳跃事件稀少，为空间旋转增强提供了应用场景。然而，固定透视下的坡面与阴影可能破坏旋转对称性。本实验分别变换空间位置与图块像素，以真实横向入口检验合成经验的适用性。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="124" viewBox="0 0 660 124" role="img" aria-label="实验 14 · 图解　以顺时针旋转 90° 为例，箭头表示图块内部的纹理朝向。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 14 · 图解　以顺时针旋转 90° 为例，箭头表示图块内部的纹理朝向。</title><text x="110.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">原始场景</text><rect x="76.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="99.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="110.0" y="44.519999999999996" fill="#b34c21" text-anchor="middle" style="font-size:14px;font-weight:700">↑</text><rect x="122.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="76.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="99.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="110.0" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="122.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="76.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="99.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="122.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="110.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">上方图块朝上</text><path d="M220.0 12 L220.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="330.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">整体旋转</text><rect x="296.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="319.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="342.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="296.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="319.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="330.0" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="342.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="353.0" y="67.52" fill="#b34c21" text-anchor="middle" style="font-size:14px;font-weight:700">→</text><rect x="296.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="319.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="342.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="330.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">位置与纹理同步变换</text><path d="M440.0 12 L440.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="550.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">仅旋转格阵</text><rect x="516.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="539.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="562.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="516.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="539.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="550.0" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="562.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="573.0" y="67.52" fill="#b34c21" text-anchor="middle" style="font-size:14px;font-weight:700">↑</text><rect x="516.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="539.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="562.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="550.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">图块内部朝向不变</text></svg>

<figcaption><b>实验 14 · 图解</b>　以顺时针旋转 90° 为例，箭头表示图块内部的纹理朝向。</figcaption></figure>#### 图块旋转与动作置换的分组设计

每版固定 2,000 条训练经验，依据前 50 步估计动作方向。五组实验共享初始化、批次顺序和更新次数。各样本预先分配旋转相位，随后每轮递增 90°。V1 保留原始样本，V2 仅旋转图像，V3 仅旋转动作与位移，V4 同步旋转全部信息，V5 旋转格阵与动作效果并保持图块内部朝向。V2 和 V3 构成错配负对照。

实测区域增设 4 号道路。总体与跳跃指标均在未经合成旋转的四张地图上计算，另对该道路的横向跳台单独评价。反向错误指模型将本应受阻的反向入口误判为可通行。


<table><thead><tr><th>版本</th><th>组</th><th>三类命中</th><th>跳跃命中</th><th>误报跳</th><th>反向错 / 总数</th></tr></thead><tbody><tr><td>红</td><td>V1</td><td>67.05%</td><td>252 / 290</td><td>98</td><td>18 / 290</td></tr><tr><td>红</td><td>V2</td><td>70.06%</td><td>0 / 290</td><td>0</td><td>126 / 290</td></tr><tr><td>红</td><td>V3</td><td>77.61%</td><td>0 / 290</td><td>0</td><td>280 / 290</td></tr><tr><td>红</td><td>V4</td><td>84.46%</td><td>0 / 290</td><td>0</td><td>251 / 290</td></tr><tr><td>红</td><td>V5</td><td>92.43%</td><td>0 / 290</td><td>0</td><td>121 / 290</td></tr><tr><td>火红</td><td>V1</td><td>79.05%</td><td>181 / 326</td><td>16</td><td>312 / 326</td></tr><tr><td>火红</td><td>V2</td><td>85.62%</td><td>0 / 326</td><td>0</td><td>326 / 326</td></tr><tr><td>火红</td><td>V3</td><td>84.30%</td><td>0 / 326</td><td>0</td><td>326 / 326</td></tr><tr><td>火红</td><td>V4</td><td>79.57%</td><td>0 / 326</td><td>0</td><td>26 / 326</td></tr><tr><td>火红</td><td>V5</td><td>81.30%</td><td>0 / 326</td><td>0</td><td>22 / 326</td></tr></tbody></table>

#### 总体命中率与跳跃召回率的分离

红版 V5 总体准确率超过 92%，却未正确预测任何跳跃。五组方法在横向跳台上的命中数均为红版 0/28、火红版 0/25。旋转增强扩大了样本集合，但未能弥补横向交互证据的缺失。固定透视和阴影可能使旋转后的局部图案偏离真实场景。

> 结果提示空间对称性的适用条件需要独立检验。方向实验仅采用一个训练种子，结论限于本组增强方式。

数据与实现　spatial/rotation.py · results/entry/rotation.csv · test_rotation.py




## 5　经验复用机制

<!-- PDF 25 -->
**实验 15**

### 跨版本迁移中网络预测与经验检索的消融分析

旋转增强未能改善横向跳跃预测，尚需区分参数模型与检索经验在迁移误差中的作用。本实验在相同的入口样本上分别评估动作先验、网络、历史近邻及融合模型，保留完整位移输出以避免候选筛选掩盖误判。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="104" viewBox="0 0 660 104" role="img" aria-label="实验 15 · 图解　冻结融合模型在两个迁移方向上的完整位移准确率，训练种子为 42。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 15 · 图解　冻结融合模型在两个迁移方向上的完整位移准确率，训练种子为 42。</title><text x="151" y="31.0" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">火红版 → 红版</text><rect x="168" y="19.0" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="19.0" width="332.325" height="14" rx="1" fill="#416895" stroke="none"></rect><text x="556" y="31.0" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">88.62%</text><text x="151" y="83.0" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">红版 → 火红版</text><rect x="168" y="71.0" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="71.0" width="90.525" height="14" rx="1" fill="#00766f" stroke="none"></rect><text x="556" y="83.0" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">24.14%</text></svg>

<figcaption><b>实验 15 · 图解</b>　冻结融合模型在两个迁移方向上的完整位移准确率，训练种子为 42。</figcaption></figure>#### 完整位移空间下的统一评测协议

两个版本分别在尼比市随机执行 2,000 次动作以训练源模型，每回合 30 步，两版共享控制映射。在四个留出区枚举合法起点，每次独立执行一个控制，排除相邻目标位于地图内部范围以外的记录。评分要求预测与实际位移完全一致，包括碰撞及跨两格跳跃。

动作先验返回各控制在源域中最常见的位移。网络仅接收当前窗口，记忆模块对七个同动作近邻的后验加权，融合模块依据最近邻相似度确定记忆权重。采用种子 42 的冻结模型，目标域不参与再训练，各探针间不累积经验。


<table><thead><tr><th>来源 → 目标</th><th>探针</th><th>先验</th><th>网络</th><th>记忆</th><th>融合</th><th>融合跳跃命中</th></tr></thead><tbody><tr><td>红 → 红</td><td>10,431</td><td>82.51%</td><td>74.15%</td><td>59.06%</td><td>67.05%</td><td>0 / 290</td></tr><tr><td>红 → 火红</td><td>12,639</td><td>84.60%</td><td>24.63%</td><td>23.58%</td><td>24.14%</td><td>0 / 326</td></tr><tr><td>火红 → 红</td><td>10,431</td><td>82.51%</td><td>88.62%</td><td>91.76%</td><td>88.62%</td><td>0 / 290</td></tr><tr><td>火红 → 火红</td><td>12,639</td><td>84.60%</td><td>83.82%</td><td>87.32%</td><td>83.95%</td><td>6 / 326</td></tr></tbody></table>

#### 双向迁移性能的不对称性

在该种子下，火红版迁移至红版的融合准确率为 88.62%，反向迁移仅为 24.14%。共享控制映射统一了动作编号，跨版迁移性能仍呈明显的方向差异。

四种融合配置中，仅火红版同版预测正确识别了部分跳跃（6/326），其余三组均未命中。先前的旋转实验将候选限制为停止、一步和两步，并采用独立的训练与评分流程，不能与完整 13 类输出直接比较。

> 合法入口探针由实验程序构造，其分布与随机轨迹不同。动作先验用于估计高频前进事件对总体准确率的贡献。

数据与实现　experiments/pokemon_transfer.py · results/ewm/transfer.csv



<!-- PDF 26 -->
**实验 16**

### 单次效果与四维动作表征的迁移性能比较

单次反馈仅描述特定动作下的结果。将同一纹理的四向反馈联合编码，可能为视觉表征提供更稳定的功能约束。本实验进一步引入推动条件随邻域变化的推箱子场景，检验该聚合方式在动态环境中的适用性。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="88" viewBox="0 0 660 88" role="img" aria-label="实验 16 · 图解　两类辅助监督的构造方式。四维表征只使用训练阶段完整观测的纹理。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 16 · 图解　两类辅助监督的构造方式。四维表征只使用训练阶段完整观测的纹理。</title><text x="50" y="27" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:700">单次 A1</text><rect x="108" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="195" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">一次观测与动作</text><path d="M283 22 L293 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="295" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="382" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">效果后验内积</text><path d="M470 22 L480 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="482" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="569" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">样本间软目标</text><text x="50" y="71" fill="#416895" text-anchor="middle" style="font-size:14px;font-weight:700">四维 A4</text><rect x="108" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="195" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">同纹理多次交互</text><path d="M283 66 L293 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="295" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="382" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">四向前进率</text><path d="M470 66 L480 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="482" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="569" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">视觉与功能对齐</text></svg>

<figcaption><b>实验 16 · 图解</b>　两类辅助监督的构造方式。四维表征只使用训练阶段完整观测的纹理。</figcaption></figure>#### 单次交互对齐与纹理级四向对齐

基线结合内容注意力与近邻检索。A1 对齐单次观测的注意力汇聚特征与动作效果，以批内效果后验的内积构造软目标。A4 根据训练反馈推断控制指向的相邻格，按完整 RGB 分组，以各方向累计前进证据与尝试次数之比构建四维表征。地形实验采用同方向一步与两步后验之和，推箱子采用相邻像素是否改变的指标。

缺失分量保留为未知。辅助损失仅使用四向观测完整的纹理，主损失使用全部样本。视觉特征与 2f−1 分别投影至 16 维并单位化。每批对全部完整纹理等权计算视觉到功能及功能到视觉的双向匹配交叉熵。

<div class="eq">Tᵢⱼ = softmaxⱼ(−‖fᵢ−fⱼ‖² / 0.25)　　 Lᵢⱼ = vᵢᵀgⱼ / 0.1<br>损失 = CE(动作效果) + 0.1 CE(L,T) + 0.1 CE(Lᵀ,T)</div>

<table><thead><tr><th>训练与测试</th><th>base</th><th>A1</th><th>A4</th></tr></thead><tbody><tr><td>红 → 红</td><td>65.48%</td><td>74.61%</td><td>74.06%</td></tr><tr><td>红 → 火红</td><td>44.64%</td><td>42.83%</td><td>40.44%</td></tr><tr><td>火红 → 红</td><td>88.23%</td><td>76.85%</td><td>87.82%</td></tr><tr><td>火红 → 火红</td><td>88.85%</td><td>84.35%</td><td>87.70%</td></tr><tr><td>推箱子 · 单头</td><td>58.41%</td><td>56.21%</td><td>62.85%</td></tr><tr><td>推箱子 · 四头</td><td>94.69%</td><td>88.59%</td><td>94.34%</td></tr></tbody></table>

#### 环境与网络结构对辅助监督收益的影响

各源域每个种子均使用 2,000 步交互和 5×5 输入，以 Adam 训练 30 轮，学习率 0.004，批量 128。种子 42、43、44 同时改变交互轨迹与参数初始化。红版同版预测的 A4 均值有所提高，但两个跨版方向均未超过基线。推箱子采用四头网络后，总体增益也随之消失。

A1 与 A4 在对齐单位、数据权重及目标分布上均有差异，因此无法将性能变化单独归因于表征维数。

> 推箱子使用 Classic90 第 2 关训练，其余 89 关测试。A4 推断时不读取目标图块的实测四向结果。

数据与实现　ewm/profiles.py · experiments/profiles4.py · results/profiles4/summary.csv



<!-- PDF 27 -->
**实验 17**

### 四向观测缺失与训练随机性的影响

红版同版实验中，四维表征的平均增益超过八个百分点。为判断这一增益能否跨训练重复出现，以及改善是否延伸至跳跃和推动等低频事件，本实验按随机种子和动作效果分解总体指标。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="115" viewBox="0 0 660 115" role="img" aria-label="实验 17 · 图解　红版同版 A4 相对基线的配对差值（百分点）。竖线为零，右侧表示改善。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 17 · 图解　红版同版 A4 相对基线的配对差值（百分点）。竖线为零，右侧表示改善。</title><path d="M240 5 L240 110" stroke="#17394d" stroke-width="1.6" fill="none"></path><text x="45" y="26" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">种子 42</text><rect x="201.92000000000002" y="13" width="38.08" height="16" rx="2" fill="#b34c21" stroke="none"></rect><text x="161.92000000000002" y="26" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:700">-4.76</text><text x="45" y="62" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">种子 43</text><rect x="240" y="49" width="306.96" height="16" rx="2" fill="#00766f" stroke="none"></rect><text x="586.96" y="62" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:700">+38.37</text><text x="45" y="98" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">种子 44</text><rect x="176.96" y="85" width="63.04" height="16" rx="2" fill="#b34c21" stroke="none"></rect><text x="136.96" y="98" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:700">-7.88</text></svg>

<figcaption><b>实验 17 · 图解</b>　红版同版 A4 相对基线的配对差值（百分点）。竖线为零，右侧表示改善。</figcaption></figure>#### 相同源经验下的种子内配对比较

对每次随机探索，逐数组核验基线、A1 与 A4 的训练记忆是否一致。固定测试集后，分别计算三个种子下 A4 相对于基线的配对差值。据此估计样本标准差，并统计差值严格为正的次数。在真实跳跃与推动子集上，分别计算完整结果的命中率。


<table><thead><tr><th>配置</th><th>平均差 / 点</th><th>差值标准差</th><th>胜数</th><th>基线稀有</th><th>A4 稀有</th></tr></thead><tbody><tr><td>红 → 红</td><td>8.574</td><td>25.848</td><td>1 / 3</td><td>1.03%</td><td>24.48%</td></tr><tr><td>红 → 火红</td><td>-4.201</td><td>30.525</td><td>1 / 3</td><td>0.41%</td><td>5.11%</td></tr><tr><td>火红 → 红</td><td>-0.419</td><td>1.118</td><td>1 / 3</td><td>13.10%</td><td>6.90%</td></tr><tr><td>火红 → 火红</td><td>-1.147</td><td>3.373</td><td>1 / 3</td><td>51.84%</td><td>48.88%</td></tr><tr><td>推箱子 · 单头</td><td>4.442</td><td>3.463</td><td>3 / 3</td><td>0.07%</td><td>0.22%</td></tr><tr><td>推箱子 · 四头</td><td>-0.348</td><td>1.017</td><td>1 / 3</td><td>68.32%</td><td>71.76%</td></tr></tbody></table>


<table><thead><tr><th>源域</th><th>完整纹理 / 全部，按种子排列</th><th>完整纹理覆盖的训练尝试比例</th></tr></thead><tbody><tr><td>红</td><td>11/44　9/37　10/41</td><td>91.30%　91.65%　88.45%</td></tr><tr><td>火红</td><td>21/86　17/87　21/95</td><td>82.75%　72.80%　75.90%</td></tr><tr><td>推箱子</td><td>4/4　4/4　4/4</td><td>100.00%　100.00%　100.00%</td></tr></tbody></table>

#### 总体准确率与稀有事件召回率的差异

红版同版的三次准确率差值分别为 −4.76、+38.37、−7.88 个百分点，均值提升主要来自第二次训练。推箱子单头模型三次均有改善，但实际推动分别仅命中 3、0、0 次。四头 A4 的推动命中数为 348、365、288，基线为 224、349、380。少数高频纹理占据大量交互记录，位置层面的尝试覆盖率难以反映功能类型的覆盖程度。

> 独立训练仅有三次，且共享测试样本，因此不对种子间差异作总体显著性推断。

数据与实现　results/profiles4/coverage.csv · paired.csv · runs.csv · control_replay.csv



<!-- PDF 28 -->
**实验 18**

### 历史案例与旋转变换的可靠性估计

四向聚合的收益随模型容量和训练样本而变化。保留原始案例并在检索时判断其适用性，为处理这种变异提供了另一条途径。本实验分别考察同向近邻的可靠性和经验经旋转后的有效性。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="104" viewBox="0 0 660 104" role="img" aria-label="实验 18 · 图解　推箱子单头模型的总体准确率。A4BC 在四向对齐的基础上加入两种可靠性估计。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 18 · 图解　推箱子单头模型的总体准确率。A4BC 在四向对齐的基础上加入两种可靠性估计。</title><text x="151" y="22.333333333333332" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">基线</text><rect x="168" y="10.333333333333332" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="10.333333333333332" width="219.0375" height="14" rx="1" fill="#416895" stroke="none"></rect><text x="556" y="22.333333333333332" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">58.41%</text><text x="151" y="57.0" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">四向对齐 A4</text><rect x="168" y="45.0" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="45.0" width="235.6875" height="14" rx="1" fill="#00766f" stroke="none"></rect><text x="556" y="57.0" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">62.85%</text><text x="151" y="91.66666666666667" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">联合模型 A4BC</text><rect x="168" y="79.66666666666667" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="79.66666666666667" width="238.3875" height="14" rx="1" fill="#b34c21" stroke="none"></rect><text x="556" y="91.66666666666667" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">63.57%</text></svg>

<figcaption><b>实验 18 · 图解</b>　推箱子单头模型的总体准确率。A4BC 在四向对齐的基础上加入两种可靠性估计。</figcaption></figure>#### 案例可靠性与朝向可靠性的独立估计

B 的输入包括局部上下文、动作、候选效果、逐格特征差、注意力与相似度。监督目标为候选反馈与查询真实反馈分布的内积。以预测分数乘原相似度，作为近邻投票权重。C 在四个直角朝向下同步变换格阵、控制和位移，保留图块内部朝向。各朝向检索七个近邻，以原投票赋予真实结果的概率为监督。U 固定纳入四个朝向，不学习门控。

按源回合编号的奇偶性进行两折交叉检索，避免同回合自匹配。编码器已利用完整源库训练，交叉检索仅适用于评分器。两个评分器的隐层宽度为 64 和 32，采用 Adam 训练 12 轮，学习率为 0.003。BC 先调整组内案例权重，再融合各朝向的结果。


<table><thead><tr><th>训练与测试</th><th>base</th><th>B</th><th>C</th><th>BC</th><th>U</th><th>A4BC</th></tr></thead><tbody><tr><td>红 → 红</td><td>65.48%</td><td>65.02%</td><td>64.43%</td><td>64.67%</td><td>65.66%</td><td>72.60%</td></tr><tr><td>红 → 火红</td><td>44.64%</td><td>44.57%</td><td>44.16%</td><td>44.20%</td><td>44.79%</td><td>40.05%</td></tr><tr><td>火红 → 红</td><td>88.23%</td><td>88.24%</td><td>88.21%</td><td>88.23%</td><td>88.21%</td><td>87.79%</td></tr><tr><td>火红 → 火红</td><td>88.85%</td><td>88.67%</td><td>88.68%</td><td>88.46%</td><td>88.75%</td><td>87.19%</td></tr><tr><td>推箱子 · 单头</td><td>58.41%</td><td>58.90%</td><td>58.78%</td><td>59.30%</td><td>58.85%</td><td>63.57%</td></tr><tr><td>推箱子 · 四头</td><td>94.69%</td><td>94.70%</td><td>94.79%</td><td>94.78%</td><td>94.76%</td><td>94.37%</td></tr></tbody></table>

#### 可靠性加权的跨版本迁移表现

推箱子单头模型的 A4BC 准确率为 63.57%，基线为 58.41%，仅使用 A4 时已达到 62.85%。在四头模型中，新增评分机制引起的总体变化不足一个百分点。红版迁移至火红版的 A4BC 准确率仅为 40.05%，域偏移仍然显著。

案例相似度、案例预测的正确性和引入案例后的边际收益需要分别评价。B 的监督信号仅反映案例结果是否正确。当网络已经能够准确预测时，可靠案例的额外收益可能较小。

> 各列为相同配置下的种子均值。B 与 C 增加训练和检索开销，尚缺少等计算量对照。

数据与实现　ewm/reuse.py · experiments/reuse.py · results/profiles4/summary.csv




## 6　动态视觉预测

<!-- PDF 29 -->
**实验 19**

### TinyWorld 单地图训练下的七种预测方法比较

前述实验中，总体准确率提高与推动识别率偏低同时出现。为降低美术风格差异的影响，本实验采用纯色的 TinyWorld 观测，比较不同模型能否从局部像素中区分箱体后方的空位与障碍。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="124" viewBox="0 0 660 124" role="img" aria-label="实验 19 · 图解　固定原坐标观察一次推动。圆点为智能体，方块为箱体，绿色为变化位置。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 19 · 图解　固定原坐标观察一次推动。圆点为智能体，方块为箱体，绿色为变化位置。</title><text x="110.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">动作前</text><rect x="73.0" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="88.2" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="103.4" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="118.6" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="133.8" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="88.2" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="103.4" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="118.6" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="133.8" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="88.2" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="94.8" cy="62.0" r="5.168" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="103.4" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#df874c" stroke="none"></rect><rect x="106.352" y="58.352" width="7.295999999999999" height="7.295999999999999" rx="1" fill="none" stroke="white"></rect><rect x="118.6" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="133.8" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="88.2" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="103.4" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="118.6" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="133.8" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="88.2" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="103.4" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="118.6" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="133.8" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="110.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">5×5 原始 RGB</text><path d="M220.0 12 L220.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="330.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">向右后</text><rect x="293.0" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="323.4" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="338.6" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="353.8" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="323.4" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="338.6" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="353.8" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="323.4" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="330.0" cy="62.0" r="5.168" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="338.6" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#df874c" stroke="none"></rect><rect x="341.552" y="58.352" width="7.295999999999999" height="7.295999999999999" rx="1" fill="none" stroke="white"></rect><rect x="353.8" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="323.4" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="338.6" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="353.8" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="308.2" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="323.4" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="338.6" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="353.8" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="330.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">裁剪中心不变</text><path d="M440.0 12 L440.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="550.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">差分支持区域</text><rect x="513.0" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="528.2" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="543.4" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="558.6" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="573.8" y="25.0" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="513.0" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="528.2" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="543.4" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="558.6" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="573.8" y="40.2" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="520.6" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="535.8" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#00766f" stroke="none"></rect><rect x="551.0" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#00766f" stroke="none"></rect><rect x="566.2" y="55.4" width="13.2" height="13.2" rx="1.5" fill="#00766f" stroke="none"></rect><rect x="513.0" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="528.2" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="543.4" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="558.6" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="573.8" y="70.6" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="513.0" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="528.2" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="543.4" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="558.6" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="573.8" y="85.8" width="13.2" height="13.2" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="550.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">三格颜色发生变化</text></svg>

<figcaption><b>实验 19 · 图解</b>　固定原坐标观察一次推动。圆点为智能体，方块为箱体，绿色为变化位置。</figcaption></figure>#### 单图训练与留出关卡测试协议

Gym-Sokoban [22] 提供动力学，适配器将控制限制为四个方向并置换编号。SYASokoban 默认 90 关 [20]保留原始尺寸。第 2 关随机执行 2,000 步，每回合最长 128 步。其余关卡各测试 128 次动作。5×5 观测含 75 个强度值。训练记录包括行走 1,167 次、撞墙 591 次、推动 69 次及接触箱体未移动 173 次，事件类型仅用于统计。

训练集包含 15 种完整差分。RGB 基线依据原始像素检索七个同动作近邻，决策树基线为每个控制独立拟合一棵树。单头、多头与关系注意力模型均预测差分类别，关系注意力允许位置间的信息传递。记忆及融合模型使用单头表征。


<table><thead><tr><th>模型</th><th>总体精确率</th><th>像素 MAE</th><th>推动命中 / 465</th><th>顶箱未动 / 687</th></tr></thead><tbody><tr><td>RGB 近邻</td><td>62.39%</td><td>2.806</td><td>35</td><td>251</td></tr><tr><td>单头网络</td><td>60.29%</td><td>3.157</td><td>0</td><td>343</td></tr><tr><td>四头网络</td><td>93.89%</td><td>0.528</td><td>227</td><td>578</td></tr><tr><td>关系注意力</td><td>87.02%</td><td>1.077</td><td>210</td><td>503</td></tr><tr><td>特征近邻</td><td>61.45%</td><td>3.092</td><td>27</td><td>296</td></tr><tr><td>网络与近邻</td><td>60.30%</td><td>3.161</td><td>1</td><td>344</td></tr><tr><td>逐动作树</td><td>96.80%</td><td>0.229</td><td>392</td><td>683</td></tr></tbody></table>

#### 逐动作决策树与神经网络的预测性能

注意力头数由一增加至四后，准确率由 60.29% 提高至 93.89%。在相同测试集上，逐动作决策树达到 96.80%，且正确识别了更多推动。这一结果提示，纯色环境中的部分判别条件可由少量局部特征的分裂表示。

> 本实验仅采用一个随机种子。96 个测试变化未出现在单图训练词表中，输出限定为该词表 15 类的分类器无法识别这些变化。

数据与实现　experiments/tinyworld.py · results/tinyworld/summary.json · scores.csv



<!-- PDF 30 -->
**实验 20**

### 多头注意力对箱体与目标位置的权重分配

在相同训练数据下，单头模型未命中推动，四头模型正确识别了 227 次。推动同时涉及接触位置与箱体可能移入的位置。本实验比较不同注意力头在这两个位置上的权重分布，分析多头模型的空间分工。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="124" viewBox="0 0 660 124" role="img" aria-label="实验 20 · 图解　沿动作方向区分相邻格和第二格。下方数值取自真实推动样本的平均权重。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 20 · 图解　沿动作方向区分相邻格和第二格。下方数值取自真实推动样本的平均权重。</title><text x="110.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">向右推动</text><rect x="53.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="76.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="87.0" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="99.5" y="51.5" width="21" height="21" rx="1.5" fill="#df874c" stroke="none"></rect><rect x="104.48" y="56.480000000000004" width="11.04" height="11.04" rx="1" fill="none" stroke="white"></rect><rect x="122.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="145.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="110.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">圆点右侧为箱体</text><path d="M220.0 12 L220.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="330.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">第 3 头 · 相邻格</text><rect x="273.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="296.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="307.0" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="319.5" y="51.5" width="21" height="21" rx="1.5" fill="#00766f" stroke="none"></rect><rect x="342.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="365.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="330.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">平均权重约 0.466</text><path d="M440.0 12 L440.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="550.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">第 2 头 · 第二格</text><rect x="493.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="516.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="527.0" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="539.5" y="51.5" width="21" height="21" rx="1.5" fill="#df874c" stroke="none"></rect><rect x="544.48" y="56.480000000000004" width="11.04" height="11.04" rx="1" fill="none" stroke="white"></rect><rect x="562.5" y="51.5" width="21" height="21" rx="1.5" fill="#00766f" stroke="none"></rect><rect x="585.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="550.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">平均权重约 0.116</text></svg>

<figcaption><b>实验 20 · 图解</b>　沿动作方向区分相邻格和第二格。下方数值取自真实推动样本的平均权重。</figcaption></figure>#### 沿推动方向的分头注意力统计

冻结实验 19 的模型参数，由评价器识别实际发生推动的 465 个时刻。沿真实控制方向确定相邻格和第二格，分别计算各注意力头对这两格的 softmax 权重，并在事件维度取均值。该统计仅在测试阶段进行，不参与训练。

四头网络通过四个独立查询从共享键值中提取信息，按固定顺序连接四个输出向量与动作嵌入，仅在检索阶段平均注意力权重。关系网络则预先通过位置间注意力传递信息。


<table><thead><tr><th>网络</th><th>头编号</th><th>相邻格平均权重</th><th>第二格平均权重</th></tr></thead><tbody><tr><td>network</td><td>1</td><td>0.256</td><td>0.002</td></tr><tr><td>multi</td><td>1</td><td>0.004</td><td>0.022</td></tr><tr><td>multi</td><td>2</td><td>0.128</td><td>0.116</td></tr><tr><td>multi</td><td>3</td><td>0.466</td><td>0.015</td></tr><tr><td>multi</td><td>4</td><td>0.278</td><td>0.008</td></tr><tr><td>self</td><td>1</td><td>0.012</td><td>0.016</td></tr><tr><td>self</td><td>2</td><td>0.108</td><td>0.103</td></tr><tr><td>self</td><td>3</td><td>0.015</td><td>0.019</td></tr><tr><td>self</td><td>4</td><td>0.486</td><td>0.059</td></tr></tbody></table>

#### 接触位置与落点的权重分布差异

单头模型赋予第二格的平均权重约为 0.00155。四头网络中，第 2 头对第二格的平均权重约为 0.116，第 3 头对相邻格的平均权重约为 0.466。这一分布与不同注意力头分别利用接触位置和潜在落点信息的解释相符。

关系网络中的位置特征可能已融合邻域信息，末层权重难以完整刻画信息传递过程。后续实验通过改变箱体周围的可见范围直接检验各位置的作用。

> 成功推动样本偏向落点为空的情形，不能据此推断模型在受阻样本上依赖相同特征。

数据与实现　results/tinyworld/push_attention.csv · ewm/network.py · experiments/tinyworld.py



<!-- PDF 31 -->
**实验 21**

### 重复训练与新增交互的样本利用效率

多头模型已对第二格分配一定权重，但仍漏判约半数推动。为区分优化不足与交互样本不足，本实验固定网络和训练地图，在相近的更新预算下比较重复训练已有记录与增加新交互的效果。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="88" viewBox="0 0 660 88" role="img" aria-label="实验 21 · 图解　控制更新总量，比较重复使用旧记录和扩大单图交互样本的影响。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 21 · 图解　控制更新总量，比较重复使用旧记录和扩大单图交互样本的影响。</title><text x="50" y="27" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:700">短轨迹</text><rect x="108" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="195" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">2,000 条经验</text><path d="M283 22 L293 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="295" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="382" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">重复 300 轮</text><path d="M470 22 L480 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="482" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="569" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">4,800 次更新</text><text x="50" y="71" fill="#416895" text-anchor="middle" style="font-size:14px;font-weight:700">长轨迹</text><rect x="108" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="195" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">20,000 条经验</text><path d="M283 66 L293 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="295" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="382" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">重复 30 轮</text><path d="M470 66 L480 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="482" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="569" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">4,710 次更新</text></svg>

<figcaption><b>实验 21 · 图解</b>　控制更新总量，比较重复使用旧记录和扩大单图交互样本的影响。</figcaption></figure>#### 近似等更新次数下的经验量对照

固定第 2 关、5×5 输入与四头网络。短轨迹组使用 2,000 条经验训练 300 轮，长轨迹组使用 20,000 条经验训练 30 轮。保留每轮最后一个不完整批次，两组分别更新 4,800 次与 4,710 次。

两组均使用固定的 89 关测试集，按种子报告末轮结果。除总体准确率外，分别统计实际推动与接触箱体后未移动的识别结果，以检验偏向静止的预测是否掩盖了推动漏判。


<table><thead><tr><th>种子</th><th>经验数</th><th>变化类型</th><th>训练准确率</th><th>测试准确率</th><th>推动命中</th><th>顶箱未动</th></tr></thead><tbody><tr><td>42</td><td>2,000</td><td>15</td><td>100.00%</td><td>93.51%</td><td>269</td><td>557</td></tr><tr><td>42</td><td>20,000</td><td>15</td><td>100.00%</td><td>97.12%</td><td>415</td><td>683</td></tr><tr><td>43</td><td>2,000</td><td>15</td><td>100.00%</td><td>95.10%</td><td>291</td><td>481</td></tr><tr><td>43</td><td>20,000</td><td>15</td><td>98.00%</td><td>94.94%</td><td>165</td><td>626</td></tr><tr><td>44</td><td>2,000</td><td>15</td><td>100.00%</td><td>95.10%</td><td>307</td><td>562</td></tr><tr><td>44</td><td>20,000</td><td>15</td><td>100.00%</td><td>97.04%</td><td>433</td><td>685</td></tr></tbody></table>

#### 新增交互收益的跨种子差异

交互量由 2,000 步增至 20,000 步后，种子 42 的推动命中数由 269 增至 415，种子 44 由 307 增至 433，种子 43 则由 291 降至 165。延长单图轨迹改变了事件频率与局部组合，却未带来稳定的跨图收益。

训练误差描述模型对既有记录的拟合程度。对于训练词表未包含的差分类别，即使训练误差接近零，分类器仍缺少相应的输出项。

> 两组优化更新次数接近但未完全相等。结果保留各次运行记录，未经最优轮次筛选。

数据与实现　experiments/tiny_long.py · results/tinyworld/long.json



<!-- PDF 32 -->
**实验 22**

### 固定交互预算下的训练地图多样性效应

单图交互量增加后，箱体仍可能集中于少数边界位置，限制局部布局的多样性。为控制交互总量，本实验将十万步预算分别用于单关采样与十关分散采样，比较两种分配方式的跨图预测性能。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="88" viewBox="0 0 660 88" role="img" aria-label="实验 22 · 图解　两组均采集十万步，按分段匹配动作流种子，并在同一组留出关卡上评价。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 22 · 图解　两组均采集十万步，按分段匹配动作流种子，并在同一组留出关卡上评价。</title><text x="50" y="27" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:700">单图组</text><rect x="108" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="195" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">第 2 关</text><path d="M283 22 L293 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="295" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="382" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">10 段 × 1 万步</text><path d="M470 22 L480 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="482" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="569" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">80 关共同测试集</text><text x="50" y="71" fill="#416895" text-anchor="middle" style="font-size:14px;font-weight:700">十图组</text><rect x="108" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="195" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">10 个不同布局</text><path d="M283 66 L293 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="295" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="382" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">每关 1 万步</text><path d="M470 66 L480 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="482" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="569" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">80 关共同测试集</text></svg>

<figcaption><b>实验 22 · 图解</b>　两组均采集十万步，按分段匹配动作流种子，并在同一组留出关卡上评价。</figcaption></figure>#### 配对动作流与共同留出集设计

单图组在第 2 关分十段随机采集，每段一万步。十图组依据 2 + 9j 选关，j 从 0 至 9，每关采集一万步。对应分段采用相同的动作流种子 10000+j。测试排除十张训练地图，两组均在其余 80 关各执行 128 步。

四头网络训练 30 轮，批量 512，学习率由 0.004 余弦退火至 0.0001。两组分别依据实际经验构建差分词表。为控制输出类别缺失的影响，另在两个词表均可表达的 10,163 个样本上计算准确率。


<table><thead><tr><th>地图数</th><th>种子</th><th>总体 / 10,240</th><th>推动 / 429</th><th>顶箱未动 / 643</th><th>共同词表命中率</th></tr></thead><tbody><tr><td>1</td><td>42</td><td>97.92%</td><td>413</td><td>632</td><td>98.66%</td></tr><tr><td>1</td><td>43</td><td>97.00%</td><td>410</td><td>625</td><td>97.74%</td></tr><tr><td>1</td><td>44</td><td>96.59%</td><td>396</td><td>629</td><td>97.32%</td></tr><tr><td>10</td><td>42</td><td>99.42%</td><td>420</td><td>630</td><td>99.52%</td></tr><tr><td>10</td><td>43</td><td>99.80%</td><td>425</td><td>643</td><td>99.82%</td></tr><tr><td>10</td><td>44</td><td>99.58%</td><td>413</td><td>638</td><td>99.63%</td></tr></tbody></table>


<table><thead><tr><th>训练来源</th><th>效果类别</th><th>测试词表外</th><th>实际训练推动</th><th>训练顶箱未动</th></tr></thead><tbody><tr><td>单图</td><td>15</td><td>77</td><td>3,177</td><td>7,402</td></tr><tr><td>十图</td><td>38</td><td>1</td><td>3,729</td><td>5,462</td></tr></tbody></table>

#### 共同效果词表下的多地图训练收益

十图组在三次训练中的总体准确率均高于单图组。将评价范围限制在共同词表后，十图组仍保持领先，说明词表扩张只能解释部分增益。十图组同时获得了更多真实推动，训练事件频率的改变也可能影响结果。

> 训练地图数量、局部布局与事件比例共同变化，难以分离各因素的独立贡献。后续推演沿用十图数据。

数据与实现　experiments/tiny_collect.py · experiments/tiny_maps.py · results/tinyworld/maps.json




## 7　多步推演与空间记忆

<!-- PDF 33 -->
**实验 23**

### 两步直接预测与单步递归推演的对照

多图采样改善了单步预测，但连续动作会改变后续判断所依赖的局部状态。以连续两次向右为例，首次推动会同时改变箱体与智能体的位置。本实验比较直接预测两步净变化和依据预测中间状态递归推演的跨图表现。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="88" viewBox="0 0 660 88" role="img" aria-label="实验 23 · 图解　直接预测与递归推演的计算路径。递归分支仅使用自身生成的中间画面。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 23 · 图解　直接预测与递归推演的计算路径。递归分支仅使用自身生成的中间画面。</title><text x="50" y="27" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:700">直接两步</text><rect x="108" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="195" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">初态与动作对</text><path d="M283 22 L293 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="295" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="382" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">预测两步净差分</text><path d="M470 22 L480 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="482" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="569" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">终态准确率 93.68%</text><text x="50" y="71" fill="#416895" text-anchor="middle" style="font-size:14px;font-weight:700">单步递归</text><rect x="108" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="195" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">初态与动作一</text><path d="M283 66 L293 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="295" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="382" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">预测中间态＋动作二</text><path d="M470 66 L480 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="482" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="569" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">终态准确率 99.90%</text></svg>

<figcaption><b>实验 23 · 图解</b>　直接预测与递归推演的计算路径。递归分支仅使用自身生成的中间画面。</figcaption></figure>#### 统一终态判据下的两步预测协议

将 5×5 四头模型迁移至 7×7，复制中心位置权重及可对应的输出行。两种方法均由相同种子的十图单步模型初始化。单步模型保留四个控制与 38 类变化。直接模型将动作对编码为 4a+b，以 qₐ+0.35qᵦ 初始化 16 个嵌入，词表扩展至 182 类。训练集包含 100,000 条单步记录，剔除跨重置序列后获得 99,210 个动作对。训练 30 轮，批量 512，学习率由 0.001 余弦退火至 0.00005。

递归推演首先将预测差分叠加至初始画面。依据训练中连续帧重叠区可唯一配准的记录，估计各变化最常见的视角位移，据此平移预测画面并用零填充未知区域。第二步差分经逆向平移后累加至起始坐标系。两种方法均要求 7×7 终态的全部通道精确一致。


<table><thead><tr><th>网络种子</th><th>测试动作对</th><th>直接命中</th><th>递归命中</th><th>递归两帧均对</th><th>差值 / 点</th></tr></thead><tbody><tr><td>42</td><td>10160</td><td>9635</td><td>10134</td><td>10132</td><td>4.911</td></tr><tr><td>43</td><td>10160</td><td>9484</td><td>10158</td><td>10158</td><td>6.634</td></tr><tr><td>44</td><td>10160</td><td>9435</td><td>10158</td><td>10158</td><td>7.116</td></tr></tbody></table>

#### 递归推演在留出地图上的一致性优势

直接预测与递归推演的平均准确率分别为 93.68% 和 99.90%。按关卡汇总三个种子的命中数后，递归方法在全部 80 张留出地图上均占优。因此，总体差异并非由少数高频地图主导。

> 递归方法执行两次网络计算并显式维护中间状态，预训练也偏向单步预测。现有比较尚无法分离上述因素与时间尺度的影响。

数据与实现　experiments/tiny_chains.py · tiny_rollout.py · ewm/rollout.py · paper/ieee/exhibits.py



<!-- PDF 34 -->
**实验 24**

### 输入重复与输出词表覆盖对预测误差的影响

直接分类器无法输出训练词表以外的净变化。为估计这一限制对两步性能差距的贡献，本实验分别核查完整输入的重复情况与真实输出的词表覆盖情况，并在已知输出子集上重新比较两种方法。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="88" viewBox="0 0 660 88" role="img" aria-label="实验 24 · 图解　对同一批 10,160 个动作对分别核验输入与输出。两行的计数不可相加。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 24 · 图解　对同一批 10,160 个动作对分别核验输入与输出。两行的计数不可相加。</title><text x="50" y="27" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:700">输入索引</text><rect x="108" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="195" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">初态及有序动作对</text><rect x="295" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="382" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">2 个已见</text><rect x="482" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="569" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">10,158 个未见</text><text x="50" y="71" fill="#416895" text-anchor="middle" style="font-size:14px;font-weight:700">输出索引</text><rect x="108" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="195" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">有符号终态差分</text><rect x="295" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="382" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">10,153 个已见</text><rect x="482" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="569" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">7 个未见</text></svg>

<figcaption><b>实验 24 · 图解</b>　对同一批 10,160 个动作对分别核验输入与输出。两行的计数不可相加。</figcaption></figure>#### 训练输入与目标差分的独立核查

输入键由初始 7×7 RGB 数组的原始字节与有序动作对构成，任一像素或动作不同即判为不同输入。输出键为终态与初态的有符号差分，与直接分类器的 182 个词条精确匹配。分别统计含推动、连续推动、已见与未见变化，各子集可重叠。

从第 30 轮预测文件解码直接预测结果，从递归缓存提取终态画面，逐像素核对目标。分别计算三个种子的命中比例，再估计种子间样本标准差，并通过程序断言核对回放总数。


<table><thead><tr><th>子集</th><th>动作对</th><th>直接预测 / %</th><th>递归预测 / %</th></tr></thead><tbody><tr><td>全部</td><td>10,160</td><td>93.68 ± 1.03</td><td>99.90 ± 0.14</td></tr><tr><td>至少推动一次</td><td>766</td><td>63.19 ± 6.44</td><td>99.70 ± 0.08</td></tr><tr><td>两次均推动</td><td>83</td><td>54.62 ± 3.68</td><td>98.80 ± 0.00</td></tr><tr><td>已见净变化</td><td>10,153</td><td>93.75 ± 1.03</td><td>99.92 ± 0.13</td></tr><tr><td>未见净变化</td><td>7</td><td>0.00 ± 0.00</td><td>66.67 ± 8.25</td></tr><tr><td>已见变化且推动</td><td>759</td><td>63.77 ± 6.50</td><td>100.00 ± 0.00</td></tr><tr><td>完整输入未见</td><td>10,158</td><td>93.68 ± 1.03</td><td>99.90 ± 0.14</td></tr></tbody></table>

#### 已见净变化的选择误差

共有 10,158 个完整输入未在训练中出现，真实输出超出直接模型词表的样本仅有 7 个。即使这 7 个样本全部改判正确，总体增幅也不超过 0.069 个百分点。在已知净变化上，两种方法的差距仍为 6.17 个百分点，表明主要误差发生在已有结果的选择过程中。

进一步限定至 759 对已见推动样本，递归模型在三次训练中均全部命中，直接模型平均准确率为 63.77%。这一差异支持显式中间状态有助于组合单步经验的解释。

> 未见完整输入仍可能包含重复的局部结构。仅凭 7 个词表外案例不足以判断模型对新机制的组合能力。

数据与实现　paper/ieee/exhibits.py · out/tinyworld/chains7/2_42/experience.npz · results/tinyworld/rollout7.json



<!-- PDF 35 -->
**实验 25**

### 多步推演中的终态误差与路径误差

两步推演只需将预测状态回传一次。随着序列延长，早期位移误差可能改变后续观测的空间参照。本实验从同一组起点逐步延长预测时域，联合考察终态准确率与整段轨迹的一致性。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="115" viewBox="0 0 660 115" role="img" aria-label="实验 25 · 图解　评分示例。两条轨迹在第五步均与真值一致，但均未满足全路径正确的要求。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 25 · 图解　评分示例。两条轨迹在第五步均与真值一致，但均未满足全路径正确的要求。</title><text x="140" y="18" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">第 1 步</text><rect x="110" y="29" width="60" height="30" rx="4" fill="#daf0eb" stroke="none"></rect><text x="140" y="49" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:400">一致</text><path d="M172 44 L197 44" stroke="#506777" stroke-width="1.3" fill="none"></path><path d="M197 44 L191.7930849219341 46.98128082706242" stroke="#506777" stroke-width="1.3" fill="none"></path><path d="M197 44 L191.7930849219341 41.01871917293758" stroke="#506777" stroke-width="1.3" fill="none"></path><rect x="110" y="72" width="60" height="30" rx="4" fill="#fbe6d7" stroke="none"></rect><text x="140" y="92" fill="#b34c21" text-anchor="middle" style="font-size:14px;font-weight:400">偏差</text><path d="M172 87 L197 87" stroke="#506777" stroke-width="1.3" fill="none"></path><path d="M197 87 L191.7930849219341 89.98128082706242" stroke="#506777" stroke-width="1.3" fill="none"></path><path d="M197 87 L191.7930849219341 84.01871917293758" stroke="#506777" stroke-width="1.3" fill="none"></path><text x="231" y="18" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">第 2 步</text><rect x="201" y="29" width="60" height="30" rx="4" fill="#fbe6d7" stroke="none"></rect><text x="231" y="49" fill="#b34c21" text-anchor="middle" style="font-size:14px;font-weight:400">偏差</text><path d="M263 44 L288 44" stroke="#506777" stroke-width="1.3" fill="none"></path><path d="M288 44 L282.7930849219341 46.98128082706242" stroke="#506777" stroke-width="1.3" fill="none"></path><path d="M288 44 L282.7930849219341 41.01871917293758" stroke="#506777" stroke-width="1.3" fill="none"></path><rect x="201" y="72" width="60" height="30" rx="4" fill="#fbe6d7" stroke="none"></rect><text x="231" y="92" fill="#b34c21" text-anchor="middle" style="font-size:14px;font-weight:400">偏差</text><path d="M263 87 L288 87" stroke="#506777" stroke-width="1.3" fill="none"></path><path d="M288 87 L282.7930849219341 89.98128082706242" stroke="#506777" stroke-width="1.3" fill="none"></path><path d="M288 87 L282.7930849219341 84.01871917293758" stroke="#506777" stroke-width="1.3" fill="none"></path><text x="322" y="18" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">第 3 步</text><rect x="292" y="29" width="60" height="30" rx="4" fill="#daf0eb" stroke="none"></rect><text x="322" y="49" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:400">一致</text><path d="M354 44 L379 44" stroke="#506777" stroke-width="1.3" fill="none"></path><path d="M379 44 L373.7930849219341 46.98128082706242" stroke="#506777" stroke-width="1.3" fill="none"></path><path d="M379 44 L373.7930849219341 41.01871917293758" stroke="#506777" stroke-width="1.3" fill="none"></path><rect x="292" y="72" width="60" height="30" rx="4" fill="#fbe6d7" stroke="none"></rect><text x="322" y="92" fill="#b34c21" text-anchor="middle" style="font-size:14px;font-weight:400">偏差</text><path d="M354 87 L379 87" stroke="#506777" stroke-width="1.3" fill="none"></path><path d="M379 87 L373.7930849219341 89.98128082706242" stroke="#506777" stroke-width="1.3" fill="none"></path><path d="M379 87 L373.7930849219341 84.01871917293758" stroke="#506777" stroke-width="1.3" fill="none"></path><text x="413" y="18" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">第 4 步</text><rect x="383" y="29" width="60" height="30" rx="4" fill="#daf0eb" stroke="none"></rect><text x="413" y="49" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:400">一致</text><path d="M445 44 L470 44" stroke="#506777" stroke-width="1.3" fill="none"></path><path d="M470 44 L464.7930849219341 46.98128082706242" stroke="#506777" stroke-width="1.3" fill="none"></path><path d="M470 44 L464.7930849219341 41.01871917293758" stroke="#506777" stroke-width="1.3" fill="none"></path><rect x="383" y="72" width="60" height="30" rx="4" fill="#fbe6d7" stroke="none"></rect><text x="413" y="92" fill="#b34c21" text-anchor="middle" style="font-size:14px;font-weight:400">偏差</text><path d="M445 87 L470 87" stroke="#506777" stroke-width="1.3" fill="none"></path><path d="M470 87 L464.7930849219341 89.98128082706242" stroke="#506777" stroke-width="1.3" fill="none"></path><path d="M470 87 L464.7930849219341 84.01871917293758" stroke="#506777" stroke-width="1.3" fill="none"></path><text x="504" y="18" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">第 5 步</text><rect x="474" y="29" width="60" height="30" rx="4" fill="#daf0eb" stroke="none"></rect><text x="504" y="49" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:400">一致</text><rect x="474" y="72" width="60" height="30" rx="4" fill="#daf0eb" stroke="none"></rect><text x="504" y="92" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:400">一致</text><text x="47" y="49" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">序列甲</text><text x="47" y="92" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">序列乙</text><text x="604" y="49" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:700">终态正确</text><text x="604" y="92" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:700">终态正确</text></svg>

<figcaption><b>实验 25 · 图解</b>　评分示例。两条轨迹在第五步均与真值一致，但均未满足全路径正确的要求。</figcaption></figure>#### 相同起点下的多步轨迹评测

在 80 张留出地图各自的 128 步测试流中提取不跨重置边界的连续五步窗口。按关卡编号与步号对齐既有两步记录，核对初始画面、前两个动作及相应的内部推演结果，共保留 9,920 个窗口。初始记忆与网络输入均为 7×7，推演期间不输入真实中间帧。

终态指标要求当前步的中心区域准确，路径指标要求截至当前步的所有预测均准确。含推动子集由截至当前步至少发生一次推动的窗口构成。此前各步均正确时出现的错误计为首次失败。


<table><thead><tr><th>步长</th><th>终态准确</th><th>全路径准确</th><th>含推窗口数</th><th>含推终态准确</th><th>平均首次失败</th></tr></thead><tbody><tr><td>1</td><td>99.94%</td><td>99.94%</td><td>416</td><td>99.76%</td><td>6.0</td></tr><tr><td>2</td><td>99.90%</td><td>99.89%</td><td>748</td><td>99.69%</td><td>4.7</td></tr><tr><td>3</td><td>99.69%</td><td>99.67%</td><td>1053</td><td>97.94%</td><td>21.7</td></tr><tr><td>4</td><td>99.18%</td><td>99.16%</td><td>1312</td><td>95.73%</td><td>50.7</td></tr><tr><td>5</td><td>98.34%</td><td>98.31%</td><td>1557</td><td>92.98%</td><td>84.7</td></tr></tbody></table>

<svg viewBox="0 0 645 211" role="img"><path d="M50 169.0H613" stroke="#d7dfe6"></path><text x="42" y="173.0" text-anchor="end">88</text><path d="M50 135.5H613" stroke="#d7dfe6"></path><text x="42" y="139.5" text-anchor="end">91</text><path d="M50 102.0H613" stroke="#d7dfe6"></path><text x="42" y="106.0" text-anchor="end">94</text><path d="M50 68.5H613" stroke="#d7dfe6"></path><text x="42" y="72.5" text-anchor="end">97</text><path d="M50 35.0H613" stroke="#d7dfe6"></path><text x="42" y="39.0" text-anchor="end">100</text><text x="53.0" y="192" text-anchor="middle">1</text><text x="190.75" y="192" text-anchor="middle">2</text><text x="328.5" y="192" text-anchor="middle">3</text><text x="466.25" y="192" text-anchor="middle">4</text><text x="604.0" y="192" text-anchor="middle">5</text><text x="55" y="19" fill="#007673" font-weight="bold">━ 终态</text><polyline points="53.0,35.67540322580646 190.75,36.12567204301067 328.5,38.48958333333334 466.25,44.11794354838706 604.0,53.53606630824369" fill="none" stroke="#007673" stroke-width="2.4"></polyline><circle cx="53.0" cy="35.67540322580646" r="3" fill="#007673"></circle><circle cx="190.75" cy="36.12567204301067" r="3" fill="#007673"></circle><circle cx="328.5" cy="38.48958333333334" r="3" fill="#007673"></circle><circle cx="466.25" cy="44.11794354838706" r="3" fill="#007673"></circle><circle cx="604.0" cy="53.53606630824369" r="3" fill="#007673"></circle><text x="200" y="19" fill="#c2582a" font-weight="bold">━ 全路径</text><polyline points="53.0,35.67540322580646 190.75,36.20071684587816 328.5,38.639672939067964 466.25,44.34307795698932 604.0,53.87376792114708" fill="none" stroke="#c2582a" stroke-width="2.4"></polyline><circle cx="53.0" cy="35.67540322580646" r="3" fill="#c2582a"></circle><circle cx="190.75" cy="36.20071684587816" r="3" fill="#c2582a"></circle><circle cx="328.5" cy="38.639672939067964" r="3" fill="#c2582a"></circle><circle cx="466.25" cy="44.34307795698932" r="3" fill="#c2582a"></circle><circle cx="604.0" cy="53.87376792114708" r="3" fill="#c2582a"></circle><text x="345" y="19" fill="#344d92" font-weight="bold">━ 含推动的终态</text><polyline points="53.0,37.68429487179483 190.75,38.483363042186596 328.5,57.976680384087885 466.25,82.66260162601623 604.0,113.4129023050024" fill="none" stroke="#344d92" stroke-width="2.4"></polyline><circle cx="53.0" cy="37.68429487179483" r="3" fill="#344d92"></circle><circle cx="190.75" cy="38.483363042186596" r="3" fill="#344d92"></circle><circle cx="328.5" cy="57.976680384087885" r="3" fill="#344d92"></circle><circle cx="466.25" cy="82.66260162601623" r="3" fill="#344d92"></circle><circle cx="604.0" cy="113.4129023050024" r="3" fill="#344d92"></circle></svg>

#### 终点命中与路径一致性的差异

总体终态准确率由一步的 99.94% 降至五步的 98.34%，包含推动的窗口降幅更大。部分轨迹在中间状态发生偏差后重新达到正确终态，因此单独评价终点会低估推演过程中的错误。

> 各步均采用可连续执行五次动作的起点。包含推动的样本集合随步长变化，其逐步差异也受样本构成影响。

数据与实现　experiments/tiny_horizons.py · results/tinyworld/horizons.json



<!-- PDF 36 -->
**实验 26**

### 初始空间记忆范围对多步预测的影响

长序列预测误差可能来自先前状态的估计偏差，也可能源于后续动作所需的区域超出初始视野。本实验保持预测模型不变，仅调整出发时可用的空间范围，以估计初始信息不足对递归推演的影响。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="124" viewBox="0 0 660 124" role="img" aria-label="实验 26 · 图解　初始可见范围示意。浅色外圈为未知区域，网络每步仍读取 7×7。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 26 · 图解　初始可见范围示意。浅色外圈为未知区域，网络每步仍读取 7×7。</title><text x="110.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">初始记忆 5×5</text><rect x="73.0" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="81.44444444444444" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="89.88888888888889" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="98.33333333333333" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="106.77777777777777" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="115.22222222222223" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="123.66666666666667" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="132.11111111111111" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="140.55555555555554" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="81.44444444444444" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="89.88888888888889" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="98.33333333333333" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="106.77777777777777" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="115.22222222222223" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="123.66666666666667" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="132.11111111111111" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="140.55555555555554" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="81.44444444444444" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="89.88888888888889" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="98.33333333333333" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="106.77777777777777" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="115.22222222222223" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="123.66666666666667" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="132.11111111111111" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="140.55555555555554" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="81.44444444444444" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="89.88888888888889" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="98.33333333333333" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="106.77777777777777" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="115.22222222222223" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="123.66666666666667" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="132.11111111111111" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="140.55555555555554" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="81.44444444444444" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="89.88888888888889" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="98.33333333333333" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="106.77777777777777" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="110.0" cy="62.0" r="2.8711111111111114" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="115.22222222222223" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="123.66666666666667" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="132.11111111111111" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="140.55555555555554" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="81.44444444444444" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="89.88888888888889" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="98.33333333333333" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="106.77777777777777" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="115.22222222222223" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="123.66666666666667" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="132.11111111111111" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="140.55555555555554" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="81.44444444444444" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="89.88888888888889" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="98.33333333333333" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="106.77777777777777" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="115.22222222222223" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="123.66666666666667" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="132.11111111111111" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="140.55555555555554" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="81.44444444444444" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="89.88888888888889" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="98.33333333333333" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="106.77777777777777" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="115.22222222222223" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="123.66666666666667" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="132.11111111111111" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="140.55555555555554" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="73.0" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="81.44444444444444" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="89.88888888888889" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="98.33333333333333" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="106.77777777777777" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="115.22222222222223" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="123.66666666666667" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="132.11111111111111" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="140.55555555555554" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="110.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">初始窗口需补零</text><path d="M220.0 12 L220.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="330.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">初始记忆 7×7</text><rect x="293.0" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="301.44444444444446" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="309.8888888888889" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="318.3333333333333" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="326.77777777777777" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="335.22222222222223" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="343.6666666666667" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="352.1111111111111" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="360.55555555555554" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="301.44444444444446" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="309.8888888888889" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="318.3333333333333" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="326.77777777777777" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="335.22222222222223" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="343.6666666666667" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="352.1111111111111" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="360.55555555555554" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="301.44444444444446" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="309.8888888888889" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="318.3333333333333" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="326.77777777777777" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="335.22222222222223" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="343.6666666666667" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="352.1111111111111" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="360.55555555555554" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="301.44444444444446" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="309.8888888888889" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="318.3333333333333" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="326.77777777777777" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="335.22222222222223" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="343.6666666666667" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="352.1111111111111" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="360.55555555555554" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="301.44444444444446" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="309.8888888888889" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="318.3333333333333" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="326.77777777777777" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="330.0" cy="62.0" r="2.8711111111111114" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="335.22222222222223" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="343.6666666666667" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="352.1111111111111" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="360.55555555555554" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="301.44444444444446" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="309.8888888888889" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="318.3333333333333" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="326.77777777777777" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="335.22222222222223" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="343.6666666666667" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="352.1111111111111" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="360.55555555555554" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="301.44444444444446" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="309.8888888888889" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="318.3333333333333" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="326.77777777777777" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="335.22222222222223" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="343.6666666666667" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="352.1111111111111" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="360.55555555555554" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="301.44444444444446" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="309.8888888888889" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="318.3333333333333" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="326.77777777777777" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="335.22222222222223" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="343.6666666666667" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="352.1111111111111" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="360.55555555555554" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="293.0" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="301.44444444444446" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="309.8888888888889" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="318.3333333333333" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="326.77777777777777" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="335.22222222222223" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="343.6666666666667" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="352.1111111111111" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="360.55555555555554" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="330.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">与网络窗口等宽</text><path d="M440.0 12 L440.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="550.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">初始记忆 9×9</text><rect x="513.0" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="521.4444444444445" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="529.8888888888889" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="538.3333333333334" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="546.7777777777778" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="555.2222222222222" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="563.6666666666666" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="572.1111111111111" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="580.5555555555555" y="25.0" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="513.0" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="521.4444444444445" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="529.8888888888889" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="538.3333333333334" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="546.7777777777778" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="555.2222222222222" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="563.6666666666666" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="572.1111111111111" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="580.5555555555555" y="33.44444444444444" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="513.0" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="521.4444444444445" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="529.8888888888889" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="538.3333333333334" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="546.7777777777778" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="555.2222222222222" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="563.6666666666666" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="572.1111111111111" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="580.5555555555555" y="41.888888888888886" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="513.0" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="521.4444444444445" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="529.8888888888889" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="538.3333333333334" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="546.7777777777778" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="555.2222222222222" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="563.6666666666666" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="572.1111111111111" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="580.5555555555555" y="50.33333333333333" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="513.0" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="521.4444444444445" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="529.8888888888889" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="538.3333333333334" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="546.7777777777778" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="550.0" cy="62.0" r="2.8711111111111114" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="555.2222222222222" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="563.6666666666666" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="572.1111111111111" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="580.5555555555555" y="58.77777777777778" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="513.0" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="521.4444444444445" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="529.8888888888889" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="538.3333333333334" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="546.7777777777778" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="555.2222222222222" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="563.6666666666666" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="572.1111111111111" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="580.5555555555555" y="67.22222222222223" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="513.0" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="521.4444444444445" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="529.8888888888889" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="538.3333333333334" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="546.7777777777778" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="555.2222222222222" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="563.6666666666666" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="572.1111111111111" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="580.5555555555555" y="75.66666666666667" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="513.0" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="521.4444444444445" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="529.8888888888889" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="538.3333333333334" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="546.7777777777778" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="555.2222222222222" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="563.6666666666666" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="572.1111111111111" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="580.5555555555555" y="84.11111111111111" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="513.0" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="521.4444444444445" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="529.8888888888889" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="538.3333333333334" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="546.7777777777778" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="555.2222222222222" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="563.6666666666666" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="572.1111111111111" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="580.5555555555555" y="92.55555555555556" width="6.444444444444445" height="6.444444444444445" rx="1.5" fill="#77c8b9" stroke="none"></rect><text x="550.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">可读取额外背景</text></svg>

<figcaption><b>实验 26 · 图解</b>　初始可见范围示意。浅色外圈为未知区域，网络每步仍读取 7×7。</figcaption></figure>#### 固定网络输入下的初始记忆宽度控制

将边长为 5、7、9、11、13 的初始 RGB 画面分别置于统一缓冲区中心。每步以预测位置为中心裁剪 7×7 窗口，输入同一四头网络。初始观测以外的区域填零。缓冲区仅写入预测变化，推演期间不从模拟器补充观测。

各组统一评价起始坐标系下中央 7×7 区域的累积视觉差分。预测位置偏离原点后，更大的初始记忆可为后续裁剪提供额外背景。表中按初始记忆宽度分行，按预测步数分列。


<table><thead><tr><th>宽度</th><th>一步</th><th>两步</th><th>三步</th><th>四步</th><th>五步</th></tr></thead><tbody><tr><td>5</td><td>99.94%</td><td>98.52%</td><td>95.93%</td><td>92.48%</td><td>88.82%</td></tr><tr><td>7</td><td>99.94%</td><td>99.90%</td><td>99.69%</td><td>99.18%</td><td>98.34%</td></tr><tr><td>9</td><td>99.94%</td><td>99.89%</td><td>99.85%</td><td>99.77%</td><td>99.66%</td></tr><tr><td>11</td><td>99.94%</td><td>99.89%</td><td>99.85%</td><td>99.81%</td><td>99.77%</td></tr><tr><td>13</td><td>99.94%</td><td>99.89%</td><td>99.85%</td><td>99.81%</td><td>99.77%</td></tr></tbody></table>

<svg viewBox="0 0 645 211" role="img"><path d="M50 169.0H613" stroke="#d7dfe6"></path><text x="42" y="173.0" text-anchor="end">88</text><path d="M50 135.5H613" stroke="#d7dfe6"></path><text x="42" y="139.5" text-anchor="end">91</text><path d="M50 102.0H613" stroke="#d7dfe6"></path><text x="42" y="106.0" text-anchor="end">94</text><path d="M50 68.5H613" stroke="#d7dfe6"></path><text x="42" y="72.5" text-anchor="end">97</text><path d="M50 35.0H613" stroke="#d7dfe6"></path><text x="42" y="39.0" text-anchor="end">100</text><text x="53.0" y="192" text-anchor="middle">1</text><text x="190.75" y="192" text-anchor="middle">2</text><text x="328.5" y="192" text-anchor="middle">3</text><text x="466.25" y="192" text-anchor="middle">4</text><text x="604.0" y="192" text-anchor="middle">5</text><text x="55" y="19" fill="#007673" font-weight="bold">━ 记忆 5×5</text><polyline points="53.0,35.63788082437267 190.75,51.47233422939077 328.5,80.47715053763447 466.25,118.93761200716844 604.0,159.79950716845875" fill="none" stroke="#007673" stroke-width="2.4"></polyline><circle cx="53.0" cy="35.63788082437267" r="3" fill="#007673"></circle><circle cx="190.75" cy="51.47233422939077" r="3" fill="#007673"></circle><circle cx="328.5" cy="80.47715053763447" r="3" fill="#007673"></circle><circle cx="466.25" cy="118.93761200716844" r="3" fill="#007673"></circle><circle cx="604.0" cy="159.79950716845875" r="3" fill="#007673"></circle><text x="200" y="19" fill="#c2582a" font-weight="bold">━ 记忆 7×7</text><polyline points="53.0,35.67540322580646 190.75,36.12567204301084 328.5,38.48958333333334 466.25,44.11794354838706 604.0,53.53606630824369" fill="none" stroke="#c2582a" stroke-width="2.4"></polyline><circle cx="53.0" cy="35.67540322580646" r="3" fill="#c2582a"></circle><circle cx="190.75" cy="36.12567204301084" r="3" fill="#c2582a"></circle><circle cx="328.5" cy="38.48958333333334" r="3" fill="#c2582a"></circle><circle cx="466.25" cy="44.11794354838706" r="3" fill="#c2582a"></circle><circle cx="604.0" cy="53.53606630824369" r="3" fill="#c2582a"></circle><text x="345" y="19" fill="#344d92" font-weight="bold">━ 记忆 9×9</text><polyline points="53.0,35.67540322580646 190.75,36.20071684587816 328.5,36.650985663082366 466.25,37.51400089605744 604.0,38.827284946236574" fill="none" stroke="#344d92" stroke-width="2.4"></polyline><circle cx="53.0" cy="35.67540322580646" r="3" fill="#344d92"></circle><circle cx="190.75" cy="36.20071684587816" r="3" fill="#344d92"></circle><circle cx="328.5" cy="36.650985663082366" r="3" fill="#344d92"></circle><circle cx="466.25" cy="37.51400089605744" r="3" fill="#344d92"></circle><circle cx="604.0" cy="38.827284946236574" r="3" fill="#344d92"></circle><text x="490" y="19" fill="#914971" font-weight="bold">━ 记忆 13×13</text><polyline points="53.0,35.67540322580646 190.75,36.20071684587816 328.5,36.650985663082366 466.25,37.10125448028671 604.0,37.551523297490945" fill="none" stroke="#914971" stroke-width="2.4"></polyline><circle cx="53.0" cy="35.67540322580646" r="3" fill="#914971"></circle><circle cx="190.75" cy="36.20071684587816" r="3" fill="#914971"></circle><circle cx="328.5" cy="36.650985663082366" r="3" fill="#914971"></circle><circle cx="466.25" cy="37.10125448028671" r="3" fill="#914971"></circle><circle cx="604.0" cy="37.551523297490945" r="3" fill="#914971"></circle></svg>

#### 记忆范围对长期误差的影响

扩大初始记忆后，第一步准确率变化很小，第五步准确率则由 88.82% 提高至 99.77%。宽度为 11 和 13 时，本批样本的中央区域指标相同。模型参数保持不变时，补充初始背景信息已能显著减少后期误差。

> 5×5 初始记忆小于网络窗口，零填充可能与真实黑色混淆。中央区域评分可能遗漏远离中心的误差。

数据与实现　experiments/tiny_width.py · ewm/rollout.py · results/tinyworld/memory_width.json



<!-- PDF 37 -->
**实验 27**

### 碰撞频率对五步预测准确率的影响

初始记忆仅为 5×5 时，五步终态准确率仍接近九成。连续受阻可能减少状态变化，从而抬高总体指标。本实验按实际运动轨迹分层，比较持续移动、连续受阻及越出初始视野时的预测表现。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="104" viewBox="0 0 660 104" role="img" aria-label="实验 27 · 图解　5×5 初始记忆下，运动模式不同的五步窗口具有明显不同的终态准确率。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 27 · 图解　5×5 初始记忆下，运动模式不同的五步窗口具有明显不同的终态准确率。</title><text x="151" y="22.333333333333332" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">末三步均撞墙</text><rect x="168" y="10.333333333333332" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="10.333333333333332" width="372.4125" height="14" rx="1" fill="#416895" stroke="none"></rect><text x="556" y="22.333333333333332" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">99.31%</text><text x="151" y="57.0" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">每步均移动</text><rect x="168" y="45.0" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="45.0" width="294.825" height="14" rx="1" fill="#00766f" stroke="none"></rect><text x="556" y="57.0" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">78.62%</text><text x="151" y="91.66666666666667" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">越出初始区域</text><rect x="168" y="79.66666666666667" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="79.66666666666667" width="3.0375" height="14" rx="1" fill="#b34c21" stroke="none"></rect><text x="556" y="91.66666666666667" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">0.81%</text></svg>

<figcaption><b>实验 27 · 图解</b>　5×5 初始记忆下，运动模式不同的五步窗口具有明显不同的终态准确率。</figcaption></figure>#### 按运动状态对轨迹分层

依据引擎记录的实际结果，将五步窗口划分为每步均移动、末三步均撞墙、末三步均静止及越出初始方形区域等子集。分组信息仅在预测完成后读取，同一轨迹可归入多个子集。逐步重算累积变化，真实碰撞次数由环境记录确定。

沿用原有 80 张地图的随机动作流和三个模型种子。真实移动包括步行与成功推动，真实静止包括撞墙及接触箱体后未移动。


<table><thead><tr><th>五步轨迹</th><th>数量</th><th>宽 5</th><th>宽 7</th><th>宽 9</th><th>宽 13</th></tr></thead><tbody><tr><td>全部</td><td>9920</td><td>88.82%</td><td>98.34%</td><td>99.66%</td><td>99.77%</td></tr><tr><td>大图</td><td>5952</td><td>87.77%</td><td>98.21%</td><td>99.69%</td><td>99.80%</td></tr><tr><td>每步均移动</td><td>1667</td><td>78.62%</td><td>96.26%</td><td>99.00%</td><td>99.48%</td></tr><tr><td>大图且每步均移动</td><td>1035</td><td>78.52%</td><td>96.20%</td><td>99.07%</td><td>99.55%</td></tr><tr><td>后三步均撞墙</td><td>727</td><td>99.31%</td><td>99.82%</td><td>99.77%</td><td>99.77%</td></tr><tr><td>后三步均未移动</td><td>1002</td><td>98.90%</td><td>99.87%</td><td>99.83%</td><td>99.83%</td></tr><tr><td>始终在起始5×5内</td><td>9306</td><td>94.63%</td><td>99.83%</td><td>99.79%</td><td>99.79%</td></tr><tr><td>曾离开起始5×5</td><td>614</td><td>0.81%</td><td>75.79%</td><td>97.67%</td><td>99.57%</td></tr></tbody></table>

#### 连续受阻对总体准确率的影响

在末三步均受阻的 727 个窗口中，最小记忆下的准确率为 99.31%。在五步均移动的 1,667 个窗口中，该指标仅为 78.62%。连续受阻样本的占比因而会影响总体准确率。

在越出初始方形区域的 614 个窗口中，最小记忆下的准确率仅为 0.81%，将记忆扩大至 9×9 后达到 97.67%。这一差异支持空间信息不足的解释，但原有关卡的房间尺度仍可能限制轨迹分布。

> 大图筛选要求两个维度均不小于 13 格。地图外部尺寸无法保证起始连通区足够大。

数据与实现　experiments/tiny_audit.py · results/tinyworld/collision_audit.csv



<!-- PDF 38 -->
**实验 28**

### 大连通区域中的空间记忆效应验证

既有轨迹的分层分析仍受原始房间尺度制约。为检验空间记忆效应能否在连续移动空间较大的环境中复现，本实验依据布局与连通区重新选图并生成独立动作流，重点评价越出初始视野的轨迹。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="104" viewBox="0 0 660 104" role="img" aria-label="实验 28 · 图解　大连通区内越出初始视野的 859 个窗口。仅改变初始记忆宽度。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 28 · 图解　大连通区内越出初始视野的 859 个窗口。仅改变初始记忆宽度。</title><text x="151" y="31.0" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">初始记忆 5×5</text><rect x="168" y="19.0" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="19.0" width="1.3125" height="14" rx="1" fill="#416895" stroke="none"></rect><text x="556" y="31.0" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">0.35%</text><text x="151" y="83.0" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">初始记忆 9×9</text><rect x="168" y="71.0" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="71.0" width="363.225" height="14" rx="1" fill="#00766f" stroke="none"></rect><text x="556" y="83.0" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">96.86%</text></svg>

<figcaption><b>实验 28 · 图解</b>　大连通区内越出初始视野的 859 个窗口。仅改变初始记忆宽度。</figcaption></figure>#### 基于初始连通面积的选图与独立采样

在留出地图中筛选长宽均至少为 13 格的关卡，按初始可站立连通区面积降序选取前五关，依次为 23、35、18、14、81。每关以 67000 加关号为种子，重新随机执行 2,048 次动作。剔除跨重置窗口后，每关保留 1,984 个窗口，共 9,920 个。

本组样本量与前组相同，动作流独立生成。冻结原模型，在五种记忆宽度下重复推演。真实累积位移的任一坐标绝对值超过 2 时，判定轨迹越出初始区域。


<table><thead><tr><th>分组</th><th>样本数</th><th>宽 5</th><th>宽 7</th><th>宽 9</th><th>宽 11</th><th>宽 13</th></tr></thead><tbody><tr><td>全部</td><td>9920</td><td>89.02%</td><td>97.50%</td><td>98.98%</td><td>99.06%</td><td>99.06%</td></tr><tr><td>每步均移动</td><td>2477</td><td>81.17%</td><td>95.37%</td><td>98.55%</td><td>98.76%</td><td>98.76%</td></tr><tr><td>后三步均撞墙</td><td>540</td><td>99.51%</td><td>99.63%</td><td>99.57%</td><td>99.51%</td><td>99.51%</td></tr><tr><td>曾离开初始5×5</td><td>859</td><td>0.35%</td><td>79.24%</td><td>96.86%</td><td>98.06%</td><td>98.06%</td></tr><tr><td>始终在初始5×5内</td><td>9061</td><td>97.42%</td><td>99.23%</td><td>99.18%</td><td>99.15%</td><td>99.15%</td></tr></tbody></table>

<svg viewBox="0 0 645 211" role="img"><path d="M50 169.0H613" stroke="#d7dfe6"></path><text x="42" y="173.0" text-anchor="end">0</text><path d="M50 135.5H613" stroke="#d7dfe6"></path><text x="42" y="139.5" text-anchor="end">25</text><path d="M50 102.0H613" stroke="#d7dfe6"></path><text x="42" y="106.0" text-anchor="end">50</text><path d="M50 68.5H613" stroke="#d7dfe6"></path><text x="42" y="72.5" text-anchor="end">75</text><path d="M50 35.0H613" stroke="#d7dfe6"></path><text x="42" y="39.0" text-anchor="end">100</text><text x="53.0" y="192" text-anchor="middle">5</text><text x="190.75" y="192" text-anchor="middle">7</text><text x="328.5" y="192" text-anchor="middle">9</text><text x="466.25" y="192" text-anchor="middle">11</text><text x="604.0" y="192" text-anchor="middle">13</text><text x="55" y="19" fill="#007673" font-weight="bold">━ 全部</text><polyline points="53.0,49.7132 190.75,38.349999999999994 328.5,36.36680000000001 466.25,36.25959999999998 604.0,36.25959999999998" fill="none" stroke="#007673" stroke-width="2.4"></polyline><circle cx="53.0" cy="49.7132" r="3" fill="#007673"></circle><circle cx="190.75" cy="38.349999999999994" r="3" fill="#007673"></circle><circle cx="328.5" cy="36.36680000000001" r="3" fill="#007673"></circle><circle cx="466.25" cy="36.25959999999998" r="3" fill="#007673"></circle><circle cx="604.0" cy="36.25959999999998" r="3" fill="#007673"></circle><text x="200" y="19" fill="#c2582a" font-weight="bold">━ 始终移动</text><polyline points="53.0,60.23219999999999 190.75,41.2042 328.5,36.94300000000001 466.25,36.66159999999999 604.0,36.66159999999999" fill="none" stroke="#c2582a" stroke-width="2.4"></polyline><circle cx="53.0" cy="60.23219999999999" r="3" fill="#c2582a"></circle><circle cx="190.75" cy="41.2042" r="3" fill="#c2582a"></circle><circle cx="328.5" cy="36.94300000000001" r="3" fill="#c2582a"></circle><circle cx="466.25" cy="36.66159999999999" r="3" fill="#c2582a"></circle><circle cx="604.0" cy="36.66159999999999" r="3" fill="#c2582a"></circle><text x="345" y="19" fill="#344d92" font-weight="bold">━ 曾走出</text><polyline points="53.0,168.531 190.75,62.8184 328.5,39.20760000000001 466.25,37.59959999999998 604.0,37.59959999999998" fill="none" stroke="#344d92" stroke-width="2.4"></polyline><circle cx="53.0" cy="168.531" r="3" fill="#344d92"></circle><circle cx="190.75" cy="62.8184" r="3" fill="#344d92"></circle><circle cx="328.5" cy="39.20760000000001" r="3" fill="#344d92"></circle><circle cx="466.25" cy="37.59959999999998" r="3" fill="#344d92"></circle><circle cx="604.0" cy="37.59959999999998" r="3" fill="#344d92"></circle><text x="490" y="19" fill="#914971" font-weight="bold">━ 未走出</text><polyline points="53.0,38.4572 190.75,36.031800000000004 328.5,36.09879999999998 466.25,36.13900000000001 604.0,36.13900000000001" fill="none" stroke="#914971" stroke-width="2.4"></polyline><circle cx="53.0" cy="38.4572" r="3" fill="#914971"></circle><circle cx="190.75" cy="36.031800000000004" r="3" fill="#914971"></circle><circle cx="328.5" cy="36.09879999999998" r="3" fill="#914971"></circle><circle cx="466.25" cy="36.13900000000001" r="3" fill="#914971"></circle><circle cx="604.0" cy="36.13900000000001" r="3" fill="#914971"></circle></svg>

#### 越出初始观测范围后的预测精度

在越出初始区域的 859 个窗口中，初始记忆扩大至 9×9 后，准确率提高 96.51 个百分点。五步均移动的子集由 81.17% 提高至 98.55%。相比之下，全体窗口的准确率由 89.02% 提高至 98.98%。大量近距离轨迹降低了总体指标对空间信息不足的敏感性。

> 选图仅依据布局尺寸与连通区，未使用预测成绩。五张地图共享规则与调色板，跨画风多步推演仍待验证。

数据与实现　experiments/tiny_large.py · results/tinyworld/large_rooms.csv




## 8　物体视角与状态搜索

<!-- PDF 39 -->
**实验 29**

### 起点与目标的表征距离及其与推动代价的相关性

给定动作序列的状态预测尚未涉及动作选择。若单步模型的表征距离能够反映任务进度，便可据此为候选动作排序。为评估这一可能性，本实验比较起点与目标之间的潜在距离和箱体移动代价。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="88" viewBox="0 0 660 88" role="img" aria-label="实验 29 · 图解　两种距离分别依据冻结网络和单箱匹配计算，在留出地图上比较排序。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 29 · 图解　两种距离分别依据冻结网络和单箱匹配计算，在留出地图上比较排序。</title><text x="50" y="27" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:700">表征距离</text><rect x="108" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="195" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">共同空闲站位</text><rect x="295" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="382" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">四动作隐层特征</text><rect x="482" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="569" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">均方根差</text><text x="50" y="71" fill="#416895" text-anchor="middle" style="font-size:14px;font-weight:700">任务代价</text><rect x="108" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="195" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">单箱有向图</text><rect x="295" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="382" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">置信加权最短路</text><rect x="482" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="569" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">最小代价匹配</text></svg>

<figcaption><b>实验 29 · 图解</b>　两种距离分别依据冻结网络和单箱匹配计算，在留出地图上比较排序。</figcaption></figure>#### 表征距离与松弛推动代价的计算

为 90 关分别构造起始画面及全部箱体归位的目标画面，不限定智能体最终站位。依据训练 RGB 变化恢复地面、占用颜色与动作位移。对起终画面中共同空闲的每个位置，假定智能体位于该处并分别输入四个控制。计算冻结单步网络分类层前 64 维激活的均方根差，再对位置和种子取均值。

另构建单箱有向图，要求出发格、落点及反向施力格均具有可用背景。忽略其他箱体与站位间的步行代价，计算单箱至各目标的最短路，再求一对一最小代价匹配。单位边权给出推动下界。令边权为 1−ln p，其中 p 为第二格发生变化的预测概率质量，得到置信加权代价。


<table><thead><tr><th>示例关</th><th>箱数</th><th>推数下界</th><th>潜在距离</th><th>置信加权代价</th></tr></thead><tbody><tr><td>1</td><td>6</td><td>95</td><td>7.108</td><td>95.003</td></tr><tr><td>3</td><td>11</td><td>128</td><td>10.386</td><td>351.048</td></tr><tr><td>14</td><td>18</td><td>231</td><td>7.967</td><td>317.090</td></tr><tr><td>18</td><td>11</td><td>90</td><td>6.981</td><td>173.381</td></tr><tr><td>23</td><td>18</td><td>286</td><td>8.251</td><td>313.201</td></tr><tr><td>35</td><td>17</td><td>362</td><td>7.168</td><td>362.061</td></tr><tr><td>81</td><td>12</td><td>167</td><td>7.177</td><td>397.767</td></tr></tbody></table>

#### 两类距离的秩相关分析

在 80 张测试地图上，潜在距离与置信加权代价的 Spearman 秩相关系数为 0.2033，呈弱正相关。第 1 关的推动下界为 95 次，实际回放为 97 次。独立匹配忽略箱体间的相互阻挡，可能低估可执行方案的代价。

该分析采用代价估计作为参照，未直接测量真实最短解，因此无法据此判定表征距离与实际求解难度无关。

> 整关目标不限制智能体最终位置。后续短程目标要求位置精确一致，两类达成率应分别报告。

数据与实现　experiments/classic_pairs.py · goal_distance.py · results/classic90/distance.json



<!-- PDF 40 -->
**实验 30**

### 箱体中心视角下的接触效果预测

潜在距离与任务代价的弱相关性限制了全局距离作为动作选择依据的可靠性。考虑到任务进度取决于箱体位置的变化，本实验转向箱体中心视角，首先检验已满足正面接触条件时局部九格对推动结果的判别能力。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="124" viewBox="0 0 660 124" role="img" aria-label="实验 30 · 图解　以箱体为中心固定施力位置，仅改变沿动作方向的落点条件。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 30 · 图解　以箱体为中心固定施力位置，仅改变沿动作方向的落点条件。</title><text x="110.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">接触且落点可用</text><rect x="76.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="99.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="122.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="76.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="87.0" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="99.5" y="51.5" width="21" height="21" rx="1.5" fill="#df874c" stroke="none"></rect><rect x="104.48" y="56.480000000000004" width="11.04" height="11.04" rx="1" fill="none" stroke="white"></rect><rect x="122.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="76.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="99.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="122.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="110.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">向右可推动</text><path d="M220.0 12 L220.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="330.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">接触且落点受阻</text><rect x="296.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="319.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="342.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="296.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="307.0" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="319.5" y="51.5" width="21" height="21" rx="1.5" fill="#df874c" stroke="none"></rect><rect x="324.48" y="56.480000000000004" width="11.04" height="11.04" rx="1" fill="none" stroke="white"></rect><rect x="342.5" y="51.5" width="21" height="21" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="296.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="319.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="342.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="330.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">向右无位移</text><path d="M440.0 12 L440.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="550.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">实际反馈</text><rect x="516.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="539.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="562.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="516.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="539.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="550.0" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="562.5" y="51.5" width="21" height="21" rx="1.5" fill="#df874c" stroke="none"></rect><rect x="567.48" y="56.480000000000004" width="11.04" height="11.04" rx="1" fill="none" stroke="white"></rect><rect x="516.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="539.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="562.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="550.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">可推动时的后继画面</text></svg>

<figcaption><b>实验 30 · 图解</b>　以箱体为中心固定施力位置，仅改变沿动作方向的落点条件。</figcaption></figure>#### 正面接触条件下的物体中心采样

依据训练帧中心在移动后的颜色替换关系恢复智能体覆盖的背景。在其余变化位置中区分智能体新占用格与其他颜色变化格，推断可移动对象的颜色替换表。按动作统计新占用格相对中心的偏移，映射不唯一时终止并报告异常。

仅当动作指向的相邻格具有候选对象颜色时，才将记录纳入接触样本。以对象为中心裁剪 3×3 区域，按四个动作分别拟合决策树，预测中心颜色是否变化。真实事件类别仅用于事后核验。


<table><thead><tr><th>留出接触</th><th>样本</th><th>正确</th><th>解释</th></tr></thead><tbody><tr><td>实际推动</td><td>429</td><td>429</td><td>箱子原格被智能体占据</td></tr><tr><td>顶箱未动</td><td>643</td><td>643</td><td>前方受限，中心不变</td></tr><tr><td>合计</td><td>1,072</td><td>1,072</td><td>只含已正面接触情景</td></tr></tbody></table>

#### 接触样本上的判别能力与外推限制

在正面接触子集上，决策树完全区分了成功推动与接触后未移动两类事件。该筛选预先限定了施力位置，因而尚未涉及智能体处于箱体另一侧或远离箱体的情况。若仅保留成功推动记录，还会遗漏 643 个直接反例。

据此，可将推动可行性分解为落点是否可用、当前施力位置是否满足要求，以及能否在保持箱体布局不变的前提下抵达该位置。

> RGB 替换推断假定颜色角色稳定且映射唯一。对象中心选择与移动证据的提取方式由程序指定。

数据与实现　experiments/goal_features.py · box_contacts.py · results/tinyworld/box_contacts.json



<!-- PDF 41 -->
**实验 31**

### 智能体相对位置对箱体移动预测的影响

正面接触筛选隐含了智能体已处于施力位置的前提。为检验该前提对推动预测的影响，本实验取消接触筛选，并比较保留和遮蔽智能体时的预测结果，从而区分落点可用性与当前动作的可执行性。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="124" viewBox="0 0 660 124" role="img" aria-label="实验 31 · 图解　遮蔽智能体后，原本具有不同推动结果的局部状态可能无法区分。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 31 · 图解　遮蔽智能体后，原本具有不同推动结果的局部状态可能无法区分。</title><text x="110.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">左侧已就位</text><rect x="76.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="99.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="122.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="76.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="87.0" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="99.5" y="51.5" width="21" height="21" rx="1.5" fill="#df874c" stroke="none"></rect><rect x="104.48" y="56.480000000000004" width="11.04" height="11.04" rx="1" fill="none" stroke="white"></rect><rect x="122.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="76.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="99.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="122.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="110.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">向右推动</text><path d="M220.0 12 L220.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="330.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">位于上方</text><rect x="296.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="319.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="330.0" cy="39.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="342.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="296.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="319.5" y="51.5" width="21" height="21" rx="1.5" fill="#df874c" stroke="none"></rect><rect x="324.48" y="56.480000000000004" width="11.04" height="11.04" rx="1" fill="none" stroke="white"></rect><rect x="342.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="296.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="319.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="342.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="330.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">向右不推动</text><path d="M440.0 12 L440.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="550.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">还原占用格后</text><rect x="516.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="539.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="562.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="516.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="539.5" y="51.5" width="21" height="21" rx="1.5" fill="#df874c" stroke="none"></rect><rect x="544.48" y="56.480000000000004" width="11.04" height="11.04" rx="1" fill="none" stroke="white"></rect><rect x="562.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="516.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="539.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="562.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="550.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">两个输入相同</text></svg>

<figcaption><b>实验 31 · 图解</b>　遮蔽智能体后，原本具有不同推动结果的局部状态可能无法区分。</figcaption></figure>#### 智能体位置线索的双组消融

枚举中央 5×5 内的候选箱体，在同一坐标系中分别裁剪前后帧的 3×3 邻域。训练集含 217,224 个样本，其中推动 3,729 次。保留组使用完整邻域，遮蔽组在训练与测试期间均以背景还原智能体占用格，避免仅在测试阶段引入分布变化。

另以冻结的 7×7 智能体中心网络预测完整差分，再依据箱体原格、目标格与目标颜色判定该箱体是否移动。两分支独立训练，评价时按关号、时刻及箱体位置配对。


<table><thead><tr><th>模型</th><th>真推动</th><th>误报</th><th>漏报</th><th>推动召回</th><th>总正确率</th></tr></thead><tbody><tr><td>箱子 · 保留</td><td>429</td><td>0</td><td>0</td><td>100.00%</td><td>100.00%</td></tr><tr><td>箱子 · 删除</td><td>14</td><td>298</td><td>415</td><td>3.26%</td><td>96.85%</td></tr><tr><td>agent42</td><td>428</td><td>0</td><td>1</td><td>99.77%</td><td>100.00%</td></tr><tr><td>agent43</td><td>428</td><td>0</td><td>1</td><td>99.77%</td><td>100.00%</td></tr><tr><td>agent44</td><td>428</td><td>0</td><td>1</td><td>99.77%</td><td>100.00%</td></tr></tbody></table>


<table><thead><tr><th>实际推动</th><th>正向被挡</th><th>邻近但方向不对</th><th>远处</th><th>合计</th></tr></thead><tbody><tr><td>429</td><td>643</td><td>3,299</td><td>18,255</td><td>22,626</td></tr></tbody></table>

#### 移除位置线索后的推动召回损失

遮蔽智能体后，总体准确率仍为 96.85%，推动召回率却仅为 3.26%。始终预测静止的基线也可达到 98.10% 的总体准确率。样本中静止事件占比较高，掩盖了模型对推动事件的漏判。仅凭箱体周围的空闲空间，难以判断当前施力条件是否成立。

> 同一帧可贡献多个箱体样本。80 关测试流中有 78 关产生了对象样本，结论限于当前模型与观测协议。

数据与实现　experiments/paired_views.py · results/tinyworld/paired_views.json



<!-- PDF 42 -->
**实验 32**

### 空间特征子集对经验匹配与推动召回率的影响

施力位置的缺失会导致漏判，保留过多背景又可能减少历史经验的匹配机会。本实验在预先指定的空间范围内比较精确匹配的效果，估计无关细节对经验复用的影响，为实验 41 的条件选择提供参照。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="124" viewBox="0 0 660 124" role="img" aria-label="实验 32 · 图解　以水平推动为例。绿色区域为查询键保留的位置，中心已由对象筛选确定。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 32 · 图解　以水平推动为例。绿色区域为查询键保留的位置，中心已由对象筛选确定。</title><text x="82.5" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">完整邻域</text><rect x="49.0" y="28.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="72.0" y="28.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="95.0" y="28.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="49.0" y="51.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="72.0" y="51.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="95.0" y="51.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="49.0" y="74.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="72.0" y="74.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="95.0" y="74.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><text x="82.5" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">九格</text><path d="M165.0 12 L165.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="247.5" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">十字邻域</text><rect x="214.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="237.0" y="28.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="260.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="214.0" y="51.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="237.0" y="51.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="260.0" y="51.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="214.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="237.0" y="74.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="260.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="247.5" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">五格</text><path d="M330.0 12 L330.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="412.5" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">动作轴</text><rect x="379.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="402.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="425.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="379.0" y="51.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="402.0" y="51.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="425.0" y="51.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="379.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="402.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="425.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="412.5" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">三格</text><path d="M495.0 12 L495.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="577.5" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">两侧位置</text><rect x="544.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="567.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="590.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="544.0" y="51.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="567.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="590.0" y="51.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="544.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="567.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="590.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="577.5" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">两格</text></svg>

<figcaption><b>实验 32 · 图解</b>　以水平推动为例。绿色区域为查询键保留的位置，中心已由对象筛选确定。</figcaption></figure>#### 空间匹配条件的逐级删减

沿用对象中心视角的留出样本。参考 Dockhorn 等对局部转移函数的研究 [16]，将控制编号与选定位置的 RGB 值拼接为精确查询键。比较完整 3×3、中心与四邻、中心与动作轴两侧，以及仅保留施力侧与落点四种输入。

仅在历史移动票数严格占优时预测移动，未知键默认预测静止。四种掩码由研究者预先指定。该实验仅改变条件集合，未训练深层特征，也未依据测试集表现自动选择掩码。


<table><thead><tr><th>条件</th><th>训练键</th><th>冲突键</th><th>未匹配样本</th><th>未匹配推动</th><th>推动命中</th><th>误报</th></tr></thead><tbody><tr><td>九格</td><td>8705</td><td>0</td><td>13073</td><td>297</td><td>132</td><td>0</td></tr><tr><td>十字</td><td>1078</td><td>0</td><td>515</td><td>4</td><td>425</td><td>0</td></tr><tr><td>动作轴</td><td>182</td><td>0</td><td>17</td><td>1</td><td>428</td><td>0</td></tr><tr><td>仅两侧</td><td>143</td><td>0</td><td>7</td><td>0</td><td>429</td><td>0</td></tr></tbody></table>

<div class="eq">同一个视觉值是否必要，取决于查询之前已经给定了哪些条件。</div>
#### 双侧位置匹配的经验覆盖率

九格精确匹配仅检出 132/429 次推动。保留箱体两侧后，训练键减少至 143 个，全部推动均获识别且无误报。样本选择已限定中心为箱体，动作编号也已给定。在此前提下，完整邻域中的额外差异降低了匹配率。

这与扩大初始记忆改善多步推演的结果相容。空间记忆的范围决定未来所需信息是否可用，单步匹配的范围则决定哪些差异会阻止当前经验复用。

> 本实验采用带有对象中心先验的局部改写，未在同一基准上复现文献原方法。两格条件的充分性仅在当前任务中得到检验。

数据与实现　experiments/object_hash_audit.py · results/tinyworld/object_hash_audit.json



<!-- PDF 43 -->
**实验 33**

### 基于无推动可达区域的候选推动生成

箱体中心模型估计给定站位下的推动结果。为了枚举当前局面可执行的下一次推动，还需判断相应站位能否到达。由于纯步行保持箱体布局不变，可先求取无推动可达区域，再逐一检验候选施力位置。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="124" viewBox="0 0 660 124" role="img" aria-label="实验 33 · 图解　连通性对候选推动的约束。浅绿为不推动箱体时的可达位置。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 33 · 图解　连通性对候选推动的约束。浅绿为不推动箱体时的可达位置。</title><text x="110.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">固定箱体</text><rect x="53.5" y="28.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="76.5" y="28.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="99.5" y="28.5" width="21" height="21" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="122.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="145.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="53.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="64.0" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="76.5" y="51.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="99.5" y="51.5" width="21" height="21" rx="1.5" fill="#df874c" stroke="none"></rect><rect x="104.48" y="56.480000000000004" width="11.04" height="11.04" rx="1" fill="none" stroke="white"></rect><rect x="122.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="145.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="53.5" y="74.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="76.5" y="74.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="99.5" y="74.5" width="21" height="21" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="122.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="145.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="110.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">不可达侧不生成推动</text><path d="M220.0 12 L220.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="330.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">可达施力位置</text><rect x="273.5" y="28.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="296.5" y="28.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="319.5" y="28.5" width="21" height="21" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="342.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="365.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="273.5" y="51.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="296.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="307.0" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="319.5" y="51.5" width="21" height="21" rx="1.5" fill="#df874c" stroke="none"></rect><rect x="324.48" y="56.480000000000004" width="11.04" height="11.04" rx="1" fill="none" stroke="white"></rect><rect x="342.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="365.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="273.5" y="74.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="296.5" y="74.5" width="21" height="21" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="319.5" y="74.5" width="21" height="21" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="342.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="365.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="330.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">抵达箱体左侧</text><path d="M440.0 12 L440.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="550.0" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">执行下一推</text><rect x="493.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="516.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="539.5" y="28.5" width="21" height="21" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="562.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="585.5" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="493.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="516.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="539.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="550.0" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="562.5" y="51.5" width="21" height="21" rx="1.5" fill="#df874c" stroke="none"></rect><rect x="567.48" y="56.480000000000004" width="11.04" height="11.04" rx="1" fill="none" stroke="white"></rect><rect x="585.5" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="493.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="516.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="539.5" y="74.5" width="21" height="21" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="562.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="585.5" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="550.0" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">核验步行前缀及推动</text></svg>

<figcaption><b>实验 33 · 图解</b>　连通性对候选推动的约束。浅绿为不推动箱体时的可达位置。</figcaption></figure>#### 无推动路径与候选站位的枚举

根据起始画面恢复智能体所在位置的背景，保持箱体布局不变。依据训练中观测到的步行位移与背景替换关系构建步行图。从当前位置执行广度优先搜索，记录各可达格及其最短步行序列。依次将智能体置于各候选位置，以相邻箱体为中心提取观测，调用四棵已训练的决策树判断下一次推动。

候选记录包含箱体原格、控制、落点与步行前缀。对每个候选均将 Gym 重置至相同起点，逐步核验前缀是否仅移动智能体，以及末步是否推动指定箱体。另行枚举环境允许的候选以核查遗漏。


<table><thead><tr><th>分组</th><th>关卡</th><th>站位合计</th><th>可选推动</th><th>无需先走</th><th>回放通过</th><th>漏检</th></tr></thead><tbody><tr><td>训练</td><td>10</td><td>251</td><td>66</td><td>1</td><td>66</td><td>0</td></tr><tr><td>测试</td><td>80</td><td>1555</td><td>385</td><td>38</td><td>385</td><td>0</td></tr></tbody></table>

#### 候选推动的可达性与执行核验

测试关卡的起始状态共生成 385 次候选推动，其中 38 次可立即执行，347 次需先移动至相应站位。全部候选均通过环境核验。可达区域搜索统一处理步行路径，局部模型则评估到位后的推动结果。

施力位置为空仅说明该位置可容纳智能体。当墙壁或其他箱体隔断通路时，将所有空格视为可达会引入实际无法执行的推动边。

> 实验提供完整布局，仅评估各关起始状态。初始候选全部正确无法保证后继状态具有相同精度。

数据与实现　experiments/push_planner.py · next_push.py · results/tinyworld/next_push.json



<!-- PDF 44 -->
**实验 34**

### 以推动次数为代价的广度优先搜索与死局剪枝

局部可执行的推动仍可能将箱体移入无法脱离的角落。为检验候选推动能否组成整关解，本实验以一次推动为单位执行广度优先搜索，并比较引入死局剪枝前后的状态规模与解长度。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="104" viewBox="0 0 660 104" role="img" aria-label="实验 34 · 图解　首关两种剪枝策略均得到 97 推的解。横条表示搜索记录的状态数。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 34 · 图解　首关两种剪枝策略均得到 97 推的解。横条表示搜索记录的状态数。</title><text x="151" y="31.0" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">静态剪枝</text><rect x="168" y="19.0" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="19.0" width="358.99453125" height="14" rx="1" fill="#416895" stroke="none"></rect><text x="556" y="31.0" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">1,531,710</text><text x="151" y="83.0" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">增强剪枝</text><rect x="168" y="71.0" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="71.0" width="230.521171875" height="14" rx="1" fill="#00766f" stroke="none"></rect><text x="556" y="83.0" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">983,557</text></svg>

<figcaption><b>实验 34 · 图解</b>　首关两种剪枝策略均得到 97 推的解。横条表示搜索记录的状态数。</figcaption></figure>#### 单位推动代价与可达分量去重

节点键由无序箱体集合 B 与当前可达连通分量 R 构成。B 与 R 均相同时，智能体可在不推动箱体的条件下抵达相同施力位置，故可合并状态。每条边对应一次单格推动，推动后重新计算可达分量。搜索按推动次数分层，全部箱体归位后恢复完整步行与推动序列。

与相关性剪枝 [17] 的取舍不同，静态剪枝从每个目标按单箱模型逆向搜索，标记无法到达任何目标的位置。增强剪枝进一步迭代移除可能移动的箱体，检查剩余冻结箱体是否处于目标之外，并核验箱体与目标能否一一匹配。程序显式排除落点已被其他箱体占用的推动。

<div class="eq">状态 S = (B, R)　　 边代价 = 1 次推动　　 同一 R 内的行走代价 = 0</div>

<table><thead><tr><th>第 1 关</th><th>搜索状态数</th><th>推动数</th><th>判定依据</th></tr></thead><tbody><tr><td>静态剪枝</td><td>1,531,710</td><td>97</td><td>历史批量档案</td></tr><tr><td>增强剪枝</td><td>983,557</td><td>97</td><td>历史档案与单关回放</td></tr></tbody></table>

#### 相同解长度下的状态规模变化

剪枝后记录的状态数减少约 35.8%，两次搜索所得方案均包含 97 次推动。该数值仅计入最终解中的推动，实际回放还需执行步行动作。搜索期间访问的状态数远高于 97。由于未单独测量剪枝开销，状态数降幅不能直接折算为运行时间降幅。

历史 90 关批量记录中，仅首关采用 200 万状态预算，其余 89 关均达到十万状态上限。当前实现默认深度上限为 100 推，两种截止条件约束不同的搜索资源。

> 最短性仅相对于保留图和单位推动代价成立。首关包含六个箱体。达到状态或深度上限均不足以证明关卡无解。

数据与实现　experiments/push_bfs.py · deadlocks.py · results/tinyworld/bfs_static.json · bfs_trials.json · bfs_01.json



<!-- PDF 45 -->
**实验 35**

### 跨关卡集的搜索性能与训练布局重叠分析

首关验证了局部推动与整关搜索的衔接，但原批量实验中多数搜索因状态预算耗尽而终止。为考察不同布局下的求解表现，本实验引入扩展关卡集，分别统计推动下界超限、搜索截断和回放通过的任务。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="88" viewBox="0 0 660 88" role="img" aria-label="实验 35 · 图解　扩展关卡的评测范围。去重仅排除已识别的训练布局重叠。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 35 · 图解　扩展关卡的评测范围。去重仅排除已识别的训练布局重叠。</title><text x="50" y="27" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:700">搜索流程</text><rect x="108" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="195" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">665 个关卡</text><path d="M283 22 L293 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="295" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="382" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">推动下界与预算筛选</text><path d="M470 22 L480 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="482" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="569" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">环境回放核验</text><text x="50" y="71" fill="#416895" text-anchor="middle" style="font-size:14px;font-weight:700">重叠复核</text><rect x="108" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="195" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">对照十张训练图</text><path d="M283 66 L293 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="295" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="382" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">排除 5 个重复布局</text><path d="M470 66 L480 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="482" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="569" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">通过 226 / 660</text></svg>

<figcaption><b>实验 35 · 图解</b>　扩展关卡的评测范围。去重仅排除已识别的训练布局重叠。</figcaption></figure>#### 外部布局的求解与训练重叠核查

选取 AI Gallery [21] 的主线 100 关与扩展 565 关。沿用相同的视觉角色映射及推动判别方法，原游戏代码不参与预测。依据松弛单箱匹配计算推动次数下界，超过 100 次时跳过。首轮按推动次数分层搜索，每关预算为 25,000 个状态。后续对部分未通过关卡追加 A* 搜索，以已推动次数与剩余下界之和排序。

合并记录保留成功方法、实际预算及验证状态。与十张训练地图逐一核对后发现，五张主线地图的布局与训练地图相同，其中部分智能体起点不同。


<table><thead><tr><th>阶段</th><th>已验证解</th><th>下界超限</th><th>状态超限</th><th>推动超限</th><th>总关数</th></tr></thead><tbody><tr><td>首次 BFS</td><td>164</td><td>164</td><td>334</td><td>3</td><td>665</td></tr><tr><td>补充 A* 后</td><td>227</td><td>164</td><td>264</td><td>10</td><td>665</td></tr></tbody></table>


<table><thead><tr><th>重复主线关号</th><th>43</th><th>52</th><th>81</th><th>94</th><th>98</th></tr></thead><tbody><tr><td>对应训练关号</td><td>2</td><td>11</td><td>38</td><td>29</td><td>47</td></tr><tr><td>起始位置相同</td><td>是</td><td>否</td><td>是</td><td>是</td><td>否</td></tr><tr><td>合并判定</td><td>超限</td><td>超限</td><td>通过</td><td>超限</td><td>超限</td></tr></tbody></table>

#### 搜索预算与关卡来源对求解规模的影响

补充搜索累计新增 63 个通过关卡。合并后剔除五个已识别的重复布局，历史验证通过数为 226/660。本次筛选仅排除了匹配程序发现的重复，原始 665 关的严格独立性尚未得到确认。

显式状态表示允许规划器在保留局部预测模块的情况下调整扩展顺序。改变搜索预算时可复用同一学习模型。

> 补充轮预算存在差异，且仅覆盖部分任务。累计求解量不适用于 BFS 与 A* 的等预算性能比较。

数据与实现　experiments/gallery_bfs.py · results/ai_gallery/push_bfs.csv · push_combined.csv · training_overlap.csv



<!-- PDF 46 -->
**实验 36**

### 可达状态图的枚举规模与计算成本

对于同一起点下的多目标查询，预先构建可达状态图可以减少重复搜索，其可行性取决于图的规模与构建成本。本实验以穷举全部可达状态为终止条件，测量节点数、边数和运行时间。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="115" viewBox="0 0 660 115" role="img" aria-label="实验 36 · 图解　扩展包第 48 关的节点拆分原理示意。同一箱体布局可对应不同可达区域，该关共形成 22,825 个节点。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 36 · 图解　扩展包第 48 关的节点拆分原理示意。同一箱体布局可对应不同可达区域，该关共形成 22,825 个节点。</title><rect x="10" y="34" width="180" height="47" rx="4" fill="#daf0eb" stroke="none"></rect><text x="100.0" y="53" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">同一箱体布局</text><text x="100.0" y="71" fill="#17394d" text-anchor="middle" style="font-size:13px;font-weight:400">20,105 种</text><path d="M190 57 L253 57" stroke="#506777" stroke-width="1.5" fill="none"></path><path d="M253 57 L247.7930849219341 59.98128082706242" stroke="#506777" stroke-width="1.5" fill="none"></path><path d="M253 57 L247.7930849219341 54.01871917293758" stroke="#506777" stroke-width="1.5" fill="none"></path><rect x="263.5" y="26.5" width="19" height="19" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="284.5" y="26.5" width="19" height="19" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="305.5" y="26.5" width="19" height="19" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="326.5" y="26.5" width="19" height="19" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="347.5" y="26.5" width="19" height="19" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="263.5" y="47.5" width="19" height="19" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="284.5" y="47.5" width="19" height="19" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="305.5" y="47.5" width="19" height="19" rx="1.5" fill="#df874c" stroke="none"></rect><rect x="309.96" y="51.96" width="10.08" height="10.08" rx="1" fill="none" stroke="white"></rect><rect x="326.5" y="47.5" width="19" height="19" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="347.5" y="47.5" width="19" height="19" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="263.5" y="68.5" width="19" height="19" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="284.5" y="68.5" width="19" height="19" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="305.5" y="68.5" width="19" height="19" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="326.5" y="68.5" width="19" height="19" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="347.5" y="68.5" width="19" height="19" rx="1.5" fill="#edf2f4" stroke="none"></rect><path d="M374 57 L426 29" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M426 29 L422.8288864665419 34.09352912604995" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M426 29 L420.00203704148595 28.843665908088866" stroke="#506777" stroke-width="1.6" fill="none"></path><rect x="442.5" y="4.5" width="15" height="15" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="459.5" y="4.5" width="15" height="15" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="476.5" y="4.5" width="15" height="15" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="493.5" y="4.5" width="15" height="15" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="510.5" y="4.5" width="15" height="15" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="442.5" y="21.5" width="15" height="15" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="459.5" y="21.5" width="15" height="15" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="467.0" cy="29.0" r="5.78" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="476.5" y="21.5" width="15" height="15" rx="1.5" fill="#df874c" stroke="none"></rect><rect x="479.92" y="24.92" width="8.16" height="8.16" rx="1" fill="none" stroke="white"></rect><rect x="493.5" y="21.5" width="15" height="15" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="510.5" y="21.5" width="15" height="15" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="442.5" y="38.5" width="15" height="15" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="459.5" y="38.5" width="15" height="15" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="476.5" y="38.5" width="15" height="15" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="493.5" y="38.5" width="15" height="15" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="510.5" y="38.5" width="15" height="15" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="593" y="34" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:700">可达区域甲</text><path d="M374 57 L426 86" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M426 86 L420.0003810465466 86.06761962261345" stroke="#506777" stroke-width="1.6" fill="none"></path><path d="M426 86 L422.90455590169773 80.86013367544587" stroke="#506777" stroke-width="1.6" fill="none"></path><rect x="442.5" y="61.5" width="15" height="15" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="459.5" y="61.5" width="15" height="15" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="476.5" y="61.5" width="15" height="15" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="493.5" y="61.5" width="15" height="15" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="510.5" y="61.5" width="15" height="15" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="442.5" y="78.5" width="15" height="15" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="459.5" y="78.5" width="15" height="15" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="476.5" y="78.5" width="15" height="15" rx="1.5" fill="#df874c" stroke="none"></rect><rect x="479.92" y="81.92" width="8.16" height="8.16" rx="1" fill="none" stroke="white"></rect><rect x="493.5" y="78.5" width="15" height="15" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="501.0" cy="86.0" r="5.78" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="510.5" y="78.5" width="15" height="15" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="442.5" y="95.5" width="15" height="15" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="459.5" y="95.5" width="15" height="15" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="476.5" y="95.5" width="15" height="15" rx="1.5" fill="#17394d" stroke="none"></rect><rect x="493.5" y="95.5" width="15" height="15" rx="1.5" fill="#77c8b9" stroke="none"></rect><rect x="510.5" y="95.5" width="15" height="15" rx="1.5" fill="#77c8b9" stroke="none"></rect><text x="593" y="91" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:700">可达区域乙</text></svg>

<figcaption><b>实验 36 · 图解</b>　扩展包第 48 关的节点拆分原理示意。同一箱体布局可对应不同可达区域，该关共形成 22,825 个节点。</figcaption></figure>#### 完整状态图的构建、核验与计时

建图时不执行死局剪枝，也不限制推动深度。通关状态不再展开，返回已知节点的有向边均予保留。为每个节点指定代表站位，将边记录为推动前步行、一次推动及抵达下一代表站位的动作序列，使相邻边可以直接连接。

每关初始上限为一万次扩展，随后对部分关卡追加预算。下表列出四个已完整导出并逐边核验的案例。计时包括建图、补全步行路径及导出，不包括环境下载与模型加载。


<table><thead><tr><th>关卡</th><th>箱子布局</th><th>带连通区节点</th><th>有向边</th><th>被拆布局</th><th>总秒数</th></tr></thead><tbody><tr><td>main 1</td><td>967</td><td>971</td><td>3,964</td><td>4</td><td>0.020</td></tr><tr><td>main 5</td><td>17,550</td><td>17,587</td><td>124,726</td><td>37</td><td>0.541</td></tr><tr><td>main 6</td><td>2,278</td><td>2,818</td><td>8,831</td><td>540</td><td>0.063</td></tr><tr><td>more 48</td><td>20,105</td><td>22,825</td><td>101,756</td><td>2,561</td><td>0.643</td></tr></tbody></table>


<table><thead><tr><th>来源</th><th>关数</th><th>一万次内完成</th><th>追加后完成</th><th>初轮已扩展</th><th>初轮已生成边</th></tr></thead><tbody><tr><td>main</td><td>100</td><td>36</td><td>38</td><td>672,157</td><td>6,813,046</td></tr><tr><td>more</td><td>565</td><td>52</td><td>53</td><td>5,305,966</td><td>75,560,836</td></tr><tr><td>classic</td><td>90</td><td>0</td><td>0</td><td>900,000</td><td>9,996,596</td></tr><tr><td>total</td><td>755</td><td>88</td><td>91</td><td>6,878,123</td><td>92,370,478</td></tr></tbody></table>

#### 同一布局下的多连通分量现象

扩展包第 48 关的 20,105 种箱体布局对应 22,825 个节点。其中 2,561 种布局需要区分智能体可达区域，若仅按箱体坐标合并，可能丢失推动边的适用条件。初轮累计生成约 9,237 万条边，耗时约 275 秒，仅 88 关完成穷举。未完成关卡的剩余耗时难以由已扩展比例线性推算。

> 完成建图要求穷举从起点可达的状态。计时采用 CPU 单进程，部分任务并行运行。

数据与实现　experiments/state_graph.py · graph_routes.py · graph_verify.py · results/push_graph/exports.csv · summary.json



<!-- PDF 47 -->
**实验 37**

### 未解关卡的双向搜索与预算扩展

每关最多扩展一万次时，755 关中仅 88 关能够完整建图。对于单一目标，可将搜索限制在起点与目标之间。本实验分别从两端扩展状态，并对成功交汇的候选路径执行环境回放。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="115" viewBox="0 0 660 115" role="img" aria-label="实验 37 · 图解　双向搜索的交汇条件。反向扩展用于枚举前驱，实际执行仍沿正向进行。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 37 · 图解　双向搜索的交汇条件。反向扩展用于枚举前驱，实际执行仍沿正向进行。</title><rect x="1" y="32" width="150" height="47" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="76.0" y="51" fill="#416895" text-anchor="middle" style="font-size:15px;font-weight:700">起始布局</text><text x="76.0" y="69" fill="#17394d" text-anchor="middle" style="font-size:13px;font-weight:400">正向扩展</text><rect x="509" y="32" width="150" height="47" rx="4" fill="#fbe6d7" stroke="none"></rect><text x="584.0" y="51" fill="#b34c21" text-anchor="middle" style="font-size:15px;font-weight:700">目标布局</text><text x="584.0" y="69" fill="#17394d" text-anchor="middle" style="font-size:13px;font-weight:400">分连通区逆向扩展</text><path d="M155 56 L222 56" stroke="#416895" stroke-width="2" fill="none"></path><path d="M222 56 L216.7930849219341 58.98128082706242" stroke="#416895" stroke-width="2" fill="none"></path><path d="M222 56 L216.7930849219341 53.01871917293758" stroke="#416895" stroke-width="2" fill="none"></path><path d="M505 56 L438 56" stroke="#b34c21" stroke-width="2" fill="none"></path><path d="M438 56 L443.2069150780659 53.01871917293758" stroke="#b34c21" stroke-width="2" fill="none"></path><path d="M438 56 L443.2069150780659 58.98128082706242" stroke="#b34c21" stroke-width="2" fill="none"></path><rect x="224" y="32" width="212" height="47" rx="4" fill="#daf0eb" stroke="none"></rect><text x="330.0" y="51" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">交汇判定</text><text x="330.0" y="69" fill="#17394d" text-anchor="middle" style="font-size:13px;font-weight:400">箱体集合与可达分量相同</text><text x="330" y="17" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:700">两侧推动次数之和 ≤ 100</text><text x="330" y="104" fill="#506777" text-anchor="middle" style="font-size:14px;font-weight:400">连接动作序列后，由环境从真实起点逐推回放</text></svg>

<figcaption><b>实验 37 · 图解</b>　双向搜索的交汇条件。反向扩展用于枚举前驱，实际执行仍沿正向进行。</figcaption></figure>#### 未解任务的分阶段预算扩展

合并 Classic90 与两个外部关卡包。历史记录中已有 228 条通过验证，其余 527 条进入重试。正向搜索从实际布局出发，反向搜索为目标布局的每个自由连通区域建立根节点。反向边对应可能的正向推动。仅当箱体集合与可达分量均相同且两段推动次数之和不超过 100 时，才连接路径。

两端均按 g+2.5h 排序，h 由单箱有向图的匹配下界估计。首轮状态预算为 25,000，达到上限的任务增至 65,000。所有候选方案均在真实环境中执行并逐推记录。


<table><thead><tr><th>最终来源</th><th>已验证</th><th>下界超限</th><th>状态超限</th><th>队列耗尽</th></tr></thead><tbody><tr><td>main</td><td>42</td><td>55</td><td>1</td><td>2</td></tr><tr><td>more</td><td>282</td><td>109</td><td>162</td><td>12</td></tr><tr><td>classic</td><td>1</td><td>83</td><td>4</td><td>2</td></tr><tr><td>合计</td><td>325</td><td>247</td><td>167</td><td>16</td></tr></tbody></table>

<div class="eq">原有 228 关　+　首轮新增 81 关　+　加预算新增 16 关　=　325 关</div>
#### 新增可行解与剩余失败类型

新增的 97 条验证通过记录均来自扩展包。其余 430 条中，247 条的估计下界已超过 100 推，增加状态预算无法解除深度限制。另有 167 条达到状态上限，可进一步考察启发式与内存策略。剩余 16 条在保留图中耗尽队列，仍需核查剪枝与反向边的完整性。

上述失败分别涉及目标约束、搜索资源与图的构造，单凭未通过记录无法估计单步模型的误判率。

> 汇总记录含重复布局、训练关及不同预算。加权搜索不保证推动次数最少，累计通过比例也不能解释为独立泛化率。

数据与实现　experiments/retry_graph.py · retry_report.py · results/graph_retry/retry.csv · deeper.csv · all_levels.csv




## 9　目标引导与逆向推理

<!-- PDF 48 -->
**实验 38**

### 基于起始与目标图像的动作序列检索

整关搜索利用了箱体布局、指定目标与人工剪枝。为单独考察从视觉目标反推动作的能力，本实验采用五步内可达的目标画面，先检索历史动作片段，再由单步模型验证候选序列，分别测量候选覆盖与选择误差。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="104" viewBox="0 0 660 104" role="img" aria-label="实验 38 · 图解　五步目标的实际达成率。增加候选数后，由正向模型选择终态误差最小的序列。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 38 · 图解　五步目标的实际达成率。增加候选数后，由正向模型选择终态误差最小的序列。</title><text x="151" y="22.333333333333332" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">首选序列</text><rect x="168" y="10.333333333333332" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="10.333333333333332" width="122.1375" height="14" rx="1" fill="#416895" stroke="none"></rect><text x="556" y="22.333333333333332" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">32.57%</text><text x="151" y="57.0" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">至多 8 条</text><rect x="168" y="45.0" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="45.0" width="227.925" height="14" rx="1" fill="#00766f" stroke="none"></rect><text x="556" y="57.0" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">60.78%</text><text x="151" y="91.66666666666667" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">至多 32 条</text><rect x="168" y="79.66666666666667" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="79.66666666666667" width="273.225" height="14" rx="1" fill="#b34c21" stroke="none"></rect><text x="556" y="91.66666666666667" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">72.86%</text></svg>

<figcaption><b>实验 38 · 图解</b>　五步目标的实际达成率。增加候选数后，由正向模型选择终态误差最小的序列。</figcaption></figure>#### 候选生成与候选排序的独立评估

从五张大地图的随机轨迹中各选取 50 个不同状态。独立评价器在 Gym 中以单次动作为单位执行广度优先搜索，根据最短距离（一至五步）及箱体布局是否改变分组。每个非空组抽取一个目标，排除净状态不变的情形。模型仅接收起始坐标系下的两幅 13×13 RGB 图像，无法访问最短距离与路径。

从十万条训练经验中提取不跨重置边界、每步均有变化且净变化非空的片段。按净差分位置与 RGB 改变量建立倒排索引，共获得 2,155 种变化。依次按变化集合的对称差大小、长度和频次排序，至多保留 8 或 32 条候选。由冻结的 7×7 单步网络推演，选取终态不匹配格数最少的序列。


<table><thead><tr><th>真实步长</th><th>目标数</th><th>首条即执行</th><th>8 条内有解</th><th>推演选 8</th><th>推演选 32</th></tr></thead><tbody><tr><td>1</td><td>297</td><td>100.00%</td><td>100.00%</td><td>100.00%</td><td>100.00%</td></tr><tr><td>2</td><td>341</td><td>93.55%</td><td>100.00%</td><td>100.00%</td><td>100.00%</td></tr><tr><td>3</td><td>390</td><td>75.90%</td><td>97.18%</td><td>97.01%</td><td>98.03%</td></tr><tr><td>4</td><td>419</td><td>55.85%</td><td>86.40%</td><td>86.08%</td><td>93.64%</td></tr><tr><td>5</td><td>436</td><td>32.57%</td><td>61.01%</td><td>60.78%</td><td>72.86%</td></tr></tbody></table>

<small>“8 条内有解”为评测器事后检验的候选上限，选择时不能读取该信息。</small>
#### 五步目标中的候选覆盖瓶颈

五步任务中，首选序列的达成率为 32.57%，候选数增至八条和三十二条后分别达到 60.78% 和 72.86%。八条候选中至少包含一条可行解的任务占 61.01%，与模型选择后的达成率接近。在本组任务中，增加可行候选的潜在收益高于改进现有候选的排序。

> 达成要求整盘状态及智能体位置完全一致。目标按可达性分层抽取，所得比例不代表任意关卡或随机目标的达成概率。

数据与实现　ewm/inverse.py · experiments/inverse_goals.py · inverse_trial.py · results/inverse/summary.csv · budget.csv



<!-- PDF 49 -->
**实验 39**

### 局部视觉编辑的组合与前置条件保留

检索方法受历史序列覆盖范围限制。将不同轨迹中的单步经验重新组合可以扩大候选集合，但前一步产生的状态必须满足后一步的执行条件。本实验考察如何在复合经验中保留起止差分未能体现的中间约束。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="124" viewBox="0 0 660 124" role="img" aria-label="实验 39 · 图解　两步移动后，中间格恢复原色。组合规则仍需保留该格的初始空闲条件。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 39 · 图解　两步移动后，中间格恢复原色。组合规则仍需保留该格的初始空闲条件。</title><text x="82.5" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">初始状态</text><rect x="26.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="49.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="59.5" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="72.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="95.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="118.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="82.5" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">检查中间格</text><path d="M165.0 12 L165.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="247.5" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">第一步</text><rect x="191.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="214.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="237.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="247.5" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="260.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="283.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="247.5" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">中间格被占用</text><path d="M330.0 12 L330.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="412.5" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">第二步</text><rect x="356.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="379.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="402.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="425.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="435.5" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="448.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="412.5" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">中间格恢复</text><path d="M495.0 12 L495.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="577.5" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">净变化</text><rect x="521.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="544.0" y="51.5" width="21" height="21" rx="1.5" fill="#00766f" stroke="none"></rect><rect x="567.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="590.0" y="51.5" width="21" height="21" rx="1.5" fill="#00766f" stroke="none"></rect><rect x="613.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="577.5" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">中间格不在差分中</text></svg>

<figcaption><b>实验 39 · 图解</b>　两步移动后，中间格恢复原色。组合规则仍需保留该格的初始空闲条件。</figcaption></figure>#### 局部编辑的坐标变换与约束合并

对每个控制与差分索引的组合保留最早样本，剔除零效果。记录各变化格的相对坐标、原始颜色与更新颜色，并附加推断位移和控制编号，共形成 37 条非空编辑。正向应用要求原始颜色匹配，逆向应用从末位置减去位移并核验更新颜色。若某动作无可用编辑，正向预测停留，逆向不扩展空操作。

合成时依据第一条编辑的位移将第二条编辑映射至同一坐标系。重叠位置的前步更新值须与后步所要求的原始值一致，否则拒绝合成。对发生变化后又恢复原值的位置，保留其初始颜色约束。


<table><thead><tr><th>简化示意</th><th>位置 0</th><th>位置 1</th><th>位置 2</th><th>相对位移</th></tr></thead><tbody><tr><td>动作前</td><td>人</td><td>地面</td><td>地面</td><td>0</td></tr><tr><td>A 后</td><td>地面</td><td>人</td><td>地面</td><td>+1</td></tr><tr><td>B 后</td><td>地面</td><td>地面</td><td>人</td><td>+2</td></tr><tr><td>净变化中仍须检查</td><td>旧值</td><td>曾经可落脚</td><td>旧值</td><td>+2</td></tr></tbody></table>

<small>示意文字便于阅读。实现保存压缩 RGB 值，不把“人”和“地面”作为编辑标签。</small>
<div class="eq">若 ΔA = +1，第二段的局部坐标 u 在第一段坐标系中为 u + 1。</div>
#### 净变化抵消后的前置条件保留

示例中的中间位置在起点与终点取值相同，仅记录净变化会丢失该位置必须为空地的约束。显式保留执行中读取的旧值，可以排除中途经过障碍的无效组合。程序在求解后保存了 892 条复合记录，后续测试未读取这些记录。

> 原子编辑仅检查发生变化的位置。若动作依赖未变化的开关或远处条件，抽取过程仍可能遗漏必要信息。

数据与实现　ewm/composition.py · experiments/composition.py · results/inverse/forward.json · test_composition.py



<!-- PDF 50 -->
**实验 40**

### 相同编辑规则下的正向与反向搜索比较

局部编辑既可由起点正向应用，也可从目标反向追溯。为分离表征方式与搜索方向的影响，本实验固定编辑集合，仅改变搜索起点，比较两个方向的任务达成集合与状态扩展成本。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="88" viewBox="0 0 660 88" role="img" aria-label="实验 40 · 图解　相同编辑集合下的搜索方向。两个方向生成的动作序列均从起点正向回放。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 40 · 图解　相同编辑集合下的搜索方向。两个方向生成的动作序列均从起点正向回放。</title><text x="50" y="27" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:700">正向搜索</text><rect x="108" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="195" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">起始画面</text><path d="M283 22 L293 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="295" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="382" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">检验原色并写入新色</text><path d="M470 22 L480 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="482" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="569" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">抵达目标</text><text x="50" y="71" fill="#416895" text-anchor="middle" style="font-size:14px;font-weight:700">反向搜索</text><rect x="108" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="195" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">目标画面</text><path d="M283 66 L293 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="295" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="382" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">检验新色并恢复原色</text><path d="M470 66 L480 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="482" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="569" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">追溯起点</text></svg>

<figcaption><b>实验 40 · 图解</b>　相同编辑集合下的搜索方向。两个方向生成的动作序列均从起点正向回放。</figcaption></figure>#### 共享编辑库与等深度搜索协议

采用与检索实验相同的 1,883 个任务。起点位于画面中央，依据训练帧中心出现过的颜色定位目标画面中的智能体。两个方向均执行最多五个原始动作的广度优先搜索。若当前深度与剩余位置曼哈顿距离之和超过五，则剪除该分支。状态去重键由画面及推断位置构成。

反向搜索枚举能够生成当前画面的前驱编辑，无需环境提供逆向拉箱动作。获得序列后，从原始状态在 Gym 中正向执行，以完整棋盘状态及智能体位置核验目标是否达成。


<table><thead><tr><th>任务子集</th><th>样本</th><th>双方达成</th><th>达成率</th><th>正向扩展</th><th>反向扩展</th></tr></thead><tbody><tr><td>全部</td><td>1,883</td><td>1,872</td><td>99.42%</td><td>12,735</td><td>14,555</td></tr><tr><td>历史净变化未见</td><td>227</td><td>217</td><td>95.59%</td><td>2,471</td><td>3,257</td></tr><tr><td>箱子布局改变</td><td>639</td><td>628</td><td>98.28%</td><td>5,827</td><td>7,455</td></tr></tbody></table>


<table><thead><tr><th>独立五步前推</th><th>显式编辑</th><th>神经 42</th><th>神经 43</th><th>神经 44</th></tr></thead><tbody><tr><td>全 13×13 匹配 / 9,920</td><td>9,904</td><td>9,672</td><td>9,904</td><td>9,901</td></tr></tbody></table>

#### 目标达成集合与状态扩展成本

两个方向成功达成的任务集合完全一致。反向搜索多扩展 1,820 个状态，增幅约为 14.3%。历史库中未记录的 227 个目标净变化中，217 个可通过重组单步规则实现。结果支持局部经验具有组合复用能力，但未显示反向搜索在扩展成本上的优势。

表下半部分的正向预测对照未使用目标画面。在色表有限且动力学稳定的环境中，显式编辑具有较强的基线性能。

> 未见性依据过滤后的历史净变化索引判定。此处独立比较两个搜索方向，与前章双向交汇算法的评价对象不同。

数据与实现　experiments/paired_search.py · results/inverse/paired_search.csv · experiments/composition.py




## 10　结论与研究设计

<!-- PDF 51 -->
### 基于训练冲突的空间条件选择方法

两个方向的搜索均可组合局部编辑，但都依赖预先确定的适用条件。实验 32 中表现最好的两格由研究者指定，因此仍需检验交互记录本身能否支持相同的位置选择。

#### 10.1　候选位置集合与冲突判据

在给定动作下，同一视觉特征对应相反反馈，意味着当前表征不足以唯一确定样本中的结果。过度细分特征则可能使每条记录形成独立类别，从而在训练集上表现出表面一致性。因此，条件选择需同时考察训练冲突以及留出布局上的命中与拒识。

回溯分析固定原有对象中心样本、动作与预测目标，取消预设的十字、轴向和两侧掩码。对每个匿名控制，在 3×3 邻域中枚举空集、单位置及双位置组合，共计 1+9+36=46 个候选。候选生成过程不使用动作的几何方向。

<div class="eq">Eₐ(S) = Σₖ min{ nₐ,ₖ,₀ , nₐ,ₖ,₁ }</div>
给定控制 a，以 S 表示保留的位置集合，k 表示按行优先顺序拼接的颜色键，n 表示该键下各类反馈的训练样本数。E 为多数决无法正确解释的记录数。选择时依次最小化 E 与位置数，仍有并列时按格号字典序确定。四个控制独立选择，不施加旋转一致性约束。

#### 10.2　训练选择与留出评测的分离

全部控制完成训练排序后才读取留出数据。已见颜色键采用多数决，平票或未知时预测静止，最优单位置作为对照。记录冲突键数、错误数、未知次数及推动召回率。候选上限取二源于前期观察，故该分析属于探索性复核。

> 复核通过独立脚本读取已保存的交互样本，未修改原训练过程与原始实验结果。

数据与实现　paper/monograph/audit.py · out/tinyworld/paired_views/{train,test}.npz



<!-- PDF 52 -->
**实验 41**

### 动作反馈约束下的最小无冲突空间特征子集

实验 32 预先指定了箱体两侧的位置，因而无法判断训练反馈本身是否足以识别这些条件。本实验固定箱体中心，在不指定施力侧和落点的情况下依据训练冲突选择相对位置，并在留出关卡上检验所选组合。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="124" viewBox="0 0 660 124" role="img" aria-label="实验 41 · 图解　按匿名控制独立选择位置。深绿为训练选中位置，中心圆点标示对象参照点。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 41 · 图解　按匿名控制独立选择位置。深绿为训练选中位置，中心圆点标示对象参照点。</title><text x="82.5" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">控制 0</text><rect x="49.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="72.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="95.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="49.0" y="51.5" width="21" height="21" rx="1.5" fill="#00766f" stroke="none"></rect><rect x="72.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="82.5" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="95.0" y="51.5" width="21" height="21" rx="1.5" fill="#00766f" stroke="none"></rect><rect x="49.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="72.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="95.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="82.5" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">位置 3、5</text><path d="M165.0 12 L165.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="247.5" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">控制 1</text><rect x="214.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="237.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="260.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="214.0" y="51.5" width="21" height="21" rx="1.5" fill="#00766f" stroke="none"></rect><rect x="237.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="247.5" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="260.0" y="51.5" width="21" height="21" rx="1.5" fill="#00766f" stroke="none"></rect><rect x="214.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="237.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="260.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="247.5" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">位置 3、5</text><path d="M330.0 12 L330.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="412.5" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">控制 2</text><rect x="379.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="402.0" y="28.5" width="21" height="21" rx="1.5" fill="#00766f" stroke="none"></rect><rect x="425.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="379.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="402.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="412.5" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="425.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="379.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="402.0" y="74.5" width="21" height="21" rx="1.5" fill="#00766f" stroke="none"></rect><rect x="425.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="412.5" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">位置 1、7</text><path d="M495.0 12 L495.0 112" stroke="#d5e1e3" stroke-width="1" fill="none"></path><text x="577.5" y="17" fill="#00766f" text-anchor="middle" style="font-size:15px;font-weight:700">控制 3</text><rect x="544.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="567.0" y="28.5" width="21" height="21" rx="1.5" fill="#00766f" stroke="none"></rect><rect x="590.0" y="28.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="544.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="567.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><circle cx="577.5" cy="62.0" r="7.82" fill="#00766f" stroke="none" stroke-width="1.6"></circle><rect x="590.0" y="51.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="544.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><rect x="567.0" y="74.5" width="21" height="21" rx="1.5" fill="#00766f" stroke="none"></rect><rect x="590.0" y="74.5" width="21" height="21" rx="1.5" fill="#edf2f4" stroke="none"></rect><text x="577.5" y="118" fill="#506777" text-anchor="middle" style="font-size:13px;font-weight:400">位置 1、7</text></svg>

<figcaption><b>实验 41 · 图解</b>　按匿名控制独立选择位置。深绿为训练选中位置，中心圆点标示对象参照点。</figcaption></figure>#### 按动作独立选取条件与跨关卡评测

训练集包含 217,224 条对象记录。每个控制下的候选共享同一批记录。依据训练冲突完成选择后，在 22,626 条留出对象记录上评价。格号按行从 0 至 8 排列，编号 4 对应箱体中心。深色表示训练阶段选定的位置。

<div class="grids"><div><b>控制 0</b><div class="grid tri"><i>0</i><i>1</i><i>2</i><i style="background:#007673;color:white">3</i><i>4</i><i style="background:#007673;color:white">5</i><i>6</i><i>7</i><i>8</i></div>
</div>
<div><b>控制 1</b><div class="grid tri"><i>0</i><i>1</i><i>2</i><i style="background:#007673;color:white">3</i><i>4</i><i style="background:#007673;color:white">5</i><i>6</i><i>7</i><i>8</i></div>
</div>
<div><b>控制 2</b><div class="grid tri"><i>0</i><i style="background:#007673;color:white">1</i><i>2</i><i>3</i><i>4</i><i>5</i><i>6</i><i style="background:#007673;color:white">7</i><i>8</i></div>
</div>
<div><b>控制 3</b><div class="grid tri"><i>0</i><i style="background:#007673;color:white">1</i><i>2</i><i>3</i><i>4</i><i>5</i><i>6</i><i style="background:#007673;color:white">7</i><i>8</i></div>
</div>
</div>

<table><thead><tr><th>控制</th><th>训练数</th><th>训练推动</th><th>单格最少错</th><th>零错集合</th><th>留出推动命中</th><th>未知键样本</th></tr></thead><tbody><tr><td>0</td><td>54,337</td><td>962</td><td>939</td><td>[3, 5]</td><td>120 / 120</td><td>4</td></tr><tr><td>1</td><td>54,122</td><td>934</td><td>923</td><td>[3, 5]</td><td>109 / 109</td><td>1</td></tr><tr><td>2</td><td>54,154</td><td>1120</td><td>1,118</td><td>[1, 7]</td><td>123 / 123</td><td>0</td></tr><tr><td>3</td><td>54,611</td><td>713</td><td>696</td><td>[1, 7]</td><td>77 / 77</td><td>2</td></tr></tbody></table>

#### 相反动作的空间轴一致性

每个控制均对应唯一的零冲突候选。控制 0、1 选中左右两格，控制 2、3 选中上下两格。虽然未预先指定相反动作的配对关系，同一轴线上的控制仍选中了相同的无序位置集合。最优单格合计仅检出 3/429 次推动，双格组合则检出 429/429 次且无误报。七个未知样本均未发生推动，其正确分类也依赖回退规则。

位置集合本身无法区分施力侧与落点，两者的角色由控制编号与有序颜色键之间的对应关系确定。

> 离线分析已给定对象中心、有限色表、二值反馈与至多两格的搜索范围。任意 RGB 视频中的自主条件提取仍待研究。

数据与实现　新增复核　paper/monograph/audit.py · audit.json　每一候选均有训练统计



<!-- PDF 53 -->
**实验 42**

### 交互样本量对空间条件可辨识性的影响

完整训练集上的唯一零冲突解并不能说明该条件何时可以被识别。探索早期若仅观察到静止事件，空条件即可解释已有记录。本实验按时间顺序截取训练前缀，考察反例积累对条件选择及预测覆盖的影响。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="88" viewBox="0 0 660 88" role="img" aria-label="实验 42 · 图解　训练前缀中控制 3 的候选消歧与四个控制的总体进展。各截点共用留出集。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 42 · 图解　训练前缀中控制 3 的候选消歧与四个控制的总体进展。各截点共用留出集。</title><text x="50" y="27" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:700">交互前缀</text><rect x="108" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="195" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">500 步</text><rect x="295" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="382" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">2,000 步</text><rect x="482" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="569" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">5,000 步</text><text x="50" y="71" fill="#416895" text-anchor="middle" style="font-size:14px;font-weight:700">条件选择</text><rect x="108" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="195" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">控制 3 有三个候选</text><rect x="295" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="382" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">控制 3 最优解唯一</text><rect x="482" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="569" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">四个控制轴向均正确</text></svg>

<figcaption><b>实验 42 · 图解</b>　训练前缀中控制 3 的候选消歧与四个控制的总体进展。各截点共用留出集。</figcaption></figure>#### 嵌套训练前缀与固定留出集设计

依据原始训练帧索引截取前 N 步对象记录，分别为四个动作重新选择条件。在相同留出集上统计推动命中与误报。各截点独立拟合频数表，平票或未知键均预测静止。测试误差不参与后续选择。

训练流按地图分段连接，每段包含一万步。对象颜色表与样本构造使用了完整训练集，因此本实验评价已识别对象上的条件选择，不能估计自主发现对象所需的交互量。


<table><thead><tr><th>前 N 步</th><th>控制 0</th><th>控制 1</th><th>控制 2</th><th>控制 3</th><th>推动命中</th><th>误报</th></tr></thead><tbody><tr><td>100</td><td>左</td><td>空集</td><td>空集</td><td>下</td><td>195</td><td>261</td></tr><tr><td>500</td><td>横轴</td><td>横轴</td><td>空集</td><td>纵轴</td><td>301</td><td>0</td></tr><tr><td>1,000</td><td>横轴</td><td>横轴</td><td>空集</td><td>纵轴</td><td>301</td><td>0</td></tr><tr><td>2,000</td><td>横轴</td><td>横轴</td><td>空集</td><td>纵轴</td><td>301</td><td>0</td></tr><tr><td>5,000</td><td>横轴</td><td>横轴</td><td>纵轴</td><td>纵轴</td><td>421</td><td>0</td></tr><tr><td>10,000</td><td>横轴</td><td>横轴</td><td>纵轴</td><td>纵轴</td><td>421</td><td>0</td></tr><tr><td>20,000</td><td>横轴</td><td>横轴</td><td>纵轴</td><td>纵轴</td><td>421</td><td>0</td></tr><tr><td>50,000</td><td>横轴</td><td>横轴</td><td>纵轴</td><td>纵轴</td><td>429</td><td>0</td></tr></tbody></table>

<div class="eq">控制 2 的训练推动数　　前 2,000 步为 0　　前 5,000 步为 6</div>
#### 正例缺失下的条件不可辨识性

前 2,000 步中，控制 2 在目标样本中未产生成功推动，空集已能解释全部负例，因而按最短原则被选中。至 5,000 步时，所有控制均选中相应轴线，但仅检出 421 次推动。空间条件得到识别后，具体颜色组合仍可能覆盖不足。

在 500 步截点，控制 3 存在三个并列最小候选，结果受字典序选择影响。至 2,000 步截点，该控制的最优候选才具有唯一性。

> 各截点来自同一训练流的嵌套前缀，并共享留出数据。5,000 步不能解释为适用于其他环境的样本复杂度。

数据与实现　新增复核　paper/monograph/robust.py · robust.json → prefix



<!-- PDF 54 -->
**实验 43**

### 等特征预算下的训练选择与随机选择对照

缩小匹配范围本身就可能提高历史经验的命中率。为分离条件选择与维数缩减的作用，本实验固定保留两格，将训练反馈选出的组合与等概率选取所有双格组合时的期望表现进行比较。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="104" viewBox="0 0 660 104" role="img" aria-label="实验 43 · 图解　429 次真实推动中的命中数。随机双格为枚举全部组合所得的期望值。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 43 · 图解　429 次真实推动中的命中数。随机双格为枚举全部组合所得的期望值。</title><text x="151" y="22.333333333333332" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">均匀随机双格</text><rect x="168" y="10.333333333333332" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="10.333333333333332" width="21.905594405594407" height="14" rx="1" fill="#416895" stroke="none"></rect><text x="556" y="22.333333333333332" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">25.06</text><text x="151" y="57.0" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">完整九格</text><rect x="168" y="45.0" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="45.0" width="115.38461538461539" height="14" rx="1" fill="#00766f" stroke="none"></rect><text x="556" y="57.0" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">132</text><text x="151" y="91.66666666666667" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">训练选择双格</text><rect x="168" y="79.66666666666667" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="79.66666666666667" width="375.0" height="14" rx="1" fill="#b34c21" stroke="none"></rect><text x="556" y="91.66666666666667" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">429</text></svg>

<figcaption><b>实验 43 · 图解</b>　429 次真实推动中的命中数。随机双格为枚举全部组合所得的期望值。</figcaption></figure>#### 双格子集的穷举与均匀选择基线

每个控制均可在 3×3 邻域中选取两个位置，共 36 种组合。各组合使用同一十万步训练流中的对象记录拟合多数决，并在同一留出集上评价。假定各控制均匀选取一个固定组合，先计算该控制下 36 个结果的均值，再对各控制的期望命中数求和。枚举可避免有限次随机抽样产生的波动。

两组具有相同的最终输入尺寸与未知键处理方式。冲突选择器还需比较各候选的训练误差，因此两组训练计算量不同。


<table><thead><tr><th>控制</th><th>实测推动</th><th>均匀选择期望命中</th><th>均匀选择期望误报</th><th>训练选取命中</th></tr></thead><tbody><tr><td>0</td><td>120</td><td>7.86</td><td>7.56</td><td>120</td></tr><tr><td>1</td><td>109</td><td>8.00</td><td>8.22</td><td>109</td></tr><tr><td>2</td><td>123</td><td>4.53</td><td>2.19</td><td>123</td></tr><tr><td>3</td><td>77</td><td>4.67</td><td>2.75</td><td>77</td></tr><tr><td>合计</td><td>429</td><td>25.06</td><td>20.72</td><td>429</td></tr></tbody></table>

<div class="eq">均匀双格的期望推动召回 5.84%　　训练选择的推动召回 100.00%</div>
#### 固定输入维度下的条件选择收益

均匀选择时，部分组合遗漏施力位置或落点，期望命中约 25 次，误报约 21 次。完整九格虽不存在训练冲突，但精确匹配仅检出 132 次推动。相较于两组对照，依据训练冲突选择位置既保留了必要信息，也减少了无关差异造成的匹配失败。

这一结果支持条件选择具有独立于维数缩减的作用。保留施力者的决策树同样检出全部推动，因此尚无证据表明冲突最小化优于决策树。显式条件表的优势在于可以逐项核查所选位置与拒识记录。

> 期望值通过枚举候选计算，未估计重复训练的统计区间。候选空间由研究者限定，验证仅涉及一种规则、调色板及对象定义。

数据与实现　新增复核　paper/monograph/robust.py · robust.json → uniform



<!-- PDF 55 -->
**实验 44**

### 逐帧反馈回放中的空间条件修正

实验 03–04 已验证通行反馈如何影响探索决策。这里沿用先预测、后接收反馈的时序，将更新的对象从已有特征下的通行估计扩展到预测所用的空间位置。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="104" viewBox="0 0 660 104" role="img" aria-label="实验 44 · 图解　2,000 步源经验，每折追加 2,048 帧后，在 429 次实际推动中的命中数。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 44 · 图解　2,000 步源经验，每折追加 2,048 帧后，在 429 次实际推动中的命中数。</title><text x="151" y="22.333333333333332" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">冻结</text><rect x="168" y="10.333333333333332" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="10.333333333333332" width="263.1118881118881" height="14" rx="1" fill="#416895" stroke="none"></rect><text x="556" y="22.333333333333332" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">301</text><text x="151" y="57.0" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">仅追加</text><rect x="168" y="45.0" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="45.0" width="263.1118881118881" height="14" rx="1" fill="#00766f" stroke="none"></rect><text x="556" y="57.0" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">301</text><text x="151" y="91.66666666666667" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">在线修正</text><rect x="168" y="79.66666666666667" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="79.66666666666667" width="368.8811188811189" height="14" rx="1" fill="#b34c21" stroke="none"></rect><text x="556" y="91.66666666666667" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">422</text></svg>

<figcaption><b>实验 44 · 图解</b>　2,000 步源经验，每折追加 2,048 帧后，在 429 次实际推动中的命中数。</figcaption></figure>#### 反馈时序与地图留出协议

取源训练流的前 2,000 或 5,000 步建立初始模型。将 78 张留出地图分为四折，每折的反馈地图和评分地图互斥。按原有轨迹顺序回放，在整帧预测完成后才读取箱体移动反馈。冻结组保留源记忆，追加组更新频数并固定源位置，修正组在预测与反馈不一致时重新比较 46 种空间候选。


<table><thead><tr><th>源步数</th><th>每折反馈帧</th><th>冻结命中</th><th>仅追加命中</th><th>修正命中</th><th>修正误报</th></tr></thead><tbody><tr><td>2,000</td><td>0</td><td>301</td><td>301</td><td>301</td><td>0</td></tr><tr><td>2,000</td><td>32</td><td>301</td><td>301</td><td>334</td><td>6</td></tr><tr><td>2,000</td><td>128</td><td>301</td><td>301</td><td>388</td><td>0</td></tr><tr><td>2,000</td><td>2,048</td><td>301</td><td>301</td><td>422</td><td>0</td></tr><tr><td>5,000</td><td>2,048</td><td>421</td><td>422</td><td>422</td><td>0</td></tr></tbody></table>

<small>种子 42 的四折共 429 次推动。每帧可包含多个对象，反馈预算按帧计。</small>
#### 新反例对条件选择的影响

2,000 步源模型缺少控制 2 的成功推动样本，最初选为空条件。四折都在收到新反馈后找回轴向双格。早期修正产生过误报，后续反馈使最终推动召回从 70.16% 增至 98.37%，最终误报为零。5,000 步源模型已选中正确位置，追加组和修正组表现一致。

> 数据来自回放，修正不会改变既有动作序列。对象中心沿用源数据中的识别结果，独立探针衡量修正后的单步预测。

数据与实现　experiments/online_conditions.py · results/tinyworld/online_conditions.json



<!-- PDF 56 -->
**实验 45**

### 相同反馈预算下的空间条件选择对照

实验 44 的收益可能来自更多训练反馈，也可能来自重新选择空间位置。本实验在相同反馈预算下与固定条件及其他学习方法比较。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="104" viewBox="0 0 660 104" role="img" aria-label="实验 45 · 图解　同预算下的平均推动命中数。固定双格使用人工先验，修正组从反馈确定位置。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 45 · 图解　同预算下的平均推动命中数。固定双格使用人工先验，修正组从反馈确定位置。</title><text x="151" y="22.333333333333332" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">固定双格</text><rect x="168" y="10.333333333333332" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="10.333333333333332" width="368.8811188811189" height="14" rx="1" fill="#416895" stroke="none"></rect><text x="556" y="22.333333333333332" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">422</text><text x="151" y="57.0" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">箱体中心 VRR</text><rect x="168" y="45.0" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="45.0" width="368.53146853146853" height="14" rx="1" fill="#00766f" stroke="none"></rect><text x="556" y="57.0" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">421.6</text><text x="151" y="91.66666666666667" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">在线修正</text><rect x="168" y="79.66666666666667" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="79.66666666666667" width="368.8811188811189" height="14" rx="1" fill="#b34c21" stroke="none"></rect><text x="556" y="91.66666666666667" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">422</text></svg>

<figcaption><b>实验 45 · 图解</b>　同预算下的平均推动命中数。固定双格使用人工先验，修正组从反馈确定位置。</figcaption></figure>#### 经验数量、输入条件与预测器对照

用五个种子重排地图与反馈顺序。比较冻结、仅追加、完整九格、人工固定双格、逐动作决策树、箱体中心视觉重写规则（VRR）[10] 及在线修正。VRR 以动作前后视觉变化提取重写范围，按箱体中心观测适配。每折各组共享输入对象、反馈记录和探针，决策树在每个检查点重训。


<table><thead><tr><th>方法</th><th>平均推动命中</th><th>召回率</th><th>平均误报</th><th>平均无匹配</th></tr></thead><tbody><tr><td>冻结</td><td>301.0</td><td>70.16%</td><td>0</td><td>590.0</td></tr><tr><td>仅追加</td><td>301.2</td><td>70.21%</td><td>0</td><td>121.6</td></tr><tr><td>完整九格</td><td>43.2</td><td>10.07%</td><td>0</td><td>17,957.8</td></tr><tr><td>固定双格</td><td>422.0</td><td>98.37%</td><td>0</td><td>182.8</td></tr><tr><td>逐动作决策树</td><td>425.2</td><td>99.11%</td><td>33.6</td><td>0</td></tr><tr><td>箱体中心 VRR</td><td>421.6</td><td>98.28%</td><td>0</td><td>660.4</td></tr><tr><td>在线修正</td><td>422.0</td><td>98.37%</td><td>0</td><td>182.8</td></tr></tbody></table>

<small>2,000 步源经验加每折 2,048 帧反馈。每个种子均在同一组 429 次推动上评分。</small>
#### 人工条件与学习条件的表现

在线修正最终达到人工固定双格的表现。低反馈预算下，提前提供正确位置的固定双格更有效。决策树平均多识别 3.2 次推动，同时产生 33.6 次误报。视觉重写规则的推动识别与在线修正接近。

> 各方法使用等量反馈，计算量有差异。种子重排共享评分样本，仅用于观察地图划分与反馈顺序带来的变动。

数据与实现　experiments/online_condition_baselines.py · results/tinyworld/online_condition_baselines.json



<!-- PDF 57 -->
**实验 46**

### 布局、色表与动作机制变化下的经验迁移

跨图结果混合了外观差异与动作规则差异。本实验固定状态和动作探针，分别改变色表与推动规则。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="104" viewBox="0 0 660 104" role="img" aria-label="实验 46 · 图解　局部禁推条件下，每折收到 256 帧反馈时的变更案例平均误报数。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 46 · 图解　局部禁推条件下，每折收到 256 帧反馈时的变更案例平均误报数。</title><text x="151" y="22.333333333333332" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">冻结源经验</text><rect x="168" y="10.333333333333332" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="10.333333333333332" width="365.8536585365854" height="14" rx="1" fill="#416895" stroke="none"></rect><text x="556" y="22.333333333333332" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">120</text><text x="151" y="57.0" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">合并源与目标反馈</text><rect x="168" y="45.0" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="45.0" width="235.97560975609758" height="14" rx="1" fill="#00766f" stroke="none"></rect><text x="556" y="57.0" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">77.4</text><text x="151" y="91.66666666666667" fill="#17394d" text-anchor="end" style="font-size:14px;font-weight:700">定向重置</text><rect x="168" y="79.66666666666667" width="375" height="14" rx="2" fill="#edf2f4" stroke="none"></rect><rect x="168" y="79.66666666666667" width="129.26829268292684" height="14" rx="1" fill="#b34c21" stroke="none"></rect><text x="556" y="91.66666666666667" fill="#17394d" text-anchor="start" style="font-size:14px;font-weight:700">42.4</text></svg>

<figcaption><b>实验 46 · 图解</b>　局部禁推条件下，每折收到 256 帧反馈时的变更案例平均误报数。</figcaption></figure>#### 配对探针及按控制更新

以 5,000 步源经验为起点。布局对照使用原探针。色表干预通过与源色表不重叠的一一映射同时替换前后帧颜色。机制干预保留动作前画面，将控制 2 的 123 次原可推动转移改为静止。比较冻结、合并源与目标反馈及定向重置。某控制累积三帧已见键误判后，重置组以已收集的目标反馈重新拟合该控制。


<table><thead><tr><th>测试场景</th><th>初始结果</th><th>256 帧</th><th>2,048 帧</th></tr></thead><tbody><tr><td>仅换布局</td><td>命中 421/429</td><td>更新组 421/429</td><td>更新组 422/429</td></tr><tr><td>更换色表</td><td>命中 0/429</td><td>更新组 385/429</td><td>更新组 422/429</td></tr><tr><td>禁止控制 2 推动</td><td>变更案例误报 120/123</td><td>合并 77.4，重置 42.4</td><td>合并与重置均为 0</td></tr></tbody></table>

<small>反馈帧数按折计。计数按五组反馈顺序汇总。</small>
#### 外观失配与规则失效的差异

新布局保留了可复用的动作条件。更换色表使精确颜色键全部失配，恢复依赖目标反馈。改变机制后，旧键能匹配却产生错误结果，定向重置降低了中期误报。20 次机制回放中，重置均只发生在受影响的控制上，其他方向的推动召回与合并组一致。

> 机制干预基于反事实单步探针，后继画面不进入后续轨迹。重置阈值属于探索性设定，旧地图保持性及任务达成仍需单独评估。

数据与实现　experiments/isolated_transfer.py · results/tinyworld/isolated_transfer.json



<!-- PDF 58 -->
**实验 47**

### 图块分辨率与结构编码对跨版本迁移的影响

实验 46 的换色对照揭示了精确 RGB 键的局限。回到宝可梦两版，用相同的注意力近邻模型检验图块分辨率、色度和边缘对迁移的作用。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="132" viewBox="0 0 660 132" role="img" aria-label="实验 47 · 图解　4×4 图块输入的跨版本融合准确率。跳跃命中与误报见正文。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 47 · 图解　4×4 图块输入的跨版本融合准确率。跳跃命中与误报见正文。</title><text x="50" y="27" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:700">图块输入</text><rect x="108" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="195" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">原始 RGB</text><rect x="295" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="382" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">低色度 RGB</text><rect x="482" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="569" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">亮度与边缘</text><text x="50" y="71" fill="#416895" text-anchor="middle" style="font-size:14px;font-weight:700">红→火红</text><rect x="108" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="195" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">34.65%</text><rect x="295" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="382" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">82.94%</text><rect x="482" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="569" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">82.68%</text><text x="50" y="115" fill="#b34c21" text-anchor="middle" style="font-size:14px;font-weight:700">火红→红</text><rect x="108" y="93" width="174" height="34" rx="4" fill="#fbe6d7" stroke="none"></rect><text x="195" y="115" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">86.77%</text><rect x="295" y="93" width="174" height="34" rx="4" fill="#fbe6d7" stroke="none"></rect><text x="382" y="115" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">85.83%</text><rect x="482" y="93" width="174" height="34" rx="4" fill="#fbe6d7" stroke="none"></rect><text x="569" y="115" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">92.51%</text></svg>

<figcaption><b>实验 47 · 图解</b>　4×4 图块输入的跨版本融合准确率。跳跃命中与误报见正文。</figcaption></figure>#### 等交互预算下的六种图块输入

两个版本分别使用源区 2,000 步经验，在三个种子及两种迁移方向上比较六种输入。4×4 采用块平均，16×16 保留像素。低色度组保留原色度的 25%，结构组采用亮度及横纵亮度绝对差。模型均输出 24 维图块特征，在以智能体为中心的 5×5 视野中按动作条件注意力检索七个同动作近邻。


<table><thead><tr><th>图块输入</th><th>红→火红</th><th>火红→红</th><th>跳跃命中 红→火红</th><th>跳跃命中 火红→红</th></tr></thead><tbody><tr><td>4×4 RGB</td><td>34.65%</td><td>86.77%</td><td>47/978</td><td>0/870</td></tr><tr><td>4×4 低色度</td><td>82.94%</td><td>85.83%</td><td>50/978</td><td>0/870</td></tr><tr><td>4×4 亮度与边缘</td><td>82.68%</td><td>92.51%</td><td>883/978</td><td>404/870</td></tr><tr><td>16×16 RGB</td><td>73.24%</td><td>83.51%</td><td>0/978</td><td>0/870</td></tr><tr><td>16×16 低色度</td><td>79.77%</td><td>81.19%</td><td>0/978</td><td>0/870</td></tr><tr><td>16×16 亮度与边缘</td><td>79.17%</td><td>45.35%</td><td>0/978</td><td>0/870</td></tr></tbody></table>

<small>完整位移准确率为三个种子的均值。跳跃计数合计三个种子在共享探针上的预测。</small>
#### 总体迁移与跳跃识别

降低色度改善了红版到火红版的总体准确率，跳跃命中变化较小。4×4 亮度与边缘输入在两个方向均提高跳跃命中，红到火红的跳跃误报由 60 增至 188，反向维持为零。采用 16×16 的三个融合模型均未识别跨版跳跃。

> 16×16 同时增大首层参数量。实验评价输入编码的迁移表现，24 维输出保持固定。两个版本还存在地图与机制差异。

数据与实现　experiments/pokemon_tile_inputs.py · results/ewm/tile_inputs.csv



<!-- PDF 59 -->
**实验 48**

### 实时探索中的空间条件修正与旧地图回测

实验 44–46 在固定轨迹中复现了空间条件修正。本实验将同一更新原则接入实验 03–04 的主动探索流程，检验修正是否会改变后续动作及旧地图判断。

<figure class="studyfig"><svg xmlns="http://www.w3.org/2000/svg" width="660" height="88" viewBox="0 0 660 88" role="img" aria-label="实验 48 · 图解　两个实验组的轨迹及各检查点结果完全重合，累计条件切换次数为零。" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>实验 48 · 图解　两个实验组的轨迹及各检查点结果完全重合，累计条件切换次数为零。</title><text x="50" y="27" fill="#00766f" text-anchor="middle" style="font-size:14px;font-weight:700">在线探索</text><rect x="108" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="195" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">六张目标地图</text><path d="M283 22 L293 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M293 22 L287.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="295" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="382" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">十个配对种子</text><path d="M470 22 L480 22" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 24.98128082706242" stroke="#00766f" stroke-width="1.4" fill="none"></path><path d="M480 22 L474.7930849219341 19.01871917293758" stroke="#00766f" stroke-width="1.4" fill="none"></path><rect x="482" y="5" width="174" height="34" rx="4" fill="#daf0eb" stroke="none"></rect><text x="569" y="27" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">每条轨迹一万步</text><text x="50" y="71" fill="#416895" text-anchor="middle" style="font-size:14px;font-weight:700">回测旧图</text><rect x="108" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="195" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">初始准确率 98.36%</text><path d="M283 66 L293 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M293 66 L287.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="295" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="382" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">更新后准确率 98.89%</text><path d="M470 66 L480 66" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 68.98128082706242" stroke="#416895" stroke-width="1.4" fill="none"></path><path d="M480 66 L474.7930849219341 63.01871917293758" stroke="#416895" stroke-width="1.4" fill="none"></path><rect x="482" y="49" width="174" height="34" rx="4" fill="#e2ebf6" stroke="none"></rect><text x="569" y="71" fill="#17394d" text-anchor="middle" style="font-size:14px;font-weight:400">正确判断退化 0 次</text></svg>

<figcaption><b>实验 48 · 图解</b>　两个实验组的轨迹及各检查点结果完全重合，累计条件切换次数为零。</figcaption></figure>#### 配对在线探索与固定旧图探针

使用红版、火红版的六张测试地图及十个配对种子，每条轨迹执行 10,000 个动作。两组用尼比市经验选择相同的初始条件，共用探索策略和频数更新。修正组仅在已匹配经验的预测与实际反馈冲突后，为该控制重选空间位置。候选包含目标格与智能体周围至多两格。旧地图回测使用两个版本尼比市的固定合法入口探针。


<table><thead><tr><th>第 10,000 步</th><th>固定条件，仅追加</th><th>允许修正条件</th></tr></thead><tbody><tr><td>尝试覆盖率</td><td>53.82%</td><td>53.82%</td></tr><tr><td>各自／共同未尝试格准确率</td><td>80.78%</td><td>80.78%</td></tr><tr><td>每条轨迹平均碰撞</td><td>1,844.87</td><td>1,844.87</td></tr><tr><td>旧地图动作判断准确率</td><td>98.89%</td><td>98.89%</td></tr><tr><td>旧地图由对变错的探针</td><td>0</td><td>0</td></tr></tbody></table>

<small>地图等权，随后对种子取均值。碰撞为执行动作后位置未变。</small>
#### 覆盖、碰撞与旧图保持性

所有控制初始均只依赖目标格。60 组配对均未观测到满足唯一定位及经验写入要求的已见键反馈冲突，因而未触发条件切换。两组动作序列和环境结果逐步一致。追加经验后，旧地图平均准确率由 98.36% 提高到 98.89%。

> 该结果衡量当前静态地形中的触发机会和追加后的保持性。发生条件切换后的旧图保持性仍待验证。

数据与实现　spatial/condition_coverage.py · results/condition_coverage/paired.csv



<!-- PDF 60 -->
### 局部条件的经验充分性与框架集成

以向右推动为例，分析同一交互记录在不同推理模块中的使用方式及其成立所需的假设。

#### 10.3　局部条件的经验充分性

给定动作 a 的有限记录集，若任意两条在位置子集 S 上颜色相同的记录均具有相同反馈，则称 S 对该记录集具有经验充分性。此定义等价于 Eₐ(S)=0。若同一键包含两种反馈，多数决至少误判一条记录。反之，每个键均可唯一确定反馈。本文将这一致性特征选择判据 [24] 应用于按控制分组的空间条件，并在留出地图上验证物体动作预测。

若 S 具有经验充分性，则其任意超集在训练集上也具有该性质。增加条件只会细分已有记录组，不会合并反馈不同的组。因此，完整九格也可实现零训练冲突，但更细的分组可能降低新地图的匹配率。训练误差不足以同时衡量条件的一致性与可迁移性。


<table><thead><tr><th>调用阶段</th><th>输入和操作</th><th>该层交付的结果</th></tr></thead><tbody><tr><td>记录</td><td>保存原始局部画面、控制和固定坐标后帧</td><td>下一次可重切的经验</td></tr><tr><td>条件选择</td><td>以箱子为中心比较候选键内的反馈</td><td>控制 0 读取位置 3 和 5</td></tr><tr><td>可达判断</td><td>从当前位置搜索不推动的连通分量</td><td>左施力点能否到达</td></tr><tr><td>局部预测</td><td>将施力者放在左侧，查询两侧颜色键</td><td>中心是否可能变化</td></tr><tr><td>任务推理</td><td>若可推，更新布局与可达区域</td><td>一条候选推动边</td></tr><tr><td>独立评分</td><td>从真实起点回放走位与推动</td><td>该边能否兑现</td></tr></tbody></table>

#### 10.4　集成边界

表中列示各模块的接口关系。已完成的关卡搜索调用四棵决策树，尚未接入实验 41 的双格选择器。后续评价应对照环境真值核查更换选择器后新增与缺失的候选边，再评估这些差异对整关达成率的影响。

数据与实现　依据　实验 03–04、31–34、41–48　·　充分性限于当前反馈、样本集合和候选空间。



<!-- PDF 61 -->
### 经验复用框架的实验依据与适用范围

框架的评价分别考察对照实验所支持的性能差异、现有系统已实现的功能和仍待验证的研究假设。


<table><thead><tr><th>困难</th><th>框架怎样处理</th><th>实际证据与边界</th></tr></thead><tbody><tr><td>地图变了，完整输入几乎不再出现</td><td>保留动作造成的变化，在新画面上逐步选择</td><td>实验 24 中 10,158 个新输入。已见变化上分步高 6.17 个百分点</td></tr><tr><td>相同目标外观有时可动、有时不可动</td><td>允许把视角转到候选对象，保留施力者</td><td>实验 31 中删除施力者后推动召回只有 3.26%</td></tr><tr><td>观察过多导致近邻极少</td><td>用训练冲突搜索较小的空间条件集合</td><td>实验 41 中四个控制各有唯一零错双格，留出推动全部命中</td></tr><tr><td>观察太少导致远处状态缺失</td><td>把初始记忆与每步网络输入分开</td><td>实验 28 中离开起始范围时，由 0.35% 提至 96.86%</td></tr><tr><td>视觉类似未必功能相同</td><td>独立保存视觉、功能预测和实测记录</td><td>实验 12 可定位同簇冲突。自动修正仍待验证</td></tr><tr><td>不知道错在候选还是模型</td><td>分开候选上界、内部验证、真实重放</td><td>实验 38 五步候选上界距验证结果约 0.23 个百分点</td></tr><tr><td>搜索方向和经验表示同时变化</td><td>正反向共用规则、预算与真实评分器</td><td>实验 40 两者成功集一致，反向多扩展约 14.3%</td></tr></tbody></table>

#### 10.5　全局记忆与局部条件选择的互补性

对一次推动而言，邻域中与施力及落点无关的位置可能降低检索覆盖率。对于后续动作，这些位置又可能成为必要条件。实验 43 表明，任意保留两格难以取得相同效果。实验 42 则表明，早期样本可能不足以揭示必要条件。综合两项结果，保留原始交互记录、在查询阶段依据动作和对象选择条件，有利于在新证据出现后重新估计适用范围。

数据与实现　证据范围　实验 12、24、28、31、38、40–43。没有把不同协议的准确率相加。



<!-- PDF 62 -->
### 与既有方法的比较及证据边界

鉴于各项研究的平台与评价协议存在差异，以下比较聚焦于研究对象、表征方式和验证方法。


<table><thead><tr><th>直接先例</th><th>原文处理的问题</th><th>本文补充了什么</th><th>仍欠缺的证据</th></tr></thead><tbody><tr><td>可供性学习 [5,9]</td><td>从交互效果学习对象或区域的动作可能性</td><td>把视觉、预测、实际入口独立保存，对缺测和跳跃分别核对</td><td>未开展真实机器人与跨传感器实验</td></tr><tr><td>惊讶学习与类别修正 [7,8]</td><td>利用预测失配提出新条件，或吸收、派生类别</td><td>对缓存中的冲突穷举小型位置集，再冻结到新关卡检验</td><td>尚未由在线失败自主触发更新</td></tr><tr><td>功能等价 [6] 与双模拟 [3]</td><td>比较效果或递归比较奖励和未来状态</td><td>按动作、按可观测维度比较，避免假设未知方向失败</td><td>局部等价不推出长期策略等价</td></tr><tr><td>视觉重写规则 [10]</td><td>把局部视觉变化表示为可预测和搜索的规则</td><td>保留位移和正反前提，在相同规则上逐任务核对搜索方向</td><td>原子可能漏掉不变条件</td></tr><tr><td>局部前向模型 [16]</td><td>从局部格子转移预测后继状态</td><td>在对象中心对照不同查询范围，并从训练冲突反选位置</td><td>没有在相同代码下复现原论文全流程</td></tr><tr><td>多步模型 [13]</td><td>直接训练长跨度预测以控制累积误差</td><td>在离散差分词表中拆出新输入、已见输出与推动窗口</td><td>尚缺等计算预算和从零训练</td></tr><tr><td>路径与宏操作 [14,15]</td><td>复用历史路径或动作序列以改善规划</td><td>保留中间颜色约束，并核验组合后真实终态</td><td>未测复合经验加速</td></tr></tbody></table>

#### 10.6　方法贡献与验证范围

近邻检索、动作条件注意力与状态搜索均有既有研究基础。本文的方法贡献主要体现为以统一的交互记录组织预测证据，通过视觉与效果之间的冲突定位可能遗漏的条件，并在独立样本上检验条件的适用性。实验 45 统一了本项目中各实现的观测与反馈预算。在线修正最终达到人工固定双格的表现，箱体中心 VRR 对照亦接近。该比较适用于当前任务与实现。



<!-- PDF 63 -->
### 研究结论与后续验证方案

后续研究需要逐步放宽对象中心与候选位置数量的先验约束，检验模型能否依据新增反例识别并修正经验的适用条件。

#### 10.7　从反馈修正到闭环验证

实验 03–04 已在实时地形探索中利用新反馈调整通行预测与候选目标排序，实验 06–08 则分别定义训练尝试覆盖与全图预测覆盖。实验 44–46 使用固定动作轨迹检验空间条件修正。实验 48 随后将两条路径接入同一实时探索流程。原静态地图未产生符合写入条件的冲突，修正组与追加组的轨迹一致。

在固定局部观测预算下，动作执行前记录预测值及其引用的历史经验，执行后记录真实变化。当同一条件下反复出现不同反馈时，应先排查位置配准误差和观测噪声，再生成候选位置。分别保留冲突样本与一致样本，以减少仅使用失败记录造成的选择偏差。

候选空间与触发阈值仅在源地图上确定，各组在新地图上采用相同试探预算并随机分配试探。每次修正前预留独立样本，同时评价新增条件对冲突的解释能力及其对既有判断的影响。仅当简化条件在独立验证集上的表现不劣于原条件时，才合并规则。

进一步引入局部观测无法辨识的机制，例如交换同色地块的隐藏状态，或令推动依赖不可见开关。允许模型拒绝预测，并统计证据不足时的高置信度错误，以评估其对可辨识性边界的判断能力。


<table><thead><tr><th>待验证主张</th><th>严格对照</th><th>否定或削弱主张的结果</th></tr></thead><tbody><tr><td>冲突引导采集更有效</td><td>等次数随机试探、按熵试探</td><td>新图错误与旧图遗忘都不改善</td></tr><tr><td>自动找条件能迁移</td><td>随机掩码、固定掩码、完整局部图</td><td>只在已知对象中心与固定色表有效</td></tr><tr><td>分步优于直接长预测</td><td>同样推理预算，从零训练 1 至 5 步</td><td>计算对齐后差距消失或方向反转</td></tr><tr><td>有益于强化学习</td><td>同预算 DQN、等参数控制、冻结模块、打乱模块</td><td>跨图成功率和样本效率无改善</td></tr></tbody></table>

#### 10.8　结论

现有证据支持在所测离散环境中，以单步动作和少量相关空间条件组织视觉交互经验。时间分解使中间状态可用于后续预测，空间条件选择减少了无关背景对复用的限制，目标回放则独立检验了组合结果的可执行性。这些机制在未见动力学下能否保持有效，仍需进一步验证。

数据与实现　已完成实时接入和追加经验后的旧地图回测。发生条件切换后的行动收益与旧图保持性仍待验证。




## 附录与参考文献

<!-- PDF 64 -->
### 复核顺序与数据字典

部分实验版本共用缓存。结果复核按数据来源、模型配置、评价协议与统计汇总四个层次展开。

#### 附录 A　实验复核流程

本文依据项目已有记录汇总结果，未重新训练全部模型。单步与两步逐帧复算脚本位于 paper/ieee/exhibits.py。长篇研究稿的 collect.py 提取结果并重算配对统计，audit.py 根据已保存的对象样本选择空间条件。book.py 读取三个 JSON 快照生成排版内容，随附 HTML 支持离线阅读。

各页下方列示相应结果文件。summary、runs、paired 通常分别表示组均值、逐次记录与种子内配对差值。事件命中率采用对应子集的样本数为分母。未知键（unknown）、缺测（missing）与受阻（blocked）具有不同统计含义，应分别处理。


<table><thead><tr><th>复核对象</th><th>优先入口</th><th>需要固定</th></tr></thead><tbody><tr><td>静态空间与覆盖</td><td>SPATIAL.md、out/versions</td><td>版本、测试区、动作流、重置方式</td></tr><tr><td>方向地形</td><td>spatial/directional.py、rotation.py</td><td>条件三类与完整位移空间</td></tr><tr><td>迁移与辅助对齐</td><td>experiments/reuse_data.py、profiles4.py</td><td>源记忆、测试探针、动作置换</td></tr><tr><td>动作对</td><td>experiments/tiny_chains.py、tiny_rollout.py</td><td>起点、动作顺序、差分词表</td></tr><tr><td>多步轨迹</td><td>tiny_horizons.py、tiny_large.py</td><td>是否同批起点、中央或全窗</td></tr><tr><td>物体候选</td><td>paired_views.py、next_push.py</td><td>样本单位为箱子或候选边</td></tr><tr><td>任务与状态图</td><td>inverse_goals.py、paired_search.py</td><td>棋盘相等或箱子归位、动作计价</td></tr></tbody></table>

#### 统计约束

相邻时间窗口可能共享帧，同一时刻可能产生多个箱体样本，聚类配对也会重复使用同一格。估计跨地图不确定性时，可按地图和采样流分层重抽样，另行报告参数初始化带来的变异。仅含三次训练的实验保留各次计数。



<!-- PDF 65 -->
### 参考文献与资料 · 价值、表征与认知修正

条目按主题分列。点击英文题名可打开论文、出版页面或项目来源。

<div class="ref" id="r1"><b>[1]</b><div>V. Mnih et al.. <a href="https://arxiv.org/abs/1312.5602">Playing Atari with Deep Reinforcement Learning</a>. arXiv:1312.5602, 2013.</div>
</div>
<div class="ref" id="r2"><b>[2]</b><div>A. Pritzel et al.. <a href="https://arxiv.org/abs/1703.01988">Neural Episodic Control</a>. ICML, 2017.</div>
</div>
<div class="ref" id="r3"><b>[3]</b><div>A. Zhang et al.. <a href="https://arxiv.org/abs/2006.10742">Learning Invariant Representations for Reinforcement Learning without Reconstruction</a>. ICLR, 2021.</div>
</div>
<div class="ref" id="r4"><b>[4]</b><div>S. Griffith et al.. <a href="https://shanedgriffith.github.io/research/2009_ICDL_griffith_et_al.pdf">Toward Interactive Learning of Object Categories by a Robot: A Case Study with Container and Non-Container Objects</a>. IEEE ICDL, 2009.</div>
</div>
<div class="ref" id="r5"><b>[5]</b><div>E. Uğur, E. Oztop and E. Şahin. <a href="https://bicr.atr.jp/~erhan/Papers/UgurOztopSahin2011.pdf">Goal emulation and planning in perceptual space using learned affordances</a>. Robotics and Autonomous Systems, 59(7–8), 580–595, 2011.</div>
</div>
<div class="ref" id="r6"><b>[6]</b><div>M. Andries et al.. <a href="https://doi.org/10.3389/fnbot.2018.00026">Affordance Equivalences in Robotics: A Formalism</a>. Frontiers in Neurorobotics, 12, 26, 2018.</div>
</div>
<div class="ref" id="r7"><b>[7]</b><div>N. Ranasinghe and W.-M. Shen. <a href="https://robots.isi.edu/prl/ranasinghe2008-surprise-based-learning-for-developmental-robotics.pdf">Surprise-Based Learning for Developmental Robotics</a>. 2008. DOI 10.1109/LAB-RS.2008.18.</div>
</div>
<div class="ref" id="r8"><b>[8]</b><div>E. Uğur and J. Piater. <a href="https://doi.org/10.1109/HUMANOIDS.2015.7363477">Refining discovered symbols with multi-step interaction experience</a>. IEEE-RAS Humanoids, 2015.</div>
</div>


<!-- PDF 66 -->
### 参考文献与资料 · 视觉动力学与经验组合

条目按主题分列。点击英文题名可打开论文、出版页面或项目来源。

<div class="ref" id="r9"><b>[9]</b><div>T. Nagarajan and K. Grauman. <a href="https://arxiv.org/abs/2008.09241">Learning Affordance Landscapes for Interaction Exploration in 3D Environments</a>. NeurIPS, 33, 2020.</div>
</div>
<div class="ref" id="r10"><b>[10]</b><div>Y. Xie, M. Li, S. Yu and M. Littman. <a href="https://arxiv.org/abs/2112.05218">Learning Generalizable Behavior via Visual Rewrite Rules</a>. AAAI Workshop on Reinforcement Learning in Games, 2022.</div>
</div>
<div class="ref" id="r11"><b>[11]</b><div>M. Asai and A. Fukunaga. <a href="https://arxiv.org/abs/1705.00154">Classical Planning in Deep Latent Space: Bridging the Subsymbolic-Symbolic Boundary</a>. AAAI, 2018.</div>
</div>
<div class="ref" id="r12"><b>[12]</b><div>S. Racanière et al.. <a href="https://arxiv.org/abs/1707.06203">Imagination-Augmented Agents for Deep Reinforcement Learning</a>. NeurIPS, 30, 2017.</div>
</div>
<div class="ref" id="r13"><b>[13]</b><div>K. Asadi et al.. <a href="https://arxiv.org/abs/1905.13320">Combating the Compounding-Error Problem with a Multi-step Model</a>. arXiv:1905.13320, 2019.</div>
</div>
<div class="ref" id="r14"><b>[14]</b><div>E. Pairet, C. Chamzas, Y. R. Petillot and L. E. Kavraki. <a href="https://doi.org/10.1109/LRA.2021.3063063">Path Planning for Manipulation Using Experience-Driven Random Trees</a>. IEEE Robotics and Automation Letters, 2021.</div>
</div>
<div class="ref" id="r15"><b>[15]</b><div>A. Botea, M. Enzenberger, M. Müller and J. Schaeffer. <a href="https://new.aaai.org/Library/JAIR/Vol24/jair24-015.php">Macro-FF: Improving AI Planning with Automatically Learned Macro-Operators</a>. JAIR, 24, 581–621, 2005.</div>
</div>
<div class="ref" id="r16"><b>[16]</b><div>A. Dockhorn et al.. <a href="https://arxiv.org/abs/1909.00442">Learning Local Forward Models on Unforgiving Games</a>. IEEE CoG, 2019.</div>
</div>


<!-- PDF 67 -->
### 参考文献与资料 · 搜索方法与环境来源

条目按主题分列。点击英文题名可打开论文、出版页面或项目来源。

<div class="ref" id="r17"><b>[17]</b><div>A. Junghanns and J. Schaeffer. <a href="https://www.sciencedirect.com/science/article/pii/S0304397500000803">Sokoban: Improving the search with relevance cuts</a>. Theoretical Computer Science, 252, 151–175, 2001.</div>
</div>
<div class="ref" id="r18"><b>[18]</b><div>pret contributors. <a href="https://github.com/pret/pokered/blob/1982c0c7c5fee5ce28c6e3406cca1f4dc6b2b9c7/data/tilesets/ledge_tiles.asm">pokered / data / tilesets / ledge_tiles.asm</a>. 红版跳台组合，提交 1982c0c7.</div>
</div>
<div class="ref" id="r19"><b>[19]</b><div>pret contributors. <a href="https://github.com/pret/pokefirered/blob/ce6406d8c2eaf46d543c8a2606de0c3cb1951982/src/event_object_movement.c">pokefirered / src / event_object_movement.c</a>. 火红版方向机制，提交 ce6406d8.</div>
</div>
<div class="ref" id="r20"><b>[20]</b><div>D. Joffe et al.. <a href="https://github.com/davidjoffe/sokoban/blob/8719493ee18ade34ef047ed343ad97eb7e3d9b6a/data/sokoban/levels/default.txt">SYASokoban / default.txt</a>. Classic90 关卡来源，提交 8719493e.</div>
</div>
<div class="ref" id="r21"><b>[21]</b><div>selfboot. <a href="https://github.com/selfboot/ai_gallery">AI Gallery</a>. 历史导入的主线与扩展布局，记录见 results/ai_gallery/catalog.csv.</div>
</div>
<div class="ref" id="r22"><b>[22]</b><div>Gym-Sokoban contributors. <a href="https://pypi.org/project/gym-sokoban/0.0.6/">gym-sokoban</a>. 项目依赖 0.0.6，Gym 适配器见 environments/sokoban/adapter.py.</div>
</div>
<div class="ref" id="r23"><b>[23]</b><div>A. Dittadi, T. Bolander and O. Winther. <a href="https://doi.org/10.29007/s8jk">Learning to Plan from Raw Data in Grid-based Games</a>. GCAI 2018, proceedings pp. 54–67, 2019.</div>
</div>
<div class="ref" id="r24"><b>[24]</b><div>M. Dash and H. Liu. <a href="https://doi.org/10.1016/S0004-3702(03)00079-1">Consistency-based search in feature selection</a>. Artificial Intelligence, 2003. DOI 10.1016/S0004-3702(03)00079-1.</div>
</div>
#### 资源使用与方法说明

[17] 用相关性剪枝处理推动搜索的组合复杂性。本文的剪枝按死格、冻结和匹配条件实现，未复现该文的相关性剪枝。[18–19] 是方向地形依据，静态红版图像另依赖本地校准材料。[20–22] 用于关卡布局和环境接口。本文只分发汇总和分析脚本，不随稿件重发游戏素材。

初稿由生成式 AI 协助组织文字、整理文献和编写离线复核脚本。稿件未指定作者和院校，不构成学位授予文件。正式投稿前须由研究者核对原始实验、署名及目标机构的披露要求。
