# OpenSpiRobs 创新点：是什么 · 为什么要改进

对照论文 Wang / Freris / Wei, *Device* 3:100646 (arXiv:2303.09861) 原文与 `Open-Spiral-Robots/design-tool/spiral_robot/` 的实际实现。「是什么」写做到的内容，「为什么要改」对应论文原文的具体局限。

论文的核心贡献是一条纯几何设计方程（常数 `b` 的对数螺线）加一套开环缠绕抓取策略；
其 Discussion 明确把「逆运动学 + 动力学模型 + 反馈控制」列为首要未来工作，
Note S2 明确说它的承载分析（Eq.16 力矩平衡，Figure 2G 的 260× 自重实验以它为依据）忽略了三项因素，只是理论上限，
Note S4 明确把吸盘推迟为未来工作。下面 11 项 + 6 项额外实现都沿这些缺口展开。

**状态统计：已完成 7 项 · 部分完成 2 项 · 未开工 2 项 · 清单外额外 6 项**

---

## 一、11 个创新点逐项对照

### #1 变螺距螺旋 `b(s)` — 已完成

**是什么**：把论文里唯一的常数 `b = cot ψ` 变成沿曲线变化的函数 `b(θ)` 或 `b(s)`：`r(θ)=a·exp(∫b dθ)`，弧长参数化用 `solve_ivp` 解耦合 ODE；采用精确曲率 `κ=(1+b²−db/dθ)/(r(1+b²)^{3/2})` 替代只适用于常数 `b` 的 `κ=sinψ/r`；反向再用 L-BFGS-B 从目标性能反解最优 `b(s)` 并求 Pareto 前沿。模块：`variable_spiral.py`、`optimal_design.py`。

**为什么要改**：论文 Eq.1 把单一常数 `b` 强加给整条臂，正文 Figure 2E/2F 指出小锥角（小 `b`）带来大工作空间，大锥角（大 `b`）带来可抓更小物体与更大承载力——刚度/承载与灵巧/可达被同一个标量锁死，无法根部刚性支撑、尖端精细接触。把参数变成函数即可解耦；同时简写式 `κ=sinψ/r` 只在 `b` 恒定时成立，变螺距下曲率误差可达约 80%，会继续污染 Capstan 摩擦与接触修正模型。

### #2 广义螺旋族 — 已完成

**是什么**：把对数、阿基米德、费马、lituus、代数五族统一写成 `r=a·f(θ)`，闭式给出弧长/曲率/切线角，把各族 `b_eff=f'/f` 接回通用变螺距积分器做双路径交叉验证；等弧长归一化后比较包围面积、填充率、最小弯曲半径并求 Pareto 前沿。模块：`spiral_family.py`。

**为什么要改**：论文的 Figure S3 只把对数螺旋臂和自身的变体（SR−/SR+）及常曲率臂（锥形、圆柱）比较了可抓取空间，没有和其他螺旋族比，也就没有回答「在相同长度、相同制造与驱动约束下，它是不是最优曲线」。不固定总弧长的比较没有意义（大曲线天然占优）；等弧长基准 + Pareto 前沿才能用数字回答曲线选型问题，也能为 #1 的 `b(s)` 提供各族 `b_eff` 初值。

### #3 双螺线 / 分段螺线 — 未做

**是什么**：目前仅隐含支持：`variable_spiral.py` 的 `b(s)` 接受任意可调用对象，理论上可写分段函数；但没有独立模块、没有 C¹ 拼接约束、没有跨段刚度匹配与分段制造验证。

**为什么要改**：工程上根部与尖端常需不同曲线段并分段打印再拼接，论文把长臂分段打印、用燕尾榫拼接（Figure 3 的 2 缆臂 2 段，Figure 5 的 3 缆臂 4 段），但各段都在同一条对数螺线上，没有不同参数的曲线段，也就不涉及拼接处的曲率跳变与应力集中。这是 #1 的离散工程版，复用成本最低但尚未开工。

### #4 完整逆运动学（缆长→形状）— 已完成

**是什么**：两套模型。

① `tendon_statics.py`（2 缆平面臂用这个）：按设计工具导出到 MuJoCo 的结构建模——刚性单元、带弹簧和 `±Δθ` 限位的铰链，缆穿过每节按比例缩小的孔。每个铰链处缆段长度 `g_j(φ_j)=|R(φ_j)B−A|` 只取决于这一个铰链角，力臂 `r_j=−dg_j/dφ_j`，所以平衡式逐关节解耦：`k_j(φ_j−φ_rest)=Σ_c T_c r_cj(φ_j)`。弯曲怎么分配由刚度和孔位算出来，不再假设；小单元弯得多是结果，不是规则。逆解：给定缆长，求满足 `l_c(φ)≤L_c`（缆能松不能伸长）的最小弹性能形状，同时得到两根缆的张力，松弛的缆为 0。与 MuJoCo 导出模型对比：关节角误差 ≤1e-9°，用 MuJoCo 的缆长反解出的张力误差 <1e-6 N（`check_tendon_statics_mujoco.py`）。这一致性在意料之中，因为 MuJoCo 对导出臂的假设相同（刚性单元、铰链弹簧、孔间直线缆段、孔内无摩擦），所以它验证的是几何和求解，不是实物臂的物理。

② `tendon_statics_3d.py`（3 缆、球关节）：同样的逐关节平衡，每个关节是三维问题 `k_j θ_j + Σ T_c (p_c × n_c) = 0`（θ 是转动向量；MuJoCo 球关节弹簧正是 −kθ，已核对），锥形限位 `|θ| ≤ Δθ` 起作用时按 KKT 条件求解。与 MuJoCo 的 3 缆导出（上游 xml_generator，球关节带 30° 锥形限位）对比：关节在限位以内时误差 ≤1e-9°，用 MuJoCo 缆长反解的三根张力误差 <1e-4 N；两根缆同时拉时有 1–7 个关节先碰到锥形限位，MuJoCo 的限位是软约束（默认 20 ms），会超出到 41.7°，把限位调硬（0.05 ms）后差异降到 0.02°。只拉一根缆时结果与 2 缆模型完全相同。

③ `kinematics.py`（原几何模型，`controller.py`、`workspace.py` 仍用它）：单一缆偏距 `θ_c=(l_top−l_bottom)/(2d)` + 尖端先弯满的分配律、关节角→末端位姿、Jacobian 与奇异位形。在 MuJoCo 的同一状态上，即使给它正确的总弯角，末端也偏 42–191 mm（1–60 N）；能复现总弯角的 d 随张力从 10.3 mm 漂到 13.8 mm，而实际孔距从根部 36.4 mm 缩到尖端 4.4 mm。单元顺序与论文一致：0 号是根部（最大的单元），N−1 号是尖端（之前 `ArmGeometry` 把最小的单元放在基座，臂朝自由端越长越粗，末端位置和 #5 的工作空间都是按这个反过来的臂算的；设计工具默认臂的工作空间面积因此从 1179 cm² 改为 473 cm²）。

`controller.py` 再把目标位姿规划成缆长命令。

**为什么要改**：这是论文 Discussion 结尾亲口点名的头号缺口——「the absence of an inverse kinematic and dynamical model that would serve to infer the optimal cable actuation to reach a target configuration while also incorporating feedback ... developing such models and controllers constitutes the top priority of our future work」。论文只给了几何前向映射 `(a, b, q₀)→形状`，控制靠开环分段线性力序列 + 电机电流检测接触，无法由编码器缆长反推当前形状做闭环。

### #5 工作空间解析刻画 — 已完成

**是什么**：证明旋转对称可把 3D 工作空间降到平面，用 Green 定理给出精确区域一阶矩→旋转体体积 `V=πM`，精确面积/形心/内切圆与自交区域去重；给出缆长映射行列式 `det=(√3/2)d²θ_c`（仅在伸直 `θ_c=0` 时奇异）以及给定抓取直径/可达距离反求最小 `b`。模块：`workspace.py`（10 月 24 日还修掉了 5 个积分与体积 bug）。单元顺序修正后（根部是最大的单元），常用设计（Δθ = 30°）的尖端轨迹不再自交，工作空间面积和内切圆都比之前小：默认设计 473 cm²、146 mm（之前 1179 cm²、269 mm）。

**为什么要改**：论文 Note S2 用中心螺线的渐开线近似工作空间包络，内部可达性靠 MuJoCo 随机采样验证，抓取后也只把抓取当作「有效长度的损失」来近似另一条对数螺线。近似包络给不出精确面积/体积/形心，也无法解析回答「要达到这个抓取直径，`b` 至少多大」，更没有自交与奇异位形的处理。

### #6 Capstan 摩擦分布参数模型 — 已完成

**是什么**：沿全长积分 `dT/ds=−μ(s)T(s)κ(s)`。缆和中心线平行，缆转过的角度就是中心线转过的角度，所以包角是 `∫κ ds`（离散臂上就是各关节角之和），与缆到中心线的距离 d 无关（之前的版本用 `κ_c=κ_b(1+dκ_b)` 沿中心线弧长积分，包角多算了 `1+dκ` 倍）；给出 `T(s)`、累计包角、效率、反求目标张力比所需 `μ`、离散单元版与缆路长度。模块：`mechanics.py`。

**为什么要改**：论文 Note S2 明确写道「we ignore the elastic force exerted from the elastic layer, the friction between the cable and the body, and the deformation of the units: the extreme case analyzed here is thus a theoretical upper bound on the load value」；摩擦只以 MuJoCo tendon 的 `frictionloss=0.1` 常数存在，没有沿弧长的解析模型。没有它就无法做电机选型、无法解释统一拉缆下根部先弯/尖端滞后的非均匀变形，也无法给控制器做根部张力预放大。

### #7 接触态曲率修正 — 已完成

**是什么**：两层实现：① 给定物体轮廓，用 Procrustes 对齐 + L-BFGS-B 求修正曲率场 `Δκ(s)` 与接触压力 `p(s)`（圆拟合误差 28 mm → <1 mm）；② 把接触稳定性写成摩擦锥可行性 (SOCP)，导出 Capstan 法向力 `N_total = T_root(1−e^{−μα})/μ`（随包角增大，但上限是 `T_root/μ`，不是指数增长）与给定载荷所需包角 `α ≥ −ln(1−μF/T_root)/μ`。模块：`mechanics.py`、`contact_stability.py`。

注意这两个公式里的量：它们是「缠在物体上、在物体上滑动的绳或带」的 capstan 关系，`T_root` 是这根绳在受载一侧进入包裹处的张力，`μ` 是绳与物体之间的摩擦系数。SpiRob 的缆在孔里，不碰物体；压在物体上的是单元，单元整体是被压紧而不是被拉伸。所以 `T_root` 不是电机/缆的张力，`μ` 也不是缆与孔的摩擦（`controller.py` 默认 0.1）。把它们代进去算的是一根绳的握力：20 N、μ=0.1 给出 200 N 的法向力上限，与臂实际能压多大力无关。SpiRob 的握力由每个铰链的力矩平衡决定——铰链 j 以外各单元的接触力要平衡净力矩 `T r_j(φ_j) − k_j(φ_j−φ_rest)`（`r_j` 来自 `tendon_statics.py`）——再加单元表面与物体之间的摩擦锥。`arm_grasp.py` 实现了无摩擦部分：物体固定时按铰链力矩平衡求包裹形状和每节的法向力，与 MuJoCo 对比每节相差不超过 0.04 N（默认臂，20–40 N 拉缆，合力 6.8–28.3 N，集中在 2–4 节上；按绳模型 μ=0.1 的上限是 200–400 N）。物体放开后，无摩擦时包裹附近没有平衡位置，物体沿臂朝尖端滑；按准静态跟踪，它滑进卷曲内部 16–29 cm 后停住（被内圈围住），物体平移加大阻尼的 MuJoCo 停在同一位置（相差 ≤1.4 mm），不加阻尼时四组里有三组被甩出去——被甩出是动量的问题，不是没有平衡位置。`arm_friction.py` 建了带摩擦的准静态增量模型（法向罚函数、带记忆的库仑摩擦、逐步加载），从 MuJoCo 卡住的状态开始加载，物体可转动的 23 组比较全部与 MuJoCo 相差不超过一级（0.25 N），21 组完全相同；脱出载荷 20 N 拉缆时 3.25–4.25 N、40 N 时 9.5–11.75 N，绳公式 `T(1−e^{−2πμ})` 给出 14–40 N。μ 从 0.2 到 1.0 几乎不影响保持力，因为物体会滚动；锁住物体转动后摩擦才起作用（例如第 10 节旁从 4 N 升到 7.25 N 和 15 N），这 6 组里 5 组与 MuJoCo 相差不超过一级，1 组差 1 N。把摩擦关掉，12 组里有 7 组仍能保持（卷曲把物体围住），其余 5 组需要摩擦。模型自己完成包裹、放开、加载时，卡住位置与 MuJoCo 相差 1–9 mm，但保持力只有 5/12 组相差不超过一级——滑动后的摩擦状态取决于滑动的动力学，所以可靠的用法是从已知的卡住状态（实测或 MuJoCo）开始。对 SpiRob 而言，`contact_stability.py` 里 `cable_tension_max` 的上限仍只是绳模型的替代。

**为什么要改**：论文证明全卷曲态中心线是对数螺线，但 Note S2 Eq.12/13 把抓取简化为「损失一段有效长度」，没有求接触后臂的真实形状、接触压力分布，也没回答「它到底抓得住还是会滑脱」。现实中臂压在物体上必须改变曲率；摩擦锥判据把「存在一组可行接触力」作为稳定性条件，才能真正评估抓取裕度与载荷极限。

### #8 260× 自重承重的真实边界 — 部分完成

**是什么**：已实现变刚度颗粒摩擦层自锁（闭合律、卡滞力矩/刚度三次饱和、摩擦滞后环、Janssen 应力饱和、自持能力）与抓取承载力/临界摩擦/包裹角阈值；但尚未建立「弹性梁应变能 + 分布摩擦 + 接触反力」耦合的边值问题。模块：`jamming.py`、`contact_stability.py`。

**为什么要改**：260× 自重是 Figure 2G 的实验结果（38.4 g 的臂抓起 10 kg）；Note S2 的 Eq.16 用纯力矩平衡给出理论依据，原文自称这一分析是「a theoretical upper bound on the load value」，因为忽略了弹性层弹力、缆体摩擦与单元变形。要把上界变成真实工作域预测，必须把这三项耦合起来；jamming 解释了自锁成因，但完整 BVP 仍未闭合。

### #9 螺旋弹性臂波动方程 — 已完成

**是什么**：用罚函数式 Cosserat 杆（硬不可伸长约束用高刚度轴向弹簧替代，绕开 DAE）建立能量/耗散/内力、线化矩阵、模态频率与平面性、弦波色散校验、Euler 屈曲临界张力，以及不同螺距的螺旋 vs 直杆频谱对比。模块：`whipping.py`。

**为什么要改**：论文整体是准静态的，Note S3 的 MuJoCo 串列弹性关节模型只用来验证可达点，抛物的出手速度 10.5 m/s（elephant throw，Figure S12）、甩鞭够取（Figures 5C、S13）和无人机上甩鞭抓桶（Figure 5F）都只有定性演示，没有横向波动、模态、色散与失稳阈值的解析模型。而盘绕臂恰好最容易在加速时因外圈惯性超过内圈恢复刚度而甩动/屈曲，需要这套动力学回答「多快会失稳、变螺距是否减振」。

### #10 任务驱动形状-控制协同设计 — 部分完成

**是什么**：已具备几何侧 `b(s)` 优化、Gymnasium 风格 `SpiralArmEnv`（`rl/` 内有 PPO checkpoint 与 rollout 视频）、摩擦补偿控制器；但未把「任务成功率最大」与制造/驱动/稳定性约束合成一个联合优化闭环。模块：`optimal_design.py`、`variable_mujoco.py`、`controller.py`。

**为什么要改**：论文控制是「两缆力的分段线性开环序列」，物体位置仅由相机给出 `(p, α)`，不按任务目标优化设计与控制。设计与控制分开调，得到的 `b` 可能根本无法被现有缆索驱动稳定实现；只有联合优化才能让几何参数真正服务于任务成功率。当前 RL 训练脚本未入库且环境需适配，是这个闭环的证据短板。

### #11 形态-能力映射理论 — 未做

**是什么**：尚未开始。目前只有零散的单点指标（面积、最小弯曲半径、承载力、工作空间体积等），没有统一的 `(设计空间 G, 能力空间 C)` 度量、可微性与 Pareto 结构定理。

**为什么要改**：论文只有 Table S1 的设计参数→抓取尺寸/重量对照表和锥角单调性的经验结论。缺这层理论，前 10 项就只是彼此孤立的计算工具，无法回答「哪一类形态在整体能力上占优、改动某参数的能力梯度是多少」这类纲领性问题。

---

## 二、清单之外的 6 项实现

| 主题 | 是什么 | 为什么要改进 | 模块 |
|---|---|---|---|
| 变刚度自锁 (jamming) | 在相邻单元间加薄颗粒摩擦层，转角超过阈值 `φ_c=t/L_ov` 后接触闭合，摩擦锁住关节；含闭合律、卡滞力矩/刚度、滞后环、Janssen 饱和 | 论文把臂当刚度 `k=3EI/L²` 恒定不变的被动弹性梁，因此静态保持必须持续供能，且刚度不能按段调节。自锁让零电流保载，并允许根部硬、尖端软 | `jamming.py` |
| 3D 曲率-扭转耦合 (conchospiral) | 用 Frenet-Serret 方程积分耦合的 `κ(s)` 与 `τ(s)`，把弯曲+扭转映射到 3 根斜向缆的张力，生成锥螺并实现三维目标可达 | 论文 2 缆只能平面弯曲；3 缆方案在 MuJoCo 里用球关节模拟，没有曲率-扭转耦合的解析模型，无法给出三维壳状/章鱼臂式轨迹 | `conchospiral.py` |
| 被动吸盘多机器人阵列 | 把任意机器人 XML 复制成圆形阵列，在每条臂最末端自动挂载参数化被动吸盘（杯壁/密封唇/接触 site），含 GUI、CLI 与一键复现 | 论文 Note S4 明文写「we only focus on reproducing the wrapping behavior and defer exploring the addition of suction cups to future work」；阵列+吸盘把纯缠绕抓取扩展到吸附协作抓取 | `extensions/multi-robot-array` |
| 摩擦补偿控制器 | 给定位姿目标先由 IK 求缆长，再按 Capstan 指数损耗预放大根部张力，并由 `FrictionCompensator` 对观测尖端张力闭环补偿 | 论文开环分段线性力序列不考虑沿程摩擦损耗，实际尖端张力会低于指令值，导致抓取力不足与位置误差 | `controller.py` |
| MuJoCo + RL 环境 | 由 `b(s)` 生成逐单元梯形网格、ASCII STL 与 MuJoCo XML；Gymnasium 风格 `SpiralArmEnv`；`rl/` 有 PPO checkpoint、TensorBoard 事件与视频 | 论文全文无优化/强化学习/策略表述，且原 XML 生成器只支持常数 `b`，变螺距设计与学习控制都缺少仿真与训练入口 | `variable_mujoco.py`、`rl/` |
| GUI 创新面板 | 三个子面板：变螺距 `b(s)` 实时预览、Capstan 张力分布实时求解、控制器缆长/摩擦补偿规划；无 PySide6 时降级为空壳 | 上述理论成果全在 Python API 层，`DesignTool.py`（150 KB）未 `import spiral_robot`；面板让设计者可直接调参看结果，但目前尚未接线进主窗口 | `innovations_panel.py` |

---

## 三、一句话总括

论文给出了「一条常数 `b` 的对数螺线 + 开环缠绕」这一漂亮的最小模型；全部创新点都在把这条最小模型往真实设计维度上扩展——几何上从常数到函数/多族、运动学上从正向前向到逆解与 Jacobian、力学上从理想上限到摩擦/接触/自锁/动力、控制上从开环到闭环与学习，最后指向形态-能力的统一理论。

---

## 四、论文原文依据（摘录）

- **Discussion**：「the absence of an inverse kinematic and dynamical model that would serve to infer the optimal cable actuation to reach a target configuration while also incorporating feedback ... developing such models and controllers constitutes the top priority of our future work.」
- **Note S2（承载分析）**：「we ignore the elastic force exerted from the elastic layer, the friction between the cable and the body, and the deformation of the units: the extreme case analyzed here is thus a theoretical upper bound on the load value.」
- **Note S2（工作空间与抓取）**：包络「approximately captured by the involute of the central spiral」，抓取建模为「a loss of a portion of the effective length」。
- **Note S4**：「here, we only focus on reproducing the wrapping behavior and defer exploring the addition of suction cups to future work.」
- **正文结论**：锥角越小工作空间越大、可抓最小直径越大；锥角越大可抓最小直径越小、承载力越大（Figure 2E/2F）。
