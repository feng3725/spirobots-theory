# 创新点对照：已实现 vs 论文缺口

论文基线：Wang / Freris / Wei, *Device* 3:100646 (2025), arXiv:2303.09861。左侧为论文自身在该主题上的覆盖程度（依据正文、Note S2–S6 与 Discussion 原文），右侧为 `design-tool/spiral_robot/` 中的实现状态。

逐项「是什么 / 为什么要改进」见 [INNOVATIONS_MEANINGS.md](INNOVATIONS_MEANINGS.md)；实现总览见 [INNOVATIONS_OVERVIEW.md](INNOVATIONS_OVERVIEW.md)。

---

## 一、逐项对照（评级 0–3：0 = 完全没有 · 1 = 仅提及 · 2 = 有近似或简化 · 3 = 完整实现）

| # | 创新点 | 论文现状（含原文依据） | 论文缺什么 | 本仓库实现 | 论文 / 本仓库 | 状态 |
|---|---|---|---|---|---|---|
| 1 | 变螺距螺旋 `b(s)` | `b` 是单常数，Eq 1 的 `r = a·e^{bθ}` 对全臂统一；不均匀离散化只在角度域 `Δθ` 上做 | `b(s)` 沿弧长变化；以及反过来由目标形状反解 `b(s)` | `variable_spiral.py`（`b(θ)/b(s)` 双参数化、`solve_ivp` 弧长参数化）+ `optimal_design.py`（L-BFGS-B 反解 + Pareto 前沿） | 1 / 3 | 已补 |
| 2 | 广义螺旋族 | Figure S3 只和自身的变体（SR−/SR+，间隙各改 10°）及两种常曲率臂（锥形 CC-T、圆柱 CC-C）比较了可抓取空间，没有和其他螺旋族在同约束下比较 | 在相同弧长 / 相同最小弯曲半径约束下，对数螺旋是否真是最优族 | `spiral_family.py`（五族统一为 `r = a·f(θ)`：对数 / 阿基米德 / 费马 / lituus / 代数；等弧长归一化后比面积·填充率·最小弯曲半径） | 1 / 3 | 已补 |
| 3 | 双螺线 / 分段螺线 | 长臂分段打印、用燕尾榫拼接（Figure S2A；Figure 3 的 2 缆臂 2 段，Figure 5 的 3 缆臂 4 段），但各段是同一条对数螺线上切下来的，没有不同参数的分段曲线 | 分段拼接的 C¹ 连续性、跨段刚度匹配、可制造性 | 仅部分支撑：`variable_spiral` 的 `b(s)` 接受任意可调用对象，理论上可表达分段，但无独立模块与拼接约束 | 0 / 1 | 未开工 |
| 4 | 完整逆运动学 | 明确缺失。Discussion 原话：缺少「inverse kinematic and dynamical model ... infer the optimal cable actuation to reach a target configuration」，并称「top priority of our future work」 | 缆长 → 形状的逆映射、Jacobian、奇异位形、目标位姿的可达性判据 | `tendon_statics.py` / `tendon_statics_3d.py`（2 缆铰链 / 3 缆球关节：逐节孔距 + 逐关节弹性平衡的缆长→形状/张力，对 MuJoCo 导出模型验证）+ `kinematics.py`（3 缆闭式几何 IK、尖端先弯曲分配律、Jacobian、奇异位形）+ `controller.py` | 0 / 3 | 已补 |
| 5 | 工作空间解析刻画 | Note S2 给出包络「approximately captured by the involute of the central spiral」，Eq 14/15 给出 `d_min / d_max`，内部可达性靠 MuJoCo 随机采样验证 | 包络本身是近似式；无精确区域积分、无面积/体积/形心、无自交处理、无解析反解 | `workspace.py`（旋转对称降维 → 平面；精确面积/体积/形心/内切圆；自交检测；`minimum_b_for_grasp_diameter` 解析反解） | 2 / 3 | 已补 |
| 6 | Capstan 摩擦分布参数模型 | Note S2 明确忽略：「we ignore the elastic force exerted from the elastic layer, the friction between the cable and the body, and the deformation of the units」。摩擦仅作为 MuJoCo tendon 的 `frictionloss=0.1` 存在，无解析模型 | 沿全长积分的摩擦分布参数模型、根部张力预放大、所需 `μ` 反解 | `mechanics.py`（沿弧长积分 `dT/ds = −μT·κ_c(s)`，线性与精确曲率两版；`required_mu_for_tension_ratio`；离散单元形式） | 1 / 3 | 已补 |
| 7 | 接触态曲率修正 | Note S2 Eq 12/13 把抓取建模为「a loss of a portion of the effective length」，即有效长度的几何损失，未求解接触后的真实形状与接触压力 | 接触后曲率场的实际修正、接触压力分布、积分力/力矩 | `mechanics.py`（Procrustes 对齐 + L-BFGS-B 修正曲率场；圆拟合误差 28 mm → <1 mm）+ `contact_stability.py`（摩擦锥 SOCP 可行性、Capstan 抓力（绳/带模型，不能直接代 SpiRob 的缆张力和缆–孔 μ）、法向力不定性）+ `arm_grasp.py` / `arm_friction.py`（SpiRob 自身的握力：无摩擦包裹的每节法向力，带摩擦的准静态脱出载荷，均对 MuJoCo 验证） | 2 / 3 | 已补 |
| 8 | 260× 自重承重真实边界 | 260× 是 Figure 2G 的实验（自重 38.4 g 的臂抓起 10 kg）；Note S2 的 Eq 16 力矩平衡是它的理论依据，原文明说这一分析是「a theoretical upper bound on the load value」，因为忽略了弹性层弹力、缆-体摩擦、单元变形三项 | 把这三项耦合起来的真实工作域（BVP），使承载力预测与实验一致而非上界 | `jamming.py`（变刚度自锁：颗粒层闭合律、卡滞力矩/刚度、滞后环、Janssen 饱和、自持能力）+ `contact_stability.py`（抓取承载力、临界摩擦、包裹角阈值）——覆盖了上界的成因，但耦合 BVP 尚未建立 | 2 / 2 | 部分 |
| 9 | 螺旋弹性臂波动方程 | 整体为准静态。Note S3 的 MuJoCo 串列弹性关节模型仅用于验证可达点；抛物（elephant throw，出手速度 10.5 m/s，Figure S12）和甩鞭（Figures 5C、S13；无人机上甩鞭抓桶，Figure 5F）都只作定性演示，无解析模型 | 横向波动力学、模态与色散、屈曲临界张力、螺旋 vs 直杆对比 | `whipping.py`（罚函数式 Cosserat 杆绕开 DAE、能量/耗散/内力、线性化矩阵、模态与平面性、弦波色散、屈曲临界张力、螺旋 vs 直杆对比） | 1 / 3 | 已补 |
| 10 | 任务驱动形状-控制协同设计 | 控制是「piece-wise linear control sequence of the forces on the two cables」的开环序列；物体位置仅由相机给出 `(p, α)`；无优化 | `max P_success(task)` s.t. 制造/驱动/稳定性约束的联合优化闭环；任务空间 → 设计空间映射 | `optimal_design.py`（几何侧优化）+ `variable_mujoco.py`（RL 环境）+ `controller.py`（摩擦补偿控制器）——三件套齐备，但联合优化闭环未闭合 | 1 / 2 | 部分 |
| 11 | 形态-能力映射理论 | 只有 Table S1 的设计参数 → 抓取尺寸/重量对照表，以及锥角单调性的经验结论 | `(设计空间, 能力空间)` 的度量、可微性、Pareto 结构的一般性定理 | 未开始。需要先定义 `(G, C)` 度量空间，目前只有零散单点指标 | 1 / 0 | 未开工 |

**统计**：论文缺口已闭合 7 项 · 部分闭合 2 项 · 未开工 2 项 · 论文未达完整的项 10 项。

---

## 二、论文完全没有的概念（5 项独立提出）

| 主题 | 模块 | 为什么论文里没有 | 本仓库实现 |
|---|---|---|---|
| 变刚度自锁 (jamming) | `jamming.py` | 论文把臂当作「passive elastic beam」且刚度 `k = 3EI/L²` 恒定，因此静态保持必须持续供能；自锁、零电流保持、刚度分区可调全部不存在 | 颗粒摩擦层闭合律 `f(φ)=1−t/(φL_ov)`、卡滞力矩与刚度（阈值处为零、三次饱和）、摩擦滞后环、Janssen 应力饱和、自持能力 |
| 3D 曲率-扭转耦合 (conchospiral) | `conchospiral.py` | 论文 3 缆方案在 MuJoCo 中用球关节模拟，无 Frenet-Serret 解析耦合；锥螺的 3D 运动学无解析模型 | Frenet-Serret 积分、螺旋线解析解校验、缆梯映射、三维可达性 |
| 吸盘（论文明文推迟） | `extensions/multi-robot-array` | Note S4 原话：「defer exploring the addition of suction cups to future work」 | 参数化阵列（数量/偏移/倾角）+ 被动吸盘几何（杯壁/密封唇/接触点）+ 一键复现脚本 + GUI |
| 摩擦补偿控制器 | `controller.py` | 论文控制是开环分段线性力序列；无根部张力预放大、无观测张力闭环 | 目标位姿 → 缆长规划、根部张力按指数摩擦损耗预放大、`FrictionCompensator` 闭环补偿 |
| RL / 学习控制 | `variable_mujoco.py` + `rl/` | 论文全文无 optimize / reinforcement / learning / policy 任何表述 | Gymnasium 风格 `SpiralArmEnv`、逐单元几何、STL/XML 导出；`rl/` 内有 PPO checkpoint（20,480 步）与 rollout 视频 |

---

## 三、本仓库自身的真实缺口

| 问题 | 具体说明 | 严重度 |
|---|---|---|
| RL 训练脚本缺失，环境当前也无法直接训练 | `rl/` 只有 `ppo_reach.zip`（SB3 2.7.1 / gymnasium 1.2.3 / PyTorch 2.10.0-cpu，20,480 步）、tensorboard 事件和 `reach_policy.mp4`，仓库里找不到任何训练脚本。`requirements.txt` 未列 gymnasium 与 stable-baselines3，当前 `.venv` 两者都没装。checkpoint 记录的 `observation_space` 是真正的 `gymnasium.spaces.Box`（shape `[52]`，对应 `n_units=24`），而 `SpiralArmEnv` 返回的是自带 `_Box` 鸭子类型（非 `gymnasium.spaces.Space` 子类），SB3 的 `check_env` 会直接拒绝——现有环境必须经适配才能训练，训练脚本还得一并补上 | 高 |
| 变螺距 XML 缺 tendon / actuator / 关节限位 | 实测导出结果：`<tendon>`、`<actuator>`、`<motor>`、`range=`、`limited=`、`{site}` 计数全为 0——只有裸 hinge + stiffness/damping，既无执行器也无缆索锚点，更没有限位。基线 `xml_generator.py` 三者俱全；论文 Note S3 明确说 `±Δθ` 限位「critical」——没有限位就模拟不出紧密堆叠。另外 `export_variable_arm_xml` 的 `cable_mode` 与 `cable_offset` 两个参数被接收后从未写入 XML | 高 |
| `workspace.py` 的 docstring 对论文的描述过强 | 模块头写论文「never answers the question a designer actually has: Where can the tip go, and how big is the region it can enclose?」。但论文 Note S2 确实给出了渐开线近似包络、Eq 14 的 `d_min`、Eq 15 的 `d_max`，Fig 2B/2E 也画了 graspable space。准确说法应是：论文有近似包络与解析抓取尺寸刻画，缺的是精确区域积分、面积/体积/形心、自交处理与解析反解 | 中 |
| #3 与 #11 完全未开工 | 分段螺线与形态-能力映射理论均未实现。前者复用成本低（`b(s)` 已接受任意可调用对象），后者是整套工作的理论骨架，缺它则各项能力仍是孤立指标 | 中 |
| #8 与 #10 的关键一环未闭合 | #8 缺「弹性梁 + 分布摩擦 + 接触反力」的耦合 BVP——没有它，260× 仍只是上界；#10 缺 `max P_success` 的联合优化闭环 | 中 |
| 全部成果未接入 GUI | `DesignTool.py`（150 KB）完全没有 `import spiral_robot`。`innovations_panel.py`（686 行，三个子面板）已写好但未接线，所有创新点只能走 Python API | 低 |
| 全部未提交 | 13 个新模块、`tests/` 目录、`docs/INNOVATIONS.md` 均为未跟踪；`extensions/` 下另有既有改动。当前在 `main` 分支，没有任何 commit | 低 |

---

## 四、结论与优先级

论文自陈的头号缺口（逆运动学 + 动力学 + 反馈控制）已完整补齐，理论侧 11 点中 7 点闭合、2 点部分、2 点未开工，另有 5 项论文完全未涉及的概念。

真正的短板不在覆盖度，而在**可复现性**与**表述严谨性**：RL 训练脚本缺失、变螺距 XML 缺 tendon/限位、workspace 文档对论文有夸大。把这三件事修掉，本仓库相对论文的理论增量才站得住。

优先顺序：先补 RL 训练脚本与 `gymnasium` 适配，再修变螺距 XML 与 `workspace.py` 文档措辞，然后推进 #10 联合优化闭环与 #8 耦合 BVP。
