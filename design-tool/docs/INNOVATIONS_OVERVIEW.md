# OpenSpiRobs 创新点总览

相对论文 Wang / Freris / Wei, *Device* 3:100646 (arXiv:2303.09861) 的理论扩展实现清单。基线为仓库原始 `spiral.py` / `design.py` / `viz.py` / `export_cad.py`。

**统计：11 项创新中已完成 7 项 · 部分完成 2 项 · 未开工 2 项 · 清单外额外 6 项 · 17 个新增模块 10,583 行非空代码 · 测试 223 passed / 7 skipped**

逐项「是什么 / 为什么要改进」见 [INNOVATIONS_MEANINGS.md](INNOVATIONS_MEANINGS.md)；论文缺口与自身短板对照见 [INNOVATIONS_GAPS.md](INNOVATIONS_GAPS.md)。

---

## 一、11 个创新点的实现状态

状态依据：是否已有可运行的独立模块 + 是否有回归测试覆盖。编号统一采用最初 11 项清单（注意：部分模块 docstring 里的 `Innovation #N` 编号有冲突，详见第四节）。

| # | 创新点 | 承载模块 | 状态 | 已实现的关键产出 / 缺口 |
|---|---|---|---|---|
| 1 | 变螺距螺旋 `b(s)` | `variable_spiral.py` · `optimal_design.py` | 已完成 | `b(θ)/b(s)` 两种参数化；`r=a·exp(∫b)`、`solve_ivp` 弧长参数化；精确曲率公式；L-BFGS-B 反解最优 `b(s)` + Pareto 前沿 |
| 2 | 广义螺旋族 | `spiral_family.py` | 已完成 | 对数/阿基米德/费马/lituus/代数五族统一为 `r=a·f(θ)`；等弧长归一化后比面积·填充率·最小弯曲半径；跨模块交叉验证 |
| 3 | 双螺线 / 分段螺线 | — | 未做 | `variable_spiral` 的 `b(s)` 可传入任意可调用对象，理论上可表达分段；但无独立模块、无 C¹ 拼接约束、无分段制造验证 |
| 4 | 完整逆运动学（缆长→形状） | `tendon_statics.py` · `tendon_statics_3d.py` · `kinematics.py` · `controller.py` | 已完成 | 2 缆（铰链）和 3 缆（球关节）：逐节孔距 + 逐关节弹性平衡，缆长→形状与张力，对 MuJoCo 导出模型关节角误差 ≤1e-9°（3 缆限位起作用时取决于 MuJoCo 限位的软硬）；原几何模型（单一 d + 尖端先弯）末端偏 42–191 mm |
| 5 | 工作空间解析刻画 | `workspace.py` | 已完成 | 旋转对称降维、Green 定理精确区域积分（含自交区域去重）/面积/体积/形心/内切圆；最小 `b` 反解（抓取直径、可达距离）；奇异位形与缆长映射行列式 |
| 6 | Capstan 摩擦分布参数模型 | `mechanics.py` | 已完成 | 沿全长积分 `dT/ds=−μT·κ(s)`（包角与缆偏距无关）；线性+精确缆曲率两版、反求所需 `μ`、离散单元形式、缆长计算 |
| 7 | 接触态曲率修正 | `mechanics.py` · `contact_stability.py` · `arm_grasp.py` · `arm_friction.py` | 已完成 | Procrustes 对齐 + L-BFGS-B 求修正曲率场与接触压力；摩擦锥可行性 (SOCP)、Capstan 法向力（上限 `T_root/μ`；绳/带模型，`T_root`、`μ` 是缠绕件自身的张力和它与物体的摩擦，不是 SpiRob 的缆张力和缆–孔摩擦）、法向力不定性；SpiRob 用 `arm_grasp.py`：铰链力矩平衡求包裹形状和每节法向力（无摩擦，对 MuJoCo 每节差 ≤0.04 N）；`arm_friction.py`：带摩擦的准静态增量模型，从 MuJoCo 卡住的状态开始，物体脱出载荷 23/23 组与 MuJoCo 相差 ≤0.25 N |
| 8 | 260× 自重承重真实边界 | `jamming.py` · `contact_stability.py` | 部分 | 已覆盖：自持能力、临界摩擦、包裹角阈值、抓取承载力。缺失：弹性梁应变能 + 分布摩擦 + 接触反力的耦合 BVP（真实工作域） |
| 9 | 螺旋弹性臂波动方程 | `whipping.py` | 已完成 | 罚函数式 Cosserat 杆（绕开 DAE）、能量/耗散/内力、线性化矩阵、模态与平面性、弦波色散、屈曲临界张力、螺旋 vs 直杆对比 |
| 10 | 任务驱动形状-控制协同设计 | `optimal_design.py` · `variable_mujoco.py` · `controller.py` | 部分 | 已覆盖：几何侧优化、RL 环境、摩擦补偿控制器。缺失：`max P_success(task)` s.t. 制造/驱动/稳定性约束的联合优化闭环与任务空间→设计空间映射 |
| 11 | 形态-能力映射理论 | — | 未做 | 未开始：需要先定义 `(G, C)` 度量空间与可微性/Pareto 结构，目前只有零散的单点指标 |

---

## 二、模块规模分布（非空代码行）

| 模块 | 非空行 | 角色 |
|---|---:|---|
| `whipping.py` | 1,409 | #9 波动动力学 |
| `workspace.py` | 960 | #5 工作空间解析刻画 |
| `tendon_statics.py` | 832 | #4 弹性静力学逆运动学（2 缆） |
| `mechanics.py` | 718 | #6 Capstan + #7 接触曲率 |
| `innovations_panel.py` | 676 | GUI 面板 |
| `variable_spiral.py` | 618 | #1 变螺距 `b(s)` |
| `contact_stability.py` | 610 | #7b 抓取稳定性（绳/带模型） |
| `tendon_statics_3d.py` | 641 | #4 弹性静力学逆运动学（3 缆、球关节） |
| `kinematics.py` | 562 | #4 几何逆运动学（`controller.py`、`workspace.py` 仍用） |
| `spiral_family.py` | 545 | #2 广义螺旋族 |
| `variable_mujoco.py` | 491 | MuJoCo 导出 + RL 环境 |
| `jamming.py` | 464 | 变刚度自锁（额外） |
| `controller.py` | 408 | 摩擦补偿控制器 |
| `arm_friction.py` | 454 | #7b SpiRob 握力，带摩擦（准静态增量） |
| `arm_grasp.py` | 424 | #7b SpiRob 握力（铰链力矩平衡） |
| `optimal_design.py` | 388 | #1 逆问题：最优 `b(s)` |
| `conchospiral.py` | 383 | 3D 曲率+扭转（额外） |
| **合计** | **10,583** | 17 个新增模块 |

---

## 三、超出原始清单的额外实现

| 主题 | 模块 | 内容 |
|---|---|---|
| 变刚度自锁 (jamming) | `jamming.py` | 颗粒摩擦层闭合律、卡滞力矩/刚度（含三次饱和）、滞后环、Janssen 应力饱和、自持能力 |
| 3D 锥螺 (conchospiral) | `conchospiral.py` | Frenet-Serret 耦合曲率+扭转积分、3 缆梯形映射、三维可达性 |
| 被动吸盘多机器人阵列 | `extensions/multi-robot-array` | 圆形阵列复制、参数化被动吸盘（杯壁/密封唇/接触 site）、GUI + CLI + 一键复现与截图（论文 Note S4 明确推迟为未来工作） |
| 摩擦补偿控制器 | `controller.py` | 位姿→缆长规划、根部张力预放大、`FrictionCompensator` 闭环 |
| MuJoCo + RL 环境 | `variable_mujoco.py` · `rl/` | 逐单元几何、STL/MuJoCo XML 导出、Gymnasium 风格 `SpiralArmEnv`；`rl/` 内有 PPO checkpoint 与 rollout 视频（训练脚本未入库） |
| GUI 创新面板 | `innovations_panel.py` | 变螺距预览、Capstan 实时张力分布、控制器面板；无 PySide6 时优雅降级 |

---

## 四、需要注意的三件事

1. **模块头注释编号冲突**：`workspace.py` 与 `jamming.py` 都标 `Innovation #5`；`mechanics.py` 与 `conchospiral.py` 都标 `#6`。本清单统一采用最初的 11 项编号，建议后续把 docstring 改成 `#7b` / `#2-3D` 消歧。
2. **GUI 尚未接线**：`DesignTool.py`（150 KB）没有 `import spiral_robot`，13 个创新模块只能通过 Python API 使用；`innovations_panel.py`（686 行，三个子面板）可作为 `QDockWidget` 挂进主窗口，但接线代码还没写。
3. **全部未提交**：`design-tool/` 下 13 个新模块与 `tests/` 目录、`docs/` 均为未跟踪状态，`extensions/multi-robot-array/` 另有既有改动；当前在 `main` 分支，尚未创建任何 commit。

---

## 五、测试覆盖

Source: `design-tool/tests/test_*.py` · 13 个测试文件共 4,592 行 · 收集 230 项，实际 223 passed / 7 skipped（7 项是需要 PySide6 的 GUI 测试；全量约 70 秒）。

| 测试文件 | 用例数 | 覆盖内容 |
|---|---:|---|
| `test_theory_v3.py` | 36 | T1 自锁 / T2 接触稳定性 / T3 波动动力学 |
| `test_spiral_family.py` | 33 | #2 广义螺旋族（参数化展开） |
| `test_workspace.py` | 28 | #5 工作空间（含新增回归） |
| `test_innovations.py` | 23 | #1 变螺距 / #4 IK / #6 Capstan / #7 接触曲率 |
| `test_tendon_statics.py` | 21 | #4 弹性静力学 IK（含 MuJoCo 对比，无 mujoco 时跳过） |
| `test_tendon_statics_3d.py` | 15 | #4 3 缆弹性静力学 IK（含 MuJoCo 对比，无 mujoco 时跳过） |
| `test_arm_grasp.py` | 12 | #7b SpiRob 握力（含 MuJoCo 对比，无 mujoco 时跳过） |
| `test_arm_friction.py` | 9 | #7b 带摩擦握力（用 MuJoCo 卡住状态的夹具对比，不需要 mujoco） |
| `test_innovations_v2.py` | 20 | 最优 `b(s)`、接触修正 v2（圆拟合 28mm→0.5mm）、自适应离散、锥螺 |
| `test_curvature.py` | 15 | 变螺距曲率精确性（参数化展开） |
| `test_innovations_panel.py` | 7 | GUI 面板 |
| `test_controller.py` | 6 | 控制器 |
| `test_variable_mujoco.py` | 5 | MuJoCo 导出 + RL |

---

## 六、下一步的自然候选

按「理论深度 × 可发表性 × 工具复用度」排序：

- 优先补 **#10** 的联合优化闭环（复用已有 RL 环境与控制器，先补 RL 训练脚本并适配 `gymnasium.spaces.Box`）；
- 其次是 **#8** 的真实承载域 BVP（耦合弹性梁 + 分布摩擦 + 接触反力）；
- **#3** 与 **#11** 尚未开工，其中 **#3** 可直接复用 `variable_spiral` 的可调用 `b(s)` 接口，成本最低。
