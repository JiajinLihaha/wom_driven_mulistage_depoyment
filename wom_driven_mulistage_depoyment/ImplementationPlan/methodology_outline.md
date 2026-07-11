# AEV 多阶段动态部署与定价模型——方法论撰写大纲

> 本大纲对应论文第 3 节"方法论"的总体结构与撰写思路。通过后再逐节补充完整内容。

---

## 整体结构

```
3  方法论
├── 3.1  问题描述
│   ├── 3.1.1  研究背景与决策场景
│   ├── 3.1.2  多阶段滚动决策框架
│   ├── 3.1.3  时空扩展网络 (TSEN)
│   └── 3.1.4  需求侧建模（Bass 扩散 + WOM 口碑 + MNL 选择）
├── 3.2  数学模型构建
│   ├── 3.2.1  符号与参数总表
│   ├── 3.2.2  状态空间与决策变量
│   ├── 3.2.3  状态转移方程
│   ├── 3.2.4  约束体系
│   └── 3.2.5  目标函数与价格离散化线性化
└── 3.3  求解算法：近似动态规划 (ADP)
    ├── 3.3.1  贝尔曼方程与维数灾难
    ├── 3.3.2  价值函数近似架构：Family of PWL
    ├── 3.3.3  贪心初始化（LP 差分法）
    ├── 3.3.4  前向求解—反向更新双循环训练
    ├── 3.3.5  自适应断点机制
    └── 3.3.6  最终策略评估
```

---

## 3.1  问题描述

### 3.1.1  研究背景与决策场景

**撰写思路**：阐明研究的商业背景——一个自动驾驶出行服务运营商面临的多阶段联合决策问题。

**要点**：
- 运营商在多个阶段（$Z$ 个阶段，每阶段代表一段运营期间）中，需联合决策：
  - **车队规模决策**：每阶段购入/卖出车辆数量
  - **动态定价决策**：各OD对各时段的服务定价
  - **车辆调度决策**：空驶重定位（rebalancing）策略
- 决策目标：最大化多阶段累计运营利润
- 核心挑战：车队投资的长期性 vs. 需求的随机演化；定价-需求的非线性耦合

**需说明的关键参数**：
| 参数 | 含义 | 代码对应 |
|------|------|----------|
| $Z$ | 总阶段数 | `N_STAGES` |
| $D_{\text{stage}}$ | 每阶段运营天数 | `DAYS_PER_STAGE` |
| $E^z_{\text{give}}$ | 各阶段外部资金注入 | `E_GIVE` |

---

### 3.1.2  多阶段滚动决策框架

**撰写思路**：描述多阶段决策的时间线结构。

**要点**：
- 总决策周期分为 $Z$ 个阶段，阶段索引 $z = 0, 1, \ldots, Z-1$
- 每个阶段内部包含 $T$ 个时段（代表一天内的时间离散化）
- 阶段间通过**状态转移**连接：
  - 车队状态 $F_z$：从上阶段累积
  - 资金状态 $B_z$：上阶段剩余 + 运营利润 + 新注入
  - 口碑状态 $\omega_z$：上阶段服务质量的累积反馈
- 每阶段独立求解一个 MILP，阶段间通过价值函数传递未来价值信息

**关键参数**：
| 参数 | 含义 | 代码对应 |
|------|------|----------|
| $N$ | 区域数量 | `N_REGIONS` |
| $T$ | 每阶段时段数 | `T_PERIODS` |
| $Z$ | 阶段数量 | `N_STAGES` |

---

### 3.1.3  时空扩展网络 (TSEN)

**撰写思路**：定义单阶段内的车辆运营网络结构。

**要点**：
- **节点**：$(i, t)$ 表示区域 $i$ 在时段 $t$ 的状态，$i \in \{1,\ldots,N\}$，$t \in \{0,\ldots,T-1\}$
- 虚拟节点：SOURCE（源点）和 SINK（汇点），用于车队注入和回收
- **弧类型**（五种）：

| 弧类型 | 连接 | 含义 | 收益/成本 |
|--------|------|------|-----------|
| 服务弧 (SERVICE) | $(i,t) \to (j, t+\tau_{ij})$ | 载客出行 | 有收入，有移动成本 |
| 调度弧 (REBALANCE) | $(i,t) \to (j, t+\tau_{ij})$ | 空驶重定位 | 无收入，有移动成本 |
| 等待弧 (WAIT) | $(i,t) \to (i, t+1)$ | 原地等待 | 无成本 |
| 源弧 (SOURCE) | SOURCE $\to (i, 0)$ | 车队注入 | — |
| 汇弧 (SINK) | $(i, T-1) \to$ SINK | 车队回收 | — |

- **行程时间**：$\tau_{ij}$ 由外部数据（OD 行程时间矩阵）给定，$\tau_{ii} = 0$
- **网络构建规则**：仅当 $t + \tau_{ij} < T$ 时才创建服务弧和调度弧

**关键参数**：
| 参数 | 含义 | 代码对应 |
|------|------|----------|
| $\tau_{ij}$ | 区域 $i \to j$ 的行程时间（时段数） | `tau[i,j]` |
| $c_a$ | 单位时段移动成本 | `C_A` |

---

### 3.1.4  需求侧建模

**撰写思路**：介绍需求侧的三个级联子模型，依次建模宏观渗透增长、跨阶段口碑反馈和微观用户选择。

#### (a) Bass 扩散模型（宏观渗透增长）

- 建模用户对自动驾驶出行服务的认知与采纳过程
- 每阶段更新渗透量 $UN_{ij,t}$：
$$\Delta UN_{ij,t} = \left(p + q \cdot \frac{UN_{ij,t}^{\text{prev}}}{M_{ij,t}}\right) \cdot \left(M_{ij,t} - UN_{ij,t}^{\text{prev}}\right)$$
$$UN_{ij,t} = \min\left(UN_{ij,t}^{\text{prev}} + \Delta UN_{ij,t},\ M_{ij,t}\right)$$
- 其中 $M_{ij,t}$ 为总市场容量（外生给定），$p$ 为创新系数，$q$ 为模仿系数

| 参数 | 含义 | 代码对应 |
|------|------|----------|
| $p$ | Bass 创新系数 | `BASS_P` |
| $q$ | Bass 模仿系数 | `BASS_Q` |
| $M_{ij,t}$ | OD对 $(i,j)$ 在时段 $t$ 的总市场容量 | `M[i,j,t]` |

#### (b) WOM 口碑模型（跨阶段反馈）

- 口碑值 $\omega$ 是一个跨阶段累积的标量状态变量
- 转移方程：
$$\omega_{z+1} = \omega_z + \lambda_1 \cdot S_z - \lambda_2 \cdot U_z$$
  - $S_z$：阶段 $z$ 的总服务完成量
  - $U_z$：阶段 $z$ 的未满足需求量（选择平台但因运力不足未被服务）
- 正反馈 $\lambda_1 \cdot S$ 提升口碑；负反馈 $\lambda_2 \cdot U$ 降低口碑
- 初始条件：$\omega_0 = 0$

| 参数 | 含义 | 代码对应 |
|------|------|----------|
| $\lambda_1$ | 正反馈系数（服务完成量） | `LAMBDA_1` |
| $\lambda_2$ | 负惩罚系数（未满足需求） | `LAMBDA_2` |

#### (c) MNL 选择模型（微观用户选择）

- 用户的效用函数：
$$V_a = \beta_1 \cdot p_{ij} \cdot \tau_{ij} + \beta_2 \cdot \omega + \beta_3 \cdot \tau_{ij}$$
  - $p_{ij}$：服务单价（元/时段）
  - $\tau_{ij}$：行程时间
  - $\omega$：当前口碑值
- 选择概率（MNL 模型）：
$$P_{ij,t} = \exp(\delta \cdot V_a)$$
  其中 $P$ 被截断至 $[0.01, 1.0]$
- 期望需求量：
$$d_{ij,t} = UN_{ij,t} \cdot P_{ij,t}$$

| 参数 | 含义 | 代码对应 |
|------|------|----------|
| $\beta_1$ | 价格敏感系数（负值） | `BETA_1` |
| $\beta_2$ | 口碑敏感系数 | `BETA_2` |
| $\beta_3$ | 行程时间系数 | `BETA_3` |
| $\delta$ | Logit 尺度参数 | `DELTA` |
| $p_{\min}, p_{\max}$ | 价格范围 | `P_MIN, P_MAX` |

---

## 3.2  数学模型构建

### 3.2.1  符号与参数总表

**撰写思路**：整理全文用到的所有符号，分为集合与索引、决策变量、状态变量、外生参数四类，以表格形式呈现。

> 该表在撰写完整版时统一列出，覆盖所有子节中出现的符号。

---

### 3.2.2  状态空间与决策变量

**撰写思路**：定义系统的状态空间和决策变量。

#### 状态变量

- **车队规模** $F_z \in \mathbb{Z}_{\geq 0}$：阶段 $z$ 结束时的累计车辆数
- **资金状态** $B_z \in \mathbb{R}_{\geq 0}$：阶段 $z$ 开始时的可用资金
- **口碑值** $\omega_z \in \mathbb{R}$：进入阶段 $z$ 时的累积口碑

#### 决策变量

| 变量 | 类型 | 含义 |
|------|------|------|
| $F_z$ | 整数 | 阶段 $z$ 的车队规模（购入/卖出后） |
| $\Delta F_z^+$ | 连续 | 新购入车辆数 |
| $\Delta F_z^-$ | 连续 | 卖出车辆数 |
| $x_e$ | 整数 | 弧 $e$ 上的流量（车辆数） |
| $\delta_{ij,t,k}$ | 二进制 | OD对 $(i,j)$ 在时段 $t$ 是否选择第 $k$ 个价格水平 |
| $w_{ij,t,k}$ | 连续 | McCormick 辅助变量（$= \delta_{ij,t,k} \times x_e$） |

---

### 3.2.3  状态转移方程

**撰写思路**：描述三个状态变量在阶段间的转移规则。

#### (a) 车队转移

$$F_z = F_{z-1} + \Delta F_z^+ - \Delta F_z^-$$

#### (b) 资金转移

$$B_{z+1} = B_z + E_z + E^{z+1}_{\text{give}}$$

其中 $E_z$ 为阶段 $z$ 的净运营利润（含购/卖车现金流）：
$$E_z = D_{\text{stage}} \cdot (\text{Revenue}_z - \text{MoveCost}_z) - c_{\text{buy}} \cdot \Delta F_z^+ + c_{\text{sell}} \cdot \Delta F_z^-$$

| 参数 | 含义 | 代码对应 |
|------|------|----------|
| $c_{\text{buy}}$ | 车辆购入成本 | `C_BUY` |
| $c_{\text{sell}}$ | 车辆折旧卖出回收价格 | `C_SELL` |

#### (c) 口碑转移

$$\omega_{z+1} = \omega_z + \lambda_1 \cdot S_z - \lambda_2 \cdot U_z$$

（已在 3.1.4(b) 中详述）

---

### 3.2.4  约束体系

**撰写思路**：列出单阶段 MILP 中的完整约束集合。

#### (a) 流量守恒约束

- **源点流出**：$\sum_{e \in \text{SOURCE}} x_e = F_z$
- **汇点流入**：$\sum_{e \in \text{SINK}} x_e = F_z$
- **节点平衡**：$\forall (i,t): \sum_{e \in \text{In}(i,t)} x_e = \sum_{e \in \text{Out}(i,t)} x_e$

#### (b) 预算约束

$$c_{\text{buy}} \cdot \Delta F_z^+ \leq B_z + c_{\text{sell}} \cdot \Delta F_z^-$$

- 购车支出不得超过当前可用资金（含卖旧车回收）

#### (c) 资金非负约束

$$B_z + E_z - c_{\text{buy}} \cdot \Delta F_z^+ + c_{\text{sell}} \cdot \Delta F_z^- \geq 0$$

#### (d) 价格唯一选择约束

$$\forall (i,j,t) \in \mathcal{A}: \sum_{k=1}^{K} \delta_{ij,t,k} = 1$$

- 每个活跃 OD 对在每个时段只能选择一个价格水平

#### (e) 需求上限约束

$$x_e \leq \sum_{k=1}^{K} \lfloor d_{ij,t}(p_k) \rfloor \cdot \delta_{ij,t,k}$$

- 服务量不得超过所选价格下的整数需求上限

#### (f) McCormick 包络约束（线性化 $w_k = \delta_k \times x$）

$$w_{ij,t,k} \leq \bar{F} \cdot \delta_{ij,t,k}$$
$$w_{ij,t,k} \leq x_e$$
$$w_{ij,t,k} \geq x_e - \bar{F} \cdot (1 - \delta_{ij,t,k})$$

- 其中 $\bar{F}$ 为车队规模上界

**关键参数**：
| 参数 | 含义 | 代码对应 |
|------|------|----------|
| $K$ | 价格离散化水平数 | `K_PRICE_LEVELS` |
| $\bar{F}_{\max}$ | 车队上限（预算/增量限制） | `MAX_DELTA_FLEET` |
| 活跃 OD 阈值 | 低于此需求量的 OD 不参与优化 | `OD_ACTIVE_THRESHOLD` |

---

### 3.2.5  目标函数与价格离散化线性化

**撰写思路**：阐述单阶段目标函数的构造，重点说明价格离散化如何将非线性的价格-需求耦合线性化。

#### 价格离散化策略

- 将连续价格域 $[p_{\min}, p_{\max}]$ 均匀离散为 $K$ 个候选价格 $\{p_1, p_2, \ldots, p_K\}$
- 预计算每个价格水平下的 MNL 选择概率和期望需求量
- 通过二进制选择变量 $\delta_k$ 选择最优价格
- 与传统 SOS2 分段逼近相比，减少了二进制变量和约束数量

#### 目标函数

$$\max \quad D_{\text{stage}} \cdot \left(\text{Revenue}_z - \text{MoveCost}_z\right) - \text{FleetCost}_z + \gamma \cdot \bar{V}_{z}(F_z, \omega_z)$$

其中：
- **收入**：$\text{Revenue}_z = \sum_{(i,j,t) \in \mathcal{A}} \tau_{ij} \cdot \sum_{k=1}^{K} p_k \cdot w_{ij,t,k}$
- **调度成本**：$\text{MoveCost}_z = \sum_{e \in \text{REBALANCE}} c_a \cdot \tau_e \cdot x_e$
- **车队成本**：$\text{FleetCost}_z = c_{\text{buy}} \cdot \Delta F_z^+ - c_{\text{sell}} \cdot \Delta F_z^-$
- **未来价值**：$\bar{V}_z(F_z, \omega_z)$ 为价值函数近似（ADP 部分详述），贪心模式下为 0

---

## 3.3  求解算法：近似动态规划 (ADP)

### 3.3.1  贝尔曼方程与维数灾难

**撰写思路**：说明为什么需要 ADP。

**要点**：
- 理想的多阶段最优策略需求解贝尔曼方程：
$$V_z(S_z) = \max_{a_z} \left\{ C(S_z, a_z) + \gamma \cdot \mathbb{E}[V_{z+1}(S_{z+1})] \right\}$$
- 状态空间维度高（车队 $F \in \mathbb{Z}$、资金 $B \in \mathbb{R}$、口碑 $\omega \in \mathbb{R}$），精确求解不可行
- 采用近似动态规划 (ADP) 框架：
  - 用参数化的价值函数近似 $\bar{V}_z$ 替代精确 $V_z$
  - 通过模拟-更新迭代逼近最优

**关键参数**：
| 参数 | 含义 | 代码对应 |
|------|------|----------|
| $\gamma$ | 折扣因子 | `GAMMA` |

---

### 3.3.2  价值函数近似架构：Family of PWL

**撰写思路**：详细说明本文采用的价值函数近似结构——Family of Piecewise Linear Value Functions。

**核心思想**：
- 将二维状态 $(F, \omega)$ 分解处理：
  - WOM 域离散化为 $M$ 个区间 $\omega \in \{\Omega_0, \Omega_1, \ldots, \Omega_{M-1}\}$
  - 每个区间维护一套独立的车队分段线性价值函数 $\bar{V}_z^{(\omega)}(F)$
- 总价值函数：
$$\bar{V}_z(F, \omega) = \bar{V}_z^{(\omega^*)}(F), \quad \omega^* = \text{bin}(\omega)$$

#### 分段线性价值函数 (PWL) 结构

$$\bar{V}^{(\omega)}(F) = v_0 + \sum_{k=1}^{K} v_k \cdot \min\left(F - s^{(k-1)},\ s^{(k)} - s^{(k-1)}\right)^+$$

- **断点**：$s^{(0)} < s^{(1)} < \ldots < s^{(K)}$（车队规模的分段点）
- **斜率**：$v_1, v_2, \ldots, v_K$（各段的边际价值）
- **凹性保证**：$v_1 \geq v_2 \geq \ldots \geq v_K$（车辆边际价值递减）

#### WOM 区间定义

- 通过 $M-1$ 个内部分割点 $\{w_1, w_2, \ldots, w_{M-1}\}$ 将 WOM 域分为 $M$ 个区间：
$$\Omega_0 = (-\infty, w_1), \quad \Omega_k = [w_k, w_{k+1}), \quad \Omega_{M-1} = [w_{M-1}, +\infty)$$

#### MILP 嵌入

- 利用凹性 + 最大化的性质，通过增量变量 $\delta_k \in [0, \text{seg\_width}_k]$ 自动贪心填充高斜率段：
$$F = s^{(0)} + \sum_{k} \delta_k, \quad \bar{V} = v_0 + \sum_{k} v_k \cdot \delta_k$$
- 无需 SOS2 约束

**关键参数**：
| 参数 | 含义 | 代码对应 |
|------|------|----------|
| $M$ | WOM 区间数（默认） | `N_WOM_BINS` |
| WOM 分割点 | 各阶段的 WOM 区间内部分割点 | `WOM_BIN_EDGES_BY_STAGE` |
| $\alpha_0$ | 初始学习率 | `ALPHA_INIT` |
| 学习率衰减 | `"harmonic"` ($\alpha_0/n$) 或 `"fixed"` | `ALPHA_DECAY` |

---

### 3.3.3  贪心初始化（LP 差分法）

**撰写思路**：说明如何利用贪心基准解和 LP 松弛差分法初始化 VF 斜率。

**核心流程**：
1. 运行一轮无 ADP 的贪心前向求解（每阶段仅最大化当期利润），获取基准解
2. 根据贪心解的车队规模，确定各阶段的断点范围：
$$F_{\max}^{(z)} = \max\left(F_{\text{greedy}}^{(z)} \times r_{\text{mult}},\ F_{\min}^{\text{range}}\right), \quad F_{\max}^{(z)} \leq F_{\text{hard\_max}}$$
3. 创建自适应断点：段数 $K = \max\left(\lceil F_{\max} / w_{\text{target}} \rceil,\ K_{\min}\right)$
4. 对每个 WOM 区间，在各断点处求解 LP 松弛问题，用有限差分估计车队边际价值：
$$v_k^{\text{init}} = \frac{\text{LP}(F = s^{(k)}) - \text{LP}(F = s^{(k-1)})}{s^{(k)} - s^{(k-1)}} \times \gamma \times c_{\text{conservative}}$$
5. PAVA 投影保证凹性

**关键参数**：
| 参数 | 含义 | 代码对应 |
|------|------|----------|
| $w_{\text{target}}$ | 目标初始段宽度 | `TARGET_INIT_SEG_WIDTH` |
| $K_{\min}$ | 最小初始分段数 | `MIN_INIT_SEGMENTS` |
| $r_{\text{mult}}$ | 车队范围乘数 | `FLEET_RANGE_MULTIPLIER` |
| $F_{\min}^{\text{range}}$ | 最小断点范围 | `MIN_FLEET_RANGE` |
| $F_{\text{hard\_max}}$ | 绝对最大车队上限 | `HARD_MAX_FLEET` |
| $c_{\text{conservative}}$ | 初始斜率保守因子 | `VF_INIT_CONSERVATIVE` |

---

### 3.3.4  前向求解—反向更新双循环训练

**撰写思路**：详细说明 ADP 训练的核心循环框架。

#### 外层循环（训练阶段）

- 支持分阶段训练（如 small → medium → final），每阶段可配置不同的迭代次数和 Gurobi 参数
- 训练阶段配置项：
  - `n_iter`：迭代次数
  - `time_limit`：Gurobi 求解时间限制
  - `mip_gap`：MIP 终止精度

#### 内层循环（单次迭代）

##### 前向求解（Forward Pass）

1. 重置需求模型状态（Bass 扩散从头计算）
2. 从阶段 $z=0$ 到 $z=Z-1$ 顺序求解：
   - 更新 Bass 扩散 → 获取 OD 上界
   - 构建 MILP 并嵌入价值函数 $\bar{V}_z^{(\omega)}(F)$
   - 求解 MILP → 提取决策变量和状态变量
   - 状态转移：更新 $B_{z+1}$、$\omega_{z+1}$、$F_z$
3. 记录各阶段的完整轨迹

##### 反向更新（Backward Update）

1. 从阶段 $z=Z-2$ 到 $z=0$ 逆序更新：
2. 确定当前轨迹落入的 WOM 区间 $\omega^*$
3. **只更新该区间**对应的车队 PWL（lazy update）
4. 在操作点附近进行 MILP 有限差分探测：
   - 找到操作点所在分段 $k^*$
   - 在 $k^*$ 及相邻分段的断点处求解 MILP
   - 计算各段样本斜率（已乘以 $\gamma$）
5. 使用**分段局部步长**平滑更新斜率：
$$v_k^{\text{new}} = (1 - \alpha_k) \cdot v_k^{\text{old}} + \alpha_k \cdot \hat{v}_k$$
$$\alpha_k = \frac{\alpha_0}{n_k}$$
   - 其中 $n_k$ 为第 $k$ 段的累积访问计数，每次有新样本时 $n_k \mathrel{+}= 1$
   - 未被探测的段保持不变（$\alpha_k = 0$，$n_k$ 不递增）
6. PAVA 投影保证凹性

---

### 3.3.5  自适应断点机制

**撰写思路**：介绍三种自适应机制，使 VF 表示能力随训练自动调整。

#### (a) 曲率自适应断点细化

- 触发条件：相邻段斜率差 $|v_k - v_{k+1}| > \theta_{\text{slope}}$ 且段宽 $> 2 \cdot w_{\min}$
- 操作：在该段中点插入新断点，新段继承原段的斜率和访问计数
- 时机：每个训练阶段结束后执行

| 参数 | 含义 | 代码对应 |
|------|------|----------|
| $\theta_{\text{slope}}$ | 斜率差阈值 | `ADAPTIVE_BP_SLOPE_THRESHOLD` |
| $K_{\max}$ | 断点数上限 | `ADAPTIVE_BP_MAX_SEGMENTS` |
| $w_{\min}$ | 最小段宽 | `ADAPTIVE_BP_MIN_WIDTH` |

#### (b) 动态范围扩展

- 触发条件：操作点 $F^* > F_{\max} \times r_{\text{trigger}}$
- 操作：在高端追加 $n_{\text{ext}}$ 个新分段，新段继承末段斜率，访问计数初始化为 1

| 参数 | 含义 | 代码对应 |
|------|------|----------|
| $r_{\text{trigger}}$ | 扩展触发比例 | `RANGE_EXTEND_TRIGGER` |
| $n_{\text{ext}}$ | 每次追加的分段数 | `RANGE_EXTEND_SEGMENTS` |

#### (c) 凹性保证：PAVA 投影

- 每次斜率更新后，使用 Pool Adjacent Violators Algorithm (PAVA) 确保斜率序列单调递减：$v_1 \geq v_2 \geq \ldots \geq v_K$
- 实现：从左到右扫描，合并违反递减的相邻块，取均值

---

### 3.3.6  最终策略评估

**撰写思路**：说明训练结束后如何用学习到的 VF 评估最终策略。

**流程**：
1. 使用训练完成的价值函数 $\{\bar{V}_z^{(\omega)}\}_{z=0}^{Z-2}$
2. 执行一次完整的前向求解（嵌入 VF）
3. 记录各阶段的车队规模、定价、需求、服务量、利润等指标
4. 与贪心基准对比计算提升百分比

---

## 附：完整参数清单

| 类别 | 参数 | 符号 | 代码 | 说明 |
|------|------|------|------|------|
| 网络 | 区域数 | $N$ | `N_REGIONS` | 时空网络节点的空间维度 |
| 网络 | 时段数 | $T$ | `T_PERIODS` | 单阶段内的时间离散化 |
| 网络 | 阶段数 | $Z$ | `N_STAGES` | 多阶段滚动求解的总阶段数 |
| 成本 | 移动成本 | $c_a$ | `C_A` | 元/时段 |
| 成本 | 购入成本 | $c_{\text{buy}}$ | `C_BUY` | 元/辆 |
| 成本 | 卖出价格 | $c_{\text{sell}}$ | `C_SELL` | 元/辆 |
| 成本 | 运营天数 | $D_{\text{stage}}$ | `DAYS_PER_STAGE` | 每阶段天数 |
| 车队 | 外部资金注入 | $E^z_{\text{give}}$ | `E_GIVE` | 各阶段注入 |
| 定价 | 价格下限 | $p_{\min}$ | `P_MIN` | 元/时段 |
| 定价 | 价格上限 | $p_{\max}$ | `P_MAX` | 元/时段 |
| 定价 | 价格水平数 | $K$ | `K_PRICE_LEVELS` | 离散化水平 |
| MNL | 价格敏感系数 | $\beta_1$ | `BETA_1` | 负值 |
| MNL | 口碑敏感系数 | $\beta_2$ | `BETA_2` | — |
| MNL | 行程时间系数 | $\beta_3$ | `BETA_3` | — |
| MNL | Logit 尺度 | $\delta$ | `DELTA` | — |
| Bass | 创新系数 | $p$ | `BASS_P` | — |
| Bass | 模仿系数 | $q$ | `BASS_Q` | — |
| WOM | 正反馈系数 | $\lambda_1$ | `LAMBDA_1` | — |
| WOM | 负惩罚系数 | $\lambda_2$ | `LAMBDA_2` | — |
| ADP | 折扣因子 | $\gamma$ | `GAMMA` | — |
| ADP | 初始学习率 | $\alpha_0$ | `ALPHA_INIT` | — |
| ADP | 学习率衰减 | — | `ALPHA_DECAY` | `"harmonic"` or `"fixed"` |
| ADP | 终端残值系数 | $c_{\text{resid}}$ | `C_RESID` | 元/辆 |
| ADP | 保守因子 | $c_{\text{cons}}$ | `VF_INIT_CONSERVATIVE` | LP 初始化乘数 |
| 断点 | 目标段宽 | $w_{\text{target}}$ | `TARGET_INIT_SEG_WIDTH` | 辆 |
| 断点 | 最小段数 | $K_{\min}$ | `MIN_INIT_SEGMENTS` | — |
| 断点 | 范围乘数 | $r_{\text{mult}}$ | `FLEET_RANGE_MULTIPLIER` | — |
| 断点 | 最小范围 | $F_{\min}^{\text{range}}$ | `MIN_FLEET_RANGE` | 辆 |
| 断点 | 硬上限 | $F_{\text{hard\_max}}$ | `HARD_MAX_FLEET` | 辆 |
| 断点 | 扩展触发比例 | $r_{\text{trigger}}$ | `RANGE_EXTEND_TRIGGER` | — |
| 断点 | 扩展段数 | $n_{\text{ext}}$ | `RANGE_EXTEND_SEGMENTS` | — |
| 断点 | 斜率差阈值 | $\theta_{\text{slope}}$ | `ADAPTIVE_BP_SLOPE_THRESHOLD` | — |
| 断点 | 最大段数 | $K_{\max}$ | `ADAPTIVE_BP_MAX_SEGMENTS` | — |
| 断点 | 最小段宽 | $w_{\min}$ | `ADAPTIVE_BP_MIN_WIDTH` | 辆 |
| Family | WOM 区间数 | $M$ | `N_WOM_BINS` | 默认值 |
| Family | WOM 分割点 | — | `WOM_BIN_EDGES_BY_STAGE` | 逐阶段配置 |
| 求解 | 最大迭代次数 | — | `MAX_ITER` | 线性化内循环 |
| 求解 | 收敛阈值 | — | `CONV_TOL` | 目标值相对变化 |
| 求解 | Gurobi 时限 | — | `GUROBI_TIME_LIMIT` | 秒 |
| 求解 | MIP 精度 | — | `MIP_GAP` | — |
