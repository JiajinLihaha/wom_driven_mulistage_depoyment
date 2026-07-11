# AEV 多阶段部署模型 — ADP（近似动态规划）应用思路

## 1. 问题背景与动机

### 1.1 当前模型的「短视」问题

当前的滚动求解框架（`main.py`）按顺序求解 4 个阶段，每阶段目标函数仅最大化**当期运营利润** $E_Z$：

$$\max \quad E_Z = \sum_{e \in \mathcal{E}_Z^M} p_{i,j,t,Z} \cdot \tau_{i,j} \cdot x_e - \sum_{e \in \mathcal{E}_Z^{R}} c_a \cdot x_e - c_v \cdot F_Z$$

这种「贪心」策略存在以下问题：

| 问题 | 具体表现 |
|:---|:---|
| **定价过高** | 当期模型倾向抬高价格获取短期收入，但高价导致服务量下降 → 口碑负增长 → 后续阶段需求萎缩 |
| **投资不足** | 当期模型不愿多买车（$c_v \cdot F_Z$ 成本），但前期规模不足导致后期服务缺口 → 口碑恶化 |
| **忽视口碑的长期价值** | 口碑（WOM）对未来需求有正反馈效应，但当期模型无法量化这种跨期回报 |

### 1.2 ADP 的核心思想

在每阶段决策时，目标函数变为：

$$\max \quad E_Z + \gamma \cdot \bar{V}_Z(S_Z^{post})$$

其中：
- $E_Z$：当期阶段运营利润（已有）
- $\gamma$：折扣因子（$0 < \gamma \leq 1$）
- $\bar{V}_Z(S_Z^{post})$：**决策后状态**的近似未来价值函数
- $S_Z^{post}$：决策后状态变量

> [!IMPORTANT]
> ADP 不是把所有阶段放在一起求解（那是完全动态规划，维度爆炸），而是**仍然逐阶段求解**，但每阶段目标函数中嵌入一个"未来价值估计"项，引导当期决策兼顾长远利益。

---

## 2. ADP 框架设计

### 2.1 状态变量定义

根据您的模型，阶段 $Z$ **决策后**的状态为：

$$S_Z^{post} = (F_Z, \; WOM_Z)$$

| 变量 | 含义 | 转移方程 | 当前代码位置 |
|:---|:---|:---|:---|
| $F_Z$ | 决策后累计车队规模 | $F_Z = F_{Z-1} + \Delta F_Z$（公式6） | `main.py` L82 |
| $WOM_Z$ | 决策后口碑值 | $WOM_Z = WOM_{Z-1} + \lambda_1 S_Z - \lambda_2 U_Z$（公式14） | `demand.py` L66 |

> [!NOTE]
> **为什么不包含资金 $B_Z$？** 资金 $B_Z$ 是 $F_Z$ 和 $E_Z$ 的确定性函数（公式4），加入会造成状态冗余。当然如果您认为资金约束是核心瓶颈，也可以考虑加入，但会增加价值函数的维度。

> [!NOTE]
> **为什么不包含 Bass 渗透量 $UN$？** Bass 扩散（公式15-16）是外生过程，不受决策影响（仅依赖上一阶段的 $UN_{Z-1}$ 和固定参数 $p, q$），因此 $UN$ 不是「决策后状态」。

### 2.2 决策变量

每阶段的决策变量保持不变：
- $\Delta F_Z$：新增车辆数
- $p_{i,j,t,Z}$：动态定价
- $x_e$：时空网络弧流量

### 2.3 阶段目标函数（改造后）

$$\max \quad E_Z + \gamma \cdot \bar{V}_Z(F_Z, \; WOM_Z)$$

其中 $E_Z$ 的计算完全不变（公式2），仅在目标函数中**追加**一个价值函数近似项。

---

## 3. 价值函数近似：分段线性方法

### 3.1 为什么选择分段线性近似？

| 方法 | 优点 | 缺点 |
|:---|:---|:---|
| **线性回归** $\bar{V} = \theta_0 + \theta_1 F + \theta_2 WOM$ | 最简单，直接加入MILP | 无法刻画非线性效应（边际递减等） |
| **分段线性近似（PWL）** | 可刻画凹/凸结构，仍可嵌入MILP | 需要更多辅助变量/约束 |
| 神经网络/非参数 | 拟合能力强 | 无法嵌入MILP求解器 |

分段线性近似的关键优势：**它可以表达价值函数的凹性**（边际递减效应——多加一辆车的边际价值随车队规模增大而递减），同时保持与 Gurobi MILP 的兼容性。

### 3.2 可分离分段线性函数形式

假设价值函数关于两个状态变量**可分离**：

$$\bar{V}_Z(F_Z, WOM_Z) = \bar{V}_Z^F(F_Z) + \bar{V}_Z^W(WOM_Z)$$

每个分量是关于其自变量的一维分段线性函数。

#### 3.2.1 车队维度 $\bar{V}_Z^F(F)$

设断点为 $\{F^{(0)}, F^{(1)}, \ldots, F^{(K_F)}\}$，对应斜率为 $\{v_1^F, v_2^F, \ldots, v_{K_F}^F\}$：

$$\bar{V}_Z^F(F) = v_0^F + \sum_{k=1}^{K_F} v_k^F \cdot \min(F - F^{(k-1)}, \; F^{(k)} - F^{(k-1)})^+$$

若价值函数是**凹的**（边际递减），则斜率满足 $v_1^F \geq v_2^F \geq \cdots \geq v_{K_F}^F$，此时最大化问题中 Gurobi 会自动按贪心顺序填充各段，**无需额外的 SOS2 / 二元变量**。

#### 3.2.2 口碑维度 $\bar{V}_Z^W(WOM)$

同理设断点 $\{W^{(0)}, W^{(1)}, \ldots, W^{(K_W)}\}$ 和斜率 $\{v_1^W, v_2^W, \ldots, v_{K_W}^W\}$：

$$\bar{V}_Z^W(WOM) = v_0^W + \sum_{k=1}^{K_W} v_k^W \cdot \min(WOM - W^{(k-1)}, \; W^{(k)} - W^{(k-1)})^+$$

### 3.3 嵌入 MILP 的实现方式

对于凹分段线性函数在**最大化**目标中的嵌入，利用辅助变量 $\delta_k$：

```
# 以车队维度为例
for k in 1..K_F:
    delta_F[k] = mdl.addVar(lb=0, ub=F^(k) - F^(k-1))  # 各段增量

mdl.addConstr(F_Z == F^(0) + sum(delta_F[k] for k in 1..K_F))

# 价值函数项
V_fleet = v_0^F + quicksum(v_k^F * delta_F[k] for k in 1..K_F)
```

> [!TIP]
> 对于凹函数 + 最大化问题，Gurobi 会自动优先填满高斜率段，**不需要额外的二元变量来强制顺序填充**。这是分段线性近似在 ADP 中被广泛使用的核心原因。

### 3.4 关于 WOM 状态变量的特殊处理

WOM 在当前模型中不是决策变量，而是阶段结束后由 `demand.py` 的 `update_wom()` 在 Python 层计算的。要在 MILP 内部使用 $\bar{V}_Z^W(WOM_Z)$，需要：

**将 WOM 的状态转移公式（公式14）内化为 MILP 约束**：

$$WOM_Z^{post} = WOM_Z^{pre} + \lambda_1 \sum_{e \in \mathcal{E}_Z^M} x_e - \lambda_2 \sum_{i,j,t} (D_{i,j,t,Z} - x_{e_{i,j,t,Z}^M})$$

其中 $WOM_Z^{pre}$ 是已知的输入参数（上一阶段传来），$WOM_Z^{post}$ 是新增的连续决策变量。

这样优化器在做决策时就能"看到"自己的决策会如何影响口碑，进而影响价值函数。

---

## 4. ADP 训练算法

### 4.1 整体流程：双循环迭代

```
外层循环：n = 1, 2, ..., N_iter  （训练迭代）
  内层循环：Z = 1, 2, 3, 4       （阶段前向求解）
    1. 用当前 V̄_Z^{n-1} 求解阶段 Z 的 MILP
    2. 记录决策后状态 S_Z^{post} = (F_Z*, WOM_Z*)
    3. 传递状态到下一阶段
  
  反向更新：Z = 3, 2, 1           （价值函数更新）
    4. 用阶段 Z+1 的实际结果更新 V̄_Z
```

### 4.2 价值函数更新规则

在第 $n$ 次迭代中，阶段 $Z$ 的价值函数更新：

$$\hat{v}_Z^n = E_{Z+1}^n + \gamma \cdot \bar{V}_{Z+1}^{n-1}(S_{Z+1}^{post,n})$$

$$\bar{V}_Z^n = (1 - \alpha_n) \cdot \bar{V}_Z^{n-1} + \alpha_n \cdot \hat{v}_Z^n$$

其中：
- $\hat{v}_Z^n$：第 $n$ 次迭代中，阶段 $Z$ 状态的实际观测价值
- $\alpha_n$：步长参数（学习率），可使用 $\alpha_n = 1/n$ 或固定步长
- 最后一个阶段（$Z=4$）没有未来价值，$\bar{V}_4 \equiv 0$

### 4.3 分段线性斜率的更新（子梯度法）

对于分段线性的每个斜率 $v_k$，可以用**水平更新（leveling）**方法：

1. 观测当前迭代的「边际价值」：$\hat{v}_k^n = \frac{\partial (E_{Z+1} + \gamma \bar{V}_{Z+1})}{\partial F_Z}$ 在第 $k$ 段对应的范围内
2. 平滑更新斜率：$v_k^{new} = (1 - \alpha) v_k^{old} + \alpha \hat{v}_k^n$
3. 投影保持凹性：确保 $v_1 \geq v_2 \geq \cdots \geq v_K$（如不满足则做单调递减投影）

> [!IMPORTANT]
> 在实际实现中，边际价值可通过 Gurobi 的**对偶信息**（影子价格）获取。具体来说，在阶段 $Z+1$ 的模型中，车队规模约束 `fleet_size >= F_prev` 的对偶值就是车队的边际价值。

---

## 5. 代码改造方案

### 5.1 需要修改/新增的文件

| 文件 | 改动类型 | 主要变更 |
|:---|:---|:---|
| `config.py` | 修改 | 新增 ADP 超参数（$\gamma$, $\alpha$, 断点数, 迭代次数等） |
| `model.py` | 修改 | `StageOptimizer.solve()` 接收价值函数参数，追加 PWL 目标项和 WOM 内化约束 |
| `value_function.py` | **新建** | 分段线性价值函数类：存储/更新/查询斜率 |
| `adp_trainer.py` | **新建** | ADP 外层训练循环逻辑 |
| `main.py` | 修改 | 支持两种模式：原始贪心 / ADP 训练 |

### 5.2 `model.py` 改造要点

```python
# StageOptimizer.solve() 新增参数
def solve(self, od_upper, wom, vf_fleet=None, vf_wom=None, gamma=0.9):
    # ... 原有约束不变 ...
    
    # ===== 新增：WOM 决策后状态变量 =====
    wom_post = mdl.addVar(lb=-GRB.INFINITY, name="wom_post")
    total_served_var = gp.quicksum(x[aid] for aid in service_arcs)
    total_unmet_var = gp.quicksum(od[k] - x[service_arc_by_key[k]] for k in active_keys)
    mdl.addConstr(wom_post == wom + LAMBDA_1 * total_served_var - LAMBDA_2 * total_unmet_var)
    
    # ===== 新增：分段线性价值函数项 =====
    if vf_fleet is not None:
        V_future_fleet = vf_fleet.add_to_model(mdl, fleet_size)
    if vf_wom is not None:
        V_future_wom = vf_wom.add_to_model(mdl, wom_post)
    
    V_future = gamma * (V_future_fleet + V_future_wom)
    
    # ===== 修改目标函数 =====
    mdl.setObjective(revenue - move_cost - fleet_cost + V_future, GRB.MAXIMIZE)
```

### 5.3 `value_function.py` 核心接口

```python
class PiecewiseLinearVF:
    """一维分段线性价值函数"""
    
    def __init__(self, breakpoints, initial_slopes):
        self.breakpoints = breakpoints   # [F^(0), F^(1), ..., F^(K)]
        self.slopes = initial_slopes     # [v_1, v_2, ..., v_K]
        self.intercept = 0.0             # v_0
    
    def add_to_model(self, mdl, state_var):
        """向 Gurobi 模型追加分段线性项，返回价值表达式"""
        deltas = []
        for k in range(len(self.slopes)):
            seg_width = self.breakpoints[k+1] - self.breakpoints[k]
            d = mdl.addVar(lb=0, ub=seg_width, name=f"delta_{k}")
            deltas.append(d)
        mdl.addConstr(state_var == self.breakpoints[0] + gp.quicksum(deltas))
        return self.intercept + gp.quicksum(self.slopes[k] * deltas[k] for k in range(len(self.slopes)))
    
    def update(self, observed_marginal_values, alpha):
        """用观测值平滑更新斜率"""
        for k in range(len(self.slopes)):
            self.slopes[k] = (1 - alpha) * self.slopes[k] + alpha * observed_marginal_values[k]
        self._project_concave()  # 保持凹性
    
    def _project_concave(self):
        """投影到单调递减序列（保持凹性）"""
        # PAVA (Pool Adjacent Violators Algorithm) 的逆序版本
        ...
```

---

## 6. 关键设计参数

| 参数 | 建议初始值 | 说明 |
|:---|:---|:---|
| $\gamma$（折扣因子） | 0.9 | 控制对未来价值的重视程度 |
| $\alpha$（学习率） | $1/n$ 或 0.3 | 步长衰减或固定步长 |
| $N_{iter}$（训练迭代数） | 20~50 | 外层迭代次数 |
| $K_F$（车队断点数） | 5~8 | 车队维度分段数 |
| $K_W$（口碑断点数） | 5~8 | 口碑维度分段数 |
| 车队断点范围 | $[0, 200]$ | 根据 `MAX_DELTA_FLEET` 和预算上限设定 |
| 口碑断点范围 | $[-5, 10]$ | 根据 600s 结果中 WOM 最终约 5.7 估算 |

---

## 7. 待确认的开放问题

> [!WARNING]
> 以下问题的选择会显著影响实现方案和效果，请您确认或补充：

### Q1：价值函数的可分离性假设
当前方案假设 $\bar{V}(F, WOM) = \bar{V}^F(F) + \bar{V}^W(WOM)$，即两个状态维度独立。实际上 $F$ 和 $WOM$ 可能有交互效应（车队大 + 口碑好 → 非线性增益）。是否接受这个简化？如果不接受，需要用二维分段线性或交叉项 $\theta_{12} F \cdot WOM$，但嵌入 MILP 更复杂。

### Q2：是否需要引入随机性？
当前模型所有参数（Bass 扩散、市场容量 $M$）都是确定性的。ADP 最常见于随机环境（如需求随机、口碑噪声等）。如果保持确定性场景：
- ADP 退化为近似值迭代（AVI），训练更简单
- 价值函数仅需学习一条确定路径上的最优回报

您是否打算在后续引入随机因素（如需求扰动、口碑噪声）？如果是确定性场景，可以考虑更简单的方法比如直接多阶段联合优化（用松弛/分解方法），效果可能更好。

### Q3：最终阶段的终端价值
阶段 4 是最后一个阶段，$\bar{V}_4 \equiv 0$。这意味着阶段 4 的决策仍然是纯贪心的。如果阶段 4 之后还有长期运营（但不建模），是否需要设定一个终端价值（如 $\bar{V}_4 = \theta \cdot F_4$，代表车辆残值或长期运营收益）？

### Q4：资金约束的处理
当前资金通过 `main.py` 在阶段间传递。引入 ADP 后，如果价值函数鼓励多买车，可能导致后续阶段资金紧张。是否需要将资金 $B_Z$ 也作为第三个状态变量？还是认为现有的预算约束（公式5）足以防止过度扩张？

### Q5：计算时间预期
每次 ADP 迭代需要顺序求解 4 个 MILP 阶段。当前每阶段约 600s，一次迭代就需要约 40 分钟。20 次迭代约 13 小时。是否可以接受？或者需要考虑：
- 减少 `BPS_POINTS`（如从 5 降到 3）
- 降低 `GUROBI_TIME_LIMIT`
- 前期迭代使用松弛（LP松弛）加速

### Q6：关于初始斜率设定
分段线性价值函数的初始斜率会影响收敛速度。可选方案：
- **零初始化**：所有斜率为 0（保守，前几轮等同于贪心）
- **启发式初始化**：用当前贪心解的边际利润估计初始斜率（更快收敛）
- **先跑一轮贪心**：用当前 4 阶段贪心结果反推初始价值估计

您倾向哪种？
