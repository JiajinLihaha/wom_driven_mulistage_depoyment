# 收入项 `p × x` 线性化方式 — 替代方案全面分析

## 当前方案回顾

你当前模型中，收入项 `Revenue = Σ τ_ij × p_ijt × x_ijt` 的处理链路如下：

```mermaid
flowchart LR
    A["价格 p (连续)"] --> B["MNL Logit\nln(P) = δ·V_a(p)"]
    B --> C["OIA 外-内逼近\ntheta_a, lambda_a (SOS2)"]
    C --> D["需求 od = UN·P\n(连续 + od_floor整数化)"]
    
    E["流量 x (整数)"] --> F["二进制展开\nx = Σ 2^k · y_k"]
    F --> G["McCormick\nz_k = p · y_k"]
    
    D --> H["Revenue = Σ τ · Σ w_k · z_k"]
    G --> H

    style C fill:#e63946,stroke:#9c2330,color:#fff
    style F fill:#e63946,stroke:#9c2330,color:#fff
    style G fill:#e63946,stroke:#9c2330,color:#fff
```

**每个活跃 OD 的变量/约束开销**（以 `fleet_ub=174`, `BPS=5` 为例）：

| 组件 | 二进制变量 | 连续变量 | 约束数 |
|:--|:--|:--|:--|
| 二进制展开 y | ~8 | — | 1 (x_decomp) |
| McCormick z = p·y | — | ~8 | ~32 (4 per bit) |
| SOS2 OIA (ln P) | 4 (lambda_a) | 6 (theta_a + LN_a) | ~10 |
| 需求/价格 | — | 3 (p, od, od_floor) | 3 |
| **小计** | **~12** | **~17** | **~46** |

> 580 个活跃 OD × 12 二进制 = **~6960 个二进制变量**，这是求解困难的根源。

---

## 方案 A：价格离散化（⭐ 最推荐）

### 核心思想

不再将 `p` 作为连续变量优化，而是将 `[P_MIN, P_MAX]` 离散为 K 个候选价格，用**二进制选择变量** `δ_k` 选取最优价格。

**关键突破**：一旦价格离散化，选择概率 P 和需求 od 都变成**预计算常数**，整个 OIA/SOS2 机制可以完全删除！

### 数学公式

对每个活跃 OD 对 (i,j,t)，给定 K 个候选价格 $p_1 < p_2 < \cdots < p_K$：

**预计算（建模前完成，不产生变量）**：
$$V_k = \beta_1 \cdot p_k \cdot \tau_{ij} + \beta_2 \cdot \text{WOM} + \beta_3 \cdot \tau_{ij} \quad \forall k$$
$$P_k = \exp(\delta \cdot V_k) \quad \forall k$$（可以增加竞争平台效用）
$$d_k = \text{UN}_{ijt} \cdot P_k, \quad \bar{d}_k = \lfloor d_k \rfloor \quad \forall k$$

**模型变量与约束**：
$$\sum_{k=1}^{K} \delta_k = 1, \quad \delta_k \in \{0, 1\} \quad \text{(选择唯一价格)}$$
$$x_{ijt} \leq \sum_{k=1}^{K} \bar{d}_k \cdot \delta_k \quad \text{(服务量 ≤ 所选价格对应的需求)}$$

**收入线性化**：需要处理 $\text{revenue} = \tau_{ij} \cdot (\sum_k p_k \delta_k) \cdot x_{ijt}$

引入辅助变量 $w_k = \delta_k \cdot x_{ijt}$（二进制×整数，McCormick 很紧）：
$$w_k \leq \text{UB} \cdot \delta_k, \quad w_k \leq x_{ijt}$$
$$w_k \geq x_{ijt} - \text{UB} \cdot (1 - \delta_k), \quad w_k \geq 0$$
$$\text{Revenue}_{ijt} = \tau_{ij} \cdot \sum_{k=1}^{K} p_k \cdot w_k \quad \text{(完全线性!)}$$

### 每个 OD 的开销对比

| | 当前方案 | 价格离散化 (K=10) | 价格离散化 (K=5) |
|:--|:--|:--|:--|
| 二进制变量 | ~12 | K = 10 | K = 5 |
| 连续变量 | ~17 | K = 10 | K = 5 |
| 约束数 | ~46 | 4K+2 = 42 | 4K+2 = 22 |
| **消除的组件** | — | OIA, theta, lambda, LN_a, p, od, od_floor, y, z **全部消除** | 同左 |

### 代码实现骨架

```python
def solve_discretized_price(self, od_upper, wom, K=10):
    # ---- 预计算候选价格及对应需求（纯 Python，不进模型） ----
    price_levels = np.linspace(P_MIN, P_MAX, K)  # [5, 6.11, ..., 15]
    
    precomputed = {}
    for i, j, t in active_keys:
        tau_ij = self.tsen.tau[i, j]
        cap = od_cap[(i, j, t)]
        demands = []
        for pk in price_levels:
            V_a = BETA_1 * pk * tau_ij + BETA_2 * wom
            P_choice = math.exp(DELTA * V_a)
            P_choice = max(0.01, min(P_choice, 1.0))  # 裁剪到 [0.01, 1]
            dk = cap * P_choice
            demands.append(int(math.floor(dk)))
        precomputed[(i, j, t)] = demands

    # ---- 变量 ----
    delta = {}  # δ_k: 价格选择 (binary)
    w = {}      # w_k = δ_k × x  (continuous)
    for i, j, t in active_keys:
        for k in range(K):
            delta[i,j,t,k] = mdl.addVar(vtype=GRB.BINARY, name=f"delta_{i}_{j}_{t}_{k}")
            w[i,j,t,k] = mdl.addVar(vtype=GRB.CONTINUOUS, lb=0, name=f"w_{i}_{j}_{t}_{k}")

    # ---- 约束 ----
    for i, j, t in active_keys:
        aid = service_arc_by_key[(i,j,t)]
        demands = precomputed[(i,j,t)]
        ub = fleet_ub_local
        
        # 唯一选择
        mdl.addConstr(gp.quicksum(delta[i,j,t,k] for k in range(K)) == 1)
        
        # 服务量 ≤ 所选价格下的需求
        mdl.addConstr(x[aid] <= gp.quicksum(demands[k] * delta[i,j,t,k] for k in range(K)))
        
        # McCormick: w_k = δ_k × x
        for k in range(K):
            mdl.addConstr(w[i,j,t,k] <= ub * delta[i,j,t,k])
            mdl.addConstr(w[i,j,t,k] <= x[aid])
            mdl.addConstr(w[i,j,t,k] >= x[aid] - ub * (1 - delta[i,j,t,k]))

    # ---- 收入（完全线性） ----
    revenue = gp.quicksum(
        tau_by_key[(i,j,t)] * gp.quicksum(
            price_levels[k] * w[i,j,t,k] for k in range(K)
        ) for i,j,t in active_keys
    )
    
    # 选定的需求量（用于 WOM 计算）
    # od_selected = Σ d_k × δ_k（预计算常数的加权和，线性）
```

### 优缺点

| 优点 | 缺点 |
|:--|:--|
| ✅ 完全消除 OIA/SOS2 机制 | ⚠️ 价格精度受 K 限制 |
| ✅ 完全消除二进制展开 y | ⚠️ 需要确保离散价格覆盖最优区间 |
| ✅ McCormick (binary×integer) 的 LP 松弛极紧 | |
| ✅ 模型规模大幅缩减 | |
| ✅ 预计算 exp() 不进模型，避免非线性逼近误差 | |

> [!TIP]
> K=10 时价格间隔约 1.1 元，K=20 时约 0.53 元。从你的结果看平均价格在 9~11 元附近，可以在该区域加密断点（非均匀离散化）以兼顾精度和效率。

---

## 方案 B：Gurobi 原生双线性约束（空间分支）

### 核心思想

Gurobi 9.0+ 支持直接处理非凸二次约束，通过 `NonConvex=2` 参数启用**空间分支（Spatial Branching）**。

### 实现

```python
mdl.setParam('NonConvex', 2)

# 直接声明双线性关系，无需任何辅助变量
revenue_parts = {}
for i, j, t in active_keys:
    aid = service_arc_by_key[(i,j,t)]
    r_var = mdl.addVar(vtype=GRB.CONTINUOUS, lb=0, name=f"rev_{i}_{j}_{t}")
    # Gurobi 直接处理 r = p × x 的非凸二次约束
    mdl.addConstr(r_var == p[(i,j,t)] * x[aid], name=f"bilinear_{i}_{j}_{t}")
    revenue_parts[(i,j,t)] = tau_by_key[(i,j,t)] * r_var

revenue = gp.quicksum(revenue_parts.values())
```

### 每个 OD 的开销

| | 当前方案 | 原生双线性 |
|:--|:--|:--|
| 二进制变量 | ~12 | 0 (来自收入项) |
| 连续变量 | ~17 | 1 (r_var) |
| 约束数 | ~46 | 1 (bilinear) |
| **消除的组件** | — | y, z, bit_weights **全部消除** |

> [!IMPORTANT]
> 注意：此方案仅消除了二进制展开部分（y, z），**OIA/SOS2 部分（theta_a, lambda_a, LN_a）仍然保留**，因为 ln(P) = δ·V_a 的连接关系仍然需要线性化。

### 优缺点

| 优点 | 缺点 |
|:--|:--|
| ✅ 代码极简，几乎不需重构 | ⚠️ Gurobi 的空间分支效率依赖实例结构 |
| ✅ 精确处理，无近似误差 | ⚠️ 仍保留 OIA 的 ~4 个二进制/OD |
| ✅ Gurobi 内部自动做 McCormick + 分支 | ⚠️ 需要 Gurobi 9.0+ |
| | ⚠️ 对大规模实例可能比手动线性化更慢 |

---

## 方案 C：收入项 2D 分段线性逼近（SOS2 三角剖分）

### 核心思想

将双线性函数 $f(p, x) = p \times x$ 在二维网格 $[P_{min}, P_{max}] \times [0, x_{ub}]$ 上进行**三角剖分**，用 SOS2 凸组合插值。

### 数学公式

在 $K_p \times K_x$ 的网格节点 $(p_i, x_j)$ 上:

$$p = \sum_{i,j} \lambda_{ij} \cdot p_i, \quad x = \sum_{i,j} \lambda_{ij} \cdot x_j$$
$$f(p,x) \approx \sum_{i,j} \lambda_{ij} \cdot (p_i \cdot x_j)$$
$$\sum_{i,j} \lambda_{ij} = 1, \quad \lambda_{ij} \geq 0, \quad \text{+ SOS2 邻接约束}$$

### 每个 OD 的开销

| | 当前方案 | 2D 分段 (Kp=5, Kx=5) |
|:--|:--|:--|
| 二进制变量 | ~12 | ~(Kp-1)(Kx-1) = 16 |
| 连续变量 | ~17 | Kp×Kx = 25 |
| 约束数 | ~46 | ~50 |

### 优缺点

| 优点 | 缺点 |
|:--|:--|
| ✅ 概念清晰，有理论收敛保证 | ❌ 变量/约束不一定比当前少 |
| ✅ 可控制逼近精度 | ❌ 2D 邻接约束复杂 |
| | ❌ x 是整数时需额外处理 |

> [!WARNING]
> 此方案在你的问题规模下，**变量数反而可能增加**，不推荐作为首选。

---

## 方案 D：对数变换法 — 将乘法转为加法

### 核心思想

取对数将 $p \times x$ 转化为 $\exp(\ln p + \ln x)$，利用已有的 ln 分段逼近基础设施。

$$\text{revenue}_{ijt} = \tau_{ij} \cdot \exp(\ln p_{ijt} + \ln x_{ijt})$$

但这要求对 exp 也做分段线性逼近，并且 $\ln x$ 在 $x=0$ 处未定义，需要特殊处理。这使得模型**更复杂而非更简单**。

> [!CAUTION]
> 不推荐。引入了更多逼近层，且 ln(x) 对整数变量的处理极为麻烦。

---

## 方案 E：Benders 分解 / 列生成

### 核心思想

将模型分解为：
- **主问题（Master）**：决定车队规模 F 和网络流量分配 x
- **子问题（Sub）**：给定 x 后，求解最优价格 p（连续优化，甚至可以闭式求解）

### 架构

```
主问题(MIP): min fleet_cost + Σ θ_cuts
    s.t. 网络流约束
         θ_cuts ≥ Benders cuts from subproblems
         
子问题(LP/NLP): 给定 x*, 求解 max Σ τ × p × x*
    s.t. MNL logit 约束
    → 生成 Benders cut 返回主问题
```

**给定 x 后**，每个 OD 的最优价格可以独立求解：

$$\max_{p_k} \; \tau_{ij} \cdot p_k \cdot x^*_{ijt} \quad \text{s.t.} \quad x^*_{ijt} \leq \lfloor \text{UN} \cdot \exp(\delta(\beta_1 p_k \tau_{ij} + \beta_2 \text{WOM})) \rfloor$$

这是一个单变量有界优化，可以用黄金分割或枚举快速求解。

### 优缺点

| 优点 | 缺点 |
|:--|:--|
| ✅ 主问题大幅简化（无价格变量） | ❌ 需要多轮迭代 |
| ✅ 子问题可并行/解析求解 | ❌ 收敛速度不确定 |
| ✅ 架构清晰，可扩展性好 | ❌ 实现复杂度较高 |

---

## 方案对比总结

| 维度 | 当前 (二进制展开) | A: 价格离散化 | B: 原生双线性 | C: 2D PWL | E: Benders |
|:--|:--|:--|:--|:--|:--|
| 每 OD 二进制 | ~12 | K (5~10) | ~4 (仅OIA) | ~16 | 0 (主问题) |
| 消除 OIA | ✗ | ✅ | ✗ | 视情况 | ✅ |
| LP 松弛质量 | 差 | **极好** | 中 | 好 | — |
| 实现改动量 | — | 中等 | **极小** | 大 | 大 |
| 价格精度 | 连续精确 | 离散近似 | 精确 | 近似 | 精确 |
| 适合你的场景 | ⚠️ | ⭐⭐⭐ | ⭐⭐ | ⭐ | ⭐ |

---

## 最终建议

```mermaid
flowchart TD
    Q{"你的优先级是什么？"} 
    Q -->|"最大化求解速度\n(首选)"| A["方案 A: 价格离散化\nK=10, 非均匀网格\n消除 OIA + 二进制展开\n二进制变量减少 ~50-60%"]
    Q -->|"最小化改动量\n(快速验证)"| B["方案 B: Gurobi NonConvex=2\n改 3 行代码即可\n消除二进制展开\n保留 OIA"]
    Q -->|"学术严谨性\n(论文导向)"| AB["先用 A 作主方案\n用 B 做对比实验\n论文中报告两者的\nGap/时间/目标值对比"]
    
    style A fill:#2d6a4f,stroke:#1b4332,color:#fff
    style B fill:#457b9d,stroke:#1d3557,color:#fff
    style AB fill:#6d597a,stroke:#355070,color:#fff
```

> [!IMPORTANT]
> **方案 A（价格离散化）是最推荐的重构方向**，因为它从根本上消除了两大复杂组件（OIA + 二进制展开），使模型从「复杂非线性逼近」变成「简洁的价格-流量联合选择」。如果你的论文不需要连续价格，K=10~20 的离散化在实际中完全够用。
> 
> 如果你想快速验证效果，可以**先试方案 B**（仅改几行代码），看看消除二进制展开后的求解时间变化。

需要我帮你实现其中某个方案吗？
