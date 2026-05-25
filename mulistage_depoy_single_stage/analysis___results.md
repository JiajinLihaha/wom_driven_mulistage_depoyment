# 单阶段 MILP 求解时间递增 — 根因分析与改进方案

## 问题现象

从四阶段求解日志可以清晰看到：

| 指标 | 阶段 1 | 阶段 2 | 阶段 3 | 阶段 4 |
|:--|:--|:--|:--|:--|
| **求解时间** | **1.21s** | **601s** | **601s** | **601s** |
| **MIP Gap** | 0.99% | 1.26% | **2.25%** | **7.70%** |
| 求解状态 | OPTIMAL | TIME_LIMIT | TIME_LIMIT | TIME_LIMIT |
| 变量数 | 10,159 | 11,725 | 12,554 | 13,291 |
| 二进制变量 | 3,053 | 3,766 | 4,153 | 4,514 |
| 约束数 | 14,049 | 16,957 | 18,527 | 19,977 |
| `fleet_ub` | 50 | 75 | 111 | 174 |
| 累计车队 F | 19 | 41 | 71 | 105 |
| 活跃 OD 数 | 539 | 567 | 578 | 581 |

> [!IMPORTANT]
> 第1阶段 1.2 秒就能找到最优解，但从第2阶段开始即触发 600 秒时限；到第4阶段 MIP Gap 恶化到 7.7%，说明 Gurobi **在时限内连接近最优解都很困难**。

---

## 核心原因分析

### 原因 1（最主要）：`fleet_ub` 膨胀导致二进制展开爆炸

这是**最根本**的原因。代码中 `fleet_ub`（即车队规模上限）的计算逻辑为：

```python
# model.py 第191-194行
budget_ub = int(math.floor(self.initial_budget / C_V))
growth_ub = self.prev_fleet + self.MAX_DELTA_FLEET  # MAX_DELTA_FLEET = 200
self.fleet_upper_bound = min(budget_ub, growth_ub)
```

随着阶段推进，预算累积增长（7500 → 11369 → 16713 → 26230），导致 `fleet_ub` 从 **50 → 75 → 111 → 174**。

**关键影响路径**：`fleet_ub` 直接决定了每个活跃 OD 对的**二进制展开位数**：

```python
# model.py 第330-342行
ub_int = min(fleet_ub_local, int(math.floor(od_cap[(i, j, t)])))
n = int(math.floor(math.log2(ub_int + 1)))  # ← 位数随 fleet_ub 增长
weights = [2**k for k in range(n)]
```

| 阶段 | fleet_ub | 每 OD 位数 (log₂) | 活跃 OD | 总二进制变量 y |
|:--|:--|:--|:--|:--|
| 1 | 50 | ~6 bit | 539 | ~3,234 |
| 2 | 75 | ~6-7 bit | 567 | ~3,969 |
| 3 | 111 | ~7 bit | 578 | ~4,046 |
| 4 | 174 | ~7-8 bit | 581 | ~4,648 |

每多一个 bit 位，就会对该 OD **新增 1 个二进制变量 `y` + 1 个连续变量 `z` + 4 条 Big-M 约束**。对 ~580 个活跃 OD 来说，额外一个 bit 意味着约 **+580 个二进制变量 + 2320 条约束**。

> [!CAUTION]
> MIP 求解难度对二进制变量数量呈**指数级敏感**。二进制变量从 3053 增到 4514（+48%），但求解难度增长了几百倍。这是因为 Branch-and-Bound 的搜索空间为 2^(二进制变量数)，变量数线性增长意味着搜索空间指数增长。

### 原因 2：活跃 OD 数量增多

Bass 扩散使渗透率从 3% 增长到 15%，更多 OD 的需求超过阈值 0.5 而变为「活跃」：

- 活跃 OD 数从 539 → 581 (+7.8%)
- 每个新增活跃 OD 需要添加：1 个价格变量 `p`、1 个需求变量 `od`、1 个 `od_floor`、1 个 `LN_a`、`m_points` 个 `theta_a`、`m_points-1` 个 `lambda_a`（二进制）、~7 个 `y`（二进制）+ ~7 个 `z` 变量

这个因素的影响**相对较小**（7.8% 的 OD 增长），但与原因 1 叠加后加剧了问题。

### 原因 3：MIP Gap 恶化 — 模型结构性松弛问题

第4阶段 MIP Gap 达到 7.7%，说明 LP 松弛的界（bound）与最优整数解之间差距很大。原因包括：

1. **Big-M 线性化的 LP 松弛质量差**：`z = p × y` 的 McCormick 包络在 `[P_MIN, P_MAX] = [5, 15]` 区间内松弛间隙较大
2. **SOS2 邻接约束的 LP 松弛**：`lambda_a` 变量在 LP 松弛中可以取分数值，使分段逼近的下界变松
3. **fleet_ub 增大使 Big-M 常数变松**：更大的上界意味着 `z ≤ P_MAX × y` 中的 Big-M 效果更弱

---

## 改进方案（按优先级排序）

### 方案 1（高优先级）：收紧 `fleet_ub` — 显著减少二进制变量

**当前问题**：`MAX_DELTA_FLEET = 200` 过于保守，实际每阶段新增仅 19-34 辆。

```python
# 改进前
growth_ub = self.prev_fleet + self.MAX_DELTA_FLEET  # 200 太大了

# 改进后：基于历史增长率 + 安全余量
MAX_DELTA_FLEET = 60  # 或更激进：max(prev_fleet * 0.6, 40)
```

**更精细的改进**：对每个 OD 的二进制展开，用 `min(fleet_ub, od_cap)` 作为上界（代码已经在做），但可以进一步用 **每条服务弧的实际流量上限**（由流量守恒和车队总量约束隐含决定）来收紧：

```python
# 在 model.py 第330行，增加更紧的上界
ub_int = min(
    fleet_ub_local,
    int(math.floor(od_cap[(i, j, t)])),
    max_arc_flow_bound  # ← 新增：基于网络结构的弧流量上界
)
```

**预期效果**：将 `MAX_DELTA_FLEET` 从 200 降到 60，第4阶段的 `fleet_ub` 从 174 降到约 131（= 71 + 60），每个 OD 少一个 bit 位，总共减少约 580 个二进制变量和 2320 条约束。

### 方案 2（高优先级）：OD 需求分层 — 减少参与完整线性化的 OD 数

对低需求 OD，可以不做完整的 MNL logit 线性化和二进制展开，而用简化约束：

```python
# 分级处理策略
OD_FULL_THRESHOLD = 2.0    # 需求 > 2：完整 MNL + 二进制展开
OD_SIMPLE_THRESHOLD = 0.5  # 0.5 < 需求 ≤ 2：简化处理（固定价格，连续松弛）
                           # 需求 ≤ 0.5：跳过（当前已有）
```

对 `OD_SIMPLE_THRESHOLD < cap ≤ OD_FULL_THRESHOLD` 的 OD，可以：
- 跳过 SOS2 分段逼近（`theta_a`, `lambda_a` 变量全部省掉）
- 直接用平均价格作为固定值
- `x` 变量设为 0 或 1（单个二进制变量即可）

### 方案 3（中优先级）：减少 BPS 断点数

当前 `BPS_POINTS = 5`，每个活跃 OD 的 SOS2 逼近需要 5 个 `theta_a` + 4 个 `lambda_a`（二进制）变量。

```python
# 对后期阶段动态减少断点
if stage >= 2:
    bps_override = 4  # 减少 1 个断点 → 每 OD 少 1 个二进制变量
```

减少 1 个断点在 ~580 个活跃 OD 上可省 **580 个二进制变量 + 约 1740 条约束**。需要评估精度影响。

### 方案 4（中优先级）：Warm Start（热启动）

利用上一阶段的解作为当前阶段的初始可行解：

```python
# 在 solve() 中添加热启动逻辑
if warm_start_solution is not None:
    for key in active_keys:
        if key in warm_start_solution['prices']:
            p[key].Start = warm_start_solution['prices'][key]
        if key in warm_start_solution['flows']:
            x[service_arc_by_key[key]].Start = warm_start_solution['flows'][key]
    fleet_size.Start = warm_start_solution['fleet_size']
```

这不会减少问题规模，但能让 Gurobi **更快找到高质量可行解**，从而更快收紧 MIP Gap。

### 方案 5（低优先级但长期有效）：用 SOS2 替代二进制展开

Gurobi 原生支持 SOS2 约束，可以用 **SOS2 分段线性函数**直接线性化 `p × x`（双线性项），而不是手动做二进制展开：

```python
# 替代方案：用 Gurobi 的 addGenConstrPWL 或 SOS2 直接处理
# 将 p*x 拆分为 (p+x)^2/4 - (p-x)^2/4 的分段线性逼近
# 这样完全消除 y（二进制）变量
```

这种方法可以将所有的 `y` 二进制变量（目前占二进制总量的 ~60%）全部消除，但需要重构收入项的线性化方式。

---

## 总结与建议实施路径

```mermaid
flowchart TD
    A["方案1: 收紧 fleet_ub\n(MAX_DELTA_FLEET: 200→60)\n预期: 减少 ~580 二进制变量"] --> D["预期效果:\n第4阶段可在时限内达到\nMIP Gap < 3%"]
    B["方案2: OD需求分层\n(低需求OD简化处理)\n预期: 减少 ~30% OD 的完整建模"] --> D
    C["方案4: Warm Start\n(用上阶段解初始化)\n预期: 加速找到可行解"] --> D

    style A fill:#2d6a4f,stroke:#1b4332,color:#fff
    style B fill:#2d6a4f,stroke:#1b4332,color:#fff
    style C fill:#457b9d,stroke:#1d3557,color:#fff
    style D fill:#e76f51,stroke:#9c4733,color:#fff
```

> [!TIP]
> **建议先实施方案 1**（改 `MAX_DELTA_FLEET`），这是改动最小、效果最直接的优化。仅改一个常数就能显著减少后期阶段的二进制变量数量。

如果需要，我可以帮你实现上述任何方案的代码修改。
