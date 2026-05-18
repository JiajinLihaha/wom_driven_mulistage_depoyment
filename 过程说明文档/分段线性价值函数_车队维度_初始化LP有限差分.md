## `_compute_fleet_slopes_by_lp` 代码详解与理论背景

---

### 一、理论背景：分段线性价值函数与 LP 有限差分

在近似动态规划（ADP）中，我们需要估计**价值函数** $V(S)$，即「当前状态 $S$ 对未来总收益的贡献值」。由于状态空间连续且高维，直接表示 $V(S)$ 不现实，因此采用**分段线性近似**：

$$V_{\text{fleet}}(F) = \sum_{k=1}^{K} s_k \cdot \min(\Delta F_k,\; F - b_{k-1})^+$$

其中 $b_0 < b_1 < \cdots < b_K$ 是**断点（breakpoints）**，$s_k$ 是第 $k$ 段的**斜率（slope）**，代表在该区间内每增加一辆车带来的边际价值。

#### 核心思想：LP 有限差分估计边际价值

要估计斜率 $s_k$，我们利用**有限差分法**：

$$s_k = \frac{V(b_{k}) - V(b_{k-1})}{b_{k} - b_{k-1}}$$

问题是 $V(b_k)$ 本身未知。这里的做法是：**在每个断点处，固定车队规模为 $b_k$，求解一个 LP 松弛问题，用 LP 的最优目标值 $Z^{LP}(b_k)$ 来近似 $V(b_k)$**。

$$s_k \approx \frac{Z^{LP}(b_{k}) - Z^{LP}(b_{k-1})}{b_{k} - b_{k-1}}$$

#### 为什么用 LP 松弛而不是原始 MILP？

| 特性       | LP 松弛                          | MILP                           |
| ---------- | -------------------------------- | ------------------------------ |
| 求解速度   | 极快（多项式时间）               | 慢（NP-hard）                  |
| 目标值特性 | 连续、光滑、关于车队规模单调     | 离散跳变、非单调               |
| 用途       | 适合**初始化**时批量探测所有断点 | 适合训练中对操作点附近精细更新 |

LP 松弛提供的是一个**乐观上界**（因为放松了整数约束），但其随车队规模变化的**趋势**是可靠的，适合用来初始化斜率。

#### 理论依据

这对应 ADP 文献中 Powell (2011) 的**分段线性凹价值函数逼近**框架：
- 价值函数关于资源量（车队）应当是**凹的**（边际递减）
- 通过在断点处求解子问题，用差分估计各段斜率
- 然后做**凹性投影（PAVA）**，强制斜率单调递减：$s_1 \geq s_2 \geq \cdots \geq s_K$

---

### 二、代码逐行详解

```python
def _compute_fleet_slopes_by_lp(
    self,
    stage_idx: int,       # 目标阶段索引（即 z+1 阶段）
    od_upper: np.ndarray, # OD 需求上界矩阵
    wom: float,           # 进入该阶段的口碑值（固定不变）
    budget: float,        # 该阶段可用预算
    fleet_bps: List[float],  # 车队维度的断点列表，如 [0, 50, 100, 150, 200]
) -> List[float]:         # 返回各段斜率列表
```

**参数含义**：这个函数要回答的问题是——「在阶段 `stage_idx`，如果车队规模分别取断点处的各个值，对应的运营利润是多少？由此推算每增加一辆车的边际价值。」

---

#### 第一部分：在每个断点处求解 LP

```python
n_seg = len(fleet_bps) - 1    # 分段数 = 断点数 - 1
bp_objectives = []              # 存储每个断点处的 LP 最优目标值

for bp_val in fleet_bps:        # 遍历每个断点值
    # 预算可行性检查：车队持有成本 = bp_val × C_V
    if bp_val * C_V > budget + 1e-3:
        bp_objectives.append(None)  # 买不起这么多车，标记为不可行
        continue

    # 构造该阶段的优化器
    opt = StageOptimizer(
        tsen=self.tsen, stage=stage_idx,
        initial_budget=budget, prev_fleet=0,
    )
    # 求解 LP 松弛：固定车队为 bp_val，固定 WOM，求最优运营利润
    obj = opt.solve_lp_relaxation(
        od_upper=od_upper, wom=wom, fixed_fleet=bp_val
    )
    bp_objectives.append(obj)   # obj = Z^{LP}(bp_val)
```

**举例**：假设断点为 `[0, 50, 100, 150, 200]`，预算只够 120 辆车，则：

| 断点      | 0    | 50   | 100   | 150    | 200    |
| --------- | ---- | ---- | ----- | ------ | ------ |
| LP 目标值 | 0    | 8000 | 12000 | `None` | `None` |

---

#### 第二部分：用差分计算各段斜率

```python
slopes = []
for k in range(n_seg):          # 遍历每一段
    obj_low = bp_objectives[k]       # 左端点目标值
    obj_high = bp_objectives[k + 1]  # 右端点目标值
    seg_width = fleet_bps[k + 1] - fleet_bps[k]  # 段宽

    if obj_low is not None and obj_high is not None and seg_width > 1e-6:
        # 正常情况：两端都可行，直接差分
        slope = (obj_high - obj_low) / seg_width

    elif obj_low is not None and obj_high is None:
        # 高端不可行（预算不够）：边际价值设为 0
        # 因为你已经买不起更多车了，多余的车没有价值
        slope = 0.0

    else:
        # 低端也不可行（极端情况）：沿用前一段的斜率
        slope = slopes[-1] if slopes else 0.0

    slopes.append(max(slope, 0.0))  # 非负约束：斜率 ≥ 0（多一辆车不应降低价值）
```

**接上面的例子**：

| 段 $k$ | 区间       | $Z^{LP}_{high}$ | $Z^{LP}_{low}$ | 斜率                   |
| ------ | ---------- | --------------- | -------------- | ---------------------- |
| 0      | [0, 50]    | 8000            | 0              | $(8000-0)/50 = 160$    |
| 1      | [50, 100]  | 12000           | 8000           | $(12000-8000)/50 = 80$ |
| 2      | [100, 150] | `None`          | 12000          | $0$（高端不可行）      |
| 3      | [150, 200] | `None`          | `None`         | $0$（沿用前段）        |

斜率递减 $160 > 80 > 0 > 0$，符合**边际递减**的经济直觉——前 50 辆车创造最大价值，之后逐渐饱和。

---

### 三、在整体流程中的位置

这个函数在 `_init_slopes_from_lp_dual`（第 160 行）中被调用，属于**贪心初始化阶段**。后续训练迭代中，车队斜率改用 `_compute_fleet_slopes_by_milp`（MILP 差分，更精确但更慢，只探测操作点附近）来更新。

```
初始化阶段：LP 差分 → 快速粗估所有断点 → 全局初始化斜率
   ↓
训练阶段：MILP 差分 → 精确但只探测操作点附近 → 局部更新斜率
```

