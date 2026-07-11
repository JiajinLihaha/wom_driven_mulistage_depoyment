# ADP 实施计划：AEV 多阶段部署模型

## 概述

在现有的 4 阶段滚动贪心求解框架基础上，引入近似动态规划（ADP），通过可分离分段线性价值函数使每阶段决策兼顾未来价值。

**已确认的设计决策：**
1. 可分离 PWL 价值函数：$\bar{V}_Z(F, WOM) = \bar{V}^F_Z(F) + \bar{V}^W_Z(WOM)$
2. 确定性主模型 + 保留扰动敏感性分析接口
3. 终端残值：$\bar{V}_4 = c_{resid} \cdot F_4$
4. 资金 $B_Z$ 作为阶段间传递约束，不作为 PWL 状态维度
5. 分阶段训练：小规模（快速调参）→ 中等规模（验证收敛）→ 最终策略评估
6. 贪心解启发式初始化斜率

---

## Proposed Changes

### 组件一：配置参数扩展

#### [MODIFY] [config.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage_depoy_single_stage/config.py)

在现有配置末尾追加 ADP 专用参数块：

```python
# ==================== ADP 参数 ====================
ADP_ENABLED = True           # 是否启用 ADP（False 则退回贪心模式）
GAMMA = 0.9                  # 折扣因子 γ
ALPHA_INIT = 0.5             # 初始学习率 α₀
ALPHA_DECAY = "harmonic"     # 学习率衰减策略："harmonic" (1/n) 或 "fixed"
N_ADP_ITER = 30              # ADP 外层训练迭代次数
C_RESID = 80.0               # 终端车辆残值系数（元/辆），用于 V̄_4 = c_resid · F_4

# PWL 断点配置
VF_FLEET_BREAKPOINTS = 6     # 车队维度分段数 K_F
VF_WOM_BREAKPOINTS = 6       # 口碑维度分段数 K_W
VF_FLEET_RANGE = (0, 200)    # 车队 PWL 断点范围
VF_WOM_RANGE = (-3.0, 10.0)  # 口碑 PWL 断点范围

# 分阶段训练配置
TRAINING_PHASES = [
    {"label": "small",  "n_iter": 5,  "time_limit": 120, "bps": 3, "mip_gap": 0.05},
    {"label": "medium", "n_iter": 15, "time_limit": 300, "bps": 5, "mip_gap": 0.02},
    {"label": "final",  "n_iter": 10, "time_limit": 600, "bps": 5, "mip_gap": 0.01},
]
```

---

### 组件二：分段线性价值函数模块

#### [NEW] [value_function.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage_depoy_single_stage/value_function.py)

核心类 `PiecewiseLinearVF`，负责一维 PWL 函数的存储、MILP 嵌入、斜率更新。

**关键接口设计：**

```python
class PiecewiseLinearVF:
    """一维凹分段线性价值函数"""
    
    def __init__(self, breakpoints: list[float], slopes: list[float], intercept: float = 0.0):
        """
        Args:
            breakpoints: [s^(0), s^(1), ..., s^(K)]，K+1 个断点
            slopes:      [v_1, v_2, ..., v_K]，K 个段斜率（凹性要求递减）
            intercept:   截距 v_0
        """
    
    def add_to_model(self, mdl: gp.Model, state_var: gp.Var, prefix: str) -> gp.LinExpr:
        """向 Gurobi 模型添加 PWL 约束，返回价值线性表达式。
        
        实现方式：引入辅助变量 delta_k ∈ [0, s^(k) - s^(k-1)]，
        约束 state_var = s^(0) + Σ delta_k，
        返回 v_0 + Σ v_k · delta_k。
        
        因为凹性 + 最大化，Gurobi 自动保证贪心填充顺序，无需额外二元变量。
        """
    
    def update_slopes(self, observed_marginals: list[float], alpha: float):
        """用观测边际价值平滑更新斜率，并投影保持凹性。"""
    
    def _project_concave(self):
        """PAVA 逆序投影：确保 slopes[0] >= slopes[1] >= ... >= slopes[K-1]"""
    
    def evaluate(self, state_val: float) -> float:
        """纯 Python 计算价值函数值（用于日志/调试）"""
```

**凹性投影算法（PAVA 逆序）：**

```python
def _project_concave(self):
    """保证斜率序列单调递减（凹性）"""
    n = len(self.slopes)
    result = list(self.slopes)
    i = 0
    while i < n - 1:
        if result[i] < result[i + 1]:  # 违反递减
            # 合并相邻段，取平均
            j = i + 1
            while j < n and result[j] > result[i]:
                j += 1
            avg = sum(result[i:j]) / (j - i)
            for k in range(i, j):
                result[k] = avg
        i += 1
    self.slopes = result
```

外层容器类 `StageValueFunction`：

```python
class StageValueFunction:
    """一个阶段的完整价值函数 V̄_Z(F, WOM) = V̄^F(F) + V̄^W(WOM)"""
    
    def __init__(self, vf_fleet: PiecewiseLinearVF, vf_wom: PiecewiseLinearVF):
        self.vf_fleet = vf_fleet
        self.vf_wom = vf_wom
    
    def add_to_model(self, mdl, fleet_var, wom_var, gamma, prefix):
        """返回 γ · [V̄^F(fleet) + V̄^W(wom)] 的表达式"""
        expr_f = self.vf_fleet.add_to_model(mdl, fleet_var, f"{prefix}_F")
        expr_w = self.vf_wom.add_to_model(mdl, wom_var, f"{prefix}_W")
        return gamma * (expr_f + expr_w)
    
    def evaluate(self, fleet_val, wom_val):
        return self.vf_fleet.evaluate(fleet_val) + self.vf_wom.evaluate(wom_val)
```

---

### 组件三：MILP 模型改造

#### [MODIFY] [model.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage_depoy_single_stage/model.py)

**改动 1：`solve()` 方法签名扩展**

```diff
-def solve(self, od_upper: np.ndarray, wom: float = 0.0) -> dict | None:
+def solve(self, od_upper: np.ndarray, wom: float = 0.0,
+          stage_vf: StageValueFunction | None = None,
+          gamma: float = 0.9) -> dict | None:
```

**改动 2：新增 WOM 决策后状态变量（约 L310 位置，Constraints 末尾）**

将 WOM 状态转移从 Python 层（`demand.py` L66）内化为 MILP 约束，使优化器能"看到"决策对口碑的影响：

```python
# ===== WOM 决策后状态（公式14内化）=====
wom_post = mdl.addVar(lb=-GRB.INFINITY, name="wom_post")

served_expr = gp.quicksum(x[service_arc_by_key[k]] for k in active_keys)
unmet_expr = gp.quicksum(
    od[k] - x[service_arc_by_key[k]] for k in active_keys
)
mdl.addConstr(
    wom_post == wom + LAMBDA_1 * served_expr - LAMBDA_2 * unmet_expr,
    name="wom_transition"
)
```

> [!IMPORTANT]
> `unmet_expr` 中的 `od[k] - x[aid]` 可能为负值（如果 x > od 由于整数化），需要加一个 `max(0, ...)` 处理。但在当前模型中 `x[aid] <= od_floor[k] <= od[k]` 已经保证 `x <= od`，所以这里安全。

**改动 3：分段线性价值函数嵌入目标函数（约 L420 位置）**

```python
# ===== 价值函数项 =====
V_future = 0.0
if stage_vf is not None:
    V_future = stage_vf.add_to_model(
        mdl, fleet_size, wom_post, gamma, f"vf_s{self.stage}"
    )

mdl.setObjective(revenue - move_cost - fleet_cost + V_future, GRB.MAXIMIZE)
```

**改动 4：返回结果中追加对偶/状态信息**

```python
return {
    # ... 原有字段 ...
    "wom_post": float(wom_post.X),           # 决策后口碑
    "total_served": float(served_expr.getValue()),
    "total_unmet": float(unmet_expr.getValue()),
}
```

**改动 5：支持覆盖 Gurobi 参数（用于分阶段训练）**

```diff
-def __init__(self, tsen, stage, initial_budget, prev_fleet=0):
+def __init__(self, tsen, stage, initial_budget, prev_fleet=0,
+             time_limit=None, bps_points_override=None, mip_gap_override=None):
```

在 `solve()` 中使用覆盖值（如果提供）而非 `config.py` 的全局默认值。

---

### 组件四：ADP 训练引擎

#### [NEW] [adp_trainer.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage_depoy_single_stage/adp_trainer.py)

**核心类 `ADPTrainer`：**

```python
class ADPTrainer:
    def __init__(self, tsen, demand_model, config):
        self.tsen = tsen
        self.dm = demand_model
        self.n_stages = config.N_STAGES
        
        # 为阶段 1, 2, 3 创建价值函数（阶段 4 使用终端残值）
        self.value_functions: list[StageValueFunction | None] = [
            self._create_initial_vf(z) for z in range(self.n_stages - 1)
        ] + [None]  # 阶段 4 无 PWL，用终端残值
    
    def train(self):
        """分阶段训练主循环"""
        for phase in TRAINING_PHASES:
            print(f"===== 训练阶段: {phase['label']} =====")
            for n in range(phase["n_iter"]):
                alpha = self._get_alpha(n, phase)
                self._forward_pass(phase)
                self._backward_update(alpha)
                self._log_iteration(n)
    
    def _forward_pass(self, phase_config):
        """前向求解 4 个阶段，记录决策和状态轨迹"""
        # 重置 DemandModel 状态
        # 顺序求解 stage 0→3，每阶段嵌入 V̄_Z
        # 阶段 4 目标函数追加终端残值 c_resid · F_4
        ...
    
    def _backward_update(self, alpha):
        """反向更新价值函数斜率（阶段 3→1）"""
        for z in range(self.n_stages - 2, -1, -1):
            # 计算观测价值：v̂_z = E_{z+1} + γ · V̄_{z+1}(S_{z+1}^post)
            # 计算边际价值（对偶信息或有限差分）
            # 平滑更新 + 凹性投影
            ...
    
    def _greedy_init(self):
        """用贪心解初始化斜率（启发式）"""
        # 1. 先跑一轮贪心（无 ADP）得到 4 阶段基准解
        # 2. 用各阶段利润估计边际价值
        # 3. 设定初始斜率
        ...
```

**贪心启发式初始化的具体逻辑：**

```python
def _greedy_init(self):
    """
    1. 运行一轮无 ADP 的贪心求解（即原始 main.py 逻辑）
    2. 记录每阶段的 (F_Z, WOM_Z, E_Z)
    3. 估计车队边际价值：v_k^F ≈ E_{Z+1} / F_{Z+1}（每辆车的平均利润贡献）
    4. 估计口碑边际价值：v_k^W ≈ ΔE / ΔWOM（利润变化 / 口碑变化）
    5. 用递减序列填充各段斜率
    """
```

**终端残值处理（阶段 4 专用）：**

```python
# 在 _forward_pass 的阶段 4 中
if stage == self.n_stages - 1:
    # 终端价值 = c_resid · F_4（线性项，直接加入目标函数）
    terminal_value = C_RESID * fleet_size
    mdl.setObjective(revenue - move_cost - fleet_cost + terminal_value, GRB.MAXIMIZE)
```

> [!NOTE]
> 终端残值 `C_RESID = 80.0` 应小于购车成本 `C_V = 150.0`（折旧），但足够大以避免最后阶段完全不投资。初始值可根据实验调整。

---

### 组件五：入口改造

#### [MODIFY] [main.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage_depoy_single_stage/main.py)

改造 `main()` 支持两种模式：

```python
def main():
    if ADP_ENABLED:
        # ADP 训练模式
        trainer = ADPTrainer(tsen, dm)
        trainer.greedy_init()       # 贪心初始化
        trainer.train()             # 分阶段训练
        trainer.evaluate()          # 最终策略评估
        trainer.save_results()      # 保存结果
    else:
        # 原始贪心模式（保持不变）
        ...
```

---

### 组件六（可选）：扰动敏感性分析

#### [NEW] [sensitivity.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage_depoy_single_stage/sensitivity.py)

训练完成后，对关键参数进行扰动分析：

```python
def sensitivity_analysis(trainer: ADPTrainer):
    """
    对训练好的 ADP 策略进行扰动敏感性分析：
    1. 市场容量 M 扰动 ±10%, ±20%
    2. Bass 参数 p, q 扰动
    3. 不同 γ, C_RESID 下的策略差异
    
    输出：各场景下的 4 阶段利润轨迹对比表
    """
```

---

## 实施顺序

```mermaid
graph LR
    A["1. config.py<br>追加参数"] --> B["2. value_function.py<br>PWL 核心类"]
    B --> C["3. model.py<br>WOM内化 + VF嵌入"]
    C --> D["4. adp_trainer.py<br>训练引擎"]
    D --> E["5. main.py<br>入口改造"]
    E --> F["6. 验证与调试"]
    F --> G["7. sensitivity.py<br>扰动分析(可选)"]
```

## Verification Plan

### 自动化验证

1. **单元测试 — PWL 函数**
   - 验证 `PiecewiseLinearVF.evaluate()` 在各断点和断点间的插值正确性
   - 验证凹性投影 `_project_concave()` 输出确实单调递减
   - 验证 `add_to_model()` 在简单 MILP 中返回的最优值与 `evaluate()` 一致

2. **集成测试 — 单阶段带 VF**
   - 用手工构造的固定斜率 VF，验证 MILP 目标函数确实包含了价值项
   - 对比有/无 VF 时 fleet_size 的差异（有 VF 应倾向多买车）

3. **收敛测试 — 完整 ADP 训练**
   - 在小规模配置（3 区域、16 时段、3 BPS）下运行完整训练
   - 验证价值函数斜率在迭代中趋于稳定（绘制斜率收敛曲线）

### 效果对比

- 运行原始贪心策略 vs ADP 策略，对比 4 阶段**总利润**（$\sum E_Z$）
- 期望 ADP 在前期适度降价 + 多投车 → 口碑更高 → 后期需求/利润更大 → 总利润超过贪心
