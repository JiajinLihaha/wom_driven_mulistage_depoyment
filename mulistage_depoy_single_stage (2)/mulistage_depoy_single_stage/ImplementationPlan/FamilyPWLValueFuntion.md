# Family of PWL VFA 实施方案

## 目标

将现有 **可分离假设** `V̄(F, WOM) = V̄^F(F) + V̄^W(WOM)` 重构为 **Family of PWL** 结构：

```
V̄_z(F, WOM) = V̄_z^{ω}(F)    其中 ω = bin_index(WOM, stage_z)
```

- M = 3 个 WOM 区间
- 区间边界逐阶段不同
- 无区间间平滑/插值

---

## WOM 区间边界设计

基于贪心基准的 WOM 轨迹数据：

| 阶段 z | VF[z] 指导阶段 z+1 | WOM_pre (进入z+1) | 设计的区间边界 |
|--------|--------------------|--------------------|----------------|
| 0 | 阶段1→阶段2 | -0.26 ~ 0.45 | [-1.0, 0.0, 1.0, 3.0] |
| 1 | 阶段2→阶段3 | 0.45 ~ 1.96 | [-0.5, 0.5, 2.0, 5.0] |
| 2 | 阶段3→阶段4 | 1.96 ~ 4.49 | [0.0, 2.0, 5.0, 10.0] |
| 3 | 阶段4→阶段5 | 4.49 ~ 8.22 | [0.0, 4.0, 8.0, 15.0] |
| 4 | 阶段5→阶段6 | 8.22 ~ 13.87 | [0.0, 6.0, 12.0, 20.0] |

> [!NOTE]
> 阶段 5 是最后一个阶段（N_STAGES=6时z从0到5），VF[5] 不需要（最后阶段用终端残值）。
> 因此只需 VF[0] 到 VF[4]，共 5 个阶段的 Family VFA。

**区间含义**：以 VF[0] 为例，边界 `[-1.0, 0.0, 1.0, 3.0]` 表示：
- ω=0: WOM ∈ [-∞, 0.0) — 负口碑/初始阶段
- ω=1: WOM ∈ [0.0, 1.0) — 低口碑
- ω=2: WOM ∈ [1.0, +∞) — 中高口碑

边界用 M-1=2 个分割点（加上 -∞ 和 +∞）形成 3 个区间。存储时只需 2 个内部分割点。

---

## 提议的修改

### value_function.py

#### [MODIFY] [value_function.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage_depoy_single_stage/value_function.py)

保留现有 `PiecewiseLinearVF` 类不变（它仍是基本构件），**删除 `StageValueFunction` 类**，新增 `FamilyPWLValueFunction` 类。

```python
class FamilyPWLValueFunction:
    """Family of PWL 价值函数：按 WOM 区间索引选择不同的车队 PWL。

    V̄_z(F, WOM) = V̄_z^{ω}(F)
    其中 ω = bin_index(WOM, wom_bin_edges)

    Attributes:
        wom_bin_edges: 2 个内部分割点 [w1, w2]，形成 3 个区间：
                       (-∞, w1), [w1, w2), [w2, +∞)
        fleet_vfs:     3 个 PiecewiseLinearVF，每个对应一个 WOM 区间
    """

    def __init__(
        self,
        wom_bin_edges: List[float],  # [w1, w2]，2 个分割点
        fleet_vfs: List[PiecewiseLinearVF],  # 3 个车队 PWL
    ):
        assert len(wom_bin_edges) == 2  # M-1 个分割点
        assert len(fleet_vfs) == 3      # M 个 PWL
        self.wom_bin_edges = sorted(wom_bin_edges)
        self.fleet_vfs = fleet_vfs

    def get_wom_bin(self, wom: float) -> int:
        """根据 WOM 值返回区间索引 ω ∈ {0, 1, 2}"""
        if wom < self.wom_bin_edges[0]:
            return 0
        elif wom < self.wom_bin_edges[1]:
            return 1
        else:
            return 2

    def get_active_vf(self, wom: float) -> PiecewiseLinearVF:
        """返回当前 WOM 对应的车队 PWL"""
        return self.fleet_vfs[self.get_wom_bin(wom)]

    def add_to_model(
        self,
        mdl: gp.Model,
        fleet_var: gp.Var,
        wom: float,          # ← 注意：改为标量（pre-decision 已知值）
        gamma: float,
        prefix: str,
    ) -> gp.LinExpr:
        """向 Gurobi 模型嵌入当前 WOM 区间对应的车队 PWL。

        返回 γ · V̄^ω(fleet) 的线性表达式。
        """
        omega = self.get_wom_bin(wom)
        vf = self.fleet_vfs[omega]
        expr_f = vf.add_to_model(mdl, fleet_var, f"{prefix}_w{omega}")
        return gamma * expr_f

    def evaluate(self, fleet_val: float, wom: float) -> float:
        """纯 Python 计算"""
        return self.get_active_vf(wom).evaluate(fleet_val)

    def copy(self) -> "FamilyPWLValueFunction":
        return FamilyPWLValueFunction(
            wom_bin_edges=list(self.wom_bin_edges),
            fleet_vfs=[vf.copy() for vf in self.fleet_vfs],
        )
```

**关键变更**：`add_to_model()` 的 `wom` 参数从 `gp.Var`（决策变量）改为 `float`（已知常量），实现 **pre-decision 索引**。

---

### config.py

#### [MODIFY] [config.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage_depoy_single_stage/config.py)

删除 `VF_WOM_SEGMENTS` 和 `VF_WOM_RANGE`，新增 Family VFA 参数：

```python
# ==================== Family PWL VFA 参数 ====================
N_WOM_BINS = 3  # WOM 区间数 M

# 逐阶段的 WOM 区间内部分割点（M-1=2 个分割点/阶段）
# VF[z] 指导阶段 z→z+1 的决策，分割点基于阶段 z 的 wom_post 历史范围设计
WOM_BIN_EDGES_BY_STAGE = {
    0: [0.0, 1.0],       # VF[0]: (-∞,0), [0,1), [1,+∞)
    1: [0.5, 2.0],       # VF[1]: (-∞,0.5), [0.5,2), [2,+∞)
    2: [2.0, 5.0],       # VF[2]: (-∞,2), [2,5), [5,+∞)
    3: [4.0, 8.0],       # VF[3]: (-∞,4), [4,8), [8,+∞)
    4: [6.0, 12.0],      # VF[4]: (-∞,6), [6,12), [12,+∞)
}
```

保留 `VF_FLEET_SEGMENTS` 和 `VF_FLEET_RANGE`。

---

### model.py

#### [MODIFY] [model.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage_depoy_single_stage/model.py)

**改动很小**：只修改 `solve()` 方法中 VFA 嵌入的调用方式。

1. 导入改为 `from value_function import FamilyPWLValueFunction`
2. `solve()` 的 `stage_vf` 参数类型改为 `FamilyPWLValueFunction | None`
3. 调用方式从：
   ```python
   V_future = stage_vf.add_to_model(mdl, fleet_size, wom_post, gamma, ...)
   ```
   改为：
   ```python
   V_future = stage_vf.add_to_model(mdl, fleet_size, wom, gamma, ...)
   ```
   即传入 **pre-decision WOM 值**（`wom` 参数，float 标量），而不是 `wom_post`（Gurobi 变量）。

> [!IMPORTANT]
> `wom_post` 变量和 WOM 状态转移约束仍然保留，因为它们用于计算口碑状态转移结果（返回 `wom_post_val`），只是不再用于 VFA 嵌入。

---

### adp_trainer.py

#### [MODIFY] [adp_trainer.py](file:///e:/研究生/AEV动态部署和定价/代码编写/mulistage_depoy_single_stage/adp_trainer.py)

这是改动最大的文件，涉及以下几个部分：

##### 1. 数据结构

```python
# 旧：
self.value_functions: List[Optional[StageValueFunction]] = [None] * n_stages

# 新：
self.family_vfs: List[Optional[FamilyPWLValueFunction]] = [None] * n_stages
```

##### 2. 贪心初始化 `greedy_init()` / `_init_slopes_from_lp_dual()`

- 不再调用 `_compute_wom_slopes_by_simulation()`
- 对每个阶段 z，对 3 个 WOM 区间分别调用 `_compute_fleet_slopes_by_lp()`：
  ```python
  for z in range(n_stages - 1):
      bin_edges = WOM_BIN_EDGES_BY_STAGE[z]
      # 每个区间的中心 WOM 值
      wom_centers = [
          bin_edges[0] - 0.5,                    # ω=0 区间代表值
          (bin_edges[0] + bin_edges[1]) / 2,      # ω=1 区间代表值
          bin_edges[1] + 1.0,                     # ω=2 区间代表值
      ]
      fleet_vfs = []
      for omega, wom_c in enumerate(wom_centers):
          slopes = _compute_fleet_slopes_by_lp(
              stage_idx=z+1, od_upper=..., wom=wom_c, budget=..., fleet_bps=...
          )
          slopes = [s * GAMMA * VF_INIT_CONSERVATIVE for s in slopes]
          vf = PiecewiseLinearVF(fleet_bps, slopes)
          vf._project_concave()
          fleet_vfs.append(vf)
      self.family_vfs[z] = FamilyPWLValueFunction(bin_edges, fleet_vfs)
  ```

##### 3. 前向求解 `_forward_pass()`

- 传入 VFA 时使用 `self.family_vfs[stage]` 代替 `self.value_functions[stage]`
- 不改变 `solve()` 调用签名（`stage_vf` 参数类型改了但传入方式不变）

##### 4. 反向更新 `_backward_update()`

**关键逻辑变更**：

```python
def _backward_update(self, records, alpha):
    for z in range(self.n_stages - 2, -1, -1):
        fvf = self.family_vfs[z]
        if fvf is None:
            continue

        rec_next = records[z + 1]
        rec_curr = records[z]

        # 确定当前轨迹落入的 WOM 区间
        wom_pre = rec_curr.wom_post  # 进入阶段 z+1 的 WOM
        omega = fvf.get_wom_bin(wom_pre)

        # 只更新该区间的车队 PWL 斜率
        active_vf = fvf.fleet_vfs[omega]

        # 重建需求模型...（与现有逻辑相同）
        dm = DemandModel(...)
        od_upper = dm.UN.copy()

        fleet_marginals = self._compute_fleet_slopes_by_milp(
            stage_idx=z+1,
            od_upper=od_upper,
            wom=wom_pre,          # 使用实际 WOM
            budget=rec_next.budget,
            fleet_bps=list(active_vf.breakpoints),
            operating_fleet=float(rec_next.fleet_size),
            current_slopes=list(active_vf.slopes),
        )

        active_vf.update_slopes(fleet_marginals, alpha)

        # ← 不再有 wom_marginals 更新
```

- **删除** `_compute_wom_slopes_by_simulation()` 方法及其调用
- **删除** `_simulate_forward_lp()` 方法
- 每次迭代只更新 **当前 WOM 区间** 对应的一套车队 PWL

##### 5. 日志和快照输出

更新 `_save_vf_snapshot()` 和 `save_results()` 以适配新数据结构：

```python
def _save_vf_snapshot(self, iteration, phase_label):
    for z in range(self.n_stages - 1):
        fvf = self.family_vfs[z]
        if fvf is None:
            continue
        f.write(f"=== 阶段 {z} Family VFA ===\n")
        f.write(f"WOM 分割点: {fvf.wom_bin_edges}\n")
        for omega in range(N_WOM_BINS):
            vf = fvf.fleet_vfs[omega]
            f.write(f"  [ω={omega}] 车队斜率: {[f'{s:.4f}' for s in vf.slopes]}\n")
```

##### 6. 零初始化后备

```python
def _zero_init(self):
    for z in range(self.n_stages - 1):
        bin_edges = WOM_BIN_EDGES_BY_STAGE[z]
        fleet_bps = create_uniform_breakpoints(VF_FLEET_RANGE, VF_FLEET_SEGMENTS)
        fleet_vfs = [PiecewiseLinearVF(fleet_bps) for _ in range(N_WOM_BINS)]
        self.family_vfs[z] = FamilyPWLValueFunction(bin_edges, fleet_vfs)
```

---

## 验证计划

### 自动化测试

1. **单元测试**：`FamilyPWLValueFunction` 的区间索引正确性、`add_to_model()` 返回合法 Gurobi 表达式
2. **回归测试**：用现有贪心基准配置运行一轮，确认前向求解无报错
3. **训练测试**：运行 2-3 轮 ADP 迭代，确认：
   - 斜率更新只影响当前区间
   - 不同区间的斜率独立演化
   - MILP 模型规模是否如预期缩小

### 人工验证

- 对比重构前后的贪心基准利润（应完全一致，因为 VFA 不参与贪心求解）
- 检查训练日志中各区间斜率的演化趋势是否合理
