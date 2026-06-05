"""
Gurobi 单阶段 MILP — 价格离散化线性化
=================================================
采用价格离散化方法替代原有的外-内逼近（OIA）+ 二进制展开方案：
  1. 将连续价格 p 离散为 K 个候选价格水平
  2. 预计算每个价格下的 MNL 选择概率和需求量
  3. 用二进制选择变量 δ_k 选取最优价格
  4. 用 McCormick 包络线性化 w_k = δ_k × x（收入项）

优势：消除了 SOS2 分段逼近和二进制展开，显著减少二进制变量和约束数量。
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from config import (
    C_A,
    C_V,
    P_MIN,
    P_MAX,
    K_PRICE_LEVELS,
    GUROBI_TIME_LIMIT,
    BETA_1,
    BETA_2,
    BETA_3,
    DELTA,
    BPS_POINTS,
    FLOOR_EPSILON,
    MIP_GAP,
    LAMBDA_1,
    LAMBDA_2,
    C_RESID,
)
from network import TSEN
from value_function import FamilyPWLValueFunction

ODKey = Tuple[int, int, int]  # (origin, dest, time)


# ==================== 旧版 OIA 辅助函数（供 select_bps.py 使用） ====================

#ANCHOR: 计算 ln(P) 的最佳分段点（固定在 log(0.01)~log(1.00) 区间内）
def bps_points(num_points: int) -> tuple[list[float], list[float]]:
    """
    Dynamic-programming breakpoint selection on U={0.01,...,1.00}.
    Returns points_x, points_y where points_y = ln(points_x).
    """
    if num_points < 2:
        raise ValueError("BPS points must be >= 2.")

    u_grid = np.linspace(0.01, 1.00, 100)  # [0.01, ..., 1.00]
    n_grid = len(u_grid)

    # Segment approximation error used in the reference implementation.
    seg_error = np.full((n_grid, n_grid), np.inf)
    for u in range(n_grid):
        for v in range(u + 1, n_grid):
            slope = (np.log(u_grid[v]) - np.log(u_grid[u])) / (u_grid[v] - u_grid[u])
            seg_error[u, v] = (
                slope * (u_grid[v] + u_grid[u])
                - 1.0
                - (slope**2) * u_grid[v] * u_grid[u]
            )

    # dp[m, v]: minimum cumulative error using m points and ending at v.
    dp = np.full((num_points + 1, n_grid), np.inf)
    pred = np.full((num_points + 1, n_grid), -1, dtype=int)

    # Base: m=2, first point fixed at index 0.
    for v in range(1, n_grid):
        dp[2, v] = seg_error[0, v]
        pred[2, v] = 0

    # Transition.
    for m in range(3, num_points + 1):
        v_min = m - 1
        v_max = n_grid - (num_points - m) - 1
        for v in range(v_min, v_max + 1):
            for u in range(m - 2, v):
                cand = dp[m - 1, u] + seg_error[u, v]
                if cand < dp[m, v]:
                    dp[m, v] = cand
                    pred[m, v] = u

    # Backtrack ending at u=1.00.
    v = n_grid - 1
    m = num_points
    selected = [v]
    while m > 2:
        v = pred[m, v]
        selected.append(v)
        m -= 1
    selected.append(0)
    selected = sorted(set(selected))

    points_x = [float(u_grid[idx]) for idx in selected]
    points_y = [float(np.log(x)) for x in points_x]
    return points_x, points_y


# ANCHOR: 为 ln(P) 添加外-内逼近（OIA）线性约束（旧版，供 select_bps.py 参考）
def _add_ln_oia(
    mdl: gp.Model,
    ln_var,
    input_expr,
    th: dict,
    la: dict,
    px: list[float],
    py: list[float],
    M: int,
    tag: str,      #约束前缀标签 a_ijt 或 h_ijt  即Pijt 或 1-Pijt
) -> None:
    """对 ln(input_expr) 添加外-内逼近（Outer-Inner Approx）线性约束。

    外逼近（切线 → 上界）：ln_var ≤ arg/P_m + ln(P_m) - 1
    内逼近（割线 + SOS2 → 下界）：通过断点凸组合插值逼近。
    参考：Guo et al. (2022), 公式 (9c)-(9l)。

    Args:
        ln_var:   代表 ln(input_expr) 的 Gurobi 连续变量
        input_expr: 对数参数表达式（P 或 1-P），是 Gurobi 线性表达式
        th:       {m: θ_m} SOS2 插值权重变量（连续 ≥ 0）
        la:       {m: λ_m} SOS2 段选择二元变量
        px, py:   断点坐标，py[m] = ln(px[m])
        M:        断点数量
        tag:      约束命名前缀
    """
    # --- 外逼近：每个断点处的切线提供 ln 的上界 ---
    for m in range(M):
        mdl.addConstr(
            ln_var <= input_expr / px[m] + py[m] - 1.0,
            name=f"tan_{tag}_{m}",
        )
    # --- 内逼近：割线凸组合提供 ln 的下界 ---
    mdl.addConstr(
        ln_var >= gp.quicksum(th[m] * py[m] for m in range(M)),
        name=f"sec_{tag}",
    )
    # SOS2 插值：arg = Σ(θ_m · P_m)，Σθ = 1
    mdl.addConstr(
        gp.quicksum(th[m] * px[m] for m in range(M)) == input_expr,
        name=f"s2x_{tag}",
    )
    mdl.addConstr(
        gp.quicksum(th[m] for m in range(M)) == 1.0,
        name=f"s2s_{tag}",
    )
    # SOS2 邻接约束：保证同时最多只有两个相邻 θ 非零
    mdl.addConstr(
        gp.quicksum(la[m] for m in range(M - 1)) == 1,
        name=f"lam_{tag}",
    )
    mdl.addConstr(th[0] <= la[0], name=f"adj0_{tag}")
    for m in range(1, M - 1):
        mdl.addConstr(th[m] <= la[m - 1] + la[m], name=f"adj_{tag}_{m}")
    mdl.addConstr(th[M - 1] <= la[M - 2], name=f"adjM_{tag}")


# ==================== 价格离散化优化器 ====================

class StageOptimizer:
    """单阶段 MILP 优化器（价格离散化线性化）。

    核心改进：将连续价格 p ∈ [P_MIN, P_MAX] 离散为 K 个候选水平，
    预计算每个价格对应的 MNL 选择概率和需求量，
    消除了 SOS2 外-内逼近和二进制展开，大幅减少二进制变量数。
    """

    # 每阶段最大新增车辆数上限（防止 fleet_upper_bound 过大导致模型膨胀）
    MAX_DELTA_FLEET = 200
    # 活跃 OD 最低需求阈值（低于此值的 OD 不参与优化，减少问题规模）
    OD_ACTIVE_THRESHOLD = 0.5

    def __init__(
        self,
        tsen: TSEN,
        stage: int,
        initial_budget: float,
        prev_fleet: int = 0,
        time_limit: float | None = None,
        bps_override: int | None = None,
        mip_gap_override: float | None = None,
    ):
        self.tsen = tsen
        self.stage = stage
        self.initial_budget = float(initial_budget)
        self.prev_fleet = prev_fleet
        # ADP 训练阶段可覆盖的 Gurobi 参数
        self._time_limit = time_limit if time_limit is not None else GUROBI_TIME_LIMIT
        self._bps = bps_override if bps_override is not None else BPS_POINTS  # 保留接口兼容性
        self._mip_gap = mip_gap_override if mip_gap_override is not None else MIP_GAP
        if self.initial_budget < 0:
            raise ValueError("Initial budget must be non-negative.")
        if C_V <= 0:
            raise ValueError("C_V must be positive to bound fleet size by budget.")

        # TODO: 收紧 fleet_upper_bound：取「预算能买的」和「合理增长上限」的较小值
        budget_ub = int(math.floor(self.initial_budget / C_V))
        growth_ub = self.prev_fleet + self.MAX_DELTA_FLEET
        self.fleet_upper_bound = min(budget_ub, growth_ub)

    # ======================== 价格离散化预计算 ========================

    @staticmethod
    def _precompute_demands(
        active_keys: list[ODKey],
        od_cap: Dict[ODKey, float],
        tau_by_key: Dict[ODKey, float],
        price_levels: np.ndarray,
        wom: float,
    ) -> Tuple[Dict[ODKey, list[float]], Dict[ODKey, list[int]]]:
        """预计算每个活跃 OD 在每个候选价格下的需求量。

        对每个候选价格 p_k：
          V_a_k = β₁·p_k·τ_ij + β₂·WOM    ← 效用函数（公式11）
          P_k   = exp(δ·V_a_k)              ← MNL 选择概率
          d_k   = UN_ijt · P_k              ← 期望需求量（公式13）

        Returns:
            precomp_demand:       {(i,j,t): [d_0, ..., d_{K-1}]}  连续需求
            precomp_demand_floor: {(i,j,t): [⌊d_0⌋, ..., ⌊d_{K-1}⌋]}  整数需求
        """
        precomp_demand: Dict[ODKey, list[float]] = {}
        precomp_demand_floor: Dict[ODKey, list[int]] = {}

        for key in active_keys:
            i, j, t = key
            cap = od_cap[key]
            tau_ij = tau_by_key[key]
            demands = []
            demands_floor = []
            for pk in price_levels:
                V_a = BETA_1 * float(pk) * tau_ij + BETA_2 * wom + BETA_3*tau_ij
                P_choice = math.exp(DELTA * V_a)
                P_choice = max(0.01, min(P_choice, 1.0))  # 裁剪到 [0.01, 1]
                dk = cap * P_choice
                demands.append(dk)
                demands_floor.append(int(math.floor(dk)))
            precomp_demand[key] = demands
            precomp_demand_floor[key] = demands_floor

        return precomp_demand, precomp_demand_floor

    # ======================== 主求解方法（价格离散化版） ========================

    def solve(
        self,
        od_upper: np.ndarray,
        wom: float = 0.0,
        stage_vf: FamilyPWLValueFunction | None = None,
        gamma: float = 0.9,
        terminal_resid: bool = False,
        fixed_fleet: float | None = None,
    ) -> dict | None:
        """求解单阶段运营利润最大化（价格离散化版本）。

        Args:
            od_upper:       外生 OD 上界矩阵 UN[i,j,t]（Bass 扩散得到），shape (N,N,T)
            wom:            当前阶段的口碑值 WOM_Z^a（公式14），第一阶段默认 0
            stage_vf:       当前阶段的价值函数（None 则退回贪心模式）
            gamma:          折扣因子
            terminal_resid: 若为 True，追加终端残值 C_RESID * F_Z
            fixed_fleet:    若非 None，固定车队规模为此值（用于 MILP 差分探测）
        Returns:
            包含求解结果的字典，无可行解时返回 None。
        """
        # ---- 价格离散化设置 ----
        price_levels = np.linspace(P_MIN, P_MAX, K_PRICE_LEVELS)
        K = len(price_levels)

        # 当固定车队时，确保上界足够大
        if fixed_fleet is not None:
            fleet_ub_local = max(self.fleet_upper_bound, int(math.ceil(fixed_fleet)))
        else:
            fleet_ub_local = self.fleet_upper_bound

        mdl = gp.Model(f"Stage_{self.stage}_MILP")
        mdl.setParam("OutputFlag", 0)
        mdl.setParam("TimeLimit", self._time_limit)
        mdl.setParam("MIPGap", self._mip_gap)
        mdl.setParam("MIPFocus", 2)
        mdl.setParam("Heuristics", 0.3)   # 增加启发式搜索比例
        mdl.setParam("Cuts", 2)           # 更激进的割平面
        mdl.setParam("Threads", 0)        # 使用所有 CPU 核心
        mdl.setParam("Presolve", 2)        # 更激进的预处理

        # -------------------- Index preparation --------------------
        service_arc_by_key: Dict[ODKey, int] = {}
        for aid in self.tsen.service_arcs:
            a = self.tsen.arcs[aid]
            service_arc_by_key[(a.origin, a.dest, a.time_start)] = aid

        active_keys: list[ODKey] = []
        od_cap: Dict[ODKey, float] = {}       # UN_ijt
        tau_by_key: Dict[ODKey, float] = {}

        for key, aid in service_arc_by_key.items():
            i, j, t = key
            cap = max(0.0, float(od_upper[i, j, t]))
            if cap <= self.OD_ACTIVE_THRESHOLD:
                continue
            active_keys.append(key)
            od_cap[key] = cap
            tau_by_key[key] = float(self.tsen.tau[i, j])

        active_set = set(active_keys)

        # ---- 预计算每个候选价格下的需求 ----
        precomp_demand, precomp_demand_floor = self._precompute_demands(
            active_keys, od_cap, tau_by_key, price_levels, wom
        )

        # -------------------- Variables --------------------
        fleet_size = mdl.addVar(
            vtype=GRB.INTEGER,
            lb=0,
            ub=fleet_ub_local,
            name=f"fleet_size_{self.stage}",
        )
        # 固定车队规模（MILP 差分探测模式）
        if fixed_fleet is not None:
            mdl.addConstr(fleet_size == fixed_fleet, name="fleet_fix")

        # Arc flow variables.
        x = {
            arc.id: mdl.addVar(
                vtype=GRB.INTEGER,
                lb=0,
                ub=fleet_ub_local,
                name=f"x_{arc.id}",
            )
            for arc in self.tsen.arcs
        }

        # 价格选择变量 δ_k（二进制）和 McCormick 辅助变量 w_k（连续）
        delta = {}
        w = {}
        for i, j, t in active_keys:
            for k in range(K):
                delta[i, j, t, k] = mdl.addVar(
                    vtype=GRB.BINARY,
                    name=f"delta_{i}_{j}_{t}_{k}",
                )
                w[i, j, t, k] = mdl.addVar(
                    vtype=GRB.CONTINUOUS,
                    lb=0.0,
                    ub=float(fleet_ub_local),
                    name=f"w_{i}_{j}_{t}_{k}",
                )

        # -------------------- Constraints --------------------
        mdl.addConstr(
            C_V * fleet_size <= self.initial_budget,
            name="stage_budget_cap",
        )

        # Source and sink flow totals.
        mdl.addConstr(
            gp.quicksum(x[aid] for aid in self.tsen.source_arcs) == fleet_size,
            name="source_flow",
        )
        mdl.addConstr(
            gp.quicksum(x[aid] for aid in self.tsen.sink_arcs) == fleet_size,
            name="sink_flow",
        )

        # Flow balance at each time-space node.
        for (i, t), in_ids in self.tsen.in_arcs.items():
            out_ids = self.tsen.out_arcs.get((i, t), [])
            if in_ids or out_ids:
                mdl.addConstr(
                    gp.quicksum(x[aid] for aid in in_ids)
                    == gp.quicksum(x[aid] for aid in out_ids),
                    name=f"fb_{i}_{t}",
                )

        # Service arcs with no demand upper bound cannot carry flow.
        for key, aid in service_arc_by_key.items():
            if key not in active_set:
                mdl.addConstr(x[aid] == 0, name=f"inactive_service_{aid}")

        # ==================== 价格离散化约束 ====================
        # 对每个活跃 OD 对 (i,j,t)：
        #   1. 从 K 个候选价格中选择唯一一个（Σ δ_k = 1）
        #   2. 服务量 x ≤ 所选价格对应的需求上限 ⌊d_k⌋
        #   3. McCormick 包络线性化 w_k = δ_k × x（用于收入计算）
        # ================================================================
        for i, j, t in active_keys:
            key = (i, j, t)
            aid = service_arc_by_key[key]
            d_floors = precomp_demand_floor[key]

            # 唯一价格选择约束
            mdl.addConstr(
                gp.quicksum(delta[i, j, t, k] for k in range(K)) == 1,
                name=f"price_select_{i}_{j}_{t}",
            )

            # 服务量 ≤ 所选价格对应的整数需求上限
            mdl.addConstr(
                x[aid] <= gp.quicksum(
                    d_floors[k] * delta[i, j, t, k] for k in range(K)
                ),
                name=f"demand_cap_{i}_{j}_{t}",
            )

            # McCormick 包络：w_k = δ_k × x_ijt
            for k in range(K):
                # w_k ≤ UB × δ_k（δ_k=0 时 w_k=0）
                mdl.addConstr(
                    w[i, j, t, k] <= fleet_ub_local * delta[i, j, t, k],
                    name=f"mc_ub1_{i}_{j}_{t}_{k}",
                )
                # w_k ≤ x（w_k 不超过实际流量）
                mdl.addConstr(
                    w[i, j, t, k] <= x[aid],
                    name=f"mc_ub2_{i}_{j}_{t}_{k}",
                )
                # w_k ≥ x - UB×(1-δ_k)（δ_k=1 时 w_k ≥ x）
                mdl.addConstr(
                    w[i, j, t, k] >= x[aid] - fleet_ub_local * (1 - delta[i, j, t, k]),
                    name=f"mc_lb_{i}_{j}_{t}_{k}",
                )

        # -------------------- WOM post-decision state (eq.14) --------------------
        wom_post = mdl.addVar(
            vtype=GRB.CONTINUOUS, lb=-GRB.INFINITY, name="wom_post"
        )
        served_expr = gp.quicksum(
            x[service_arc_by_key[key]] for key in active_keys
        )
        # 未满足需求 = 所选价格下的期望需求 - 实际服务量
        unmet_expr = gp.quicksum(
            gp.quicksum(
                precomp_demand[key][k] * delta[key[0], key[1], key[2], k]
                for k in range(K)
            ) - x[service_arc_by_key[key]]
            for key in active_keys
        )
        mdl.addConstr(
            wom_post == wom + LAMBDA_1 * served_expr - LAMBDA_2 * unmet_expr,
            name="wom_transition",
        )

        # -------------------- Objective --------------------
        # 收入 = Σ τ_ij × Σ_k (p_k × w_k)，其中 w_k = δ_k × x
        revenue = gp.quicksum(
            tau_by_key[key]
            * gp.quicksum(
                float(price_levels[k]) * w[key[0], key[1], key[2], k]
                for k in range(K)
            )
            for key in active_keys
        )
        move_cost = gp.quicksum(
            C_A * (self.tsen.arcs[aid].time_end - self.tsen.arcs[aid].time_start) * x[aid]
            for aid in self.tsen.rebalance_arcs
        )
        fleet_cost = C_V * fleet_size

        # ---- 阶段结束后资金非负约束 ----
        mdl.addConstr(
            self.initial_budget + revenue - move_cost - fleet_cost >= 0,
            name="end_budget_non_negative",
        )

        # ---- ADP value function / terminal residual (optional) ----
        V_future = 0.0
        if stage_vf is not None:
            # 使用 pre-decision WOM 值选择 Family PWL 中的对应区间
            V_future = stage_vf.add_to_model(
                mdl, fleet_size, wom, gamma, f"vf_s{self.stage}"
            )
        elif terminal_resid:
            V_future = C_RESID * fleet_size

        mdl.setObjective(revenue - move_cost - fleet_cost + V_future, GRB.MAXIMIZE)

        # -------------------- Solve --------------------
        mdl.update()
        n_vars = mdl.NumVars
        n_bin = mdl.NumBinVars
        n_int = mdl.NumIntVars
        n_constrs = mdl.NumConstrs
        print(f"  [模型规模] 变量={n_vars} (二进制={n_bin}, 整数={n_int}), "
              f"约束={n_constrs}, fleet_ub={fleet_ub_local}")
        mdl.optimize()
        if mdl.status == GRB.INFEASIBLE:
            mdl.computeIIS()
            mdl.write(f'stage_{self.stage}_infeasible.ilp')
            print(f'Wrote IIS to stage_{self.stage}_infeasible.ilp')
        if mdl.SolCount == 0:
            return None

        # -------------------- Extract solution --------------------
        flows = {aid: x[aid].X for aid in x}

        prices = np.full_like(od_upper, P_MIN, dtype=float)
        od_sol = np.zeros_like(od_upper, dtype=float)
        od_floor_sol = np.zeros_like(od_upper, dtype=float)

        for i, j, t in active_keys:
            key = (i, j, t)
            # 从 δ 选择变量中提取所选价格和对应需求
            for k in range(K):
                if delta[i, j, t, k].X > 0.5:
                    prices[i, j, t] = float(price_levels[k])
                    od_sol[i, j, t] = precomp_demand[key][k]
                    od_floor_sol[i, j, t] = float(precomp_demand_floor[key][k])
                    break

        status_map = {
            GRB.OPTIMAL: "OPTIMAL",
            GRB.TIME_LIMIT: "TIME_LIMIT",
            GRB.SUBOPTIMAL: "SUBOPTIMAL",
            GRB.INTERRUPTED: "INTERRUPTED",
            GRB.INFEASIBLE: "INFEASIBLE",
            GRB.INF_OR_UNBD: "INF_OR_UNBD",
            GRB.UNBOUNDED: "UNBOUNDED",
        }
        status_text = status_map.get(mdl.status, str(mdl.status))
        mip_gap = float(getattr(mdl, "MIPGap", np.nan))
        optimal_fleet_size = int(round(fleet_size.X))
        solve_time_sec = float(getattr(mdl, "Runtime", np.nan))

        # WOM post-decision state value
        wom_post_val = float(wom_post.X)
        total_served_val = float(served_expr.getValue())
        total_unmet_val = max(0.0, float(unmet_expr.getValue()))

        # 纯当期运营利润（不含 V_future），用于预算状态转移
        current_profit = (
            float(revenue.getValue())
            - float(move_cost.getValue())
            - C_V * float(fleet_size.X)
        )

        return {
            "flows": flows,
            "prices": prices,
            "od": od_sol,
            "od_floor": od_floor_sol,
            "objective": float(mdl.ObjVal),       # 含 V_future 的完整目标值
            "current_profit": current_profit,      # 纯当期运营利润 E_Z
            "status": status_text,
            "mip_gap": mip_gap,
            "fleet_size": optimal_fleet_size,
            "budget_cap": self.initial_budget,
            "fleet_upper_bound": self.fleet_upper_bound,
            "solve_time_sec": solve_time_sec,
            "active_od_count": len(active_keys),
            # ADP state fields
            "wom_post": wom_post_val,
            "total_served": total_served_val,
            "total_unmet": total_unmet_val,
        }

    # ==================== LP 松弛求解（用于 VF 初始化） ====================

    def solve_lp_relaxation(
        self,
        od_upper: np.ndarray,
        wom: float = 0.0,
        fixed_fleet: float | None = None,
        return_details: bool = False,
    ) -> float | dict | None:
        """求解 LP 松弛版本（价格离散化），返回纯当期运营利润目标值。

        所有整数/二进制变量松弛为连续变量，用于快速估计边际价值。
        不嵌入价值函数或终端残值，仅计算当期运营利润 E_Z。

        Args:
            od_upper:    外生 OD 上界矩阵 UN[i,j,t]
            wom:         当前口碑值
            fixed_fleet: 若非 None，则固定车队规模为此值

        Returns:
            LP 最优目标值（float），无可行解时返回 None
        """
        price_levels = np.linspace(P_MIN, P_MAX, K_PRICE_LEVELS)
        K = len(price_levels)

        mdl = gp.Model(f"Stage_{self.stage}_LP_relax")
        mdl.setParam("OutputFlag", 0)
        mdl.setParam("TimeLimit", 60)  # LP 不需要太多时间

        # ---- 车队上界：若固定车队则用该值，否则用预算上界 ----
        if fixed_fleet is not None:
            fleet_ub = max(int(math.ceil(fixed_fleet)), 0)
        else:
            fleet_ub = self.fleet_upper_bound

        # -------------------- 变量（全部 CONTINUOUS） --------------------
        fleet_size = mdl.addVar(
            vtype=GRB.CONTINUOUS, lb=0, ub=max(fleet_ub, 1),
            name="fleet_size",
        )
        if fixed_fleet is not None:
            mdl.addConstr(fleet_size == fixed_fleet, name="fleet_fix")

        # ---- 索引准备 ----
        service_arc_by_key: Dict[ODKey, int] = {}
        for aid in self.tsen.service_arcs:
            a = self.tsen.arcs[aid]
            service_arc_by_key[(a.origin, a.dest, a.time_start)] = aid

        active_keys: list[ODKey] = []
        od_cap: Dict[ODKey, float] = {}
        tau_by_key: Dict[ODKey, float] = {}

        for key, aid in service_arc_by_key.items():
            i, j, t = key
            cap = max(0.0, float(od_upper[i, j, t]))
            if cap <= self.OD_ACTIVE_THRESHOLD:
                continue
            active_keys.append(key)
            od_cap[key] = cap
            tau_by_key[key] = float(self.tsen.tau[i, j])

        active_set = set(active_keys)

        # ---- 预计算需求 ----
        precomp_demand, precomp_demand_floor = self._precompute_demands(
            active_keys, od_cap, tau_by_key, price_levels, wom
        )

        # ---- 弧流变量（连续） ----
        x = {
            arc.id: mdl.addVar(
                vtype=GRB.CONTINUOUS, lb=0, ub=max(fleet_ub, 1),
                name=f"x_{arc.id}",
            )
            for arc in self.tsen.arcs
        }

        # ---- 价格选择变量（LP 松弛：连续 [0,1]） ----
        delta = {}
        w = {}
        for i, j, t in active_keys:
            for k in range(K):
                delta[i, j, t, k] = mdl.addVar(
                    vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0,
                    name=f"delta_{i}_{j}_{t}_{k}",
                )
                w[i, j, t, k] = mdl.addVar(
                    vtype=GRB.CONTINUOUS, lb=0.0,
                    ub=float(max(fleet_ub, 1)),
                    name=f"w_{i}_{j}_{t}_{k}",
                )

        # -------------------- 约束 --------------------
        mdl.addConstr(
            C_V * fleet_size <= self.initial_budget,
            name="stage_budget_cap",
        )
        mdl.addConstr(
            gp.quicksum(x[aid] for aid in self.tsen.source_arcs) == fleet_size,
            name="source_flow",
        )
        mdl.addConstr(
            gp.quicksum(x[aid] for aid in self.tsen.sink_arcs) == fleet_size,
            name="sink_flow",
        )
        for (i, t), in_ids in self.tsen.in_arcs.items():
            out_ids = self.tsen.out_arcs.get((i, t), [])
            if in_ids or out_ids:
                mdl.addConstr(
                    gp.quicksum(x[aid] for aid in in_ids)
                    == gp.quicksum(x[aid] for aid in out_ids),
                    name=f"fb_{i}_{t}",
                )
        for key, aid in service_arc_by_key.items():
            if key not in active_set:
                mdl.addConstr(x[aid] == 0, name=f"inactive_service_{aid}")

        # ---- 价格离散化约束 ----
        for i, j, t in active_keys:
            key = (i, j, t)
            aid = service_arc_by_key[key]
            d_floors = precomp_demand_floor[key]

            mdl.addConstr(
                gp.quicksum(delta[i, j, t, k] for k in range(K)) == 1,
                name=f"price_select_{i}_{j}_{t}",
            )
            mdl.addConstr(
                x[aid] <= gp.quicksum(
                    d_floors[k] * delta[i, j, t, k] for k in range(K)
                ),
                name=f"demand_cap_{i}_{j}_{t}",
            )
            for k in range(K):
                ub_val = max(fleet_ub, 1)
                mdl.addConstr(
                    w[i, j, t, k] <= ub_val * delta[i, j, t, k],
                    name=f"mc_ub1_{i}_{j}_{t}_{k}",
                )
                mdl.addConstr(
                    w[i, j, t, k] <= x[aid],
                    name=f"mc_ub2_{i}_{j}_{t}_{k}",
                )
                mdl.addConstr(
                    w[i, j, t, k] >= x[aid] - ub_val * (1 - delta[i, j, t, k]),
                    name=f"mc_lb_{i}_{j}_{t}_{k}",
                )

        # -------------------- 目标函数（纯运营利润） --------------------
        revenue = gp.quicksum(
            tau_by_key[key]
            * gp.quicksum(
                float(price_levels[k]) * w[key[0], key[1], key[2], k]
                for k in range(K)
            )
            for key in active_keys
        )
        move_cost = gp.quicksum(
            C_A * (self.tsen.arcs[aid].time_end - self.tsen.arcs[aid].time_start)
            * x[aid]
            for aid in self.tsen.rebalance_arcs
        )
        fleet_cost = C_V * fleet_size

        mdl.addConstr(
            self.initial_budget + revenue - move_cost - fleet_cost >= 0,
            name="end_budget_non_negative",
        )

        mdl.setObjective(revenue - move_cost - fleet_cost, GRB.MAXIMIZE)

        # -------------------- 求解 --------------------
        mdl.optimize()
        if mdl.status == GRB.INFEASIBLE:
            mdl.computeIIS()
            mdl.write(f'stage_{self.stage}_infeasible.ilp')
            print(f'Wrote IIS to stage_{self.stage}_infeasible.ilp')
        if mdl.SolCount == 0:
            return None

        if return_details:
            served_val = sum(
                x[service_arc_by_key[key]].X for key in active_keys
            )
            # 从选择的价格中计算总需求
            od_selected = sum(
                sum(
                    precomp_demand[key][k] * delta[key[0], key[1], key[2], k].X
                    for k in range(K)
                )
                for key in active_keys
            )
            unmet_val = max(0.0, od_selected - served_val)
            wom_post_val = wom + LAMBDA_1 * served_val - LAMBDA_2 * unmet_val
            return {
                'profit': float(mdl.ObjVal),
                'served': served_val,
                'unmet': unmet_val,
                'wom_post': wom_post_val,
            }
        return float(mdl.ObjVal)
