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
import os
from typing import Dict, Tuple

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from config import (
    C_A,
    C_LEASE_BASE,
    LEASE_RENEWAL_RATE,
    DAYS_PER_STAGE,
    P_MIN,
    P_MAX,
    K_PRICE_LEVELS,
    GUROBI_TIME_LIMIT,
    GUROBI_THREADS,
    BETA_1,
    BETA_2,
    BETA_3,
    DELTA,
    P_O,
    LAMBDA_O,
    FLOOR_EPSILON,
    MIP_GAP,
    LAMBDA_1,
    LAMBDA_2,
    WOM_DECAY_RATE,
    WOM_FEEDBACK_ENABLED,
    wom_model_profile,
    ENERGY_PER_PERIOD,
    ELECTRICITY_COST,
    MIN_INITIAL_FLEET,
)
from network import TSEN
from value_function import FamilyPWLValueFunction

ODKey = Tuple[int, int, int]  # (origin, dest, time)
DAILY_FLEET_BALANCE_VERSION = "regional_start_end_equal_v1"
_PRICE_LEVELS = np.linspace(P_MIN, P_MAX, K_PRICE_LEVELS)


# 进程内复用 Gurobi 环境。ADP/rollout 会创建大量短生命周期模型，
# 复用 Env 可以避免重复初始化许可证、参数环境和底层资源。
_SHARED_ENV = None


def _write_infeasible_iis(mdl, stage: int) -> None:
    """写出不可行模型的 IIS，避免不同固定车队实验互相覆盖。

    固定车队实验会在同一进程内连续求解多个 F。若所有 IIS 都写到
    项目根目录的同名 stage_X_infeasible.ilp，后一次实验会覆盖前一次。
    run_fixed_fleet.py 会通过 IIS_OUTPUT_DIR 指定当前 F 的独立结果目录；
    其他调用场景未设置该变量时，保持原有的项目根目录行为。
    """
    output_dir = os.environ.get("IIS_OUTPUT_DIR")
    if output_dir:
        output_dir = os.path.abspath(output_dir)
        os.makedirs(output_dir, exist_ok=True)
        iis_path = os.path.join(output_dir, f"stage_{stage}_infeasible.ilp")
    else:
        iis_path = f"stage_{stage}_infeasible.ilp"
    mdl.write(iis_path)
    print(f"Wrote IIS to {iis_path}")


def _get_shared_env():
    global _SHARED_ENV
    if _SHARED_ENV is None:
        _SHARED_ENV = gp.Env(empty=True)
        _SHARED_ENV.setParam("OutputFlag", 0)
        _SHARED_ENV.start()
    return _SHARED_ENV


def _add_daily_fleet_balance(mdl, tsen, x, fleet_size):
    """Bind the fleet totals and close each region's representative day (Eq. 15g)."""
    mdl.addConstr(gp.quicksum(x[a] for a in tsen.source_arcs) == fleet_size, name="source_flow")
    mdl.addConstr(gp.quicksum(x[a] for a in tsen.sink_arcs) == fleet_size, name="sink_flow")

    starts, ends = {}, {}
    for a in tsen.source_arcs:
        starts.setdefault(tsen.arcs[a].dest, []).append(x[a])
    for a in tsen.sink_arcs:
        ends.setdefault(tsen.arcs[a].origin, []).append(x[a])
    for region in sorted(starts.keys() | ends.keys()):
        mdl.addConstr(gp.quicksum(starts.get(region, ())) == gp.quicksum(ends.get(region, ())),
                      name=f"daily_fleet_balance_{region}")


def _get_service_arc_index(tsen: TSEN) -> Dict[ODKey, int]:
    """缓存只依赖 TSEN 拓扑的 service-arc 索引。"""
    cached = getattr(tsen, "_service_arc_by_key_cache", None)
    if cached is None:
        cached = {}
        for aid in tsen.service_arcs:
            a = tsen.arcs[aid]
            cached[(a.origin, a.dest, a.time_start)] = aid
        setattr(tsen, "_service_arc_by_key_cache", cached)
    return cached


# ==================== 价格离散化优化器 ====================

class StageOptimizer:
    """单阶段 MILP 优化器（价格离散化线性化）。

    核心改进：将连续价格 p ∈ [P_MIN, P_MAX] 离散为 K 个候选水平，
    预计算每个价格对应的 MNL 选择概率和需求量，
    消除了 SOS2 外-内逼近和二进制展开，大幅减少二进制变量数。
    """

    # 每阶段最大新增车辆数上限（防止 fleet_upper_bound 过大导致模型膨胀）
    MAX_DELTA_FLEET = 800
    # 活跃 OD 最低需求阈值（低于此值的 OD 不参与优化，减少问题规模）
    OD_ACTIVE_THRESHOLD = 0.5

    def __init__(
        self,
        tsen: TSEN,
        stage: int,
        initial_budget: float,
        prev_fleet: int = 0,
        time_limit: float | None = None,
        mip_gap_override: float | None = None,
        cash_before: float | None = None,
        outstanding_principal: float = 0.0,
        loan_period_interest_rate: float = 0.0,
    ):
        self.tsen = tsen
        self.stage = stage
        self.initial_budget = float(initial_budget)
        self.prev_fleet = prev_fleet
        # ADP 训练阶段可覆盖的 Gurobi 参数
        self._time_limit = time_limit if time_limit is not None else GUROBI_TIME_LIMIT
        self._mip_gap = mip_gap_override if mip_gap_override is not None else MIP_GAP
        if not math.isfinite(self.initial_budget) or self.initial_budget < 0:
            raise ValueError("Initial budget must be non-negative.")
        self.cash_before = None if cash_before is None else float(cash_before)
        self.outstanding_principal = float(outstanding_principal)
        self.loan_period_interest_rate = float(loan_period_interest_rate)
        if any(not math.isfinite(v) or v < 0 for v in
               (self.outstanding_principal, self.loan_period_interest_rate)):
            raise ValueError("Principal and period interest rate must be finite and non-negative.")
        if self.cash_before is None:
            if self.outstanding_principal or self.loan_period_interest_rate:
                raise ValueError("Interest-bearing optimization requires cash_before.")
        elif (not math.isfinite(self.cash_before) or self.cash_before < 0
              or self.cash_before > self.initial_budget + 1e-4):
            raise ValueError("cash_before must be within the available budget.")
            
        lease_cost_cont = DAYS_PER_STAGE * C_LEASE_BASE * LEASE_RENEWAL_RATE
        budget_ub = int(math.floor(self.initial_budget / lease_cost_cont))  # 预算最多能租多少辆（按季度续租价估算上界）
        growth_ub = self.prev_fleet + self.MAX_DELTA_FLEET
        self.fleet_upper_bound = min(budget_ub, growth_ub)

    def _add_financing(self, mdl, total_lease_cost, *, relaxation=False):
        """计息进入目标和资金约束；租金新借款精确等于max(L-C,0)。

        现金及剩余额度均正时，MILP最多增加一个二进制变量。不能只靠
        目标惩罚保证最少借款，否则MIP容差可能容许虚增本金/利息。
        LP同步松弛这一变量；正利率下目标仍选择最小的期初借款。
        """
        if self.cash_before is None or self.loan_period_interest_rate == 0:
            return gp.LinExpr(0.0)
        cash = self.cash_before
        remaining = max(0.0, self.initial_budget - cash)
        draw = mdl.addVar(lb=0.0, ub=remaining, name="lease_credit_draw")
        if cash == 0:
            mdl.addConstr(draw == total_lease_cost, name="lease_draw_zero_cash")
        elif remaining == 0:
            mdl.addConstr(draw == 0, name="lease_draw_zero_credit")
        else:
            borrowing = mdl.addVar(vtype=GRB.CONTINUOUS if relaxation else GRB.BINARY,
                                   lb=0, ub=1, name="lease_requires_borrowing")
            mdl.addConstr(draw >= total_lease_cost - cash, name="lease_draw_lower")
            if relaxation:
                mdl.addConstr(draw <= total_lease_cost - cash * borrowing,
                              name="lease_draw_exact")
                mdl.addConstr(draw <= remaining * borrowing, name="lease_draw_switch")
            else:
                # 指示约束避免大现金/额度乘二进制容差造成虚增借款。
                mdl.addGenConstrIndicator(borrowing, False, draw == 0,
                                          name="lease_draw_no_borrow")
                mdl.addGenConstrIndicator(borrowing, True, draw == total_lease_cost - cash,
                                          name="lease_draw_borrow_exact")
        return self.loan_period_interest_rate * (self.outstanding_principal + draw)

    def _funding_fields(self, lease_cost, operating_profit):
        """从最终决策重算精确现金账；借款本身不算利润。"""
        lease, operating = float(lease_cost), float(operating_profit)
        cash = self.cash_before if self.cash_before is not None else self.initial_budget
        opening_draw = max(lease - cash, 0.0)
        interest = self.loan_period_interest_rate * (self.outstanding_principal + opening_draw)
        cash_after_lease = max(0.0, cash + opening_draw - lease)
        end_draw = max(-(cash_after_lease + operating - interest), 0.0)
        return {"profit_before_interest": operating - lease,
                "operating_profit_before_lease": operating, "interest_paid": interest,
                "loan_period_interest_rate": self.loan_period_interest_rate,
                "lease_draw": opening_draw, "operating_draw": end_draw,
                "credit_draw": opening_draw + end_draw,
                "outstanding_principal_before": self.outstanding_principal,
                "outstanding_principal_after": self.outstanding_principal + opening_draw + end_draw,
                "cash_before": cash, "cash_after_lease": cash_after_lease,
                "cash_after": max(0.0, cash_after_lease + operating - interest + end_draw),
                "remaining_credit_before": max(0.0, self.initial_budget - cash),
                "remaining_credit_after": max(0.0, self.initial_budget - cash - opening_draw - end_draw)}

    # ==================== 预算可行性快检（跳过必然不可行的候选点） ====================

    def min_lease_cost_for_fleet(self, fleet_size: float) -> float:
        """给定目标车队规模，估算能达到它的最低租金成本（下界，不调用 Gurobi）。

        续租折扣价 < 新租价，因此最省钱的方式是尽量续租：
          - 若 fleet_size <= prev_fleet：全部从续租车辆里选，r_new=0；
          - 若 fleet_size >  prev_fleet：prev_fleet 辆全部续租，缺口部分新租。
        该值只依赖 fleet_size 与 prev_fleet，是 lease_budget_cap 约束
        （total_lease_cost <= initial_budget）在该车队规模下的最小可能左边值。
        """
        target = max(float(fleet_size), 0.0)
        prev = max(float(self.prev_fleet), 0.0)
        rate_cont = DAYS_PER_STAGE * C_LEASE_BASE * LEASE_RENEWAL_RATE
        rate_new = DAYS_PER_STAGE * C_LEASE_BASE
        if target <= prev:
            return target * rate_cont
        return prev * rate_cont + (target - prev) * rate_new

    def is_fleet_budget_feasible(self, fleet_size: float) -> bool:
        """预算可行性必要条件快检：最低租金成本是否不超过当期预算。

        只是 lease_budget_cap 约束的必要条件（不考虑运营利润、需求等），
        用于在调用 Gurobi 之前提前过滤掉必然不可行的固定车队候选点，
        避免产生大量 IIS 文件、浪费求解时间。命中该检查为 False 时，
        真实 MILP 一定不可行（因为该约束是 MILP 可行域的一部分）；
        但检查通过（True）不代表 MILP 一定可行，仍需照常求解。
        """
        return self.min_lease_cost_for_fleet(fleet_size) <= self.initial_budget + FLOOR_EPSILON

    # ======================== 价格离散化预计算 ========================

    @staticmethod
    def _precompute_demands(
        active_keys: list[ODKey],
        od_cap: Dict[ODKey, float],
        tau_by_key: Dict[ODKey, float],
        price_levels: np.ndarray,
        wom: float,
        wom_o: float,
        p_o: float = P_O,
    ) -> Tuple[Dict[ODKey, list[float]], Dict[ODKey, list[float]], Dict[ODKey, list[float]]]:
        """预计算每个活跃 OD 在每个候选价格下的需求量和选择概率。

        竞争平台效用现在与本平台同构（公式11'）：
          V_o = β₁·p^o·τ_ij + β₂·WOM^o + β₃·τ_ij  ← 竞争平台效用（不随我方价格 k 变化）
        对每个候选价格 p_k：
          V_a_k = β₁·p_k·τ_ij + β₂·WOM^a + β₃·τ_ij  ← 本平台效用函数（公式11）
          P_k   = exp(δ·V_a_k) / (exp(δ·V_a_k) + exp(δ·V_o))  ← 二项 Logit 选择概率
          d_k   = UN_ijt · P_k                     ← 本平台期望需求量（公式13）
          d^o_k = UN_ijt · (1 − P_k)               ← 竞争平台期望需求量（公式18）

        Args:
            wom:   本平台口碑 WOM^a
            wom_o: 竞争平台口碑 WOM^o
            p_o:   竞争平台价格 p^o（模拟竞争激烈程度）

        Returns:
            precomp_demand:       {(i,j,t): [d_0, ..., d_{K-1}]}   本平台需求量（已取整）
            precomp_choice_prob:  {(i,j,t): [P_0, ..., P_{K-1}]}   本平台选择概率
            precomp_comp_demand:  {(i,j,t): [d^o_0, ..., d^o_{K-1}]} 竞争平台需求量
        """
        precomp_demand: Dict[ODKey, list[float]] = {}
        precomp_choice_prob: Dict[ODKey, list[float]] = {}
        precomp_comp_demand: Dict[ODKey, list[float]] = {}

        # 价格维度向量化：原实现是 active_OD × K 的 Python 双重循环。
        # 使用 sigmoid(delta * (V_a - V_o)) 与原 Logit 公式等价，
        # 同时避免两次 exp 和 Python 层逐元素调用。
        if not WOM_FEEDBACK_ENABLED:
            wom = wom_o = 0.0
        prices = np.asarray(price_levels, dtype=float)
        for key in active_keys:
            cap = float(od_cap[key])
            tau_ij = float(tau_by_key[key])
            v_o = BETA_1 * float(p_o) * tau_ij + BETA_2 * float(wom_o) + BETA_3 * tau_ij
            v_a = BETA_1 * prices * tau_ij + BETA_2 * float(wom) + BETA_3 * tau_ij
            logits = np.clip(DELTA * (v_a - v_o), -60.0, 60.0)
            probs_arr = 1.0 / (1.0 + np.exp(-logits))
            probs_arr = np.clip(probs_arr, 0.01, 0.99)
            demands_arr = np.floor(cap * probs_arr)
            comp_demands_arr = np.floor(cap * (1.0 - probs_arr))
            precomp_demand[key] = demands_arr.tolist()
            precomp_choice_prob[key] = probs_arr.tolist()
            precomp_comp_demand[key] = comp_demands_arr.tolist()

        return precomp_demand, precomp_choice_prob, precomp_comp_demand

    # ======================== 主求解方法（价格离散化版） ========================

    def solve(
        self,
        od_upper: np.ndarray,
        wom: float = 0.0,
        wom_o: float = 0.0,
        stage_vf: FamilyPWLValueFunction | None = None,
        gamma: float = 0.9,
        fixed_fleet: float | None = None,
        wom_marginal_value: float = 0.0,
    ) -> dict | None:
        """求解单阶段运营利润最大化（价格离散化版本）。

        Args:
            od_upper:       外生 OD 上界矩阵 UN[i,j,t]（Bass 扩散得到），shape (N,N,T)
            wom:            当前阶段的本平台口碑值 WOM_Z^a（公式14'），第一阶段默认 0
            wom_o:          当前阶段的竞争平台口碑值 WOM_Z^o（公式20），第一阶段默认 0
            stage_vf:       当前阶段的价值函数（None 则退回贪心模式）
            gamma:          折扣因子
            terminal_resid: 若为 True，追加终端残值 C_RESID * F_Z
            fixed_fleet:    若非 None，固定车队规模为此值（用于 MILP 差分探测）
        Returns:
            包含求解结果的字典，无可行解时返回 None。
        """
        if not WOM_FEEDBACK_ENABLED:
            wom = wom_o = wom_marginal_value = 0.0
        # 固定车队采样也必须遵守首季度最小部署量。
        if self.stage == 0 and fixed_fleet is not None and fixed_fleet < MIN_INITIAL_FLEET:
            return None

        # ---- 预算可行性快检：固定车队时，若最低租金成本已超预算，
        # 该候选点必然不可行，直接跳过（不建模、不调用 Gurobi、不写 IIS）。
        if fixed_fleet is not None and not self.is_fleet_budget_feasible(fixed_fleet):
            if os.environ.get("ADP_VERBOSE_INFEASIBLE_SKIP", "0") == "1":
                min_cost = self.min_lease_cost_for_fleet(fixed_fleet)
                print(
                    f"  [预算快检] 阶段{self.stage} F={fixed_fleet:.0f} 跳过："
                    f"最低租金成本={min_cost:,.0f} > 预算={self.initial_budget:,.0f}"
                )
            return None

        # ---- 价格离散化设置 ----
        price_levels = _PRICE_LEVELS
        K = len(price_levels)

        # 当固定车队时，确保上界足够大
        if fixed_fleet is not None:
            fleet_ub_local = max(self.fleet_upper_bound, int(math.ceil(fixed_fleet)))
        else:
            fleet_ub_local = self.fleet_upper_bound

        mdl = gp.Model(f"Stage_{self.stage}_MILP", env=_get_shared_env())
        mdl.setParam("OutputFlag", 0)
        mdl.setParam("TimeLimit", self._time_limit)
        mdl.setParam("MIPGap", self._mip_gap)
        mdl.setParam("MIPFocus", 2)
        mdl.setParam("Heuristics", 0.3)   # 增加启发式搜索比例
        mdl.setParam("Cuts", 2)           # 更激进的割平面
        mdl.setParam("Threads", GUROBI_THREADS)
        mdl.setParam("Presolve", 2)        # 更激进的预处理

        # -------------------- Index preparation --------------------
        service_arc_by_key = _get_service_arc_index(self.tsen)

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

        # ---- 归一化常数 κ_Z = ⌊Σ UN⌋（当阶段活跃 OD 的潜在用户总数，向下取整），求解前已知的常数 ----
        kappa = math.floor(sum(od_cap[key] for key in active_keys))
        if kappa <= 1e-9:
            kappa = 1.0

        # ---- 预计算每个候选价格下的本平台/竞争平台需求和选择概率 ----
        precomp_demand, precomp_choice_prob, precomp_comp_demand = self._precompute_demands(
            active_keys, od_cap, tau_by_key, price_levels, wom, wom_o, P_O
        )

        # -------------------- Variables --------------------
        fleet_lb = MIN_INITIAL_FLEET if self.stage == 0 else 0
        fleet_size = mdl.addVar(
            vtype=GRB.INTEGER,
            lb=fleet_lb,
            ub=fleet_ub_local,
            name=f"fleet_size_{self.stage}",
        )
        # 运营状态与车队一致：停运时平台没有报价/需求，不产生未满足惩罚。
        operating = mdl.addVar(vtype=GRB.BINARY, name="operating")
        mdl.addConstr(fleet_size >= operating, name="operating_fleet_min")
        mdl.addConstr(fleet_size <= fleet_ub_local * operating, name="operating_fleet_max")
        # 续租数量（从上阶段 prev_fleet 中保留多少辆）
        r_cont = mdl.addVar(vtype=GRB.INTEGER, lb=0, ub=self.prev_fleet, name="r_cont")
        # 新租数量
        r_new = mdl.addVar(vtype=GRB.INTEGER, lb=0, ub=fleet_ub_local, name="r_new")

        # 车队组成约束：总车队 = 续租 + 新租
        mdl.addConstr(fleet_size == r_cont + r_new, name="fleet_composition")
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

        # 价格选择变量 δ_k（二进制）和按价格档拆分的分量流 x_k（连续）
        # x_k 精确等价于原 McCormick 辅助变量 w_k（选中档 x_k=x，其余=0），
        # 但上界用该档需求 d_floors[k]（远小于 fleet_ub_local），LP 松弛更紧、求解更快。
        delta = {}
        w = {}  # 别名指向 x_k，下游收入/口碑项无需改动
        for i, j, t in active_keys:
            d_floors = precomp_demand[(i, j, t)]
            for k in range(K):
                delta[i, j, t, k] = mdl.addVar(
                    vtype=GRB.BINARY,
                    name=f"delta_{i}_{j}_{t}_{k}",
                )
                w[i, j, t, k] = mdl.addVar(
                    vtype=GRB.CONTINUOUS,
                    lb=0.0,
                    ub=float(d_floors[k]),
                    name=f"xk_{i}_{j}_{t}_{k}",
                )

        # -------------------- Constraints --------------------
        # 租金表达式：日租金按季度天数折算
        total_lease_cost = DAYS_PER_STAGE * (
            C_LEASE_BASE * r_new + C_LEASE_BASE * LEASE_RENEWAL_RATE * r_cont
        )
        mdl.addConstr(
            total_lease_cost <= self.initial_budget,
            name="lease_budget_cap",
        )

        _add_daily_fleet_balance(mdl, self.tsen, x, fleet_size)

        # Flow balance at each time-space node.
        for node, in_ids in self.tsen.in_arcs.items():
            out_ids = self.tsen.out_arcs.get(node, [])
            if in_ids or out_ids:
                node_name = "_".join(str(c) for c in node)
                mdl.addConstr(
                    gp.quicksum(x[aid] for aid in in_ids)
                    == gp.quicksum(x[aid] for aid in out_ids),
                    name=f"fb_{node_name}",
                )

        # Service arcs with no demand upper bound cannot carry flow.
        for key, aid in service_arc_by_key.items():
            if key not in active_set:
                mdl.addConstr(x[aid] == 0, name=f"inactive_service_{aid}")

        # ==================== 价格离散化约束 ====================
        # 对每个活跃 OD 对 (i,j,t)：
        #   1. 运营时选择唯一价格，停运时不报价（Σ δ_k = operating）
        #   2. 服务量 x ≤ 所选价格对应的需求上限 ⌊d_k⌋
        #   3. McCormick 包络线性化 w_k = δ_k × x（用于收入计算）
        # ================================================================
        for i, j, t in active_keys:
            key = (i, j, t)
            aid = service_arc_by_key[key]
            d_floors = precomp_demand[key]

            # 停运时所有价格选择均为0，本方需求和服务量因此同时为0。
            mdl.addConstr(
                gp.quicksum(delta[i, j, t, k] for k in range(K)) == operating,
                name=f"price_select_{i}_{j}_{t}",
            )

            # 拆分流量：总服务量 = 各价格档分量流之和
            mdl.addConstr(
                x[aid] == gp.quicksum(w[i, j, t, k] for k in range(K)),
                name=f"flow_split_{i}_{j}_{t}",
            )

            # 每档分量流 ≤ 该档需求 × δ_k（未选中的档 δ_k=0 → x_k=0；
            # 选中档 δ_k=1 → x_k ≤ d_floors[k]，兼作需求上界）
            for k in range(K):
                mdl.addConstr(
                    w[i, j, t, k] <= d_floors[k] * delta[i, j, t, k],
                    name=f"flow_cap_{i}_{j}_{t}_{k}",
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
        # 归一化口径（公式14'）：除以 κ_Z（常数），不破坏线性
        wom_retention = 1.0 - WOM_DECAY_RATE
        if WOM_FEEDBACK_ENABLED:
            mdl.addConstr(
                wom_post == wom_retention * wom
                + (LAMBDA_1 * served_expr - LAMBDA_2 * unmet_expr) / kappa,
                name="wom_transition",
            )
        else:
            mdl.addConstr(wom_post == 0.0, name="wom_disabled")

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

        # ---- 充电成本：能量守恒已由网络结构（post 节点强制充电）保证，无需全局约束 ----
        # 每条行驶弧走完被强制紧跟匹配充电弧，补回本弧耗电，故电费按行驶弧实际耗电计。
        driving_energy = gp.quicksum(
            ENERGY_PER_PERIOD
            * (self.tsen.arcs[aid].time_end - self.tsen.arcs[aid].time_start)
            * x[aid]
            for aid in self.tsen.service_arcs + self.tsen.rebalance_arcs
        )
        charge_cost = DAYS_PER_STAGE * ELECTRICITY_COST * driving_energy

        # 季度现金流：代表日运营收入、调度成本与充电成本乘以每阶段天数
        current_operating_profit = DAYS_PER_STAGE * (revenue - move_cost) - charge_cost

        interest_paid = self._add_financing(mdl, total_lease_cost)
        # ---- 阶段结束后资金非负约束 ----
        mdl.addConstr(
            self.initial_budget + current_operating_profit - total_lease_cost - interest_paid >= 0,
            name="end_budget_non_negative",
        )

        # ---- ADP value function (optional) ----
        V_future = 0.0
        if stage_vf is not None:
            # 使用 pre-decision WOM 值选择 Family PWL 中的对应区间
            V_future = stage_vf.add_to_model(
                mdl, fleet_size, wom, gamma, f"vf_s{self.stage}"
            )

        # ---- WOM 边际价值奖励（方案 B） ----
        wom_reward = 0.0
        if WOM_FEEDBACK_ENABLED and wom_marginal_value > 0.0:
            sum_x = gp.quicksum(x[aid] for aid in self.tsen.service_arcs)
            # sum_w = gp.quicksum(
            #     w[key[0], key[1], key[2], k]
            #     for key in active_keys for k in range(K)
            # )
            sum_d = gp.quicksum(
                precomp_demand[key][k] * delta[key[0], key[1], key[2], k]
                for key in active_keys for k in range(K)
            )

            # WOM更新 = (1/κ)·[lambda1 * 满足量 - lambda2 * (总需求 - 满足量)]（归一化口径）
            # delta_wom = (LAMBDA_1 * sum_x - LAMBDA_2 * (sum_w - sum_x)) / kappa
            delta_wom = (LAMBDA_1 * sum_x - LAMBDA_2 * (sum_d - sum_x)) / kappa
            wom_reward = wom_marginal_value * delta_wom

        # 固定VF截距不改变最优决策，却会放大相对MIPGap允许的绝对误差。
        # 只剔除LinExpr中与所有决策变量无关的常数，返回时补回完整价值口径。
        full_objective = gp.LinExpr(
            current_operating_profit - total_lease_cost - interest_paid + V_future + wom_reward
        )
        objective_offset = float(full_objective.getConstant())
        mdl.setObjective(full_objective - objective_offset, GRB.MAXIMIZE)

        # -------------------- Solve --------------------
        mdl.update()
        n_vars = mdl.NumVars
        n_bin = mdl.NumBinVars
        n_int = mdl.NumIntVars
        n_constrs = mdl.NumConstrs
        if os.environ.get("ADP_VERBOSE_MODEL_SIZE", "0") == "1":
            print(f"  [模型规模] 变量={n_vars} (二进制={n_bin}, 整数={n_int}), "
                  f"约束={n_constrs}, fleet_ub={fleet_ub_local}")
        mdl.optimize()
        if mdl.status == GRB.INFEASIBLE:
            mdl.computeIIS()
            _write_infeasible_iis(mdl, self.stage)
        if mdl.SolCount == 0:
            mdl.dispose()
            return None

        # -------------------- Extract solution --------------------
        flows = {aid: x[aid].X for aid in x}

        prices = np.full_like(od_upper, P_MIN, dtype=float)
        od_sol = np.zeros_like(od_upper, dtype=float)

        # 计算加权平均选择概率（按服务量加权）
        weighted_prob_sum = 0.0
        total_served_for_prob = 0.0

        for i, j, t in active_keys:
            key = (i, j, t)
            aid = service_arc_by_key[key]
            served_flow = flows[aid]
            # 从 δ 选择变量中提取所选价格和对应需求
            for k in range(K):
                if delta[i, j, t, k].X > 0.5:
                    prices[i, j, t] = float(price_levels[k])
                    od_sol[i, j, t] = precomp_demand[key][k]
                    # 累加选择概率（按服务量加权）
                    if served_flow > 1e-9:
                        weighted_prob_sum += precomp_choice_prob[key][k] * served_flow
                        total_served_for_prob += served_flow
                    break

        avg_choice_prob = weighted_prob_sum / total_served_for_prob if total_served_for_prob > 1e-9 else 0.0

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
        variable_obj_value = float(mdl.ObjVal)
        variable_obj_bound = float(mdl.ObjBound)
        obj_value = variable_obj_value + objective_offset
        obj_bound = variable_obj_bound + objective_offset
        absolute_gap = max(0.0, variable_obj_bound - variable_obj_value)
        optimal_fleet_size = int(round(fleet_size.X))
        solve_time_sec = float(getattr(mdl, "Runtime", np.nan))

        # WOM post-decision state value
        wom_post_val = float(wom_post.X)
        total_served_val = float(served_expr.getValue())
        total_unmet_val = max(0.0, float(unmet_expr.getValue()))

        # ---- 竞争平台口碑 WOM^o 事后计算（由本期决策确定）----
        # 停运状态定义：当前二选一模型没有outside option，全部活跃潜在需求
        # 进入竞争平台；沿用逐OD向下取整口径。运营时仍按原价格选择计算。
        comp_demand_total = (
            sum(math.floor(od_cap[key]) for key in active_keys)
            if operating.X < 0.5 else 0.0
        )
        for i, j, t in active_keys:
            key = (i, j, t)
            for k in range(K):
                if delta[i, j, t, k].X > 0.5:
                    comp_demand_total += precomp_comp_demand[key][k]
                    break
        # WOM^o 转移（公式20）：WOM^o_post = WOM^o + (λ^o/κ)·(Σ D^o + Σ U)
        wom_o_post_val = wom_retention * wom_o + (
            LAMBDA_O * (comp_demand_total + total_unmet_val) / kappa
        )
        if not WOM_FEEDBACK_ENABLED:
            wom_o_post_val = 0.0

        financing = self._funding_fields(total_lease_cost.getValue(), current_operating_profit.getValue())
        current_profit = financing["profit_before_interest"] - financing["interest_paid"]

        result = {
            **wom_model_profile(),
            "flows": flows,
            "prices": prices,
            "od": od_sol,
            "objective": obj_value,             # 含 V_future 的完整目标值
            "obj_bound": obj_bound,             # 同一完整最大化目标的上界
            "absolute_gap": absolute_gap,       # 上界减可行目标值，不是利润误差界
            "objective_offset": objective_offset, # 求解时剔除、返回时补回的常数
            "current_profit": current_profit,      # 扣租金和贷款利息的实际利润 E_Z
            **financing,
            "status": status_text,
            "mip_gap": mip_gap,
            "mip_gap_basis": "variable_objective", # Gurobi相对gap对应剔除常数后的目标
            "fleet_size": optimal_fleet_size,
            "budget_cap": self.initial_budget,
            "fleet_upper_bound": self.fleet_upper_bound,
            "solve_time_sec": solve_time_sec,
            "active_od_count": len(active_keys),
            # ADP state fields
            "wom_post": wom_post_val,
            "wom_o_post": wom_o_post_val,          # 竞争平台口碑（公式20）
            "comp_demand_total": comp_demand_total, # 竞争平台需求总量 Σ D^o
            "kappa": kappa,                         # 归一化常数 κ_Z = ⌊Σ_{活跃OD} UN⌋（本阶段使用 AV 服务的潜在用户总数）
            "total_served": total_served_val,
            "total_unmet": total_unmet_val,
            # 选择概率
            "avg_choice_prob": avg_choice_prob,
            # 租赁决策
            "r_new": int(round(r_new.X)),
            "r_cont": int(round(r_cont.X)),
            "total_lease_cost": float(total_lease_cost.getValue()),
        }
        mdl.dispose()
        return result

    # ==================== LP 松弛求解（用于 VF 初始化） ====================

    def solve_lp_relaxation(
        self,
        od_upper: np.ndarray,
        wom: float = 0.0,
        wom_o: float = 0.0,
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
        if not WOM_FEEDBACK_ENABLED:
            wom = wom_o = 0.0
        if self.stage == 0 and fixed_fleet is not None and fixed_fleet < MIN_INITIAL_FLEET:
            return None

        price_levels = _PRICE_LEVELS
        K = len(price_levels)

        mdl = gp.Model(f"Stage_{self.stage}_LP_relax", env=_get_shared_env())
        mdl.setParam("OutputFlag", 0)
        mdl.setParam("TimeLimit", 60)  # LP 不需要太多时间
        mdl.setParam("Threads", GUROBI_THREADS)

        # ---- 车队上界：若固定车队则用该值，否则用预算上界 ----
        if fixed_fleet is not None:
            fleet_ub = max(int(math.ceil(fixed_fleet)), 0)
        else:
            fleet_ub = self.fleet_upper_bound

        # -------------------- 变量（全部 CONTINUOUS） --------------------
        fleet_lb = MIN_INITIAL_FLEET if self.stage == 0 else 0
        fleet_size = mdl.addVar(
            vtype=GRB.CONTINUOUS, lb=fleet_lb, ub=max(fleet_ub, 1),
            name="fleet_size",
        )
        # 与MILP的运营开关同步松弛；固定0车队时需求/未满足均为0。
        operating = mdl.addVar(vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0, name="operating")
        mdl.addConstr(fleet_size >= operating, name="operating_fleet_min")
        mdl.addConstr(fleet_size <= max(fleet_ub, 1) * operating, name="operating_fleet_max")
        
        # 续租与新租（LP 松弛：连续型）
        r_cont = mdl.addVar(vtype=GRB.CONTINUOUS, lb=0, ub=self.prev_fleet, name="r_cont")
        r_new = mdl.addVar(vtype=GRB.CONTINUOUS, lb=0, ub=max(fleet_ub, 1), name="r_new")
        mdl.addConstr(fleet_size == r_cont + r_new, name="fleet_composition")

        if fixed_fleet is not None:
            mdl.addConstr(fleet_size == fixed_fleet, name="fleet_fix")

        # ---- 索引准备 ----
        service_arc_by_key = _get_service_arc_index(self.tsen)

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

        # ---- 归一化常数 κ_Z = ⌊Σ UN⌋（向下取整） ----
        kappa = math.floor(sum(od_cap[key] for key in active_keys))
        if kappa <= 1e-9:
            kappa = 1.0

        # ---- 预计算需求（与主模型一致，用 p_o + wom_o 计算竞争效用）----
        precomp_demand, _precomp_prob, _precomp_comp = self._precompute_demands(
            active_keys, od_cap, tau_by_key, price_levels, wom, wom_o, P_O
        )

        # ---- 弧流变量（连续） ----
        x = {
            arc.id: mdl.addVar(
                vtype=GRB.CONTINUOUS, lb=0, ub=max(fleet_ub, 1),
                name=f"x_{arc.id}",
            )
            for arc in self.tsen.arcs
        }

        # ---- 价格选择变量（LP 松弛：连续 [0,1]）+ 按价格档拆分的分量流 x_k ----
        delta = {}
        w = {}  # 别名指向 x_k
        for i, j, t in active_keys:
            d_floors = precomp_demand[(i, j, t)]
            for k in range(K):
                delta[i, j, t, k] = mdl.addVar(
                    vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0,
                    name=f"delta_{i}_{j}_{t}_{k}",
                )
                w[i, j, t, k] = mdl.addVar(
                    vtype=GRB.CONTINUOUS, lb=0.0,
                    ub=float(d_floors[k]),
                    name=f"xk_{i}_{j}_{t}_{k}",
                )

        # -------------------- 约束 --------------------
        # 租金表达式与预算约束（日租金按季度天数折算）
        total_lease_cost = DAYS_PER_STAGE * (
            C_LEASE_BASE * r_new + C_LEASE_BASE * LEASE_RENEWAL_RATE * r_cont
        )
        mdl.addConstr(
            total_lease_cost <= self.initial_budget,
            name="lease_budget_cap",
        )
        _add_daily_fleet_balance(mdl, self.tsen, x, fleet_size)
        for node, in_ids in self.tsen.in_arcs.items():
            out_ids = self.tsen.out_arcs.get(node, [])
            if in_ids or out_ids:
                node_name = "_".join(str(c) for c in node)
                mdl.addConstr(
                    gp.quicksum(x[aid] for aid in in_ids)
                    == gp.quicksum(x[aid] for aid in out_ids),
                    name=f"fb_{node_name}",
                )
        for key, aid in service_arc_by_key.items():
            if key not in active_set:
                mdl.addConstr(x[aid] == 0, name=f"inactive_service_{aid}")

        # ---- 价格离散化约束 ----
        for i, j, t in active_keys:
            key = (i, j, t)
            aid = service_arc_by_key[key]
            d_floors = precomp_demand[key]

            mdl.addConstr(
                gp.quicksum(delta[i, j, t, k] for k in range(K)) == operating,
                name=f"price_select_{i}_{j}_{t}",
            )
            # 拆分流量：总服务量 = 各价格档分量流之和
            mdl.addConstr(
                x[aid] == gp.quicksum(w[i, j, t, k] for k in range(K)),
                name=f"flow_split_{i}_{j}_{t}",
            )
            # 每档分量流 ≤ 该档需求 × δ_k
            for k in range(K):
                mdl.addConstr(
                    w[i, j, t, k] <= d_floors[k] * delta[i, j, t, k],
                    name=f"flow_cap_{i}_{j}_{t}_{k}",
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

        # ---- 充电成本（与主模型一致）：能量守恒由网络结构保证，电费按行驶弧耗电计 ----
        driving_energy = gp.quicksum(
            ENERGY_PER_PERIOD
            * (self.tsen.arcs[aid].time_end - self.tsen.arcs[aid].time_start)
            * x[aid]
            for aid in self.tsen.service_arcs + self.tsen.rebalance_arcs
        )
        charge_cost = DAYS_PER_STAGE * ELECTRICITY_COST * driving_energy

        current_operating_profit = DAYS_PER_STAGE * (revenue - move_cost) - charge_cost

        interest_paid = self._add_financing(mdl, total_lease_cost, relaxation=True)
        mdl.addConstr(
            self.initial_budget + current_operating_profit - total_lease_cost - interest_paid >= 0,
            name="end_budget_non_negative",
        )

        mdl.setObjective(current_operating_profit - total_lease_cost - interest_paid, GRB.MAXIMIZE)

        # -------------------- 求解 --------------------
        mdl.optimize()
        if mdl.status == GRB.INFEASIBLE:
            mdl.computeIIS()
            _write_infeasible_iis(mdl, self.stage)
        if mdl.SolCount == 0:
            mdl.dispose()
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
            # 归一化口径（公式14'）
            wom_post_val = (1.0 - WOM_DECAY_RATE) * wom + (
                LAMBDA_1 * served_val - LAMBDA_2 * unmet_val
            ) / kappa
            if not WOM_FEEDBACK_ENABLED:
                wom_post_val = 0.0
            result = {
                **wom_model_profile(),
                'profit': float(mdl.ObjVal),
                **self._funding_fields(total_lease_cost.getValue(), current_operating_profit.getValue()),
                'served': served_val,
                'unmet': unmet_val,
                'wom_post': wom_post_val,
            }
            mdl.dispose()
            return result
        obj = float(mdl.ObjVal)
        mdl.dispose()
        return obj
