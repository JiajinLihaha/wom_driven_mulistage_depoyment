"""
Gurobi stage-1 MILP with nonlinear reconstruction.
==================================================
Implements two linearization blocks from `非线性化重构.md`:
1. Utility-demand log relation linearization (theta/lambda + tangent envelope)
2. Price-flow bilinear term linearization (binary expansion + z = p*y)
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
    GUROBI_TIME_LIMIT,
    UTILITY_ALPHA_TC,
    UTILITY_BETA_MT,
    DEMAND_SIGMA,
    BPS_POINTS,
    FLOOR_EPSILON,
    MIP_GAP,
)
from network import TSEN

ODKey = Tuple[int, int, int]  # (origin, dest, time)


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
        if v < 0:
            # Fallback: evenly spaced if DP fails unexpectedly.
            fallback = np.linspace(0.01, 1.00, num_points)
            return fallback.tolist(), np.log(fallback).tolist()
        selected.append(v)
        m -= 1
    selected.append(0)
    selected = sorted(set(selected))

    points_x = [float(u_grid[idx]) for idx in selected]
    points_y = [float(np.log(x)) for x in points_x]
    return points_x, points_y


class StageOptimizer:
    """Single-stage MILP optimizer with nonlinear reconstruction."""

    def __init__(self, tsen: TSEN, stage: int, initial_budget: float):
        self.tsen = tsen
        self.stage = stage
        self.initial_budget = float(initial_budget)
        if self.initial_budget < 0:
            raise ValueError("Initial budget must be non-negative.")
        if C_V <= 0:
            raise ValueError("C_V must be positive to bound fleet size by budget.")
        self.fleet_upper_bound = int(math.floor(self.initial_budget / C_V))

    def solve(self, od_upper: np.ndarray) -> dict | None:
        """
        Solve first-stage operation profit maximization.

        Args:
            od_upper: exogenous OD upper bound matrix OD[i,j,t], shape (N,N,T)
        Returns:
            Dict with solution arrays and objective, or None if no feasible solution.
        """
        points_x, points_y = bps_points(BPS_POINTS)
        m_points = len(points_x)

        mdl = gp.Model(f"Stage_{self.stage}_MILP")
        mdl.setParam("OutputFlag", 0)
        mdl.setParam("TimeLimit", GUROBI_TIME_LIMIT)
        mdl.setParam("MIPGap", MIP_GAP)
        mdl.setParam("MIPFocus", 1)

        # -------------------- Index preparation --------------------
        service_arc_by_key: Dict[ODKey, int] = {}
        for aid in self.tsen.service_arcs:
            a = self.tsen.arcs[aid]
            service_arc_by_key[(a.origin, a.dest, a.time_start)] = aid

        active_keys: list[ODKey] = []
        od_cap: Dict[ODKey, float] = {}
        od_cap_int: Dict[ODKey, int] = {}
        tau_by_key: Dict[ODKey, float] = {}

        for key, aid in service_arc_by_key.items():
            i, j, t = key
            cap = max(0.0, float(od_upper[i, j, t]))
            if cap <= 1e-9:
                continue
            active_keys.append(key)
            od_cap[key] = cap
            od_cap_int[key] = int(math.ceil(cap))
            tau_by_key[key] = float(self.tsen.tau[i, j])

        active_set = set(active_keys)

        # -------------------- Variables --------------------
        fleet_size = mdl.addVar(
            vtype=GRB.INTEGER,
            lb=0,
            ub=self.fleet_upper_bound,
            name=f"fleet_size_{self.stage}",
        )

        # Arc flow variables.
        x = {
            arc.id: mdl.addVar(
                vtype=GRB.INTEGER,
                lb=0,
                ub=self.fleet_upper_bound,
                name=f"x_{arc.id}",
            )
            for arc in self.tsen.arcs
        }

        # Demand-price variables on active OD keys.
        p = {}
        od = {}
        od_floor = {}
        for i, j, t in active_keys:
            p[i, j, t] = mdl.addVar(
                vtype=GRB.CONTINUOUS,
                lb=P_MIN,
                ub=P_MAX,
                name=f"p_{i}_{j}_{t}",
            )
            od[i, j, t] = mdl.addVar(
                vtype=GRB.CONTINUOUS,
                lb=0.0,
                ub=od_cap[(i, j, t)],
                name=f"od_{i}_{j}_{t}",
            )
            od_floor[i, j, t] = mdl.addVar(
                vtype=GRB.INTEGER,
                lb=0,
                ub=od_cap_int[(i, j, t)],
                name=f"od_floor_{i}_{j}_{t}",
            )

        # Utility piecewise linearization vars.
        theta = {}
        lamda = {}
        for i, j, t in active_keys:
            for m in range(m_points):
                theta[i, j, t, m] = mdl.addVar(
                    vtype=GRB.CONTINUOUS, lb=0.0, name=f"theta_{i}_{j}_{t}_{m}"
                )
            for m in range(m_points - 1):
                lamda[i, j, t, m] = mdl.addVar(
                    vtype=GRB.BINARY, name=f"lambda_{i}_{j}_{t}_{m}"
                )

        # Binary decomposition vars for x_M and z = p * y.
        bit_weights: Dict[Tuple[int, int, int, int], int] = {}
        bit_index_by_key: Dict[ODKey, list[Tuple[int, int, int, int]]] = {}
        for i, j, t in active_keys:
            ub_int = od_cap_int[(i, j, t)]
            n = int(math.floor(math.log2(ub_int + 1)))
            weights = [2**k for k in range(n)]
            last_weight = ub_int - 2**n + 1
            if last_weight > 0:
                weights.append(last_weight)

            bit_ids = []
            for k, w in enumerate(weights):
                idx = (i, j, t, k)
                bit_weights[idx] = int(w)
                bit_ids.append(idx)
            bit_index_by_key[(i, j, t)] = bit_ids

        y = mdl.addVars(list(bit_weights.keys()), vtype=GRB.BINARY, name="y")
        z = mdl.addVars(
            list(bit_weights.keys()),
            vtype=GRB.CONTINUOUS,
            lb=0.0,
            name="z",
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

        # Demand floor linkage and utility linearization.
        for i, j, t in active_keys:
            key = (i, j, t)
            aid = service_arc_by_key[key]
            ratio_expr = od[key] / od_cap[key]

            # TC = p*tau, MT = tau, V = a*TC + b*MT.
            tc_expr = p[key] * tau_by_key[key]
            mt_const = tau_by_key[key]
            utility_expr = UTILITY_ALPHA_TC * tc_expr + UTILITY_BETA_MT * mt_const
            log_ratio_expr = -DEMAND_SIGMA * utility_expr

            # Tangent upper-envelope constraints.
            for m in range(m_points):
                mdl.addConstr(
                    log_ratio_expr
                    <= ratio_expr / points_x[m] + points_y[m] - 1.0,
                    name=f"tangent_{i}_{j}_{t}_{m}",
                )

            # Piecewise interpolation + SOS2 adjacency logic.
            mdl.addConstr(
                gp.quicksum(theta[i, j, t, m] * points_y[m] for m in range(m_points))
                <= log_ratio_expr,
                name=f"theta_y_{i}_{j}_{t}",
            )
            mdl.addConstr(
                gp.quicksum(theta[i, j, t, m] * points_x[m] for m in range(m_points))
                == ratio_expr,
                name=f"theta_x_{i}_{j}_{t}",
            )
            mdl.addConstr(
                gp.quicksum(theta[i, j, t, m] for m in range(m_points)) == 1.0,
                name=f"theta_sum_{i}_{j}_{t}",
            )
            mdl.addConstr(
                gp.quicksum(lamda[i, j, t, m] for m in range(m_points - 1)) == 1,
                name=f"lambda_sum_{i}_{j}_{t}",
            )
            mdl.addConstr(
                theta[i, j, t, 0] <= lamda[i, j, t, 0],
                name=f"theta_head_{i}_{j}_{t}",
            )
            for m in range(1, m_points - 1):
                mdl.addConstr(
                    theta[i, j, t, m] <= lamda[i, j, t, m - 1] + lamda[i, j, t, m],
                    name=f"theta_mid_{i}_{j}_{t}_{m}",
                )
            mdl.addConstr(
                theta[i, j, t, m_points - 1] <= lamda[i, j, t, m_points - 2],
                name=f"theta_tail_{i}_{j}_{t}",
            )

            # Demand integerization linkage.
            mdl.addConstr(od_floor[key] <= od[key], name=f"od_floor_lb_{i}_{j}_{t}")
            mdl.addConstr(
                od[key] <= od_floor[key] + 1.0 - FLOOR_EPSILON,
                name=f"od_floor_ub_{i}_{j}_{t}",
            )
            mdl.addConstr(x[aid] <= od_floor[key], name=f"service_dem_{aid}")

        # x_M binary decomposition and z = p*y big-M linearization.
        for i, j, t in active_keys:
            key = (i, j, t)
            aid = service_arc_by_key[key]
            bit_ids = bit_index_by_key[key]

            mdl.addConstr(
                x[aid] == gp.quicksum(bit_weights[idx] * y[idx] for idx in bit_ids),
                name=f"x_decomp_{i}_{j}_{t}",
            )

            for idx in bit_ids:
                mdl.addConstr(z[idx] >= P_MIN * y[idx], name=f"z_lb_{idx}")
                mdl.addConstr(z[idx] <= P_MAX * y[idx], name=f"z_ub_{idx}")
                mdl.addConstr(z[idx] <= p[key], name=f"z_pr_{idx}")
                mdl.addConstr(
                    z[idx] >= p[key] + P_MAX * (y[idx] - 1.0),
                    name=f"z_link_{idx}",
                )

        # -------------------- Objective --------------------
        revenue = gp.quicksum(
            tau_by_key[key]
            * gp.quicksum(bit_weights[idx] * z[idx] for idx in bit_index_by_key[key])
            for key in active_keys
        )
        move_cost = gp.quicksum(
            C_A * x[aid] for aid in (self.tsen.service_arcs + self.tsen.rebalance_arcs)
        )
        fleet_cost = C_V * fleet_size

        mdl.setObjective(revenue - move_cost - fleet_cost, GRB.MAXIMIZE)

        # -------------------- Solve --------------------
        mdl.optimize()
        if mdl.SolCount == 0:
            return None

        # -------------------- Extract solution --------------------
        flows = {aid: x[aid].X for aid in x}
        prices = np.full_like(od_upper, P_MIN, dtype=float)
        od_sol = np.zeros_like(od_upper, dtype=float)
        od_floor_sol = np.zeros_like(od_upper, dtype=float)

        for i, j, t in active_keys:
            prices[i, j, t] = p[i, j, t].X
            od_sol[i, j, t] = od[i, j, t].X
            od_floor_sol[i, j, t] = od_floor[i, j, t].X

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

        return {
            "flows": flows,
            "prices": prices,
            "od": od_sol,
            "od_floor": od_floor_sol,
            "objective": float(mdl.ObjVal),
            "status": status_text,
            "mip_gap": mip_gap,
            "fleet_size": optimal_fleet_size,
            "budget_cap": self.initial_budget,
            "fleet_upper_bound": self.fleet_upper_bound,
            "solve_time_sec": solve_time_sec,
            "active_od_count": len(active_keys),
        }
