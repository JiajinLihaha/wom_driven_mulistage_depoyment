"""Forward evaluation of the frozen G5 policy under an unanticipated demand shock.

Create one Engine per worker process. The process must not have imported the
project-root optimizers. A step uses 1-based quarters and multiplier 1 + error.
Only the realized result advances the financial account and both reputations.
"""
from __future__ import annotations

import hashlib
import importlib
import math
import os
from pathlib import Path
import pickle
import sys

import numpy as np


BATCH = "vfs261204_w85_q1_gap_stop0p5"
DEFAULT_SOURCE = Path(__file__).resolve().parent / "ParaTestResult" / BATCH
CREDIT_LIMIT = 30_000_000.0
# The forecast solver returns a floating-point linear expression evaluated
# before integer rounding. Never allow a different vehicle count or use that
# expression to post the actual rent. Five fen is only a diagnostic tolerance.
FORECAST_RENT_TOL_YUAN = 0.05
POLICY_SHA256 = "cffe7c3708df6c1ec6b233e37f106044edfefb24f0d7d339cf3e439e7777710b"
DATA_SHA256 = "17bdefdb7caa00d2242821b66b9a483fa9ef7d7b3d22761cdf8452614dafdc44"
_SOURCES = {
    "adp_trainer": "4aafeaf1bee0ad0d01158b1e6675e515724b2a66b3321b0154ced8ebc4d943f2",
    "config": "01de9b613d75953cabdaf383614cc115a11964bf5d1dcb0589df9e8ec660e863",
    "demand": "b1d58ed9210ebf8b027078a690c8377ff64f43ff7eed32ca730a02efa504093d",
    "funding": "106c2102252261741c225bcbf28625eeeed89d2fadec9bc558f50f3b209b30f4",
    "model": "c6de1a91880a48f31531dded84c8bf4812a4b8918f6b9a58ceb9b00ca34e1620",
    "network": "575659edc52e754020bf3bce21243d91309e3a9b9fdb1ac47082d2b513496ee1",
    "value_function": "5fbe074a095e1ba103704ba4172e0358759ce8a072cf2b819774329d0b103f63",
}


def _verified(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Frozen G5 input hash mismatch: {path}")
    return data


def _load_frozen(root, threads):
    """Use the exact checkpoint, module versions and Chengdu input of G5."""
    code = root / "c"
    checkpoint = _verified(root / "g5/adp_best_policy.pkl", POLICY_SHA256)
    data_path = code / "data/real_data.npz"
    _verified(data_path, DATA_SHA256)
    for name, digest in _SOURCES.items():
        path = code / (name + ".py")
        _verified(path, digest)
        if name in sys.modules and Path(sys.modules[name].__file__).resolve() != path:
            raise RuntimeError(f"Wrong {name} already imported. Use a fresh worker process.")

    os.environ.update(AEV_VFA_VARIANT="single_demand", ADP_WOM_FEEDBACK_ENABLED="1",
                      ADP_CREDIT_LIMIT="30000000", P_O="10", ADP_GUROBI_THREADS=str(threads))
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(code))
    try:
        trainer = importlib.import_module("adp_trainer")
        config = importlib.import_module("config")
        for name in _SOURCES:
            if Path(sys.modules[name].__file__).resolve() != code / (name + ".py"):
                raise RuntimeError(f"Frozen G5 imports shadowed by {name}")
        policy = pickle.loads(checkpoint)
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = old_bytecode

    config.validate_vfa_model_profile(policy)
    identity = policy["experiment_identity"]
    if (identity["batch_id"] != BATCH or identity["scenario"]["group"] != 5
            or identity["data_sha256"] != DATA_SHA256
            or policy["iteration"] != 6 or policy["phase_label"] != "train"
            or policy["credit_limit"] != CREDIT_LIMIT or policy["p_o"] != 10
            or policy["financing"]["funding_timing_version"] != "lease_upfront_no_interest_v1"
            or config.GUROBI_THREADS != threads):
        raise ValueError("Incompatible selected policy or G5 worker configuration")
    for key, value in identity["configuration"].items():
        if key != "GUROBI_THREADS" and getattr(config, key) != value:
            raise ValueError(f"Frozen G5 config mismatch in {key}")
    return trainer, config, policy, data_path


def _locked_optimizer(base):
    """Hook the existing MILP after creation of both lease variables, before solve."""
    class LockedLeases(base):
        def __init__(self, *, r_new, r_cont, **kwargs):
            super().__init__(**kwargs)
            self.locked = {"r_new": r_new, "r_cont": r_cont}

        def _add_financing(self, mdl, total_lease_cost, *, relaxation=False):
            if relaxation:
                raise ValueError("Realized operations require the original MILP")
            mdl.update()
            for name, value in self.locked.items():
                var = mdl.getVarByName(name)
                if var is None or not var.LB <= value <= var.UB:
                    raise ValueError(f"Invalid locked lease {name}={value}")
                var.LB = var.UB = value
            return super()._add_financing(mdl, total_lease_cost, relaxation=False)

    return LockedLeases


def _check_solve(result, quarter, phase):
    if result is None:
        raise RuntimeError(f"Q{quarter} {phase}: no feasible incumbent")
    gap = float(result["mip_gap"])
    if result["status"] != "OPTIMAL" or not 0 <= gap <= 0.00500001:
        raise RuntimeError(f"Q{quarter} {phase}: {result['status']}, MIP gap {gap}")


class Engine:
    def __init__(self, threads=6, source_root=None):
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
            raise ValueError("Expected a positive thread count")
        root = DEFAULT_SOURCE if source_root is None else Path(source_root).resolve()
        trainer, config, policy, data_path = _load_frozen(root, threads)
        self.trainer = trainer
        self.config = config
        self.locked_optimizer = _locked_optimizer(trainer.StageOptimizer)
        self.curves = tuple(policy["state"]["family_vfs"])
        # These are the actual coefficients used in the selected forward pass.
        # The Demand term already includes gamma; do not discount a second time.
        self.coefficients = tuple(float(rec.wom_marginal_value) for rec in policy["stage_records"])
        if (len(self.curves) != 12 or self.curves[-1] is not None
                or len(self.coefficients) != 12 or self.coefficients[-1] != 0
                or not all(math.isfinite(x) and x > 0 for x in self.coefficients[:-1])):
            raise ValueError("Unexpected selected G5 stage policy")
        for curve in self.curves[:-1]:
            config.validate_vfa_model_profile(vars(curve))
            if curve.n_bins != 1 or curve.wom_bin_edges:
                raise ValueError("Expected a single fleet-value curve per stage")

        with np.load(data_path, allow_pickle=False) as data:
            self.network = trainer.TSEN(data["tau"])
            dm = trainer.DemandModel(data)
        self.forecasts = []
        for stage in range(12):
            dm.compute_bass_diffusion(stage)
            potential = dm.UN.copy()
            potential.flags.writeable = False
            self.forecasts.append(potential)
        arcs = self.network.arcs
        self.service_index = tuple(np.array([getattr(arcs[a], field) for a in self.network.service_arcs])
                                   for field in ("origin", "dest", "time_start"))
        self.source_arcs = sorted(self.network.source_arcs, key=lambda aid: arcs[aid].dest)
        self.sink_arcs = sorted(self.network.sink_arcs, key=lambda aid: arcs[aid].origin)

    @staticmethod
    def initial_state():
        return {"completed_quarter": 0, "fleet_size": 0, "wom": 0.0, "wom_o": 0.0,
                "cash": 0.0, "remaining_credit": CREDIT_LIMIT, "outstanding_principal": 0.0}

    def _summarize(self, result, potential):
        """Keep observed prices distinct from the original model's default matrix fill."""
        network = self.network
        flows = np.fromiter((result["flows"][a] for a in range(len(network.arcs))), dtype=float)
        served_by_cell = flows[network.service_arcs]
        prices = result["prices"]
        active = potential[self.service_index] > self.trainer.StageOptimizer.OD_ACTIVE_THRESHOLD
        mask = np.zeros(potential.shape, dtype=bool)
        mask[self.service_index] = active & (result["fleet_size"] > 0)
        demand = float(result["od"].sum())
        served = float(result["total_served"])
        balance = float(np.max(np.abs(flows[self.source_arcs] - flows[self.sink_arcs])))
        if (balance > 1e-4 or abs(flows[self.source_arcs].sum() - result["fleet_size"]) > 1e-4
                or abs(served_by_cell.sum() - served) > 1e-4
                or abs(demand - served - result["total_unmet"]) > 1e-4
                or active.sum() != result["active_od_count"]):
            raise ValueError("Inconsistent OD demand, service or regional vehicle balance")
        scalar_keys = (
            "fleet_size", "r_new", "r_cont", "total_lease_cost", "current_profit",
            "operating_profit_before_lease", "total_served", "total_unmet", "kappa",
            "comp_demand_total", "active_od_count", "wom_post", "wom_o_post", "status",
            "mip_gap", "solve_time_sec", "objective", "obj_bound", "absolute_gap",
            "objective_offset", "mip_gap_basis",
        )
        fields = {k: result[k] for k in scalar_keys}
        fields.update(
            potential_total=float(potential.sum()), total_demand=demand,
            service_rate=served / demand if demand else None,
            avg_price=float(prices[self.service_index] @ served_by_cell) / served if served > 1e-9 else 0.0,
            regional_max_gap_vehicles=balance,
        )
        return fields, {"prices": prices, "od": result["od"], "flows": flows,
                        "price_mask": mask, "potential": potential}

    def step(self, quarter, state, factor):
        """Solve the plan and the realized recourse, returning row, arrays, next state."""
        if quarter not in range(1, 13) or state["completed_quarter"] != quarter - 1:
            raise ValueError("Quarters must be 1..12 and start from the previous realized state")
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError("Demand multiplier must be finite and positive")
        stage = quarter - 1
        account = self.trainer.FundingAccount.from_state(
            cash=state["cash"], remaining_credit=state["remaining_credit"],
            outstanding_principal=state["outstanding_principal"])
        if abs(account.credit_limit_total - CREDIT_LIMIT) > 1e-4:
            raise ValueError("Account no longer reconciles to initial credit limit")
        init = dict(tsen=self.network, stage=stage, initial_budget=account.available_budget,
                    prev_fleet=state["fleet_size"], **account.optimizer_kwargs)
        inputs = dict(wom=state["wom"], wom_o=state["wom_o"], stage_vf=self.curves[stage],
                      gamma=self.config.GAMMA, wom_marginal_value=self.coefficients[stage])
        forecast = self.forecasts[stage]
        plan = self.trainer.StageOptimizer(**init).solve(od_upper=forecast, **inputs)
        _check_solve(plan, quarter, "forecast")

        # Commit the opening contracts before revealing the market realization.
        # Both MILPs use the same opening balances: each already contains rent.
        # The frozen account posts the two cash events ONCE, using actual operations.
        leases = {key: plan[key] for key in ("r_new", "r_cont")}
        committed_rent = (self.config.DAYS_PER_STAGE * self.config.C_LEASE_BASE
                          * (leases["r_new"] + self.config.LEASE_RENEWAL_RATE * leases["r_cont"]))
        if abs(plan["total_lease_cost"] - committed_rent) > FORECAST_RENT_TOL_YUAN:
            raise ValueError("Forecast rent disagrees with the integer contracts")
        opening_draw = max(committed_rent - account.cash, 0.0)
        if opening_draw > account.remaining_credit + 1e-4:
            raise ValueError("Planned rent exceeds the opening budget")
        realized = forecast * factor
        actual = self.locked_optimizer(**leases, **init).solve(
            od_upper=realized, fixed_fleet=plan["fleet_size"], **inputs)
        _check_solve(actual, quarter, "actual")
        if (any(actual[key] != plan[key] for key in ("r_new", "r_cont", "fleet_size"))
                or abs(actual["total_lease_cost"] - committed_rent) > 1e-4):
            raise ValueError("Realized operations changed the committed lease")

        adp = self.trainer.ADPTrainer
        event = adp._settle_stage_result(account, actual, stage)
        if (abs(event.lease_draw - opening_draw) > 1e-4
                or abs(account.available_budget - init["initial_budget"] - event.profit) > 1e-4):
            raise ValueError("Upfront rent or realized profit failed reconciliation")
        planned_fields, planned_arrays = self._summarize(plan, forecast)
        fields, actual_arrays = self._summarize(actual, realized)
        row = {
            "quarter": quarter, "factor": float(factor), "prev_fleet": state["fleet_size"],
            "wom_pre": state["wom"], "wom_o_pre": state["wom_o"], "budget": init["initial_budget"],
            "wom_marginal_value": self.coefficients[stage], "cumulative_draw": account.total_draw,
            **{"forecast_" + k: v for k, v in planned_fields.items()}, **fields,
            **adp._funding_event_fields(account, event),
        }
        row = {k: v.item() if isinstance(v, np.generic) else v for k, v in row.items()}
        arrays = {**{"forecast_" + k: v for k, v in planned_arrays.items()},
                  **{"actual_" + k: v for k, v in actual_arrays.items()}}
        next_state = {
            "completed_quarter": quarter, "fleet_size": row["fleet_size"],
            "wom": row["wom_post"], "wom_o": row["wom_o_post"],
            "cash": account.cash, "remaining_credit": account.remaining_credit,
            "outstanding_principal": account.outstanding_principal,
        }
        return row, arrays, next_state
