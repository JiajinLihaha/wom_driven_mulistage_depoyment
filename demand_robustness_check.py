"""Read-only checks for Chengdu demand robustness (50 or 100 draws per level).

Run `python demand_robustness_check.py BATCH` after completion.  With --partial,
only completed path.json files are checked.  Does not import the solver.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random


# Independent reference values from G5 train 6, vfs261204_w85_q1_gap_stop0p5.
# The reward coefficients in stage_records already include the discount.
REWARD = (
    204759.58294914293, 371509.6724156347, 550548.521460172, 722820.740412323,
    899690.7606929211, 1061798.3741911754, 1235765.4731977617, 1388419.1140134567,
    1568317.1804237368, 1746417.6776495893, 1911089.6109937383, 0.0,
)
KAPPA = (4948, 11083, 17522, 24226, 31363, 38924, 46894, 55249, 63957, 72979, 82265, 91763)
CREDIT = 30_000_000.0


def check_path(rows: list[dict]) -> None:
    """Rebuild the lease, demand, reputation and actual financial ledgers."""
    if len(rows) != 12:
        raise ValueError(f"Expected 12 quarters, got {len(rows)}")
    path_id = rows[0].get("path_id")
    cash = drawn = profit_sum = own = rival = 0.0
    inherited = 0
    for q, row in enumerate(rows, 1):
        context = f"{path_id} Q{q}"

        def require(condition, explanation):
            if not condition:
                raise ValueError(f"{context}: {explanation}")

        def number(key):
            v = row.get(key)
            require(isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v),
                    f"invalid or missing {key}={v!r}")
            return v

        def match(key, expected, tol=1e-3):
            value = number(key)
            require(abs(value - expected) <= tol, f"{key}={value}, expected {expected}")

        def count(key):
            val = number(key)
            require(val >= -1e-5 and abs(val - round(val)) <= 1e-4, f"bad count {key}={val}")
            return round(val)

        require(bool(path_id) and row.get("path_id") == path_id, "inconsistent path_id")
        match("quarter", q, 0)
        factor = number("factor")
        require(0.7 - 1e-12 <= factor <= 1.3 + 1e-12, f"bad demand factor {factor}")
        match("wom_marginal_value", REWARD[q - 1], 1e-6)
        match("wom_pre", own, 1e-7)
        match("wom_o_pre", rival, 1e-7)
        if "prev_fleet" in row:
            match("prev_fleet", inherited, 0)
        if "forecast_potential_total" in row:
            match("potential_total", factor * number("forecast_potential_total"), 1e-6)
        match("cash_before", cash)
        match("remaining_credit_before", CREDIT - drawn)
        match("outstanding_principal_before", drawn)
        budget = cash + CREDIT - drawn
        match("budget", budget)

        fleet, new, renewed = (count(k) for k in ("fleet_size", "r_new", "r_cont"))
        require(fleet == new + renewed and renewed <= inherited, "invalid lease composition")
        require(fleet <= inherited + 800 and (q != 1 or fleet >= 1), f"bad fleet {fleet}")
        for k in ("fleet_size", "r_new", "r_cont"):
            match("forecast_" + k, row[k], 0)
        lease = 90 * (300 * new + 240 * renewed)
        require(lease <= budget + 1e-3, "insufficient funds for upfront lease")
        match("forecast_kappa", KAPPA[q - 1], 0)
        if factor == 1.0:
            match("kappa", KAPPA[q - 1], 0)

        for p in ("forecast_", ""):
            require(row.get(p + "status") == "OPTIMAL", f"{p}status={row.get(p + 'status')}")
            gap = number(p + "mip_gap")
            require(0 <= gap <= 0.005 + 1e-8, f"{p}mip_gap={gap}")
            require(number(p + "solve_time_sec") >= 0, f"negative {p}runtime")
            # Contract counts must match exactly. The unposted forecast cost
            # is a linear expression of near-integer solver values.
            match(p + "total_lease_cost", lease, 0.05 if p else 1e-4)
            match(p + "regional_max_gap_vehicles", 0, 1e-4)
            profit = number(p + "current_profit")
            require(budget + profit >= -1e-3, f"{p}negative end budget")
            objective = number(p + "objective")
            if p + "obj_bound" in row:
                difference = number(p + "obj_bound") - objective
                match(p + "absolute_gap", max(0.0, difference))
            if q == 12:
                match(p + "objective", profit, 0.01)
            d, served, unmet, comp, kappa = (
                count(p + k) for k in
                ("total_demand", "total_served", "total_unmet", "comp_demand_total", "kappa")
            )
            require(served + unmet == d and d + comp <= kappa and kappa > 0,
                    f"{p}demand mismatch: served={served}, unmet={unmet}, demand={d}, "
                    f"competitor={comp}, kappa={kappa}")
            if d:
                match(p + "service_rate", served / d, 1e-6)
                require(fleet > 0, f"{p}demand with zero fleet")
            else:
                require(row.get(p + "service_rate") is None, f"{p}zero-demand service rate")
            if served:
                avg = number(p + "avg_price")
                require(6 - 1e-5 <= avg <= 20 + 1e-5, f"{p}avg_price={avg}")
            feedback = (3 * served - 17 * unmet) / kappa
            match(p + "wom_post", 0.9 * own + feedback, 3e-6)
            match(p + "wom_o_post", 0.9 * rival + (comp + unmet) / kappa, 3e-6)
            if d and 20 * served != 17 * d and abs(feedback) > 3e-6:
                require((row[p + "wom_post"] > 0.9 * own) == (20 * served > 17 * d),
                        f"{p}feedback sign at the 85% threshold")

        # The first optimization has no account entry. Only actual operations settle.
        operating = row["current_profit"] + lease
        upfront = max(lease - cash, 0.0)
        after_lease = max(cash - lease, 0.0)
        top_up = max(-after_lease - operating, 0.0)
        cash = max(after_lease + operating, 0.0)
        drawn += upfront + top_up
        profit_sum += row["current_profit"]
        require(drawn <= CREDIT + 1e-3, "credit limit exceeded")
        match("operating_profit_before_lease", operating)
        match("lease_draw", upfront)
        match("cash_after_lease", after_lease)
        match("operating_draw", top_up)
        match("credit_draw", upfront + top_up)
        match("cumulative_draw", drawn)
        match("outstanding_principal_after", drawn)
        match("remaining_credit_after", CREDIT - drawn)
        match("cash_after", cash)
        match("cash_after", profit_sum + drawn)
        for k in ("interest_paid", "loan_annual_interest_rate", "cumulative_interest_paid"):
            if k in row:
                match(k, 0, 0)
        own, rival = row["wom_post"], row["wom_o_post"]
        inherited = fleet


def _reference_paths(replications: int = 100):
    """Reconstruct the common random numbers independently of the launcher."""
    if replications not in (50, 100):
        raise ValueError("Expected 50 or 100 random paths per level")
    yield "base", "base", 0, [1.0] * 12
    rng = random.Random(20261213)
    for rep in range(1, replications + 1):
        errors = [rng.uniform(-1, 1) for _ in range(12)]
        for level in (5, 10, 20, 30):
            scenario = f"R{level:02d}"
            yield f"{scenario}_{rep:02d}", scenario, rep, [1 + level / 100 * z for z in errors]
    for q in (2, 6, 10):
        for sign, value in (("p", 1.3), ("m", 0.7)):
            key = f"S{q:02d}{sign}"
            factors = [1.0] * 12
            factors[q - 1] = value
            yield key, key, 0, factors


class _Matrices:
    """Independently replay the Bass series, price choices, network and accounting.

    Arc order matches the frozen 10-zone network. All trips take one charging
    period. A regular node is 64*i+t and its post-trip node has offset 640.
    """

    def __init__(self, data_path):
        import numpy as np

        digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
        if digest != "17bdefdb7caa00d2242821b66b9a483fa9ef7d7b3d22761cdf8452614dafdc44":
            raise ValueError(f"Unexpected demand data hash: {digest}")
        with np.load(data_path, allow_pickle=False) as source:
            tau, market = source["tau"].astype(int), source["M"].astype(float)
        self.forecasts = []
        n = np.zeros_like(market)
        for _ in range(12):
            ratio = np.divide(n, market, out=np.zeros_like(n), where=market > 0)
            n = n + (0.02 + 0.10 * ratio) * (market - n)
            self.forecasts.append(n)

        arcs = [(1280, i * 64) for i in range(10)] + [(i * 64 + 63, 1280) for i in range(10)]
        service, charged = [], set()
        for i, j in zip(*np.nonzero(tau)):
            for t in range(63 - tau[i, j]):
                node = j * 64 + t + tau[i, j]
                service.append((len(arcs), i, j, t))
                arcs.extend([(i * 64 + t, 640 + node)] * 2)
                if node not in charged:
                    arcs.append((640 + node, node + 1))
                    charged.add(node)
        arcs.extend((i * 64 + t, i * 64 + t + 1) for i in range(10) for t in range(63))
        self.start, self.end = np.array(arcs).T
        aid, i, j, t = np.array(service).T
        self.service, self.keys, self.travel = aid, (i, j, t), tau[i, j]
        self.valid = np.zeros_like(market, dtype=bool)
        self.valid[self.keys] = True

    def check(self, data, row, actual):
        import numpy as np

        p = "" if actual else "forecast_"
        m = "actual_" if actual else "forecast_"
        context = f"{row['path_id']} Q{row['quarter']} {m}"

        def require(ok, name):
            if not ok:
                raise ValueError(context + name)

        def compare(key, expected, tol=1e-4):
            value = row[p + key]
            require(abs(expected - value) <= tol, f"{key}={value}, expected {expected}")

        n = self.forecasts[row["quarter"] - 1] * (row["factor"] if actual else 1.0)
        prices, od, flows, mask, potential = (
            data[m + k] for k in ("prices", "od", "flows", "price_mask", "potential")
        )
        require(all(a.shape == n.shape for a in (prices, od, mask, potential)), "OD dimensions")
        require(np.allclose(potential, n, rtol=0, atol=1e-10), "potential demand")
        active = self.valid & (n > 0.5)
        if p + "active_od_count" in row:
            compare("active_od_count", active.sum(), 0)
        compare("kappa", math.floor(sum(n[active].tolist())), 0)
        fleet = row[p + "fleet_size"]
        require(np.array_equal(mask, active & (fleet > 0)), "price mask")
        chosen = prices[mask]
        require(np.isin(chosen, np.arange(6, 21)).all(), "price levels")
        require(np.all(od[~mask] == 0), "unpriced demand")
        if fleet:
            travel = self.travel[active[self.keys]]
            our = -0.18 * chosen * travel + 0.1 * row["wom_pre"] - 0.09 * travel
            other = -0.18 * 10 * travel + 0.1 * row["wom_o_pre"] - 0.09 * travel
            probability = np.clip(1 / (1 + np.exp(-(our - other))), 0.01, 0.99)
            require(np.array_equal(od[mask], np.floor(n[mask] * probability)), "MNL demand")
            comp = np.floor(n[mask] * (1 - probability)).sum()
        else:
            comp = np.floor(n[active]).sum()
        compare("comp_demand_total", comp)
        compare("total_demand", od.sum())

        require(flows.shape == self.start.shape and np.isfinite(flows).all(), "flows")
        require((flows >= -1e-5).all() and (abs(flows - flows.round()) <= 2e-5).all(), "integrality")
        require(abs(flows[:10].sum() - fleet) <= 1e-4, "fleet source")
        require(abs(flows[:10] - flows[10:20]).max() <= 1e-4, "regional balance")
        balances = np.bincount(self.end, flows) - np.bincount(self.start, flows)
        require(abs(balances).max() <= 1e-4, "node balance")
        passengers, empty = flows[self.service], flows[self.service + 1]
        require((passengers <= od[self.keys] + 2e-5).all(), "service capacity")
        compare("total_served", passengers.sum())
        if passengers.sum() > 1e-6:
            compare("avg_price", (prices[self.keys] * passengers).sum() / passengers.sum())
        revenue = (prices[self.keys] * self.travel * passengers).sum()
        rebalancing = 6 * (empty * self.travel).sum()
        electricity = 1.55 * 1.15 * ((passengers + empty) * self.travel).sum()
        compare("current_profit", 90 * (revenue - rebalancing - electricity)
                - row[p + "total_lease_cost"], 0.05)


def check_batch(batch: Path, *, partial: bool = False, matrices: bool = False) -> dict:
    """Check planned identifiers and shocks, and require a full batch by default."""
    plan = json.loads((batch / "plan.json").read_text(encoding="utf-8-sig"))
    # Both plans contain one baseline and six pulse shocks. Draws 1..50
    # have identical IDs and factors in both plans.
    replications = {207: 50, 407: 100}.get(len(plan))
    if replications is None:
        raise ValueError(f"Expected 207 or 407 paths in plan.json, got {len(plan)}")
    expected = {k: (s, rep, f) for k, s, rep, f in _reference_paths(replications)}
    items = {item["path_id"]: item for item in plan}
    if len(items) != len(plan) or items.keys() != expected.keys():
        raise ValueError("Unexpected, missing or repeated IDs in plan.json")
    files = {f.parent.name: f for f in (batch / "paths").glob("*/path.json")}
    if files.keys() - expected.keys():
        raise ValueError(f"Unexpected path files: {sorted(files.keys() - expected.keys())}")
    missing = expected.keys() - files.keys()
    if missing and not partial:
        raise ValueError(f"Missing {len(missing)} paths including {sorted(missing)[:5]}")
    if matrices:
        import numpy as np

        audit = _Matrices(batch / "source" / "c" / "data" / "real_data.npz")
    for key, (scenario, rep, factors) in expected.items():
        item = items[key]
        if (item["scenario"], item["replicate"]) != (scenario, rep) or len(item["factors"]) != 12:
            raise ValueError(f"{key}: invalid scenario, replicate or factor count")
        if not all(abs(a - b) <= 1e-12 for a, b in zip(factors, item["factors"])):
            raise ValueError(f"{key}: unexpected shocks in plan.json")
        if key not in files:
            continue
        rows = json.loads(files[key].read_text(encoding="utf-8-sig"))["rows"]
        check_path(rows)
        for row, factor in zip(rows, factors):
            if (row["path_id"] != key or row.get("scenario") != scenario
                    or row.get("replicate") != rep or abs(row["factor"] - factor) > 1e-12):
                raise ValueError(f"{key} Q{row['quarter']}: incorrect ID, scenario, replicate or factor")
            if matrices:
                fn = files[key].parent / f"q{row['quarter']:02d}.npz"
                with np.load(fn, allow_pickle=False) as data:
                    for actual in (False, True):
                        audit.check(data, row, actual)
    return {"complete": not missing, "checked": len(files), "planned": len(expected),
            "replications": replications,
            "matrix_sets_checked": len(files) * 24 if matrices else 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--partial", action="store_true", help="Allow missing path files")
    parser.add_argument("--matrices", action="store_true", help="Audit the NPZ files with NumPy")
    args = parser.parse_args()
    print(json.dumps(check_batch(args.batch, partial=args.partial, matrices=args.matrices)))
