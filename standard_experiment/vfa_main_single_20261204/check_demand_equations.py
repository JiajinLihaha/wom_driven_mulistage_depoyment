"""Compare the manuscript's unclipped logit and the frozen model on the selected G5 trajectory."""
import json
from pathlib import Path
import runpy

import numpy as np
from inspect_main import inspect


def check():
    group = Path(inspect()["result_directory"])
    engine = group.parent / "c"
    root = group.parents[2]
    # Read arrays and inert checkpoint record objects without importing the optimizer.
    data_reader = runpy.run_path(str(root / "standard_experiment/vfa_shared_20261203/validation/audit_finished.py"))
    with (group / "adp_best_policy.pkl").open("rb") as f:
        records = data_reader["DataUnpickler"](f).load()["stage_records"]
    cfg = json.loads((group / "run_manifest.json").read_text(encoding="utf-8"))["configuration"]
    with np.load(engine / "data/real_data.npz", allow_pickle=False) as inp:
        tau, market = inp["tau"][:, :, None], inp["M"]
    cap = np.zeros_like(market)
    periods = cfg["T_PERIODS"]
    charge = np.maximum(1, np.ceil(cfg["ENERGY_PER_PERIOD"] * tau / (cfg["CHARGE_POWER_KW"] * .25)))
    arc = (tau > 0) & (np.arange(periods) + tau + charge <= periods - 1)
    prices = np.linspace(cfg["P_MIN"], cfg["P_MAX"], cfg["K_PRICE_LEVELS"])
    rows = []
    for rec in records:
        if not rec.fleet_size:
            raise ValueError("Use the shutdown demand formula for a nonoperating quarter")
        growth = cfg["BASS_P"] + cfg["BASS_Q"] * np.divide(cap, market, out=np.zeros_like(cap), where=market>0)
        cap = np.minimum(cap + np.maximum(growth * (market - cap), 0), market)
        active = (cap > .5) & arc
        if max(1, int(cap[active].sum())) != rec.kappa:
            raise ValueError(f"Active demand denominator mismatch at quarter {rec.stage+1}")
        def compare(price, all_prices):
            times = tau[..., None] if all_prices else tau
            od = cap[..., None] if all_prices else cap
            focal = cfg["BETA_1"] * price * times + cfg["BETA_2"] * rec.wom_pre + cfg["BETA_3"] * times
            rival = cfg["BETA_1"] * cfg["P_O"] * times + cfg["BETA_2"] * rec.wom_o_pre + cfg["BETA_3"] * times
            logits = cfg["DELTA"] * (focal-rival)
            prob = 1 / (1+np.exp(-logits))
            clipped = np.clip(1 / (1+np.exp(-np.clip(logits, -60., 60.))), .01, .99)
            demand, comp_demand = np.floor(od*clipped), np.floor(od*(1-clipped))
            if not all_prices:
                if not np.array_equal(demand[active], rec.od[active]) or comp_demand[active].sum() != rec.comp_demand_total:
                    raise ValueError(f"Demand reconstruction error at quarter {rec.stage+1}")
            changes = np.broadcast_to(clipped != prob, demand.shape)[active]
            return dict(quotes=int(changes.size), probabilities_changed=int(changes.sum()),
                        focal_integers_changed=int((demand != np.floor(od*prob))[active].sum()),
                        rival_integers_changed=int((comp_demand != np.floor(od*(1-prob)))[active].sum()))
        rows.append(dict(quarter=rec.stage+1, selected=compare(rec.prices,False),
                         candidates=compare(prices,True)))
    totals = {scope: {k:sum(r[scope][k] for r in rows) for k in rows[0][scope]} for scope in ("selected","candidates")}
    return dict(experiment="vfs261203/g5", scope="selected trajectory, fixed entering states",
                profit_counterfactual_evaluated=False, totals=totals, by_quarter=rows)


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
