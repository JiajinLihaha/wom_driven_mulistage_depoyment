"""Read completed VFA arms, verifying policy, cash, sampled returns, coverage and solver ledger."""
import argparse
from bisect import bisect_right
from collections import Counter
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import pickle

import numpy as np

BASE = Path(__file__).resolve().parents[3] / "ParaTestResult" / "vfs261203"
VARIANTS = {2: "single_no_linear", 3: "indexed_no_linear", 5: "single_demand", 6: "indexed_full"}
VERSION = "shared_rollout_v2_20261203"
SOURCE = "7cd7eacbae169c25bd48c4402fe0dc8f624361e8db5dfa5888eff751ecf437c1"


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def hash_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def same(a, b, label=""):
    if not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-3):
        raise ValueError(f"{label}: {a} differs from {b}")


class ObjectData:
    pass


class DataUnpickler(pickle.Unpickler):
    """Map known research data classes to passive attributes without any solver/module imports."""
    def find_class(self, module, name):
        if (module, name) in {("adp_trainer", "StageRecord"), ("adp_trainer", "WOMMarginalBreakdown"),
                              ("value_function", "FamilyPWLValueFunction"), ("value_function", "PiecewiseLinearVF"),
                              ("funding", "FundingAccount"), ("funding", "DrawEvent")}:
            return ObjectData
        if (module, name) in {("numpy.core.multiarray", "scalar"), ("numpy", "dtype"),
                              ("numpy.core.numeric", "_frombuffer")}:
            return super().find_class(module, name)
        raise ValueError(f"Unexpected checkpoint class {module}.{name}")


def active_weights(edges, wom, cfg):
    if cfg["WOM_BOUNDARY_INTERPOLATION_ENABLED"] and len(edges) > 1:
        for i, e in enumerate(edges):
            gaps = [abs(edges[j] - e) for j in (i - 1, i + 1) if 0 <= j < len(edges)]
            half = cfg["WOM_BOUNDARY_BLEND_FRACTION"] * min(gaps)
            if abs(wom - e) <= half + 1e-12:
                right = max(0., min(1., (wom - e + half) / (2. * half)))
                return {j: w for j, w in [(i, 1. - right), (i + 1, right)] if w > 1e-12}
    return {bisect_right(edges, wom): 1.}


def pwl_value(curve, f):
    bp, slopes = curve.breakpoints, curve.slopes
    return curve.intercept + sum(min(max(f - l, 0.), r - l) * slope
                                for l, r, slope in zip(bp, bp[1:], slopes)) + max(0., f - bp[-1]) * slopes[-1]


def check_finances(rows, cfg):
    cash, debt, credit = 0., 0., cfg["ADP_CREDIT_LIMIT"]
    own = rival = profit = 0.
    for i, r in enumerate(rows):
        assert r["stage"] == i and r["financing_version"] == cfg["FUNDING_TIMING_VERSION"]
        same(r["wom_pre"], own)
        same(r["wom_o_pre"], rival)
        same(r["cash_before"], cash)
        same(r["remaining_credit_before"], credit)
        same(r["outstanding_principal_before"], debt)
        same(r["budget"], cash + credit)
        rent = r["total_lease_cost"]
        same(rent, cfg["DAYS_PER_STAGE"] * cfg["C_LEASE_BASE"] *
             (r["r_new"] + cfg["LEASE_RENEWAL_RATE"] * r["r_cont"]))
        lease_draw = max(rent - cash, 0.)
        same(r["lease_draw"], lease_draw)
        same(r["cash_after_lease"], cash + lease_draw - rent)
        oper = r["operating_profit_before_lease"]
        oper_draw = max(0., -(r["cash_after_lease"] + oper))
        same(r["operating_draw"], oper_draw)
        same(r["credit_draw"], lease_draw + oper_draw)
        same(r["interest_paid"], 0.)
        same(r["objective"], oper - rent)
        cash += r["objective"] + lease_draw + oper_draw
        debt += lease_draw + oper_draw
        credit -= lease_draw + oper_draw
        profit += r["objective"]
        same(r["cash_after"], cash)
        same(r["remaining_credit_after"], credit)
        same(r["outstanding_principal_after"], debt)
        same(cash - debt, profit)
        assert min(cash, credit) >= -1e-3
        same(r["total_demand"], r["total_served"] + r["total_unmet"])
        own = (1.-cfg["WOM_DECAY_RATE"]) * own + (cfg["LAMBDA_1"] * r["total_served"] -
                                                      cfg["LAMBDA_2"] * r["total_unmet"]) / r["kappa"]
        rival = (1.-cfg["WOM_DECAY_RATE"]) * rival + cfg["LAMBDA_O"] * (
            r["comp_demand_total"] + r["total_unmet"]) / r["kappa"]
        same(own, r["wom_post"])
        same(rival, r["wom_o_post"])
    assert len(rows) == cfg["N_STAGES"]
    return profit


def check_capsule(path, meta, row, checkpoint_row, cfg):
    capsule = path / meta["capsule_file"]
    assert hash_file(capsule) == meta["sha256"]
    with np.load(capsule, allow_pickle=False) as d:
        prices, od, flows = d["prices"], d["od"], d["flows"]
        ids, arcs = d["arc_ids"], d["arc_meta"]
        assert int(d["stage_idx"]) == row["stage"]
        assert np.isfinite(prices).all() and np.isfinite(od).all() and np.isfinite(flows).all()
        assert np.array_equal(prices, checkpoint_row.prices) and np.array_equal(od, checkpoint_row.od)
        assert np.array_equal(ids, arcs[:,0]) and np.array_equal(flows, [checkpoint_row.flows[i] for i in ids])
        service, rebal = arcs[:,1] == 0, arcs[:,1] == 1
        same(flows[service].sum(), row["total_served"])
        same(od.sum(), row["total_demand"])
        same(flows[arcs[:,1] == 4].sum(), row["fleet_size"])
        same(flows[arcs[:,1] == 5].sum(), row["fleet_size"])
        durations = arcs[:,5] - arcs[:,4]
        price_actual = prices[arcs[service,2], arcs[service,3], arcs[service,4]]
        revenue = np.sum(price_actual * durations[service] * flows[service])
        move = cfg["C_A"] * np.sum(durations[rebal] * flows[rebal])
        drive = service | rebal
        energy = cfg["ENERGY_PER_PERIOD"] * cfg["ELECTRICITY_COST"] * np.sum(durations[drive] * flows[drive])
        realized = cfg["DAYS_PER_STAGE"] * (revenue - move - energy) - row["total_lease_cost"]
        same(realized, row["objective"], "profit rebuilt from operations")
        return float(abs(realized - row["objective"]))


def verify_missing_event(path, single, chosen_label, state):
    """Check the two documented write errors against independent, saved observations.

    Never insert missing records. An observed duration is not a replacement for
    the missing end-to-end wall time. Fail on any further unmatched event.
    """
    assert state["solve_ledger_write_errors"] == 1 and state["solve_ledger_cost_may_be_incomplete"]
    assert single["phase"] != chosen_label and single["kind"] == "MILP"
    d = path.parent
    assert sum("Permission denied" in line and "solve_calls.jsonl" in line
               for line in (d / "run_stdout.log").read_text(encoding="utf-8").splitlines()) == 1
    if d.name == "g2":
        assert (single["call_id"], single["event"], single["phase"], single["stage"]) == (
            3561, "started", "train_iter10", 0)
        trajectory, = [f for f in read(d / "run_stage_records.json")["forwards"] if f["label"] == single["phase"]]
        stage = trajectory["stage_records"][0]
        assert stage["stage"] == 0 and stage["status"] == "OPTIMAL" and stage["solve_time"] > 0
        same(single["budget"], stage["budget"])
        same(stage["obj_bound"], stage["proxy_objective"] + stage["absolute_gap"])
        return {"call_id": 3561, "missing": "terminal", "evidence": "train_iter10 Q1",
                "observed_status": stage["status"], "wall_seconds": None}
    assert d.name == "g3" and (single["call_id"], single["event"], single["phase"], single["stage"]) == (
        939, "returned_result", "bootstrap_A", 3)
    with (d / "adp_rollout_all_stages.csv").open(encoding="utf-8-sig", newline="") as stream:
        sample, = [r for r in csv.DictReader(stream) if (r["round"], r["stage_idx"], r["candidate_fleet"]) == ("A", "2", "40")]
    child = json.loads(sample["stage_rows"])[0]
    assert child["stage"] == 3 and child["quality"] == single["quality"] and child["prev_fleet"] == 40
    same(child["budget"], single["budget"])
    same(child["profit"], single["quality"]["objective"])
    return {"call_id": 939, "missing": "started", "evidence": "A Q3 fleet 40, downstream Q4",
            "observed_status": single["quality"]["status"]}


def ledger(path, chosen_label, selected, state, check_known_gaps=False):
    started, done = {}, {}
    missing = []
    counts, prechecks, time_limits, selected_ids = Counter(), [], [], []
    for row in map(json.loads, path.open(encoding="utf-8")):
        i, e, k = row["call_id"], row["event"], row["kind"]
        if e == "started":
            assert i not in started
            started[i] = row
            continue
        assert i not in done
        if i not in started:
            assert check_known_gaps
            missing.append(verify_missing_event(path, row, chosen_label, state))
        else:
            for field in ["kind", "stage", "phase", "fixed_fleet"]:
                assert started[i].get(field) == row.get(field)
        done[i] = row
        q = row.get("quality", {})
        if e == "returned_result" and k == "MILP":
            assert q["status"] in ("OPTIMAL", "TIME_LIMIT") and all(math.isfinite(q[v]) for v in
                ["objective", "obj_bound", "mip_gap", "absolute_gap", "solve_time_sec"])
            counts[k + "_" + q["status"]] += 1
            if q["status"] == "TIME_LIMIT":
                time_limits.append(dict(call_id=i, phase=row["phase"], quarter=row["stage"]+1,
                                        fleet=row["fixed_fleet"], mip_gap=q["mip_gap"]))
            if row["phase"] == chosen_label and row["fixed_fleet"] is None:
                r = selected[row["stage"]]
                assert r["status"] == q["status"]
                same(r["mip_gap"], q["mip_gap"])
                same(r["proxy_objective"], q["objective"])
                same(r["solve_time"], q["solve_time_sec"])
                selected_ids.append(i)
        elif e == "no_result":
            is_precheck = row.get("budget_precheck_would_skip") is True
            counts[k + ("_budget_precheck" if is_precheck else "_other_no_result")] += 1
            if is_precheck:
                prechecks.append(i)
        else:
            counts[k + "_" + e] += 1
    for i in started.keys() - done.keys():
        assert check_known_gaps
        missing.append(verify_missing_event(path, started[i], chosen_label, state))
    calls = {**started, **done}
    assert len(missing) == len(started.keys() ^ done.keys()) == state.get("solve_ledger_write_errors", 0)
    assert set(calls) == set(range(1, state["solve_entry_attempt_count"] + 1))
    assert len(calls) == state["solve_count"]
    assert len(selected_ids) == 12
    return {"entry_count": len(calls), "entries_by_kind": dict(Counter(r["kind"] for r in calls.values())),
            "missing_events": missing, "complete_event_pairs": not missing,
            "terminal_events": dict(counts), "budget_precheck_count": len(prechecks), "time_limits": time_limits,
            "selected_forward_call_ids": selected_ids,
            "selected_forward_time_limit_call_ids": [q["call_id"] for q in time_limits if q["call_id"] in selected_ids]}


def check_targets(family, targets, z, row, cfg):
    """A saved local update can outlive its neighbour's subsequent replacement.

    Rebuild its sampling coefficient from the *same batch* components kept in
    that target. Rebuild the selected decision from current saved components.
    """
    edges = family.wom_bin_edges
    assert set(targets) == set(range(family.n_bins))
    for i, t in targets.items():
        assert t["vfa_version"] == VERSION and t["vfa_variant"] == cfg["VFA_VARIANT"]
        for entry in t["own_support"]:
            assert bisect_right(edges, entry["wom"]) == i and len(entry["sample_points"]) >= 2
        if t["policy_mode"] == "shared_base":
            assert not t["own_support"] and not t["samples"] and t["source_round"] in ("A","B")
            continue
        context = t["context"]
        assert t["source_bin"] == bisect_right(edges, context["wom"])
        mixture, own, parts = t["sample_wom_breakdown"], t["wom_breakdown"], t["sample_components"]
        coefficient = context["sample_wom_coefficient"]
        if mixture is None:
            assert own is None and t["policy_mode"] == "greedy"
            same(coefficient,0.)
        else:
            same(coefficient,mixture.scaled_total)
            same(context["sample_base_marginal"],mixture.base_marginal)
            same(context["sample_demand_discounted"],mixture.demand_marginal_discounted)
        if parts:
            weights = active_weights(edges,context["wom"],cfg)
            assert set(parts) == set(weights) and i in weights
            for field in ["base_marginal","demand_marginal_discounted","scaled_total"]:
                same(getattr(own,field),getattr(parts[i],field))
                same(getattr(mixture,field),sum(w*getattr(parts[b],field) for b,w in weights.items()))
            if i == family.n_bins-1:
                same(own.base_marginal,0.)
        else:
            same(coefficient,0.)
        for sample in t["samples"].values():
            reward = sample["current_wom_reward"]
            increment = sample["wom_post"]-(1.-cfg["WOM_DECAY_RATE"])*context["wom"]
            same(reward,coefficient*increment,"sample reward from its original mixture")
            same(sample["vf_continuation_value"]+reward/cfg["GAMMA"],sample["continuation_value"])
    weights = active_weights(edges, row["wom_pre"], cfg)
    # A has no committed coefficient. Its demand term is estimated at run time.
    if all(targets[i]["wom_breakdown"] is not None for i in weights):
        for key, field in [("wom_marginal_value","scaled_total"), ("wom_base_marginal","base_marginal"),
                           ("wom_demand_marginal","demand_marginal_discounted")]:
            same(row[key], sum(w*getattr(targets[i]["wom_breakdown"],field) for i,w in weights.items()),
                 "selected coefficient from current saved components")


def check_local_updates(diagnostics, edges_by_stage, cfg):
    boundary_updates = 0
    for event in diagnostics["updates"]:
        assert event["attempted_rollouts"] <= 2*len(event["selected_stages"])
        assert set(event["applied_stages"]) == {u["stage"] for u in event["updates"]}
        for z in event["applied_stages"]:
            parts = [u for u in event["updates"] if u["stage"] == z]
            first = parts[0]
            ctx = first["context"]
            expected = active_weights(edges_by_stage[z],ctx["wom"],cfg)
            assert len(parts) == len(expected) and {p["omega"] for p in parts} == set(expected)
            for p in parts:
                same(p["weight"],expected[p["omega"]])
                assert p["context"] == ctx and p["sample_points"] == first["sample_points"]
            same(sum(p["weight"]*p["assigned_slope"] for p in parts),first["raw_target_slope"])
            same(sum(p["weight"]*p["wom_marginal_value"] for p in parts),ctx["sample_wom_coefficient"])
            boundary_updates += int(len(parts)==2)
    return boundary_updates


def inspect(group, check_known_gaps=False):
    root = BASE / f"g{group}"
    batch = read(BASE / "batch_manifest.json")
    manifest = read(root / "run_manifest.json")
    cfg = manifest["configuration"]
    variant = VARIANTS[group]
    assert batch["run_manifest_sha256"][root.name] == hash_file(root / "run_manifest.json")
    assert batch["configuration_changes"] == {"VF_LAZY_BIN_INIT": False}
    expected = {**batch["reference_configuration"], **batch["configuration_changes"]}
    assert all(cfg[k] == v for k, v in expected.items())
    assert batch["source_xlsx_sha256"] == manifest["source_xlsx_sha256"] == SOURCE
    assert batch["demand_total"] == 280001 and batch["data_sha256"] == manifest["data_sha256"]
    assert batch["vfa_version"] == cfg["VFA_VERSION"] == manifest["vfa_version"] == VERSION
    assert batch["greedy_reference"] == dict(group=1, source_group=6, phase_label="greedy_init", iteration=0)
    assert hash_file(BASE / "c/data/source.xlsx") == SOURCE
    for filename, digest in batch["frozen_sha256"].items():
        assert hash_file(BASE / filename) == digest, filename
    with np.load(BASE / "c/data/real_data.npz", allow_pickle=False) as demand:
        assert demand["M"].shape == (10,10,64) and demand["M"].sum() == 280001
    assert cfg["VFA_INDEXED"] == (group in (3,6)) and cfg["VFA_LINEAR"] == (group in (5,6))
    assert cfg["VFA_VARIANT"] == manifest["vfa_variant"] == manifest["scenario"]["vfa_variant"] == variant
    for name, h in manifest["source_sha256"].items():
        assert hash_file(Path(manifest["source_dir"]) / name) == h
    assert hash_file(Path(manifest["data_file"])) == manifest["data_sha256"]
    state = read(root / "run_state.json")
    assert state["status"] == "completed" and state["has_complete_selected_policy"]
    assert read(root / "worker_exit.json")["returncode"] == 0
    raw = read(root / "run_stage_records.json")
    selection = read(root / "adp_policy_selection.json")
    selected = raw["final_selected"]
    with (root / "adp_best_policy.pkl").open("rb") as stream:
        best = DataUnpickler(stream).load()
    identity = best["experiment_identity"]
    assert all(identity[k] == manifest[k] for k in identity)
    assert best["vfa_variant"] == variant == selection["vfa_variant"] and best["wom_feedback_enabled"] is True
    assert best["vfa_version"] == selection["vfa_version"] == VERSION
    assert best["p_o"] == 10 and best["credit_limit"] == 30000000
    assert best["financing"] == selection["financing"]
    assert best["n_stages"] == 12 and best["iteration"] == selection["selected_iteration"]
    assert best["phase_label"] == selection["selected_phase"]
    assert best["state"]["family_vfs"][-1] is None
    families = best["state"]["family_vfs"][:-1]
    greedy_entries = [f for f in raw["forwards"] if f["phase_label"] == "greedy_init"]
    assert len(greedy_entries) == 1 and greedy_entries[0]["iteration"] == 0
    greedy = greedy_entries[0]["stage_records"]
    greedy_profit = check_finances(greedy, cfg)
    edges_by_stage = []
    assert len(families) == 11
    for z, family in enumerate(families):
        rep = greedy[z]["wom_pre"]
        step = max(abs(rep) * cfg["WOM_BIN_STEP_FRAC"], cfg["WOM_BIN_MIN_STEP"])
        edges = [round(rep + m * step, 2) for m in (-.5,.5,1.5,2.5)] if group in (3,6) and z else []
        edges_by_stage.append(edges)
        if family is None:
            assert best["phase_label"] in ("greedy_init", "final_eval_candidate")
            continue
        check_targets(family,best["state"]["rollout_targets"][z],z,selected[z],cfg)
        assert family.vfa_variant == variant and family.wom_feedback_enabled and family.vfa_version == VERSION
        assert list(family.wom_bin_edges) == edges
        assert len(family.fleet_vfs) == family.n_bins == len(edges)+1
        assert len(family.wom_bin_edges) == family.n_bins-1
        for curve in family.fleet_vfs:
            assert len(curve.breakpoints) == len(curve.slopes)+1 and np.isfinite(curve.slopes).all()
            assert (np.diff(curve.breakpoints) > 0).all() and (np.diff(curve.slopes) <= 1e-6).all()

    train = [f for f in raw["forwards"] if f["phase_label"] == "train"]
    if best["phase_label"] == "final_eval_candidate":
        # The raw solver wrapper numbers the reevaluation separately from the policy checkpoint.
        selection_matches = [f for f in raw["forwards"] if f["label"] == "final_eval_candidate"]
    else:
        selection_matches = [f for f in raw["forwards"] if f["iteration"] == best["iteration"]
                             and f["phase_label"] == best["phase_label"]]
    assert len(selection_matches) == 1
    selected_entry = selection_matches[0]
    assert selected_entry["stage_records"] == selected
    assert len(train) == state["successful_train_forward_count"]
    assert len(raw["failed_forwards"]) == state["failed_forward_count"]
    bin_use = [Counter() for f in families]
    positive_curves = [set() for f in families]
    transitions = Counter()
    inactive_q1_reward_markers = []
    train_profit, base_history, calibration_counts, profits = [], [], Counter(), []
    for f in raw["forwards"]:
        records = f["stage_records"]
        value = check_finances(records, cfg)
        same(value,f["total_profit"])
        profits.append(value)
        if f["phase_label"] == "train":
            train_profit.append(value)
        for z, r in enumerate(records):
            base, demand, coef = (r[k] for k in ("wom_base_marginal", "wom_demand_marginal", "wom_marginal_value"))
            if group != 6:
                same(base, 0.)
            if group not in (5,6) or z in (0,11) or f["phase_label"] == "greedy_init":
                same(coef, 0.)
                same(base, 0.)
                same(demand, 0.)
            else:
                # The two components are nonnegative in this profile, so interpolating the
                # committed coefficients or interpolating components and scaling agree.
                same(coef, cfg["WOM_MARGINAL_SCALE"] * max(0., cfg["GAMMA"]*base+demand),
                     "linear forward coefficient")
            if f["phase_label"] == "train" and z < 11:
                base_history.append(base)
                edges = edges_by_stage[z]
                bin_id = bisect_right(edges, r["wom_pre"])
                if z == 0 and r["wom_bin"] == -1:
                    inactive_q1_reward_markers.append(f["iteration"])
                else:
                    assert r["wom_bin"] == bin_id, (f["iteration"], z, r["wom_bin"], bin_id)
                weights = active_weights(edges, r["wom_pre"], cfg)
                bin_use[z][bin_id] += 1
                positive_curves[z].update(weights)
                transitions[z+1] += int(len(weights) == 2)
    total = check_finances(selected, cfg)
    same(total, selection["selected_total_profit"])
    same(total, best["total_profit"])
    same(total,max(profits),"highest actual profit including greedy and final reevaluation")
    reevaluations = [f["total_profit"] for f in raw["forwards"] if f["label"] == "final_eval_candidate"]
    if reevaluations:
        assert len(reevaluations) == 1
        same(selection["reevaluated_total_profit"],reevaluations[0])
    caps = read(root / "selected_capsules/index.json")
    assert caps["experiment_identity"] == identity
    assert len(caps["stages"]) == len(best["stage_records"]) == 12
    proxy_error, flow_error = [], []
    for z, (r, checkpoint_row, capsule) in enumerate(zip(selected, best["stage_records"], caps["stages"])):
        for field, value in r.items():
            if isinstance(value, float):
                same(value,getattr(checkpoint_row, field), field)
            else:
                assert value == getattr(checkpoint_row, field), field
        flow_error.append(check_capsule(root, capsule, r, checkpoint_row, cfg))
        vf = 0.
        if z < 11 and families[z] is not None:
            family = families[z]
            weights = active_weights(family.wom_bin_edges, r["wom_pre"], cfg)
            vf = sum(w * pwl_value(family.fleet_vfs[b], r["fleet_size"]) for b,w in weights.items())
        increment = r["wom_post"] - (1-cfg["WOM_DECAY_RATE"])*r["wom_pre"]
        reconstructed = r["objective"] + cfg["GAMMA"]*vf + r["wom_marginal_value"]*increment
        same(r["proxy_objective"], reconstructed, "selected stage objective")
        proxy_error.append(abs(r["proxy_objective"]-reconstructed))
    sample_bins = [set() for f in families]
    reward_count = samples = sample_cross = sample_eligible = 0
    coverage = Counter()
    with (root/"adp_rollout_all_stages.csv").open(encoding="utf-8-sig", newline="") as source:
        for r in csv.DictReader(source):
            samples += 1
            assert r["vfa_variant"] == variant and r["vfa_version"] == VERSION
            calibration_counts[r["round"]] += 1
            z, reward = int(r["stage_idx"]), float(r["current_wom_reward"])
            coverage[r["round"],z] += 1
            entry = float(r["reference_wom"])
            weights = active_weights(edges_by_stage[z],entry,cfg)
            actual_weights = {int(b): w for b,w in json.loads(r["active_weights"]).items()}
            assert set(weights) == set(actual_weights)
            for b,w in weights.items():
                same(actual_weights[b],w)
            coef, base, demand = (float(r[k]) for k in
                                     ["sample_wom_coefficient","sample_base_marginal","sample_demand_discounted"])
            ready = r["sample_adjacent_ready"].lower() == "true"
            sample_cross += int(base>1e-8)
            sample_eligible += int(ready)
            if not ready or group != 6:
                same(base,0.)
            if group not in (5,6) or r["round"] == "A" or z == 0:
                same(coef,0.)
            same(coef,cfg["WOM_MARGINAL_SCALE"]*max(0.,cfg["GAMMA"]*base+demand))
            same(reward,coef*(float(r["wom_post"])-(1.-cfg["WOM_DECAY_RATE"])*entry))
            sample_bins[z].add(bisect_right(edges_by_stage[z],float(r["reference_wom"])))
            children = json.loads(r["stage_rows"])
            assert [s["stage"] for s in children] == list(range(z+1, 12))
            value = sum(cfg["GAMMA"] ** i * s["profit"] for i, s in enumerate(children))
            same(value,float(r["continuation_value"]))
            same(float(r["vf_continuation_value"]),value-reward/cfg["GAMMA"])
            same(float(r["full_rollout_value"]), float(r["current_profit"])+cfg["GAMMA"]*value)
            reward_count += int(abs(reward)>1e-3)
            if group not in (5,6) or r["round"] == "A":
                same(reward,0.)
                assert all(s["wom_marginal_value"] == 0. for s in children)
    assert all(coverage["A",z] >= 2 for z in range(11))
    diagnostics = read(root/"adp_rollout_training_diagnostics.json")
    assert diagnostics["vfa_version"] == VERSION and diagnostics["vfa_variant"] == variant
    blended_updates = check_local_updates(diagnostics, edges_by_stage, cfg)
    stop = diagnostics["stop"]
    assert not stop["bellman_convergence_claimed"]
    if stop["reason"] != "iteration_limit":
        assert stop["rotation_complete"] and stop["active_bins_ready"]
    completed_ledger = ledger(root/"solve_calls.jsonl", selected_entry["label"], selected, state, check_known_gaps)
    assert set(completed_ledger["entries_by_kind"]) == {"MILP"}
    if group == 6:
        greedy_ledger = ledger(root/"solve_calls.jsonl", greedy_entries[0]["label"], greedy, state)
        assert all(abs(r["objective"]-r["proxy_objective"]) < 1e-3 for r in greedy)
    else:
        greedy_ledger = None
    artifacts = ("adp_best_policy.pkl", "run_manifest.json", "run_stage_records.json", "solve_calls.jsonl",
                 "selected_capsules/index.json", "adp_rollout_all_stages.csv", "run_state.json")
    return {"status": "verified", "group": group, "variant": variant, "completed_audit_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "files_sha256": {p:hash_file(root/p) for p in artifacts}, "profit_yuan": total,
            "selected_iteration": best["iteration"], "selected_phase": best["phase_label"],
            "complete_iterations": len(train), "training_profits_yuan": train_profit,
            "final_selected_coefficients": [r["wom_marginal_value"] for r in selected],
            "selected_quarterly_gap_fraction": [r["mip_gap"] for r in selected],
            "selected_architecture_curve_counts_by_quarter": [f.n_bins if f else 0 for f in families]+[0],
            "train_entry_bin_counts_by_quarter": [dict(c) for c in bin_use],
            "train_iterations_reporting_minus_one_for_inactive_q1_reward": inactive_q1_reward_markers,
            "train_positive_weight_curves_by_quarter": [sorted(s) for s in positive_curves],
            "train_two_curve_transitions_by_quarter": dict(transitions),
            "successful_rollout_reference_bins_by_quarter": [sorted(s) for s in sample_bins],
            "successful_rollouts": samples, "nonzero_current_rollout_rewards_over_0.001_yuan": reward_count,
            "max_selected_fleet_vf_and_reward_proxy_error_yuan": max(proxy_error),
            "max_selected_flow_reconstructed_profit_error_yuan": max(flow_error),
            "total_draw_yuan": selected[-1]["outstanding_principal_after"],
            "end_cash_yuan": selected[-1]["cash_after"], "end_unused_credit_yuan": selected[-1]["remaining_credit_after"],
            "greedy_profit_yuan": greedy_profit, "greedy_source_for_g1": group == 6,
            "greedy_forward_call_ids_g1": greedy_ledger["selected_forward_call_ids"] if greedy_ledger else None,
            "nonzero_cross_bin_terms_in_train": sum(abs(b)>1e-8 for b in base_history),
            "complete_boundary_local_updates": blended_updates,
            "comparable_cross_bin_rollout_samples": sample_eligible, "nonzero_cross_bin_rollout_samples": sample_cross,
            "B_stages_with_insufficient_samples": [z for z in range(11) if coverage["B",z]<2],
            "reevaluated_profit_yuan": reevaluations[0] if reevaluations else None,
            "max_cross_bin_component": max(base_history, default=0.), "rollouts_by_round": dict(calibration_counts),
            "stop": stop, "ledger": completed_ledger}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O for verification")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", type=int, choices=list(VARIANTS))
    cli.add_argument("--save", action="store_true")
    cli.add_argument("--check-known-gaps", action="store_true", help="cross-check only the documented g2/g3 event gaps")
    args = cli.parse_args()
    result = inspect(args.group, args.check_known_gaps)
    if args.save:
        target = BASE / "validation" / f"g{args.group}_independent_audit.json"
        target.parent.mkdir(exist_ok=True)
        with target.open("x", encoding="utf-8") as stream:
            json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))
