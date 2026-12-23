"""Authenticate one four-case WOM ablation batch without importing a solver.

All inputs are saved JSON/CSV/NPZ and frozen source fingerprints.  No policy
pickle or research module is executed.  Writes are confined to a new analysis
directory.  NumPy is used only to inspect the saved numeric execution capsules.
"""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path

SCENARIOS = {"adp_wom_on": ("adp", True, 30_000_000.),
             "adp_wom_off": ("adp", False, 30_000_000.),
             "fixed_wom_on": ("fixed", True, 80_000_000.),
             "fixed_wom_off": ("fixed", False, 80_000_000.)}
FINANCING_VERSION = "lease_upfront_no_interest_v1"
REPORTING_VERSION = "undiscounted_stage_sum_v1"
TOL = .001


def logical(path):
    value = os.fspath(path)
    if value.startswith("\\\\?\\UNC\\"):
        value = "\\\\" + value[8:]
    elif value.startswith("\\\\?\\"):
        value = value[4:]
    return Path(value).resolve()


def fs_path(path):
    value = str(logical(path))
    if os.name == "nt":
        value = "\\\\?\\UNC\\" + value[2:] if value.startswith("\\\\") else "\\\\?\\" + value
    return Path(value)


def child(directory, value):
    path = Path(value)
    result = logical(path if path.is_absolute() else logical(directory) / path)
    if not result.is_relative_to(logical(directory)):
        raise ValueError("Saved artifact escaped the authenticated directory")
    return result


def read_json(path):
    return json.loads(fs_path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    digest = hashlib.sha256()
    with fs_path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def number(value, label):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Nonfinite " + label)
    return result


def equal(value, expected, label):
    if not math.isclose(number(value, label), number(expected, label), abs_tol=TOL, rel_tol=1e-10):
        raise ValueError(f"{label} differs: {value!r} != {expected!r}")


def capture(path, sources):
    path = logical(path)
    digest = sha256(path)
    previous = sources.setdefault(str(path), digest)
    if previous != digest:
        raise ValueError("Source changed during analysis: " + str(path))
    return digest


def profile(value):
    if value.get("funding_timing_version", value.get("financing_version")) != FINANCING_VERSION:
        raise ValueError("This experiment requires the saved no-interest financing version")
    for key, expected in (("loan_annual_interest_rate", 0.), ("loan_period_interest_rate", 0.),
                          ("loan_periods_per_year", 4), ("gamma", .99)):
        equal(value.get(key, value.get("value_function_gamma") if key == "gamma" else None), expected, key)
    marker = value.get("profit_reporting_version", REPORTING_VERSION)
    if marker != REPORTING_VERSION:
        raise ValueError("Saved reporting version is not the direct stage sum")


def model_profile(value, enabled):
    wanted = "wom_feedback_on_v1" if enabled else "wom_feedback_off_v1"
    if value.get("wom_feedback_enabled") is not enabled or value.get("model_variant") != wanted:
        raise ValueError("Saved WOM mode differs from the authorized scene")


def validate_batch(batch, plan, sources):
    scenes = plan["scenarios"]
    if len(scenes) != 4 or {s["name"] for s in scenes} != set(SCENARIOS):
        raise ValueError("Batch must contain exactly the four authorized WOM cases")
    profile(plan.get("financing_profile", plan.get("financing", {})))
    cfg = plan["configuration"]
    for key, wanted in (("N_STAGES", 12), ("P_O", 10), ("GAMMA", .99),
                        ("LOAN_ANNUAL_INTEREST_RATE", 0.), ("LOAN_PERIOD_INTEREST_RATE", 0.),
                        ("DAYS_PER_STAGE", 90), ("C_LEASE_BASE", 300), ("LEASE_RENEWAL_RATE", .8)):
        equal(cfg[key], wanted, "batch configuration " + key)
    if cfg.get("PROFIT_REPORTING_VERSION") != REPORTING_VERSION:
        raise ValueError("Batch reporting mode differs")
    code = child(batch, plan.get("source_dir", plan.get("code_directory")))
    if not plan["source_sha256"]:
        raise ValueError("Missing frozen source fingerprints")
    for filename, digest in plan["source_sha256"].items():
        if capture(child(code, filename), sources) != digest:
            raise ValueError("Frozen source fingerprint differs: " + filename)
    data = child(batch, plan["data_file"])
    if capture(data, sources) != plan["data_sha256"]:
        raise ValueError("Frozen data fingerprint differs")
    for filename, digest in plan.get("dependencies_sha256", {}).items():
        if capture(child(batch, filename), sources) != digest:
            raise ValueError("Frozen tool fingerprint differs: " + filename)
    analyzer_digest = plan.get("analysis_script_sha256", plan.get("analysis_sha256"))
    if analyzer_digest and sha256(__file__) != analyzer_digest:
        raise ValueError("Loaded analysis script is not the frozen analysis tool")
    for field, hash_field in (("worker_script", "runner_sha256"), ("analysis_script", "analysis_sha256")):
        if plan.get(field):
            if capture(child(batch, plan[field]), sources) != plan[hash_field]:
                raise ValueError("Frozen tool fingerprint differs: " + field)
    for scene in scenes:
        kind, enabled, credit = SCENARIOS[scene["name"]]
        if scene["kind"] != kind:
            raise ValueError("Strategy kind differs")
        equal(scene["credit_limit"], credit, "authorized credit")
        equal(scene["p_o"], 10, "authorized rival price")
        model_profile(scene, enabled)
        child(batch, scene.get("run_directory", scene["name"]))


def validate_scene_manifest(batch, plan, scene, run, sources):
    path = run / "run_manifest.json"
    capture(path, sources)
    manifest = read_json(path)
    saved = manifest["scenario"]
    model_profile(manifest.get("model_profile", manifest), scene["wom_feedback_enabled"])
    for key in ("name", "kind", "wom_feedback_enabled", "model_variant"):
        if saved.get(key) != scene.get(key):
            raise ValueError("Scenario manifest differs: " + key)
    for key in ("credit_limit", "p_o"):
        equal(saved[key], scene[key], "scenario manifest " + key)
    if manifest["source_sha256"] != plan["source_sha256"] or manifest["data_sha256"] != plan["data_sha256"]:
        raise ValueError("Scenario source/data fingerprints differ from the batch")
    if child(batch, manifest.get("source_dir", manifest.get("code_directory"))) != child(batch, plan.get("source_dir", plan.get("code_directory"))):
        raise ValueError("Scenario uses another frozen source directory")
    if child(batch, manifest["data_file"]) != child(batch, plan["data_file"]):
        raise ValueError("Scenario uses another frozen dataset")
    profile(manifest.get("financing_profile", manifest.get("financing", {})))
    cfg = manifest.get("configuration", manifest.get("expected", {}).get("configuration", {}))
    # Every common research/solver parameter is authenticated against the batch.
    allowed = {"ADP_CREDIT_LIMIT", "ADP_OUTPUT_DIR", "ADP_FILE_PREFIX", "WOM_FEEDBACK_ENABLED", "MODEL_VARIANT"}
    for key, value in plan["configuration"].items():
        if key not in allowed and cfg.get(key) != value:
            raise ValueError("Scenario research/solver configuration differs: " + key)
    if "WOM_FEEDBACK_ENABLED" in cfg and cfg["WOM_FEEDBACK_ENABLED"] is not scene["wom_feedback_enabled"]:
        raise ValueError("Scenario runtime WOM switch differs")
    if "MODEL_VARIANT" in cfg and cfg["MODEL_VARIANT"] != scene["model_variant"]:
        raise ValueError("Scenario runtime model variant differs")
    return manifest, cfg


def reconcile(records, credit, kind, enabled, configuration, *, funding=None, fixed_fleet=None):
    """Independently reproduce the upfront-rent/no-repayment cash ledger and WOM."""
    indices = list(range(12)) if kind == "adp" else list(range(1, 13))
    if [r.get("stage") for r in records] != indices:
        raise ValueError("Selected policy is not twelve ordered complete quarters")
    cash, remaining, debt, own, rival, previous = 0., float(credit), 0., 0., 0., 0.
    normalized = []
    for index, raw in enumerate(records):
        fleet = number(raw.get("fleet_size", raw.get("fleet")), "fleet")
        if fleet != round(fleet) or fleet < (1 if index == 0 or kind == "fixed" else 0):
            raise ValueError("Invalid initial/subsequent fleet")
        if fixed_fleet is not None:
            equal(fleet, fixed_fleet, "fixed fleet across quarters")
        renew, new = number(raw["r_cont"], "renewals"), number(raw["r_new"], "new leases")
        if min(renew, new) < -TOL or renew > previous + TOL:
            raise ValueError("Invalid leasing composition")
        equal(renew + new, fleet, "fleet lease identity")
        if kind == "fixed":
            equal(renew, fleet if index else 0, "canonical renewal priority")
        lease = configuration["DAYS_PER_STAGE"] * configuration["C_LEASE_BASE"] * (new + configuration["LEASE_RENEWAL_RATE"] * renew)
        equal(raw["total_lease_cost"], lease, "lease composition cost")
        if lease > cash + remaining + TOL:
            raise ValueError("Upfront lease is unaffordable")
        profit = number(raw.get("objective", raw.get("current_profit")), "actual profit")
        equal(raw["profit_before_interest"], profit, "no-interest actual profit")
        equal(raw["interest_paid"], 0., "no interest")
        equal(raw["operating_profit_before_lease"], profit + lease, "no duplicate rent")
        lease_draw = max(lease - cash, 0.)
        operating_draw = max(-(cash + lease_draw + profit), 0.)
        draw = lease_draw + operating_draw
        if draw > remaining + TOL:
            raise ValueError("Operating cash deficit exceeds unused credit")
        after_cash, after_credit, after_debt = cash + draw + profit, remaining - draw, debt + draw
        checks = {"cash_before": cash, "remaining_credit_before": remaining,
                  "outstanding_principal_before": debt, "cash_after_lease": cash + lease_draw - lease,
                  "lease_draw": lease_draw, "operating_draw": operating_draw, "credit_draw": draw,
                  "cash_after": after_cash, "remaining_credit_after": after_credit,
                  "outstanding_principal_after": after_debt, "wom_pre": own, "wom_o_pre": rival}
        for key, wanted in checks.items():
            equal(raw[key], wanted, key)
        equal(raw.get("budget", raw.get("budget_before")), cash + remaining, "opening lease budget")
        for key, wanted in (("cumulative_credit_draw", after_debt), ("cumulative_interest_paid", 0.)):
            if key in raw:
                equal(raw[key], wanted, key)
        demand, served, unmet = (number(raw[k], k) for k in ("total_demand", "total_served", "total_unmet"))
        if min(demand, served, unmet) < 0:
            raise ValueError("Negative representative-day counts")
        equal(demand, served + unmet, "demand identity")
        after_own, after_rival = number(raw["wom_post"], "own WOM"), number(raw["wom_o_post"], "rival WOM")
        kappa = number(raw["kappa"], "WOM normalization kappa")
        comp = number(raw["comp_demand_total"], "competitor demand")
        if kappa <= 0 or comp < 0:
            raise ValueError("Invalid saved WOM normalization/competitor demand")
        if enabled:
            equal(after_own, (1 - configuration["WOM_DECAY_RATE"]) * own +
                  (configuration["LAMBDA_1"] * served - configuration["LAMBDA_2"] * unmet) / kappa, "own WOM transition")
            equal(after_rival, (1 - configuration["WOM_DECAY_RATE"]) * rival +
                  configuration["LAMBDA_O"] * (comp + unmet) / kappa, "rival WOM transition")
        else:
            for key in ("wom_pre", "wom_o_pre", "wom_post", "wom_o_post"):
                equal(raw[key], 0., "disabled " + key)
            for key in ("wom_marginal_value", "current_wom_reward", "wom_reward"):
                if key in raw:
                    equal(raw[key], 0., "disabled " + key)
        quality = raw.get("quality") or {}
        proxy = quality.get("objective", raw.get("proxy_objective"))
        if kind == "fixed" and proxy is not None:
            equal(proxy, profit, "fixed immediate objective")
        normalized.append({"quarter": index + 1, "fleet": int(fleet), "r_cont": renew, "r_new": new,
            "actual_profit_yuan": profit, "total_lease_cost_yuan": lease, "budget_before_yuan": cash + remaining,
            "lease_budget_slack_yuan": cash + remaining - lease, "cash_before_yuan": cash, "cash_after_yuan": after_cash,
            "remaining_credit_before_yuan": remaining, "remaining_credit_after_yuan": after_credit,
            "outstanding_principal_yuan": after_debt, "lease_draw_yuan": lease_draw, "operating_draw_yuan": operating_draw,
            "credit_draw_yuan": draw, "interest_paid_yuan": 0., "wom_pre": own, "wom_post": after_own,
            "wom_o_pre": rival, "wom_o_post": after_rival, "total_demand_representative_day": demand,
            "total_served_representative_day": served, "total_unmet_representative_day": unmet,
            "service_rate": served / demand if demand else 0., "service_weighted_avg_price_yuan_per_15min": number(raw["avg_price"], "price"),
            "kappa": kappa, "comp_demand_total": comp, "proxy_objective": proxy,
            **{key: quality.get(key, raw.get(key)) for key in ("status", "mip_gap", "mip_gap_basis", "obj_bound", "absolute_gap", "objective_offset")},
            "solve_time_sec": quality.get("solve_time_sec", raw.get("solve_time_sec", raw.get("solve_time")))})
        cash, remaining, debt, own, rival, previous = after_cash, after_credit, after_debt, after_own, after_rival, fleet
    if funding is not None:
        for key, wanted in (("credit_limit_total", credit), ("total_draw", debt), ("outstanding_principal", debt),
                             ("total_interest", 0.), ("final_cash", cash), ("final_remaining_credit", remaining)):
            equal(funding[key], wanted, "saved funding summary " + key)
        for key in ("annual_interest_rate", "loan_period_interest_rate"):
            if key in funding:
                equal(funding[key], 0., "funding summary " + key)
        if funding.get("funding_timing_version", funding.get("financing_version", FINANCING_VERSION)) != FINANCING_VERSION:
            raise ValueError("Funding summary financing version differs")
    demand = sum(r["total_demand_representative_day"] for r in normalized)
    served = sum(r["total_served_representative_day"] for r in normalized)
    slack = min(normalized, key=lambda r: r["lease_budget_slack_yuan"])
    totals = {"actual_total_profit_yuan": sum(r["actual_profit_yuan"] for r in normalized),
              "total_credit_draw_yuan": debt, "outstanding_principal_yuan": debt,
              "total_interest_yuan": 0., "final_cash_yuan": cash, "final_remaining_credit_yuan": remaining,
              "credit_usage_fraction": debt / credit, "min_lease_budget_slack_yuan": slack["lease_budget_slack_yuan"],
              "min_slack_quarter": slack["quarter"], "min_lease_budget_slack_fraction": min(r["lease_budget_slack_yuan"] / max(r["budget_before_yuan"], 1.) for r in normalized),
              "sum_representative_day_demand": demand, "sum_representative_day_served": served,
              "sum_representative_day_unmet": demand - served, "weighted_service_rate": served / demand if demand else 0.,
              "service_flow_weighted_avg_price": sum(r["service_weighted_avg_price_yuan_per_15min"] * r["total_served_representative_day"] for r in normalized) / served if served else 0.}
    return totals, normalized


def replay_credit(records, credit=30_000_000.):
    """Evaluate the same saved fixed execution with a smaller credit, no solver."""
    cash, remaining, debt = 0., float(credit), 0.
    rows = []
    for index, raw in enumerate(records):
        lease = number(raw["total_lease_cost"], "saved lease")
        profit = number(raw.get("current_profit", raw.get("objective")), "saved profit")
        lease_draw = max(lease - cash, 0.)
        operating_draw = max(-(cash + lease_draw + profit), 0.)
        draw = lease_draw + operating_draw
        row = {"quarter": index + 1, "cash_before_yuan": cash, "remaining_credit_before_yuan": remaining,
               "lease_cost_yuan": lease, "lease_budget_slack_yuan": cash + remaining - lease,
               "lease_draw_yuan": lease_draw, "operating_draw_yuan": operating_draw}
        if draw > remaining + TOL:
            rows.append({**row, "feasible": False})
            return {"credit_limit_yuan": credit, "feasible": False, "first_infeasible_quarter": index + 1,
                    "reason": "upfront_lease" if lease_draw > remaining + TOL else "closing_operating_deficit",
                    "required_extra_credit_yuan": draw - remaining, "complete_policy_profit_recomputed": False,
                    "quarters": rows, "is_reoptimization": False}
        cash, remaining, debt = cash + draw + profit, remaining - draw, debt + draw
        rows.append({**row, "feasible": True, "cash_after_yuan": cash, "remaining_credit_after_yuan": remaining,
                     "outstanding_principal_yuan": debt})
    return {"credit_limit_yuan": credit, "feasible": True, "first_infeasible_quarter": None,
            "total_credit_draw_yuan": debt, "final_cash_yuan": cash, "final_remaining_credit_yuan": remaining,
            "actual_total_profit_yuan": sum(number(r.get("current_profit", r.get("objective")), "saved profit") for r in records),
            "quarters": rows, "is_reoptimization": False}


def verify_capsules(records, directory, sources, *, enabled=None):
    import numpy as np
    artifacts = []
    for index, row in enumerate(records):
        filename = row.get("stage_capsule_file", row.get("capsule_file"))
        digest = row.get("stage_capsule_sha256", row.get("capsule_sha256"))
        if not filename or not digest:
            raise ValueError("Missing complete selected price/demand/flow capsule")
        path = child(directory, filename)
        if capture(path, sources) != digest:
            raise ValueError("Selected execution capsule fingerprint differs")
        with fs_path(path).open("rb") as stream, np.load(stream, allow_pickle=False) as capsule:
            if enabled is not None and "wom_feedback_enabled" in capsule and bool(capsule["wom_feedback_enabled"].item()) is not enabled:
                raise ValueError("Selected capsule WOM switch differs")
            if enabled is not None and "model_variant" in capsule and str(capsule["model_variant"].item()) != ("wom_feedback_on_v1" if enabled else "wom_feedback_off_v1"):
                raise ValueError("Selected capsule model variant differs")
            for name in ("prices", "od", "flows", "arc_ids", "arc_meta"):
                if name not in capsule:
                    raise ValueError("Selected capsule lacks " + name)
                if not np.isfinite(capsule[name]).all():
                    raise ValueError("Selected capsule contains nonfinite values")
            prices, od, flows, ids, meta = (capsule[name] for name in ("prices", "od", "flows", "arc_ids", "arc_meta"))
            if (prices.shape != od.shape or od.ndim != 3 or (od < 0).any() or
                    ids.ndim != 1 or flows.shape != ids.shape or (flows < -1e-6).any() or
                    meta.ndim != 2 or meta.shape != (len(ids), 6) or
                    not np.issubdtype(ids.dtype, np.integer) or not np.issubdtype(meta.dtype, np.integer) or
                    len(set(ids.tolist())) != len(ids) or not np.array_equal(ids, meta[:, 0]) or
                    ((meta[:, 1] < 0) | (meta[:, 1] > 5)).any()):
                raise ValueError("Invalid selected capsule shape/arc metadata")
            equal(od.sum(), row["total_demand"], "capsule demand total")
            equal(flows[meta[:, 1] == 0].sum(), row["total_served"], "capsule service total")
            fleet = row.get("fleet_size", row.get("fleet"))
            equal(flows[meta[:, 1] == 4].sum(), fleet, "capsule initial fleet")
            equal(flows[meta[:, 1] == 5].sum(), fleet, "capsule final fleet")
            service = meta[:, 1] == 0
            if service.any():
                coords = meta[service][:, [2, 3, 4]]
                if (coords < 0).any() or any((coords[:, axis] >= od.shape[axis]).any() for axis in range(3)):
                    raise ValueError("Service price indices outside saved matrices")
                weighted = (flows[service] * prices[tuple(coords.T)]).sum()
                served = number(row["total_served"], "served")
                equal(weighted / served if served else 0., row["avg_price"], "capsule service-weighted price")
        artifacts.append({"quarter": index + 1, "kind": "full_price_demand_flow_capsule", "path": str(path), "sha256": digest,
                          "array_content_checks_passed": True, "full_network_flow_conservation_reverified": False})
    return artifacts


def selected_capsule_records(records, selected_dir, scene, sources, *, selection=None, data_sha256=None):
    """Attach separately indexed ADP matrices to a temporary copy of scalars."""
    if all(r.get("stage_capsule_file", r.get("capsule_file")) for r in records):
        return records
    index = _load(selected_dir / "selected_capsules/index.json", sources)
    entries = index.get("stages", index.get("entries", index.get("capsules", []))) if isinstance(index, dict) else index
    if len(entries) != 12 or [r.get("stage", r.get("stage0")) for r in entries] != list(range(12)):
        raise ValueError("Selected ADP execution capsule index is not twelve ordered quarters")
    if data_sha256 is not None and index.get("data_sha256") != data_sha256:
        raise ValueError("Selected capsule data fingerprint differs")
    if selection is not None:
        for key in ("selected_phase", "selected_iteration"):
            if index.get(key) != selection.get(key):
                raise ValueError("Selected capsule policy metadata differs: " + key)
        equal(index.get("selected_total_profit"), selection["selected_total_profit"], "capsule selected total")
    output = []
    for raw, entry in zip(records, entries):
        mode = entry.get("model_profile", index.get("model_profile", {}) if isinstance(index, dict) else {})
        model_profile(mode, scene["wom_feedback_enabled"])
        output.append({**raw, "capsule_file": entry["capsule_file"],
                       "capsule_sha256": entry.get("sha256", entry.get("capsule_sha256"))})
    return output


def drawdown(values):
    peak, maximum = -math.inf, 0.
    for value in values:
        peak = max(peak, value)
        maximum = max(maximum, peak - value)
    return maximum if values else None


def quality_summary(rows):
    counts = {}
    gaps, runtimes = [], []
    for raw in rows:
        row = raw.get("quality") or raw
        status = row.get("status") or "unknown"
        counts[status] = counts.get(status, 0) + 1
        try:
            gap = float(row.get("mip_gap"))
            if math.isfinite(gap):
                gaps.append(gap)
        except (TypeError, ValueError):
            pass
        runtime = row.get("solve_time_sec", row.get("solve_time"))
        try:
            runtime = float(runtime)
            if math.isfinite(runtime):
                runtimes.append(runtime)
        except (TypeError, ValueError):
            pass
    return {"record_count": len(rows), "status_counts": counts, "max_recorded_proxy_mip_gap": max(gaps, default=None),
            "available_gurobi_runtime_sec": sum(runtimes) if runtimes else None,
            "runtime_record_count": len(runtimes), "missing_runtime_is_unavailable_not_zero": True,
            "is_full_horizon_profit_error_bound": False}


def solve_ledger(run, state, sources):
    path = run / "solve_calls.jsonl"
    if not fs_path(path).is_file():
        return {"available": False, "saved_model_call_count": state.get("solve_count"),
                "is_complete_cost_accounting": False, "reason": "No invocation ledger saved"}
    capture(path, sources)
    starts, ends, warnings = {}, {}, []
    with fs_path(path).open(encoding="utf-8-sig") as stream:
        for line, text in enumerate(stream, 1):
            try:
                entry = json.loads(text)
            except json.JSONDecodeError:
                warnings.append("Incomplete ledger line " + str(line))
                continue
            event, identity = entry.get("event"), entry.get("call_id")
            if event == "started":
                if identity in starts:
                    warnings.append("Duplicate started call " + str(identity))
                starts[identity] = entry
            elif event in ("returned_result", "no_result", "exception"):
                if identity in ends:
                    warnings.append("Duplicate terminal call " + str(identity))
                ends[identity] = entry
            else:
                warnings.append("Unknown ledger event at " + str(line))
    unmatched = sorted(set(starts) - set(ends))
    orphan = sorted(set(ends) - set(starts))
    by_kind, by_outcome, quality, walls = {}, {}, [], []
    for identity, item in starts.items():
        kind = item.get("kind", "unknown")
        by_kind[kind] = by_kind.get(kind, 0) + 1
        terminal = ends.get(identity)
        outcome = terminal.get("event") if terminal else "outcome_unknown"
        by_outcome[outcome] = by_outcome.get(outcome, 0) + 1
        if terminal:
            if terminal.get("quality"):
                quality.append(terminal["quality"])
            try:
                wall = float(terminal.get("wall_seconds"))
                if math.isfinite(wall):
                    walls.append(wall)
            except (TypeError, ValueError):
                pass
    complete = (not warnings and not orphan and not unmatched and not state.get("solve_ledger_cost_may_be_incomplete") and
                state.get("solve_entry_attempt_count", len(starts)) == len(starts))
    return {"available": True, "invocation_entry_count": len(starts), "invocations_by_kind": by_kind,
            "outcomes": by_outcome, "known_budget_precheck_skip_count": sum(r.get("budget_precheck_would_skip") is True for r in starts.values()),
            "incomplete_call_ids": unmatched, "orphan_terminal_call_ids": orphan,
            "available_invocation_wall_seconds": sum(walls) if walls else None,
            "wall_time_record_count": len(walls), "saved_model_call_count": state.get("solve_count"),
            "saved_entry_attempt_count": state.get("solve_entry_attempt_count"),
            "is_complete_cost_accounting": complete, "write_error_flag": bool(state.get("solve_ledger_cost_may_be_incomplete")),
            "quality": quality_summary(quality), "warnings": warnings,
            "interpretation": "Entries include model building and budget prechecks; they are not all proof that Gurobi optimize ran. Incomplete/nonfinite cost is unavailable, not zero."}


def projected_fit(samples):
    """Width-weighted decreasing-slope projection, anchored at the first point."""
    points = sorted(samples)
    if len(points) < 2:
        return None
    values = [samples[p] for p in points]
    widths = [b - a for a, b in zip(points, points[1:])]
    slopes = [(b - a) / w for a, b, w in zip(values, values[1:], widths)]
    blocks = [[s * w, w, 1] for s, w in zip(slopes, widths)]
    index = 0
    while index < len(blocks) - 1:
        if blocks[index][0] / blocks[index][1] < blocks[index + 1][0] / blocks[index + 1][1]:
            left, right = blocks[index], blocks.pop(index + 1)
            for i in range(3):
                left[i] += right[i]
            index = max(0, index - 1)
        else:
            index += 1
    projected = [s / w for s, w, count in blocks for _ in range(count)]
    fitted = [values[0]]
    for width, slope in zip(widths, projected):
        fitted.append(fitted[-1] + width * slope)
    return {"sample_points": points, "raw_values": values, "raw_slopes": slopes,
            "projected_slopes": projected, "projected_values": fitted,
            "raw_nonconcave": any(a < b for a, b in zip(slopes, slopes[1:])),
            "max_point_value_distortion_yuan": max(abs(a - b) for a, b in zip(values, fitted)),
            "interpretation": "Offline approximation diagnostic, not proof of true concavity or convergence"}


def rollout_diagnostics(run, scene, manifest, sources):
    path = run / "adp_rollout_all_stages.csv"
    if not fs_path(path).is_file():
        return {"available": False, "successful_path_count": 0}
    capture(path, sources)
    code = logical(manifest.get("source_dir", manifest.get("code_directory"))) / "value_function.py"
    weighted = False
    if fs_path(code).is_file():
        capture(code, sources)
        tree = ast.parse(fs_path(code).read_text(encoding="utf-8-sig"))
        methods = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_project_concave"]
        weighted = any(isinstance(n, ast.Attribute) and n.attr == "seg_widths" for f in methods for n in ast.walk(f))
    curves, quality, identity_errors, paths = {}, [], [], []
    with fs_path(path).open(encoding="utf-8-sig", newline="") as stream:
        for line, raw in enumerate(csv.DictReader(stream), 2):
            if raw.get("model_variant") != scene["model_variant"] or raw.get("wom_feedback_enabled", "").lower() != str(scene["wom_feedback_enabled"]).lower():
                raise ValueError("Rollout CSV WOM mode differs at line " + str(line))
            profit, continuation, target, reward, full = (number(raw[k], k) for k in (
                "current_profit", "continuation_value", "vf_continuation_value", "current_wom_reward", "full_rollout_value"))
            equal(target, continuation - reward / .99, "rollout residual target")
            equal(profit + .99 * target + reward, full, "rollout reward identity")
            if not scene["wom_feedback_enabled"]:
                equal(reward, 0., "disabled rollout WOM reward")
            identity_errors.append(abs(profit + .99 * target + reward - full))
            stage = int(raw["stage_idx"])
            key = (raw["round"], raw.get("policy_mode"), stage)
            context = {k: raw.get(k) for k in ("reference_budget", "reference_wom", "reference_wom_o", "reference_prev_fleet", "iteration", "policy_version")}
            group = curves.setdefault(key, {"samples": {}, "context": context, "same_context": True, "lines": []})
            group["same_context"] &= context == group["context"]
            group["samples"][number(raw["candidate_fleet"], "candidate fleet")] = target
            group["lines"].append(line)
            current = json.loads(raw.get("current_quality") or "{}")
            stages = json.loads(raw.get("stage_rows") or "[]")
            if current:
                quality.append(current)
            quality.extend(s["quality"] for s in stages if s.get("quality"))
            paths.append({"source_csv_line": line, "round": raw["round"], "stage_idx": stage,
                          "candidate_fleet": number(raw["candidate_fleet"], "fleet"), "saved_future_stage_count": len(stages)})
    groups = [{"round": k[0], "policy_mode": k[1], "stage_idx": k[2], "context": g["context"],
        "same_context_for_all_points": g["same_context"], "source_csv_lines": g["lines"],
        "raw_samples": [{"fleet": p, "residual_continuation": v} for p, v in sorted(g["samples"].items())],
        "fit": projected_fit(g["samples"]) if weighted and g["same_context"] else None,
        "positive_domain_fit": projected_fit({p: v for p, v in g["samples"].items() if p > 0}) if weighted and g["same_context"] else None}
        for k, g in curves.items()]
    return {"available": True, "successful_path_count": len(paths), "successful_paths": paths,
        "groups": groups, "projection_width_weighted_from_authenticated_saved_source": weighted,
        "reward_identity_max_abs_error_yuan": max(identity_errors, default=None), "saved_quarter_quality": quality_summary(quality),
        "record_count_is_total_solver_call_count": False,
        "cost_note": "Successful path CSV omits failed/interrupted paths and LP and can repeat a solved stage; use run_state for calls"}


def _load(path, sources):
    capture(path, sources)
    return read_json(path)


def _adp(run, scene, cfg, manifest, sources):
    state = _load(run / "run_state.json", sources)
    model_profile(state.get("model_profile", state), scene["wom_feedback_enabled"])
    selected_dir = child(run, state.get("selected_results_dir") or run)
    payload = _load(run / "run_stage_records.json", sources)
    selected_payload = payload if selected_dir == run else _load(selected_dir / "run_stage_records.json", sources)
    for saved in (payload, selected_payload):
        model_profile(saved.get("model_profile", saved), scene["wom_feedback_enabled"])
    selection = _load(selected_dir / "adp_policy_selection.json", sources)
    funding = _load(selected_dir / "adp_funding_summary.json", sources)
    records = selected_payload["final_selected"]
    totals, rows = reconcile(records, scene["credit_limit"], "adp", scene["wom_feedback_enabled"], cfg, funding=funding)
    equal(selection["selected_total_profit"], totals["actual_total_profit_yuan"], "selected ADP total")
    forwards = payload.get("forwards", []) + ([] if selected_payload is payload else selected_payload.get("forwards", []))
    matching = [f for f in forwards if (f.get("iteration") == selection["selected_iteration"] or
                selection["selected_phase"] == "final_eval_candidate") and
                f.get("phase_label") == selection["selected_phase"] and f.get("stage_records") == records]
    if not matching:
        raise ValueError("Selected ADP policy has no identical recorded complete source forward")
    train, seen = [], {}
    for entry in forwards:
        if len(entry.get("stage_records", [])) != 12:
            continue
        identity = (entry["phase_label"], entry["iteration"])
        if identity in seen:
            if entry["stage_records"] != seen[identity]:
                raise ValueError("Repeated ADP source identity has different quarter records")
            continue
        seen[identity] = entry["stage_records"]
        metrics, _ = reconcile(entry["stage_records"], scene["credit_limit"], "adp", scene["wom_feedback_enabled"], cfg)
        if entry.get("total_profit") is not None:
            equal(entry["total_profit"], metrics["actual_total_profit_yuan"], "training forward total")
        if entry["phase_label"] in ("train", "greedy_init", "final_eval_candidate") and metrics["actual_total_profit_yuan"] > totals["actual_total_profit_yuan"] + TOL:
            raise ValueError("ADP selection failed to preserve the best complete eligible forward")
        if entry["phase_label"] != "train":
            continue
        train.append({"iteration": entry["iteration"], "actual_total_profit_yuan": metrics["actual_total_profit_yuan"],
                      "selected_source": selection["selected_phase"] == "train" and selection["selected_iteration"] == entry["iteration"]})
    train.sort(key=lambda r: r["iteration"])
    if any(r["actual_total_profit_yuan"] > totals["actual_total_profit_yuan"] + TOL for r in train):
        raise ValueError("ADP selection failed to preserve the best complete training forward")
    best = max(train, key=lambda r: r["actual_total_profit_yuan"], default=None)
    last = train[-1] if train else None
    stop = state.get("training_stop_diagnostic") or {}
    diagnostics_path = run / "adp_rollout_training_diagnostics.json"
    diagnostic = _load(diagnostics_path, sources) if fs_path(diagnostics_path).is_file() else {}
    if diagnostic.get("stop"):
        if stop and diagnostic["stop"] != stop:
            raise ValueError("Saved ADP stop diagnostics disagree")
        stop = diagnostic["stop"]
    complete = bool(train and state.get("status") == "completed")
    totals.update(status="completed_ADP" if complete else ("baseline_only" if not train else "partial_ADP"),
        worker_status=state.get("status"), complete_training=complete, complete_train_count=len(train),
        selected_phase=selection["selected_phase"], selected_iteration=selection["selected_iteration"],
        best_train_iteration=best["iteration"] if best else None,
        best_train_profit_yuan=best["actual_total_profit_yuan"] if best else None,
        last_train_profit_yuan=last["actual_total_profit_yuan"] if last else None,
        last_below_best_yuan=best["actual_total_profit_yuan"] - last["actual_total_profit_yuan"] if best and last else None,
        max_train_drawdown_yuan=drawdown([r["actual_total_profit_yuan"] for r in train]),
        stop_reason=stop.get("reason"), rotation_complete=stop.get("rotation_complete"), active_bins_ready=stop.get("active_bins_ready"),
        solve_count=state.get("solve_count"), elapsed_seconds=state.get("elapsed_seconds"))
    selected_quality = quality_summary(records)
    ledger = solve_ledger(run, state, sources)
    totals.update(selected_max_proxy_mip_gap=selected_quality["max_recorded_proxy_mip_gap"],
                  selected_path_available_gurobi_runtime_sec=selected_quality["available_gurobi_runtime_sec"],
                  solve_entry_attempt_count=ledger.get("invocation_entry_count"), cost_accounting_complete=ledger.get("is_complete_cost_accounting"))
    artifacts = verify_capsules(selected_capsule_records(records, selected_dir, scene, sources,
        selection=selection, data_sha256=manifest["data_sha256"]), selected_dir, sources, enabled=scene["wom_feedback_enabled"])
    return totals, rows, train, [], {"training_stop": stop, "saved_training_diagnostics": diagnostic,
        "rollout": rollout_diagnostics(run, scene, manifest, sources), "selected_quality": selected_quality,
        "solve_invocation_cost": ledger,
        "selected_records": records, "solve_count_basis": "run_state model-call count includes MILP and LP; missing is unavailable, not zero"}, artifacts


def _fixed(run, scene, cfg, manifest, sources):
    search = _load(run / "search_result.json", sources)
    directory = child(run, search.get("best_candidate_directory", search.get("best_directory")))
    summary = _load(directory / "fixed_fleet_summary.json", sources)
    if summary.get("feasible") is not True or summary.get("status_tag") != "completed_feasible":
        raise ValueError("Selected fixed policy has no complete feasible trajectory")
    if summary.get("provenance") != manifest.get("expected"):
        raise ValueError("Fixed candidate provenance differs from its frozen scene")
    profile(summary["financing_profile"])
    equal(summary["credit_limit"], scene["credit_limit"], "fixed credit")
    equal(summary["p_o"], scene["p_o"], "fixed competitor price")
    fleet = int(search["best_fleet"])
    equal(summary["fixed_fleet"], fleet, "selected fixed fleet")
    records = summary["stage_metrics"]
    totals, rows = reconcile(records, scene["credit_limit"], "fixed", scene["wom_feedback_enabled"], cfg,
                             funding=summary["funding"], fixed_fleet=fleet)
    equal(summary["three_year_profit"], totals["actual_total_profit_yuan"], "fixed saved total")
    equal(search["best_profit"], totals["actual_total_profit_yuan"], "fixed search best total")
    candidates = search.get("evaluated_candidates", [])
    verified, attempts, walls, attempt_quality, unknown_attempts = [], [], [], [], 0
    seen = set()
    for saved in candidates:
        candidate_fleet = int(saved["fixed_fleet"])
        if candidate_fleet in seen or candidate_fleet < 1:
            raise ValueError("Duplicate/invalid fixed candidate fleet")
        seen.add(candidate_fleet)
        candidate = child(run, saved.get("candidate_dir", f"candidates/F{candidate_fleet:04d}"))
        saved_summary = _load(candidate / "fixed_fleet_summary.json", sources)
        if saved_summary.get("provenance") != manifest["expected"]:
            raise ValueError("Search candidate belongs to another frozen mode/scenario")
        prefix = saved_summary.get("stage_metrics", [])
        if [r.get("stage") for r in prefix] != list(range(1, len(prefix) + 1)) or len(prefix) > 12:
            raise ValueError("Fixed search candidate has invalid quarter prefix")
        for quarter, raw in enumerate(prefix, 1):
            commit = _load(candidate / f"q{quarter:02d}.json", sources)
            if commit != raw:
                raise ValueError("Candidate summary differs from its committed quarter")
            if raw.get("provenance", manifest["expected"]) != manifest["expected"]:
                raise ValueError("Candidate quarter provenance differs")
        if saved_summary.get("status_tag") == "completed_feasible":
            measured, _ = reconcile(prefix, scene["credit_limit"], "fixed", scene["wom_feedback_enabled"], cfg,
                funding=saved_summary["funding"], fixed_fleet=candidate_fleet)
            equal(saved_summary["three_year_profit"], measured["actual_total_profit_yuan"], "candidate complete total")
            equal(saved["three_year_profit"], measured["actual_total_profit_yuan"], "candidate scan total")
            if saved.get("status_tag") != "completed_feasible" or saved.get("feasible") is not True:
                raise ValueError("Complete fixed candidate is incorrectly ranked as unresolved")
        elif saved.get("status_tag") == "completed_feasible":
            raise ValueError("Scan claims a complete candidate with no complete source")
        for attempt_path in sorted(fs_path(candidate).glob("attempt_*.json")):
            attempt = _load(attempt_path, sources)
            if attempt.get("provenance") != manifest["expected"] or attempt.get("fixed_fleet") != candidate_fleet:
                raise ValueError("Fixed solve-attempt provenance differs")
            equal(attempt["credit_limit"], scene["credit_limit"], "fixed attempt credit")
            attempts.append(attempt)
            if attempt.get("quality"):
                attempt_quality.append(attempt["quality"])
            try:
                wall = float(attempt.get("wall_seconds"))
                if math.isfinite(wall):
                    walls.append(wall)
            except (TypeError, ValueError):
                pass
            unknown_attempts += attempt.get("status") == "started"
        verified.append({**saved, "source_summary_sha256": capture(candidate / "fixed_fleet_summary.json", sources),
                         "source_completed_quarter_count": len(prefix)})
    scope = search.get("search_scope")
    if isinstance(scope, dict):
        evaluated = sorted(seen)
        if scope.get("evaluated_fleets") is not None and scope["evaluated_fleets"] != evaluated:
            raise ValueError("Fixed search coverage differs from saved candidate scan")
        upper = scope.get("initial_upper_bound")
        if upper is not None and scope.get("unsearched_fleets") is not None and scope["unsearched_fleets"] != sorted(set(range(1, int(upper) + 1)) - seen):
            raise ValueError("Fixed unsearched coverage differs")
    feasible = [r for r in candidates if r.get("feasible") is True and r.get("status_tag") == "completed_feasible"]
    if not any(int(r["fixed_fleet"]) == fleet for r in feasible):
        raise ValueError("Selected fleet absent from recorded complete search candidates")
    if any(number(r["three_year_profit"], "candidate total") > totals["actual_total_profit_yuan"] + TOL for r in feasible):
        raise ValueError("Fixed search failed to select its best recorded completed candidate")
    status = search.get("status")
    totals.update(status=status, complete_search=status in ("completed", "completed_with_unresolved"), best_fleet=fleet,
        recorded_candidate_count=len(candidates), feasible_candidate_count=len(feasible),
        unresolved_candidate_count=sum(r.get("status_tag") == "unresolved" for r in candidates),
        search_scope=search.get("search_scope"), global_optimum_claimed=False,
        solve_count=len(attempts) if attempts else None,
        solve_entry_attempt_count=len(attempts) if attempts else None,
        cost_accounting_complete=bool(attempts and not unknown_attempts and len(walls) == len(attempts)),
        available_solve_invocation_wall_seconds=sum(walls) if walls else None,
        elapsed_seconds=search.get("elapsed_seconds"))
    scan = [{key: value for key, value in r.items() if not isinstance(value, (list, dict))} for r in verified]
    artifacts = verify_capsules(records, directory, sources, enabled=scene["wom_feedback_enabled"])
    selected_quality = quality_summary(records)
    totals.update(selected_max_proxy_mip_gap=selected_quality["max_recorded_proxy_mip_gap"],
                  selected_path_available_gurobi_runtime_sec=selected_quality["available_gurobi_runtime_sec"])
    return totals, rows, [], scan, {"search_scope": search.get("search_scope"), "saved_search_result": search,
        "selected_records": records, "fixed_policy_credit30m_replay": replay_credit(records),
        "selected_quality": selected_quality, "search_attempt_quality": quality_summary(attempt_quality),
        "solve_invocation_cost": {"available_attempt_count": len(attempts), "incomplete_attempt_count": unknown_attempts,
            "available_invocation_wall_seconds": sum(walls) if walls else None,
            "attempts_are_not_all_proof_gurobi_optimize_ran": True},
        "search_coverage": {"tested_integer_fleets": sorted({int(r["fixed_fleet"]) for r in candidates}),
                            "exhaustive_global_optimum_certified": False},
        "solve_count_basis": "saved attempt totals only; an interrupted attempt may have unknown solver outcome"}, artifacts


def contrasts(metrics):
    rows = {r["scenario"]: r for r in metrics if r.get("valid")}
    output = {}
    for name, left, right, interpretation in (
        ("wom_effect_within_adp", "adp_wom_on", "adp_wom_off", "Same-credit ADP WOM mechanism scenario difference"),
        ("wom_effect_within_fixed", "fixed_wom_on", "fixed_wom_off", "Same-credit fixed/myopic WOM mechanism scenario difference"),
        ("full_scheme_difference_with_wom", "adp_wom_on", "fixed_wom_on", "Composite strategy and capital difference"),
        ("full_scheme_difference_without_wom", "adp_wom_off", "fixed_wom_off", "Composite strategy and capital difference"),
        ("joint_scheme_difference", "adp_wom_on", "fixed_wom_off", "Composite strategy, capital and WOM mechanism difference")):
        if left in rows and right in rows:
            output[name] = {"difference_yuan": rows[left]["actual_total_profit_yuan"] - rows[right]["actual_total_profit_yuan"],
                "left": left, "right": right, "interpretation": interpretation,
                "all_inputs_normally_completed": all(rows[n].get("complete_training", rows[n].get("complete_search", False)) for n in (left, right))}
    if all(name in rows for name in SCENARIOS):
        output["difference_between_scheme_wom_effects"] = {
            "difference_yuan": output["wom_effect_within_adp"]["difference_yuan"] - output["wom_effect_within_fixed"]["difference_yuan"],
            "interpretation": "Difference between WOM scenario effects in two composite schemes; not a pure deployment interaction or synergy"}
    return output


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k, v in r.items() if not isinstance(v, (list, dict))))
    with fs_path(path).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    with fs_path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def analyze(batch_dir, output_dir=None, *, partial=False):
    batch = logical(batch_dir)
    output = logical(output_dir) if output_dir else batch / "analysis"
    if output == batch or not output.is_relative_to(batch):
        raise ValueError("Analysis output must be a new directory inside this batch")
    if fs_path(output).exists():
        raise FileExistsError("Preserving previous analysis; choose a new output directory")
    sources = {}
    plan = _load(batch / "batch_manifest.json", sources)
    validate_batch(batch, plan, sources)
    metrics, quarters, annual, training, scan, artifacts, details, errors = [], [], [], [], [], [], {}, []
    for scene in plan["scenarios"]:
        name = scene["name"]
        base = {"scenario": name, "kind": scene["kind"], "wom_feedback_enabled": scene["wom_feedback_enabled"],
                "model_variant": scene["model_variant"], "credit_limit_yuan": scene["credit_limit"], "p_o": scene["p_o"]}
        try:
            run = child(batch, scene.get("run_directory", name))
            manifest, cfg = validate_scene_manifest(batch, plan, scene, run, sources)
            result = _adp(run, scene, cfg, manifest, sources) if scene["kind"] == "adp" else _fixed(run, scene, cfg, manifest, sources)
            totals, qrows, trows, srows, evidence, arows = result
            collected_path = run / "scenario_result.json"
            if fs_path(collected_path).is_file():
                collected = _load(collected_path, sources)
                if "wom_feedback_enabled" in collected or "model_variant" in collected:
                    model_profile(collected, scene["wom_feedback_enabled"])
                if collected.get("integrity_error"):
                    raise ValueError("Collected result has an integrity error")
                if collected.get("actual_total_profit_yuan") is not None:
                    equal(collected["actual_total_profit_yuan"], totals["actual_total_profit_yuan"], "collected actual total")
                totals.update(collected_status=collected.get("status"), worker_returncode=collected.get("worker_returncode"),
                              collected_export_error=collected.get("error"))
                if collected.get("worker_returncode") not in (None, 0) or collected.get("status") in ("export_failed", "invalid_result", "failed", "cancelled"):
                    totals["complete_training" if scene["kind"] == "adp" else "complete_search"] = False
                    totals["status"] = "partial_ADP" if scene["kind"] == "adp" else "partial_fixed_search"
            metric = {**base, "valid": True, **totals, "value_function_gamma": .99,
                      "profit_reporting_version": REPORTING_VERSION, "bellman_convergence_claimed": False, "global_optimum_claimed": False}
            metrics.append(metric)
            quarters.extend({**base, **r} for r in qrows)
            training.extend({**base, **r} for r in trows)
            scan.extend({**base, **r} for r in srows)
            artifacts.extend({**base, **r} for r in arows)
            details[name] = evidence
            for year in range(1, 4):
                subset = qrows[(year - 1) * 4:year * 4]
                annual.append({**base, "year": year, "actual_profit_yuan": sum(r["actual_profit_yuan"] for r in subset),
                    "credit_draw_yuan": sum(r["credit_draw_yuan"] for r in subset), "end_fleet": subset[-1]["fleet"],
                    "end_wom": subset[-1]["wom_post"], "end_wom_o": subset[-1]["wom_o_post"],
                    "end_cash_yuan": subset[-1]["cash_after_yuan"], "end_remaining_credit_yuan": subset[-1]["remaining_credit_after_yuan"]})
        except Exception as error:
            metric = {**base, "valid": False, "status": "validation_failed_or_no_complete_saved_policy", "error": str(error)}
            metrics.append(metric)
            errors.append(metric)
    for path, wanted in sources.items():
        if sha256(path) != wanted:
            raise ValueError("Source changed during read-only analysis: " + path)
    completed = not partial and not errors and all(r.get("complete_training", r.get("complete_search", False)) for r in metrics)
    result = {"status": "completed" if completed else "partial_or_validation_errors", "explicit_partial": bool(partial),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "batch_id": plan.get("batch_id"),
        "no_solver_or_pickle_loaded": True, "results": metrics, "errors": errors, "contrasts": contrasts(metrics),
        "scenario_diagnostics": details, "same_capital_between_strategies": False,
        "pure_deployment_or_synergy_claimed": False, "profit_reporting_version": REPORTING_VERSION,
        "unit_notes": {"profit": "Direct sum of 12 quarterly profits after rent; zero interest; loan drawings excluded",
            "cash": "Includes loan drawings; no repayment and no revolving credit",
            "training": "gamma=.99 remains in value-function/Bellman training only",
            "demand": "Each quarter's 64-slot representative day, not actual three-year trips",
            "price": "Service-flow-weighted CNY per 15 minutes; full quote/OD/flow arrays indexed separately"}}
    lines = ["# 口碑反馈与部署方案四组实验", "", "本报告只读取同批冻结代码、数据和完整执行记录；利润为12季度扣租实际利润直接求和，贷款无息。ADP价值函数训练保留季度gamma=0.99。",
        "", "|组别|额度/万元|实际利润/万元|状态|", "|---|---:|---:|---|"]
    for row in metrics:
        profit = f"{row['actual_total_profit_yuan']/10000:.4f}" if row["valid"] else "未发布"
        lines.append(f"|{row['scenario']}|{row['credit_limit_yuan']/10000:g}|{profit}|{row['status']}|")
    lines += ["", "ADP有/无口碑两组同为3000万元，固定车队有/无口碑两组同为8000万元。组内差额描述关闭服务反馈口碑机制的模型情景差异；Bass市场扩散及其模仿项仍保留。关闭口碑改变了需求环境，不能直接称为同一真实市场里企业使用口碑信息的管理价值。",
        "ADP与固定组同时改变了额度、部署及定价前瞻。跨方案利润差描述完整方案的综合表现；两组口碑差额之差不能称为纯部署交互或协同效应。固定组逐季即期定价，所选规模是已搜索候选中的最佳规模，不是全整数/全期定价全局最优。"]
    for key, item in result["contrasts"].items():
        lines.append(f"\n{key}：{item['difference_yuan']/10000:.4f}万元。")
    for row in metrics:
        if not row["valid"]:
            lines.append(f"\n{row['scenario']}核验未通过：{row['error']}。其他已核验组继续保留。")
            continue
        lines.append(f"\n{row['scenario']}：累计真实提款/未偿本金{row['total_credit_draw_yuan']/10000:.4f}万元，末现金{row['final_cash_yuan']/10000:.4f}万元（含提款），末未提额度{row['final_remaining_credit_yuan']/10000:.4f}万元；第{row['min_slack_quarter']}季度最小租金预算余量{row['min_lease_budget_slack_yuan']/10000:.4f}万元。是否资金宽松应据路径诊断，不能只据名义额度判断。")
        if row["kind"] == "adp":
            lines.append(f"完整train共{row['complete_train_count']}轮，最佳训练轮{row['best_train_iteration']}，末轮低于最佳{(row['last_below_best_yuan'] or 0)/10000:.4f}万元，最大回撤{(row['max_train_drawdown_yuan'] or 0)/10000:.4f}万元。模型调用记录{row['solve_count']}次（含MILP与LP）；平台停止和保留历史最优均不是价值函数收敛证明。")
        else:
            replay = details[row["scenario"]]["fixed_policy_credit30m_replay"]
            lines.append(f"固定规模{row['best_fleet']}辆，记录候选{row['recorded_candidate_count']}个；选中轨迹按3000万元离线重放可行={replay['feasible']}，首次不可行季度={replay['first_infeasible_quarter']}。这是相同执行轨迹的资金核对，不是3000万元下重新优化。")
    lines += ["", "状态为partial、贪心兜底或核验失败的组不能称正常完成ADP。单季代理目标Gap/ObjBound不是12季度实际利润的误差界；成功回放记录数也不是含LP、失败路径在内的总求解成本。保存的训练诊断与固定规模搜索覆盖见JSON和CSV，缺失成本记为不可用。",
        "每季度需求/服务/未服务是64时段代表日计数，季度利润已计90天；12期计数之和不是三年实际人次。完整报价、需求和车辆流胶囊列于execution_artifacts.csv，验证有限性、总需求、服务总量、车队和价格均值；未再次逐节点检验完整网络流守恒。"]
    if not completed:
        lines.append("\n本报告明确为partial/核验错误快照，保留实际完成程度。")
    fs_path(output).mkdir(parents=True, exist_ok=False)
    write_json(output / "scenario_summary.json", result)
    for name, rows in (("scenario_metrics", metrics), ("quarterly_metrics", quarters), ("annual_metrics", annual),
                       ("training_iterations", training), ("fixed_search_scan", scan), ("execution_artifacts", artifacts)):
        write_csv(output / (name + ".csv"), rows)
    for name, evidence in details.items():
        write_json(output / (name + "_diagnostics.json"), evidence)
    fs_path(output / "brief_report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(output / "analysis_manifest.json", {"no_solver_or_pickle_loaded": True, "script_sha256": sha256(__file__),
        "source_files_sha256": sources, "files": [{"relative_path": p.name, "sha256": sha256(p)} for p in sorted(fs_path(output).iterdir()) if p.is_file()]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    result = analyze(args.batch_dir, args.output_dir, partial=args.partial)
    print(result["status"], flush=True)
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
