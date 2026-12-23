"""Authenticate the saved 7000万元 fixed-fleet search without importing a solver.

The frozen entry is renamed analyze_fixed_capital_experiment.py in batch/tools;
its reference helper is fixed_analysis_reference.py in that same directory.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import math
from pathlib import Path
import sys
import zipfile


def _reference_module():
    directory = Path(__file__).resolve().parent
    name = "fixed_analysis_reference.py" if directory.name == "tools" else "analyze_fixed_capital_experiment.py"
    path = directory / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing experiment-owned fixed analysis reference: {path}")
    spec = importlib.util.spec_from_file_location("_fixed_single_analysis_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference = _reference_module()
common = reference._common
fs_path, read_json, sha256 = common.fs_path, common.read_json, common.sha256
write_json, write_csv, close = common.write_json, reference.write_csv, common.close
TERMINAL = ("completed", "completed_with_unresolved")
CAPITAL = 70_000_000.


def _record_hash(path, sources, batch):
    value = str(path)
    if value.startswith("\\\\?\\UNC\\"):
        value = "\\\\" + value[8:]
    elif value.startswith("\\\\?\\"):
        value = value[4:]
    path = Path(value).resolve()
    if not path.is_relative_to(batch):
        raise ValueError("Source artifact escaped the authenticated batch")
    digest = sha256(path)
    sources[str(path.relative_to(batch))] = digest
    return digest


def _verify_frozen(batch, manifest, sources):
    code = Path(manifest["code_directory"]).resolve()
    if not code.is_relative_to(batch):
        raise ValueError("Frozen code escaped the batch")
    for name, digest in manifest["source_sha256"].items():
        if _record_hash(reference.child_path(code, name), sources, batch) != digest:
            raise ValueError("Frozen source fingerprint differs: " + name)
    data = Path(manifest["data_file"]).resolve()
    if _record_hash(data, sources, batch) != manifest["data_sha256"]:
        raise ValueError("Frozen data fingerprint differs")
    entry = batch / "tools/analyze_fixed_capital_experiment.py"
    if _record_hash(entry, sources, batch) != manifest["analysis_script_sha256"]:
        raise ValueError("Frozen analysis entry fingerprint differs")
    dependencies = manifest.get("dependencies_sha256", {})
    if "tools/fixed_analysis_reference.py" not in dependencies:
        raise ValueError("Missing frozen fixed analysis reference fingerprint")
    for name, digest in dependencies.items():
        if _record_hash(reference.child_path(batch, name), sources, batch) != digest:
            raise ValueError("Frozen dependency fingerprint differs: " + name)
    # Root-script invocation remains useful for repair, but uses exactly the
    # same captured reference/common bytes as the frozen analysis tool.
    if sha256(reference.__file__) != dependencies["tools/fixed_analysis_reference.py"]:
        raise ValueError("Loaded fixed analysis reference differs from the frozen dependency")
    if sha256(common.__file__) != manifest["source_sha256"]["fixed_capital_common.py"]:
        raise ValueError("Loaded read-only helper differs from the frozen code")
    reference.financing(manifest["financing_profile"])
    configuration = manifest["configuration"]
    for name, value in (("N_STAGES", 12), ("P_O", 10), ("GAMMA", .99),
                        ("DAYS_PER_STAGE", 90), ("C_LEASE_BASE", 300), ("LEASE_RENEWAL_RATE", .8)):
        close(configuration[name], value, "saved configuration " + name)


def _verify_prefix(rows, expected, fleet, credit):
    """Check a partial candidate's committed ledger, without completing it."""
    cash, remaining, debt, own, rival = 0., credit, 0., 0., 0.
    if [r.get("stage") for r in rows] != list(range(1, len(rows) + 1)) or len(rows) > 12:
        raise ValueError("Candidate quarter prefix is not contiguous")
    for i, row in enumerate(rows):
        if row.get("provenance") != expected:
            raise ValueError("Committed quarter provenance differs")
        close(row["credit_limit"], credit, "quarter credit")
        close(row["fleet"], fleet, "quarter fixed fleet")
        renew = fleet if i else 0
        close(row["r_cont"], renew, "canonical renewal")
        close(row["r_new"], fleet - renew, "canonical new lease")
        lease = 90 * (240 * renew + 300 * (fleet - renew))
        if lease > cash + remaining + .001:
            raise ValueError("Committed prefix opening lease is unaffordable")
        draw_lease = max(lease - cash, 0.)
        rate = float(expected["financing_profile"]["loan_period_interest_rate"])
        interest = rate * (debt + draw_lease)
        profit = common.finite(row["profit_before_interest"], "profit before interest") - interest
        draw_operating = max(-(cash + draw_lease + profit), 0.)
        drawing = draw_lease + draw_operating
        if drawing > remaining + .001:
            raise ValueError("Committed prefix closing draw exceeds the credit")
        for name, value in {
            "cash_before": cash, "remaining_credit_before": remaining,
            "outstanding_principal_before": debt, "budget_before": cash + remaining,
            "total_lease_cost": lease, "lease_draw": draw_lease,
            "operating_draw": draw_operating, "credit_draw": drawing,
            "cash_after_lease": cash + draw_lease - lease, "interest_paid": interest,
            "current_profit": profit, "operating_profit_before_lease": profit + interest + lease,
            "cash_after": cash + drawing + profit, "remaining_credit_after": remaining - drawing,
            "outstanding_principal_after": debt + drawing, "wom_pre": own, "wom_o_pre": rival,
        }.items():
            close(row[name], value, name)
        close(row["total_demand"], row["total_served"] + row["total_unmet"], "demand identity")
        if any(common.finite(row[name], name) < 0 for name in ("total_demand", "total_served", "total_unmet")):
            raise ValueError("Negative representative-day demand/service")
        own, rival = common.finite(row["wom_post"], "own WOM"), common.finite(row["wom_o_post"], "rival WOM")
        cash, remaining, debt = cash + drawing + profit, remaining - drawing, debt + drawing


def _attempt_cost(candidate, rows, expected, fleet, credit, sources, batch):
    attempts = {}
    for path in sorted(fs_path(candidate).glob("attempt_*.json")):
        item = read_json(path)
        if item.get("provenance") != expected or item.get("fixed_fleet") != fleet or item.get("credit_limit") != credit:
            raise ValueError("Solver attempt provenance/identity differs")
        status = item.get("status")
        if status not in ("started", "returned_result", "no_result", "exception"):
            raise ValueError("Unknown solver attempt status")
        if not 1 <= int(item["stage"]) <= 12:
            raise ValueError("Solver attempt quarter is invalid")
        for value, label in ((item.get("wall_seconds") or 0., "attempt wall time"),
                             ((item.get("quality") or {}).get("solve_time_sec") or 0., "Gurobi runtime")):
            if common.finite(value, label) < 0:
                raise ValueError("Negative solver time")
        _record_hash(path, sources, batch)
        attempts[path.name] = item
    for row in rows:
        filename = row.get("solve_attempt_file")
        if filename is None or filename not in attempts:
            raise ValueError("Committed quarter lacks its authenticated solve attempt")
        path = reference.child_path(candidate, filename)
        if _record_hash(path, sources, batch) != row.get("solve_attempt_sha256"):
            raise ValueError("Committed solve attempt fingerprint differs")
        if attempts[filename]["status"] != "returned_result" or attempts[filename]["stage"] != row["stage"]:
            raise ValueError("Committed quarter's solve attempt did not return this result")
    pending = sum(item["status"] == "started" for item in attempts.values())
    return {"solve_attempt_count": len(attempts),
            "incomplete_attempt_count": pending,
            "total_solver_wall_time_sec": sum(float(item.get("wall_seconds") or 0.) for item in attempts.values()),
            "total_gurobi_runtime_available_sec": sum(float((item.get("quality") or {}).get("solve_time_sec") or 0.) for item in attempts.values()),
            "wall_time_is_lower_bound": bool(pending),
            "returned_result_attempt_count": sum(item["status"] == "returned_result" for item in attempts.values()),
            "no_result_attempt_count": sum(item["status"] == "no_result" for item in attempts.values()),
            "exception_attempt_count": sum(item["status"] == "exception" for item in attempts.values())}


def _unindexed_costs(run, indexed_fleets, expected, sources, batch, allow_partial):
    """Include a interrupted current F even when search JSON was never updated."""
    output = []
    for directory in sorted(fs_path(run / "candidates").glob("F[0-9][0-9][0-9][0-9]")):
        fleet = int(directory.name[1:])
        if fleet in indexed_fleets:
            continue
        if not allow_partial:
            raise ValueError("Unindexed candidate directory exists; inspect it or use explicit --partial accounting")
        manifest = read_json(directory / "candidate_manifest.json")
        if manifest != {"fixed_fleet": fleet, "credit_limit": CAPITAL, "provenance": expected}:
            raise ValueError("Unindexed candidate identity is missing or differs; call costs cannot be authenticated")
        _record_hash(directory / "candidate_manifest.json", sources, batch)
        summary = read_json(directory / "fixed_fleet_summary.json")
        if summary is not None:
            _record_hash(directory / "fixed_fleet_summary.json", sources, batch)
            if summary.get("provenance") != expected:
                raise ValueError("Unindexed candidate provenance differs")
            if summary.get("status_tag") == "completed_feasible":
                raise ValueError("Unindexed complete candidate requires read-only search-index reconciliation before best-fleet publication")
        rows = []
        for path in sorted(fs_path(directory).glob("q[0-9][0-9].json")):
            row = read_json(path)
            _record_hash(path, sources, batch)
            if row["capsule_file"] != f"q{row['stage']:02d}.npz":
                raise ValueError("Unindexed committed capsule filename differs")
            if _record_hash(directory / row["capsule_file"], sources, batch) != row["capsule_sha256"]:
                raise ValueError("Unindexed committed capsule fingerprint differs")
            if row.get("arc_table_file") != "../arc_table.json" or _record_hash(directory.parent / "arc_table.json", sources, batch) != row.get("arc_table_sha256"):
                raise ValueError("Unindexed shared arc table fingerprint differs")
            rows.append(row)
        if summary is not None and summary.get("stage_metrics") != rows:
            raise ValueError("Unindexed candidate summary differs from quarter commits")
        _verify_prefix(rows, expected, fleet, CAPITAL)
        cost = _attempt_cost(directory, rows, expected, fleet, CAPITAL, sources, batch)
        output.append({"fixed_fleet": fleet, "candidate_dir": str(directory), "status_tag": "interrupted_unindexed",
                       "feasible": None, "three_year_profit": None,
                       **({"discounted_profit": None} if reference.reports_discounted_profit(expected.get("financing_profile", {})) else {}),
                       "n_stages": len(rows), "unindexed_in_saved_search": True, **cost})
    return output


def _authenticate_search(batch, scenario, manifest, sources, allow_partial):
    run = reference.child_path(batch, scenario["run_directory"])
    case = read_json(run / "run_manifest.json")
    _record_hash(run / "run_manifest.json", sources, batch)
    expected = case["expected"]
    if expected.get("n_stages") != 12 or expected.get("credit_limit") != CAPITAL:
        raise ValueError("Scenario expected parameters differ from authorized 7000万元/12-quarter experiment")
    for key in ("source_sha256", "data_sha256", "configuration", "financing_profile"):
        if expected[key] != manifest[key]:
            raise ValueError("Scenario and batch frozen parameters differ: " + key)
    if Path(expected["data_file"]).resolve() != Path(manifest["data_file"]).resolve():
        raise ValueError("Scenario frozen data path differs")
    close(expected["p_o"], 10, "rival price")
    search = read_json(run / "search_result.json")
    _record_hash(run / "search_result.json", sources, batch)
    if search["status"] not in TERMINAL and not allow_partial:
        raise ValueError("Search has not completed; explicit --partial is required")
    scope = search["search_scope"]
    upper = math.floor(CAPITAL / 27000)
    if scope["initial_upper_bound"] != upper or case["scenario"]["initial_upper_bound"] != upper:
        raise ValueError("Search integer domain differs from the opening lease bound")
    step = int(scope["coarse_step"])
    if step < 1 or step != case["coarse_step"] or step != manifest["coarse_step"]:
        raise ValueError("Frozen coarse scan step differs")
    wanted_coarse = sorted({1, upper, *range(step, upper + 1, step)})
    if scope["coarse_grid"] != wanted_coarse:
        raise ValueError("Saved coarse grid does not cover the declared full-domain scan")
    scanned, authenticated, costs = set(), [], []
    for raw in search["evaluated_candidates"]:
        fleet = raw["fixed_fleet"]
        if isinstance(fleet, bool) or fleet != int(fleet) or not 1 <= fleet <= upper or fleet in scanned:
            raise ValueError("Invalid or duplicate evaluated fleet")
        scanned.add(fleet)
        candidate = run / "candidates" / f"F{fleet:04d}"
        if Path(raw["candidate_dir"]).resolve() != candidate.resolve():
            raise ValueError("Candidate scan path differs from its owned directory")
        identity = read_json(candidate / "candidate_manifest.json")
        if identity != {"fixed_fleet": fleet, "credit_limit": CAPITAL, "provenance": expected}:
            raise ValueError("Candidate identity differs")
        _record_hash(candidate / "candidate_manifest.json", sources, batch)
        summary = read_json(candidate / "fixed_fleet_summary.json")
        if summary is None:
            if raw["status_tag"] != "error":
                raise ValueError("Evaluated candidate summary is missing")
            rows = []
            for path in sorted(fs_path(candidate).glob("q[0-9][0-9].json")):
                rows.append(read_json(path))
        else:
            _record_hash(candidate / "fixed_fleet_summary.json", sources, batch)
            operational_error = raw["status_tag"] == "error" and summary["status_tag"] == "unresolved"
            if summary.get("provenance") != expected or (summary["status_tag"] != raw["status_tag"] and not operational_error):
                raise ValueError("Candidate summary differs from its evaluated status/provenance")
            if summary["status_tag"] not in ("completed_feasible", "budget_precheck_infeasible", "unresolved", "error"):
                raise ValueError("Unknown candidate completion status")
            close(summary["fixed_fleet"], fleet, "candidate summary fleet")
            close(summary["credit_limit"], CAPITAL, "candidate summary credit")
            close(summary["p_o"], 10, "candidate summary rival price")
            rows = summary["stage_metrics"]
            if summary["completed_stage_count"] != len(rows):
                raise ValueError("Candidate completed-quarter count differs")
            if summary["status_tag"] == "completed_feasible":
                common.verify_candidate_summary(summary, expected, fleet=fleet, credit_limit=CAPITAL)
                totals, _ = reference.reconcile(rows, CAPITAL, summary["funding"], fixed_fleet=fleet, profile=summary["financing_profile"])
                for key, wanted in (("three_year_profit", totals["actual_total_profit_yuan"]),
                                    *([("discounted_profit", totals["discounted_total_profit_yuan"])] if "discounted_total_profit_yuan" in totals else [])):
                    close(raw[key], wanted, "authenticated scan " + key)
                if raw.get("feasible") is not True:
                    raise ValueError("Complete candidate scan is not marked feasible")
            elif raw.get("three_year_profit") is not None or raw.get("discounted_profit") is not None:
                raise ValueError("Incomplete candidate scan claims a complete profit")
        _verify_prefix(rows, expected, fleet, CAPITAL)
        if summary is not None and summary["status_tag"] == "budget_precheck_infeasible":
            failure = summary["failure"]
            lease = fleet * (21600 if rows else 27000)
            available = rows[-1]["cash_after"] + rows[-1]["remaining_credit_after"] if rows else CAPITAL
            if (summary.get("feasible") is not False or raw.get("feasible") is not False
                    or failure["stage"] != len(rows) + 1
                    or failure["reason"] != "canonical_lease_exceeds_available_budget"
                    or failure.get("proof_scope") != "lease_unaffordable_given_committed_myopic_prefix"
                    or lease <= available + .001):
                raise ValueError("Lease precheck does not prove unaffordability under its committed prefix")
            close(failure["minimum_lease_cost"], lease, "precheck minimum lease")
            close(failure["available_budget"], available, "precheck available budget")
        quarter_files = sorted(path.name for path in fs_path(candidate).glob("q[0-9][0-9].json"))
        if quarter_files != [f"q{i:02d}.json" for i in range(1, len(rows) + 1)]:
            raise ValueError("Candidate summary and committed quarter files differ")
        for row in rows:
            quarter = candidate / f"q{row['stage']:02d}.json"
            if read_json(quarter) != row:
                raise ValueError("Candidate summary differs from its committed quarter")
            _record_hash(quarter, sources, batch)
            if row["capsule_file"] != f"q{row['stage']:02d}.npz":
                raise ValueError("Committed capsule filename differs from its quarter")
            capsule = reference.child_path(candidate, row["capsule_file"])
            if _record_hash(capsule, sources, batch) != row["capsule_sha256"]:
                raise ValueError("Committed full capsule fingerprint differs")
            if row.get("stage_capsule_file", row["capsule_file"]) != row["capsule_file"] or row.get("stage_capsule_sha256", row["capsule_sha256"]) != row["capsule_sha256"]:
                raise ValueError("Committed capsule metadata aliases disagree")
            with zipfile.ZipFile(fs_path(capsule)) as archive:
                if archive.testzip() is not None or not {"prices.npy", "od.npy", "flows.npy", "arc_ids.npy", "arc_meta.npy", "potential_demand.npy"}.issubset(archive.namelist()):
                    raise ValueError("Committed capsule lacks complete array payloads")
            if row.get("arc_table_file") != "../arc_table.json" or _record_hash(candidate.parent / "arc_table.json", sources, batch) != row.get("arc_table_sha256"):
                raise ValueError("Shared arc table fingerprint differs")
        cost = _attempt_cost(candidate, rows, expected, fleet, CAPITAL, sources, batch)
        if summary is not None:
            for key in ("solve_attempt_count", "incomplete_attempt_count", "total_solver_wall_time_sec", "total_gurobi_runtime_available_sec"):
                close(summary[key], cost[key], "all-attempt accounting " + key)
            if summary["total_solve_time_is_lower_bound"] != cost["wall_time_is_lower_bound"]:
                raise ValueError("Incomplete attempt time basis differs")
        costs.append(cost)
        authenticated.append({**raw, "candidate_summary_status_tag": summary.get("status_tag") if summary else None,
                              "committed_stage_count": len(rows), **cost})
    if scope["evaluated_fleets"] != sorted(scanned) or scope["unsearched_fleets"] != sorted(set(range(1, upper + 1)) - scanned):
        raise ValueError("Search coverage differs from its authenticated candidates")
    if search["status"] in TERMINAL:
        planned = set(scope["coarse_grid"] + scope["refinement_grid"] + scope["edge_extension_grid"])
        if not planned.issubset(scanned):
            raise ValueError("Completed search has not evaluated its declared scan/refinement grids")
    unknown = sorted(row["fixed_fleet"] for row in authenticated if row["status_tag"] in ("unresolved", "error"))
    if sorted(scope["unresolved_fleets"]) != unknown or scope["exhaustive_integer_coverage"] != (len(scanned) == upper):
        raise ValueError("Unresolved/exhaustive search metadata differs")
    totals, quarters, _ = reference.read_fixed(scenario)
    ranked = sorted((r for r in authenticated if r.get("status_tag") == "completed_feasible"), key=lambda r: r["three_year_profit"], reverse=True)
    if not ranked or ranked[0]["fixed_fleet"] != totals["best_fleet"]:
        raise ValueError("Selected fleet differs from the authenticated all-candidate ranking")
    unindexed = _unindexed_costs(run, scanned, expected, sources, batch, allow_partial)
    authenticated.extend(unindexed)
    costs.extend(unindexed)
    aggregate = {key: sum(cost[key] for cost in costs) for key in ("solve_attempt_count", "incomplete_attempt_count", "total_solver_wall_time_sec", "total_gurobi_runtime_available_sec", "returned_result_attempt_count", "no_result_attempt_count", "exception_attempt_count")}
    aggregate.update(wall_time_is_lower_bound=any(c["wall_time_is_lower_bound"] for c in costs),
                     evaluated_candidate_count=len(scanned), unresolved_candidate_count=len(unknown),
                     unindexed_candidate_count=len(unindexed),
                     declared_search_coverage_is_partial=bool(unindexed),
                     search_elapsed_seconds=common.finite(search["elapsed_seconds"], "search elapsed"),
                     wall_time_basis="all_recorded_StageOptimizer_invocations_including_build_failed_and_partial_calls")
    return totals, quarters, search, authenticated, ranked, aggregate


def analyze(batch_dir, output_dir=None, allow_partial=False):
    batch = Path(batch_dir).resolve()
    output = Path(output_dir).resolve() if output_dir else batch / "analysis"
    if output == batch or not output.is_relative_to(batch):
        raise ValueError("Analysis writes must remain in a new subdirectory of the batch")
    if fs_path(output).exists():
        raise FileExistsError("Preserving previous analysis; choose a new --output-dir")
    sources = {}
    manifest = read_json(batch / "batch_manifest.json")
    _record_hash(batch / "batch_manifest.json", sources, batch)
    if len(manifest["scenarios"]) != 1 or manifest.get("adp_sources") != []:
        raise ValueError("This analysis accepts one new 7000万元 fixed scene and no fabricated ADP comparison")
    scenario = manifest["scenarios"][0]
    if scenario["name"] != "capital_7000" or scenario["credit_limit"] != CAPITAL:
        raise ValueError("Scenario identity differs from authorized 7000万元 fixed experiment")
    _verify_frozen(batch, manifest, sources)
    fixed, quarters, search, scan, ranked, cost = _authenticate_search(batch, scenario, manifest, sources, allow_partial)
    discount = reference.reports_discounted_profit(manifest["financing_profile"])
    annual = []
    for year in range(1, 4):
        rows = quarters[(year - 1) * 4:year * 4]
        served = sum(r["total_served_representative_day"] for r in rows)
        demand = sum(r["total_demand_representative_day"] for r in rows)
        annual.append({"year": year, "fleet": fixed["best_fleet"],
                       "actual_profit_yuan": sum(r["actual_profit_yuan"] for r in rows),
                       **({"discounted_profit_yuan": sum(r["discounted_profit_yuan"] for r in rows)} if discount else {}),
                       "credit_draw_yuan": sum(r["credit_draw_yuan"] for r in rows),
                       "interest_paid_yuan": sum(r["interest_paid_yuan"] for r in rows),
                       "min_lease_budget_slack_yuan": min(r["lease_budget_slack_yuan"] for r in rows),
                       "cash_after_yuan": rows[-1]["cash_after_yuan"],
                       "remaining_credit_after_yuan": rows[-1]["remaining_credit_after_yuan"],
                       "wom_post": rows[-1]["wom_post"], "wom_o_post": rows[-1]["wom_o_post"],
                       "sum_representative_day_demand": demand, "sum_representative_day_served": served,
                       "service_rate": served / demand if demand else 0.,
                       "service_weighted_avg_price_yuan_per_15min": sum(r["service_weighted_avg_price_yuan_per_15min"] * r["total_served_representative_day"] for r in rows) / served if served else 0.})
    near = [{"fleet": r["fixed_fleet"], "actual_profit_yuan": r["three_year_profit"],
             "difference_from_best_yuan": fixed["actual_total_profit_yuan"] - r["three_year_profit"]} for r in ranked[:5]]
    fixed["credit_usage_rate"] = fixed["total_credit_draw_yuan"] / CAPITAL
    result = {"status": "completed" if search["status"] in TERMINAL and not cost["unindexed_candidate_count"] else "partial",
              "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "no_solver_called": True,
              "batch_directory": str(batch), "scenario": scenario["name"], "credit_limit_yuan": CAPITAL,
              "fixed": fixed, "annual_metrics": annual, "search_cost": cost, "top_saved_candidates": near,
              "financing_profile": manifest["financing_profile"], "adp_comparison_available": False,
              "global_integer_optimum_claimed": False, "full_horizon_pricing_optimum_claimed": False,
              "unit_notes": {"money": "CNY; profit includes lease and interest, excludes borrowing",
                             "demand_service": "64-period representative-day counts for each quarter; summed quarters are not three-year trips",
                             "price": "service-flow-weighted CNY per 15 minutes", "discount": "quarterly gamma=.99; fleet ranking uses undiscounted actual profit"}}
    scope = search["search_scope"]
    discounted_text = f"，折扣利润 **{fixed['discounted_total_profit_yuan']/10000:.4f}万元**" if discount else ""
    lines = ["# 7000万元固定车队实验", "", f"最佳已搜固定规模为 **{fixed['best_fleet']}辆**，12季度扣租扣息实际总利润 **{fixed['actual_total_profit_yuan']/10000:.4f}万元**{discounted_text}。",
             "固定车队首季全新租，后续全续租；每季度仅按即期扣租扣息利润定价，不含VF或WOM奖励。12季度、竞争价10元/15分钟、季度gamma=0.99、贷款名义年利率3%（季度0.75%）。", "",
             f"累计实际提款/未偿本金{fixed['total_credit_draw_yuan']/10000:.4f}万元，授信使用率{fixed['credit_usage_rate']:.4%}；累计付息{fixed['total_interest_yuan']/10000:.4f}万元，末未提额度{fixed['final_remaining_credit_yuan']/10000:.4f}万元。最小期初租金预算余量{fixed['min_lease_budget_slack_yuan']/10000:.4f}万元；末现金{fixed['final_cash_yuan']/10000:.4f}万元包含借款，纯利润不包含借款。",
             "这些指标描述所存最佳路径的资金支付状况；不能仅凭7000万元额度称为充分资金或无约束最优。", "",
             "|年度|实际利润/万元|折扣利润/万元|付息/万元|年度末本方WOM|年度末竞争方WOM|",
             "|---:|---:|---:|---:|---:|---:|"]
    if discount:
        lines.extend(f"|{r['year']}|{r['actual_profit_yuan']/10000:.4f}|{r['discounted_profit_yuan']/10000:.4f}|{r['interest_paid_yuan']/10000:.4f}|{r['wom_post']:.8f}|{r['wom_o_post']:.8f}|" for r in annual)
    else:
        lines[-2:] = ["|年度|实际利润/万元|年度末本方WOM|年度末竞争方WOM|", "|---:|---:|---:|---:|"]
        lines.extend(f"|{r['year']}|{r['actual_profit_yuan']/10000:.4f}|{r['wom_post']:.8f}|{r['wom_o_post']:.8f}|" for r in annual)
    search_progress = "已完成保存计划中的竞争区间逐辆细搜" if search["status"] in TERMINAL and not cost["unindexed_candidate_count"] else "采用全范围粗扫及竞争区间逐辆细搜计划，当前中断，搜索未完成"
    lines += ["", f"搜索状态：{search['status']}。首租可行整数域1—{scope['initial_upper_bound']}辆，粗扫步长{scope['coarse_step']}；{search_progress}，共核验{cost['evaluated_candidate_count']}个候选、未搜{len(scope['unsearched_fleets'])}个整数、未解决{cost['unresolved_candidate_count']}个候选。完整已搜候选统一排名，没有跨额度复用轨迹或缓存。",
              f"全搜索记录{cost['solve_attempt_count']}次模型调用，含模型构建及失败调用的已记录调用墙钟合计{cost['total_solver_wall_time_sec']:.2f}秒；可用Gurobi Runtime合计{cost['total_gurobi_runtime_available_sec']:.2f}秒。搜索墙钟{cost['search_elapsed_seconds']:.2f}秒，未完调用{cost['incomplete_attempt_count']}次；调用耗时{'是下界，未完调用时长未知' if cost['wall_time_is_lower_bound'] else '按全部已记录调用合计'}。",
              "", "|近优已搜规模/辆|实际利润/万元|比最好少/万元|", "|---:|---:|---:|"]
    lines.extend(f"|{r['fleet']}|{r['actual_profit_yuan']/10000:.4f}|{r['difference_from_best_yuan']/10000:.4f}|" for r in near)
    if cost["unindexed_candidate_count"]:
        lines += ["", f"另有{cost['unindexed_candidate_count']}个未进入保存搜索索引的中断候选，全部已保存attempt成本已计入；搜索覆盖只描述索引候选，属于部分范围，下界耗时标识另外保留。未完成轨迹不参与利润排名。"]
    lines += ["", "报告的是已搜最高利润，未证明所有整数规模或固定车队下全期联合定价的全局最优。逐季MIP容差和状态/定价路径变化可能影响近优排序；单期Gap/ObjBound不是全期利润误差界。没有7000万元ADP结果，本报告不编造同额度ADP受控对照，也不混用历史8000万元无息固定结果。",
              "需求、服务、未服务是每季度64时段代表日计数，年度或12期相加不是实际年度或三年订单；季度利润已计90天。价格均值为服务流加权元/15分钟。融资季度初先付租金，季度末运营结算并现金付息，不还本金、不恢复额度，仍是两节点近似。",
              "", "完整季度运营、双方WOM、价格、资金和阶段求解质量见 quarterly_metrics.csv；年度见 annual_metrics.csv，搜索覆盖和所有候选调用成本见 search_scan.csv / scenario_summary.json。原始候选、冻结代码、历史结果均保留。"]
    # Every validation precedes output creation; rejected artifacts do not
    # generate a plausible-looking profit report.
    if not discount:
        result["unit_notes"].pop("discount", None)
        result["unit_notes"]["money"] = "CNY; profit includes lease and excludes borrowing; no loan interest"
        result["unit_notes"]["total_profit"] = "sum of 12 stage profits; gamma=.99 retained for ADP value-function training"
    fs_path(output).mkdir(parents=True)
    write_json(output / "scenario_summary.json", result)
    write_csv(output / "fixed_totals.csv", [{"scenario": scenario["name"], "credit_limit_yuan": CAPITAL, **fixed, **cost}])
    write_csv(output / "quarterly_metrics.csv", quarters)
    write_csv(output / "annual_metrics.csv", annual)
    write_csv(output / "search_scan.csv", scan)
    if not discount:
        lines = [line.replace("扣租扣息", "扣租").replace("贷款名义年利率3%（季度0.75%）", "贷款不计利息").replace("并现金付息", "") for line in lines]
    fs_path(output / "brief_report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(output / "analysis_manifest.json", {"no_solver_called": True, "script_sha256": sha256(__file__),
               "source_files_sha256": sources, "files": [{"relative_path": path.name, "sha256": sha256(path)} for path in sorted(fs_path(output).iterdir()) if path.is_file()]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    try:
        result = analyze(args.batch_dir, args.output_dir, args.partial)
        print(result["status"], flush=True)
        return 0 if result["status"] == "completed" else 2
    except Exception as error:
        print(str(error), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
