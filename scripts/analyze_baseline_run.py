"""Read-only analysis of an ADP run against the preserved historical baseline.

No project optimizer modules or pickle files are imported. XLSX extraction uses
the standard-library ZIP/XML reader, so an unfinished workbook is recoverable
from completed forward-pass console summaries. Only --output-dir is written.
"""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import xml.etree.ElementTree as ET
import zipfile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = ROOT / "ParaTestResult/adp_stability_validation/credit10000000"
XML_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
INTEREST_FINANCING_VERSION = "lease_upfront_interest_v1"
NO_INTEREST_FINANCING_VERSION = "lease_upfront_no_interest_v1"


def reports_discounted_profit(profile=None):
    """Historical reports retain their saved convention; new runs use sums only."""
    return not profile or (profile.get("profit_reporting_version") != "undiscounted_stage_sum_v1"
                           and profile.get("financing_version") != NO_INTEREST_FINANCING_VERSION)


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def read_json(path, warnings):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        warnings.append(f"Unreadable/in-progress JSON {path.name}: {exc}")
        return None


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def read_config(path, warnings):
    values = {}
    if not path.is_file():
        warnings.append(f"Configuration snapshot missing: {path}")
        return values
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        key, separator, value = line.partition(" = ")
        if separator and key.isupper():
            try:
                values[key] = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                values[key] = value
    return values


def xlsx_sheets(path):
    """Return sheet-name -> row dictionaries, preserving spreadsheet row numbers."""
    with zipfile.ZipFile(path) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            shared = ["".join(item.itertext()) for item in
                      ET.fromstring(archive.read("xl/sharedStrings.xml"))]
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {item.attrib["Id"]: item.attrib["Target"] for item in relationships}
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        output = {}
        for sheet in workbook.find("s:sheets", XML_NS):
            relation = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            target = targets[relation]
            target = target.lstrip("/") if target.startswith("/") else "xl/" + target
            root = ET.fromstring(archive.read(target))
            rows = []
            for row in root.findall(".//s:row", XML_NS):
                record = {"__row__": int(row.attrib["r"])}
                for cell in row:
                    column = re.sub(r"\d+$", "", cell.attrib["r"])
                    value = cell.find("s:v", XML_NS)
                    if cell.attrib.get("t") == "inlineStr":
                        item = cell.find("s:is", XML_NS)
                        record[column] = "".join(item.itertext()) if item is not None else ""
                    elif value is not None:
                        raw = value.text
                        record[column] = shared[int(raw)] if cell.attrib.get("t") == "s" else raw
                rows.append(record)
            if not rows:
                output[sheet.attrib["name"]] = []
                continue
            headers = rows[0]
            output[sheet.attrib["name"]] = [
                {"__row__": row["__row__"], **{headers[column]: value for column, value in row.items()
                                              if column != "__row__" and column in headers}}
                for row in rows[1:]
            ]
        return output


def stage_label(stage):
    return f"第{stage // 4 + 1}年Q{stage % 4 + 1}"


def funding_from_profits(profits, credit):
    """Reconstruct the repository's no-interest draw-only funding convention."""
    if credit is None or any(value is None for value in profits):
        return None
    cash, remaining, draw_total = 0.0, float(credit), 0.0
    stages = []
    for stage, profit in enumerate(profits):
        entry = {"stage": stage, "budget": cash + remaining, "cash_before": cash,
                 "remaining_credit_before": remaining}
        needed = max(0.0, -(cash + profit))
        cash = max(0.0, cash + profit)
        remaining -= needed
        draw_total += needed
        entry.update(profit=profit, draw=needed, cash_after=cash,
                     remaining_credit_after=remaining, budget_after=cash + remaining)
        stages.append(entry)
    return {"method": "reconstructed_from_real_stage_profit_no_interest_no_repayment",
            "total_draw": draw_total, "usage_rate": draw_total / credit if credit else None,
            "final_cash": cash, "final_remaining_credit": remaining, "stages": stages}


def financing_profile(config=None, summary=None, manifest=None, actual=None):
    """Read saved financing metadata; never reinterpret old runs via live config."""
    config, summary, manifest, actual = config or {}, summary or {}, manifest or {}, actual or {}
    sources = (summary, actual, manifest.get("financing", {}), config, manifest.get("scenario", {}))
    version = next((source[key] for source in sources
                    for key in ("financing_version", "funding_timing_version", "FUNDING_TIMING_VERSION", "FINANCING_VERSION")
                    if source.get(key)), None)
    if not version:
        return None
    def saved_number(*keys):
        return next((value for source in sources
                     if (value := _record_number(source, *keys)) is not None), None)
    annual = saved_number("annual_interest_rate", "loan_annual_interest_rate", "LOAN_ANNUAL_INTEREST_RATE")
    periods = saved_number("periods_per_year", "loan_periods_per_year", "LOAN_PERIODS_PER_YEAR", "STAGES_PER_YEAR")
    period_rate = saved_number("period_interest_rate", "loan_period_interest_rate", "LOAN_PERIOD_INTEREST_RATE")
    if period_rate is None and annual is not None and periods is not None and periods > 0:
        period_rate = annual / periods
    result = {"financing_version": version, "annual_interest_rate": annual,
              "periods_per_year": periods, "period_interest_rate": period_rate}
    marker = next((source[key] for source in sources for key in ("profit_reporting_version", "PROFIT_REPORTING_VERSION") if source.get(key)), None)
    if marker:
        result["profit_reporting_version"] = marker
    return result


def _record_number(record, *keys):
    for key in keys:
        value = number(record.get(key))
        if value is not None:
            return value
    return None


def funding_from_stage_records(stages, credit, profile):
    """Independently audit opening leases, cash interest, and gross borrowing."""
    if credit is None:
        # E_GIVE injections have no revolving-credit ledger to reconstruct.
        return None
    if not profile:
        return funding_from_profits([stage["profit"] for stage in stages], credit)
    if profile["financing_version"] not in (INTEREST_FINANCING_VERSION, NO_INTEREST_FINANCING_VERSION):
        raise ValueError(f"Unsupported saved financing version: {profile['financing_version']}")
    rate = number(profile.get("period_interest_rate"))
    if profile["financing_version"] == NO_INTEREST_FINANCING_VERSION:
        rate = 0.0
        if any(number(profile.get(key)) not in (None, 0.) for key in ("annual_interest_rate", "period_interest_rate")):
            raise ValueError("Saved no-interest financing profile contains a nonzero rate")
    if rate is None or rate < 0 or credit is None or credit < 0:
        raise ValueError("Interest financing requires a saved nonnegative period rate and credit limit")
    annual, periods = profile.get("annual_interest_rate"), profile.get("periods_per_year")
    if annual is not None and periods is not None and (periods <= 0 or abs(rate - annual / periods) > 1e-12):
        raise ValueError("Saved annual and period interest rates are inconsistent")
    if not stages:
        raise ValueError("No exact stage records for interest financing")
    first = stages[0]
    cash = _record_number(first, "cash_before")
    cash = 0.0 if cash is None else cash
    initial_cash = cash
    principal = _record_number(first, "outstanding_principal_before", "principal_before")
    principal = 0.0 if principal is None else principal
    if cash < 0 or principal < 0 or principal > credit + .001:
        raise ValueError("Saved opening cash/principal state is invalid")
    remaining = float(credit) - principal
    total_draw, total_interest = principal, 0.0
    entries, errors = [], []
    for index, stage in enumerate(stages):
        lease, profit = number(stage.get("total_lease_cost")), number(stage.get("profit"))
        if lease is None or profit is None or lease < 0:
            raise ValueError(f"Stage {index + 1}: exact lease cost and net profit are required")
        before, remaining_before, principal_before = cash, remaining, principal
        lease_draw = max(lease - before, 0.0)
        if lease_draw > remaining + .001:
            raise ValueError(f"Stage {index + 1}: opening lease exceeds available funds by {lease_draw - remaining:.6f} yuan")
        cash_after_lease = before + lease_draw - lease
        interest = rate * (principal_before + lease_draw)
        before_interest = profit + interest
        operating = before_interest + lease
        operating_draw = max(0.0, -(cash_after_lease + operating - interest))
        if lease_draw + operating_draw > remaining + .001:
            raise ValueError(f"Stage {index + 1}: closing operating/interest shortage exceeds unused credit")
        draw = lease_draw + operating_draw
        cash = cash_after_lease + operating - interest + operating_draw
        remaining -= draw
        principal += draw
        total_draw += draw
        total_interest += interest
        entry = {"stage": index, "budget": before + remaining_before, "profit": profit,
                 "profit_before_interest": before_interest, "operating_profit_before_lease": operating,
                 "total_lease_cost": lease, "period_interest_rate": rate, "interest_paid": interest,
                 "cash_before": before, "cash_after_lease": cash_after_lease,
                 "remaining_credit_before": remaining_before, "lease_draw": lease_draw,
                 "operating_draw": operating_draw, "draw": draw, "cash_after": cash,
                 "remaining_credit_after": remaining, "budget_after": cash + remaining,
                 "outstanding_principal_before": principal_before, "outstanding_principal_after": principal,
                 "cumulative_draw": total_draw, "cumulative_interest": total_interest}
        aliases = {"draw": ("draw", "credit_draw"), "lease_draw": ("lease_draw", "opening_lease_draw"),
                   "operating_draw": ("operating_draw", "operating_shortfall_draw"),
                   "outstanding_principal_before": ("outstanding_principal_before", "principal_before"),
                   "outstanding_principal_after": ("outstanding_principal_after", "principal_after"),
                   "period_interest_rate": ("period_interest_rate", "loan_period_interest_rate"),
                   "cumulative_draw": ("cumulative_draw", "cumulative_credit_draw"),
                   "cumulative_interest": ("cumulative_interest", "cumulative_interest_paid")}
        for key, expected in entry.items():
            if key in ("stage", "profit"):
                continue
            actual = _record_number(stage, *aliases.get(key, (key,)))
            if actual is not None:
                errors.append({"stage": index, "field": key, "error": actual - expected})
        entries.append(entry)
    max_error = max((abs(item["error"]) for item in errors), default=0.0)
    return {"method": "independent_lease_upfront_cash_interest_no_principal_repayment",
            **profile, "feasible": True, "initial_cash": initial_cash,
            "total_draw": total_draw, "outstanding_principal": principal,
            "total_interest": total_interest, "usage_rate": total_draw / credit if credit else None,
            "total_profit_after_interest": sum(stage["profit"] for stage in entries),
            "total_profit_before_interest": sum(stage["profit_before_interest"] for stage in entries),
            "final_cash": cash, "final_remaining_credit": remaining,
            "max_recorded_state_reconstruction_error": max_error,
            "recorded_financing_checks_passed": max_error <= .001,
            "financing_field_errors": [item for item in errors if abs(item["error"]) > .001],
            "cash_profit_debt_reconciliation_error": cash - principal - initial_cash - sum(stage["profit"] for stage in entries),
            "stages": entries}


def normalize_record(row, n_stages, gamma, credit, source, finance_profile=None):
    stages = []
    suffixes = {"fleet": "部署车队", "wom_post": "决策后口碑", "profit": "利润",
                "avg_price": "均价", "demand": "需求", "served": "服务",
                "unmet": "未满足", "choice_probability": "选择概率"}
    for stage in range(n_stages):
        label = stage_label(stage)
        values = {key: number(row.get(label + suffix)) for key, suffix in suffixes.items()}
        stages.append({"stage": stage, "label": label, **values})
    profits = [stage["profit"] for stage in stages]
    complete = all(value is not None for value in profits)
    discount = reports_discounted_profit(finance_profile)
    discounted = sum(gamma ** stage * profit for stage, profit in enumerate(profits)) if complete and discount else None
    total = number(row.get("总利润"))
    return {"iteration": int(float(row["迭代"])), "phase": row.get("训练阶段", "unknown"),
            "total_profit": total, **({"discounted_total_profit": discounted} if discount else {}),
            "reported_sum_difference": total - sum(profits) if complete and total is not None else None,
            "wall_time_seconds": number(row.get("耗时(秒)")), "complete_stage_profit": complete,
            "source": source, "source_row": row.get("__row__"), "stages": stages,
            "funding": funding_from_profits(profits, credit) if not finance_profile else None,
            "funding_unavailable_reason": "Exact lease/financing records unavailable" if finance_profile and credit is not None else None}


def console_records(text, n_stages, gamma, credit, finance_profile=None):
    lines = text.splitlines()
    records = []
    pattern = re.compile(r"\[迭代\s+(\d+)\s*\|\s*(\w+)\]\s+总利润=([-+\deE.]+)\s+车队=(\[[^\]]+\])\s+WOM=(\[[^\]]+\]).*耗时=([-+\deE.]+)s")
    for index, line in enumerate(lines):
        match = pattern.search(line)
        if not match:
            continue
        iteration, phase, total, fleets_text, woms_text, wall = match.groups()
        try:
            fleets, woms = ast.literal_eval(fleets_text), ast.literal_eval(woms_text)
        except (ValueError, SyntaxError):
            continue
        row = {"迭代": iteration, "训练阶段": phase, "总利润": total}
        # Console reports forward-only time; workbook reports forward+backward.
        for stage in range(min(n_stages, len(fleets))):
            row[stage_label(stage) + "部署车队"] = fleets[stage]
            row[stage_label(stage) + "决策后口碑"] = woms[stage]
        for detail in lines[index + 1:index + n_stages + 7]:
            cells = [cell.strip() for cell in detail.split("|")]
            if len(cells) != 7 or not re.fullmatch(r"阶段\d+", cells[0]):
                continue
            stage = int(cells[0][2:]) - 1
            if not 0 <= stage < n_stages:
                continue
            label = stage_label(stage)
            for suffix, value in zip(("均价", "选择概率", "需求", "服务", "未满足", "利润"), cells[1:]):
                row[label + suffix] = number(value.rstrip("%"))
            probability = row[label + "选择概率"]
            row[label + "选择概率"] = probability / 100 if probability is not None else None
        record = normalize_record(row, n_stages, gamma, credit, "console_forward_summary_rounded", finance_profile)
        record["source_line"] = index + 1
        record["forward_time_seconds"] = number(wall)
        records.append(record)
    return records


def summary_statistics(records):
    values = [number(item) for item in records]
    values = [item for item in values if item is not None]
    if not values:
        return {"count": 0}
    return {"count": len(values), "min": min(values), "max": max(values),
            "mean": statistics.fmean(values), "median": statistics.median(values), "sum": sum(values)}


def projection_mode(value):
    """Normalize a saved declaration; do not consult the current project config."""
    if isinstance(value, dict):
        value = value.get("projection") or value.get("weighting") or value.get("mode")
    if value in ("width_weighted", "segment_width", "width"):
        return True
    if value in ("unweighted_legacy", "unweighted", "equal"):
        return False
    return None


def source_projection(path):
    """Recognize the saved PAVA block weights without importing frozen code."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    method = next((node for node in ast.walk(tree)
                   if isinstance(node, ast.FunctionDef) and node.name == "_project_concave"), None)
    if method is None:
        return None
    has_widths = any(isinstance(node, ast.Attribute) and node.attr == "seg_widths"
                     for node in ast.walk(method))
    for node in ast.walk(method):
        if not isinstance(node, ast.Assign) or not any(isinstance(target, ast.Name) and target.id == "blocks"
                                                      for target in node.targets):
            continue
        if not isinstance(node.value, ast.ListComp) or not isinstance(node.value.elt, (ast.List, ast.Tuple)):
            continue
        block = node.value.elt.elts
        if len(block) < 2:
            continue
        if has_widths and isinstance(block[0], ast.BinOp) and isinstance(block[0].op, ast.Mult) and isinstance(block[1], ast.Name):
            return True
        if not has_widths and isinstance(block[1], ast.Constant) and block[1].value == 1:
            return False
    return None


def saved_projection(directory, config, manifest, diagnostics, warnings):
    """Resolve this run's projection from saved evidence, regardless of comparison role."""
    for label, payload in (("manifest", manifest), ("configuration", config), ("diagnostics", diagnostics)):
        for key in ("value_projection", "projection_weighting", "VF_PROJECTION_WEIGHTING", "projection"):
            mode = projection_mode((payload or {}).get(key))
            if mode is not None:
                return {"width_weighted": mode, "projection": "width_weighted" if mode else "unweighted_legacy",
                        "source": f"{label}:{key}", "inferred": False}
    # Prefer a portable copy inside the archived run, then the manifest's frozen
    # source location. Never inspect the current working-tree value_function.py.
    paths = [directory / "code_snapshot/value_function.py"]
    if (manifest or {}).get("source_dir"):
        source_dir = Path(manifest["source_dir"])
        paths.append((source_dir if source_dir.is_absolute() else directory / source_dir) / "value_function.py")
    expected = (manifest or {}).get("source_sha256", {}).get("value_function.py")
    for path in dict.fromkeys(paths):
        if not path.is_file():
            continue
        try:
            if expected and sha256(path) != expected:
                warnings.append(f"Frozen value-function hash mismatch; not used for projection detection: {path}")
                continue
            mode = source_projection(path)
        except (OSError, SyntaxError, UnicodeError) as exc:
            warnings.append(f"Cannot inspect frozen projection source {path}: {exc}")
            continue
        if mode is not None:
            return {"width_weighted": mode, "projection": "width_weighted" if mode else "unweighted_legacy",
                    "source": str(path), "source_sha256": sha256(path), "manifest_hash_verified": bool(expected),
                    "inferred": False}
    weights = tuple(number(config.get(key)) for key in ("ROLLOUT_SLOPE_WEIGHT", "LOCAL_SLOPE_WEIGHT", "LP_SLOPE_WEIGHT"))
    modern_updates = any("selected_stages" in batch and "policy_version" in batch and
                         any(all(key in row for key in ("raw_target_slope", "smoothed_slope", "projection_max_slope_change"))
                             for row in batch.get("updates", [])) for batch in (diagnostics or {}).get("updates", []))
    if weights == (1., 0., 0.) and config.get("VF_WARMUP_ITERS") == 0 and modern_updates:
        return {"width_weighted": True, "projection": "width_weighted", "inferred": True,
                "source": "saved_v2_configuration_and_local_diagnostics"}
    if weights == (.7, .2, .1) and config.get("VF_WARMUP_ITERS") == 1 and config.get("MIN_INITIAL_FLEET") == 0:
        return {"width_weighted": False, "projection": "unweighted_legacy", "inferred": True,
                "source": "saved_original_configuration_signature"}
    warnings.append("Projection version is unavailable from saved evidence; raw rollout samples retained without a PAVA reconstruction.")
    return {"width_weighted": None, "projection": "unknown", "source": "unavailable", "inferred": False}


def projected_fit(samples, width_weighted):
    """Reconstruct the declared approximation, without asserting true concavity."""
    points = sorted(samples)
    if len(points) < 2 or width_weighted is None:
        return None
    values = [samples[point] for point in points]
    widths = [right - left for left, right in zip(points, points[1:])]
    raw = [(right - left) / width for left, right, width in zip(values, values[1:], widths)]
    weights = widths if width_weighted else [1.0] * len(widths)
    blocks = [[slope * weight, weight, 1] for slope, weight in zip(raw, weights)]
    index = 0
    while index < len(blocks) - 1:
        if blocks[index][0] / blocks[index][1] < blocks[index + 1][0] / blocks[index + 1][1]:
            left, right = blocks[index], blocks.pop(index + 1)
            left[0] += right[0]
            left[1] += right[1]
            left[2] += right[2]
            index = max(0, index - 1)
        else:
            index += 1
    projected = [total / weight for total, weight, count in blocks for _ in range(count)]
    fitted = [values[0]]
    for width, slope in zip(widths, projected):
        fitted.append(fitted[-1] + width * slope)
    return {"sample_points": points, "raw_values": values, "raw_slopes": raw,
            "projected_slopes": projected, "projected_values": fitted,
            "max_value_distortion": max(abs(left - right) for left, right in zip(values, fitted)),
            "projection": "width_weighted" if width_weighted else "unweighted_legacy",
            "raw_nonconcave": any(left < right for left, right in zip(raw, raw[1:])),
            "interpretation": "Approximation diagnostics; not proof of true value-function concavity."}


def rollout_analysis(path, gamma, width_weighted, warnings, n_stages=12, reward_coefficients=None, wom_decay=None):
    if not path.is_file():
        return {"sample_rows": 0, "groups": [], "quality": {"available": False}}
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    except (OSError, ValueError) as exc:
        warnings.append(f"Unreadable rollout CSV: {exc}")
        return {"sample_rows": 0, "groups": [], "quality": {"available": False}}
    groups, quality, round_quality, round_counts = {}, [], {}, {}
    invariant_errors, residual_errors, reward_objective_errors, coefficient_errors = [], [], [], []
    for line, row in enumerate(rows, 2):
        stage = number(row.get("stage_idx"))
        fleet = number(row.get("candidate_fleet"))
        continuation = number(row.get("continuation_value"))
        reward = number(row.get("current_wom_reward"))
        value = number(row.get("vf_continuation_value"))
        if stage is None or fleet is None or continuation is None:
            continue
        value = value if value is not None else continuation - (reward or 0) / gamma
        key = (row.get("round"), row.get("policy_mode"), int(stage))
        context = {name: row.get(name) for name in ("reference_budget", "reference_wom", "reference_wom_o",
                                                   "reference_prev_fleet", "iteration", "policy_version")}
        group = groups.setdefault(key, {"samples": {}, "source_lines": [], "context": context,
                                       "same_context_for_all_points": True, "declared_projections": set()})
        declared_projection = projection_mode(row.get("projection") or row.get("projection_weighting"))
        if declared_projection is not None:
            group["declared_projections"].add(declared_projection)
        group["same_context_for_all_points"] &= group["context"] == context
        group["samples"][fleet] = value
        group["source_lines"].append(line)
        round_label = row.get("round") or "unknown"
        count = round_counts.setdefault(round_label, {"successful_sample_paths": 0, "inferred_quarter_decisions": 0})
        count["successful_sample_paths"] += 1
        count["inferred_quarter_decisions"] += n_stages - int(stage)
        profit, full = number(row.get("current_profit")), number(row.get("full_rollout_value"))
        if profit is not None and full is not None and reward is not None:
            invariant_errors.append(abs(profit + gamma * value + reward - full))
            residual_errors.append(abs(value - (continuation - reward / gamma)))
        iteration, wom_pre, wom_post = number(row.get("iteration")), number(row.get("reference_wom")), number(row.get("wom_post"))
        coefficient = (reward_coefficients or {}).get((int(iteration), int(stage))) if iteration is not None else None
        if coefficient is not None and wom_decay is not None and wom_pre is not None and wom_post is not None and reward is not None:
            expected_reward = max(0.0, coefficient) * (wom_post - (1 - wom_decay) * wom_pre)
            coefficient_errors.append(abs(reward - expected_reward))
        for column in ("current_quality", "stage_rows"):
            raw = row.get(column)
            if not raw:
                continue
            try:
                parsed = json.loads(raw)
                if column == "current_quality" and not isinstance(parsed, dict):
                    raise ValueError("current_quality must be an object")
                if column == "stage_rows" and not isinstance(parsed, list):
                    raise ValueError("stage_rows must be a list")
                if column == "current_quality" and profit is not None and reward is not None and number(parsed.get("objective")) is not None:
                    reward_objective_errors.append(abs(number(parsed["objective"]) - profit - reward))
                values = ([parsed] if parsed else []) if column == "current_quality" else [item["quality"] for item in parsed if item.get("quality")]
                quality.extend(values)
                round_quality.setdefault(round_label, []).extend(values)
            except (ValueError, TypeError, KeyError):
                warnings.append(f"Partial/invalid quality JSON at rollout CSV line {line}")
    fits = []
    for key, value in groups.items():
        declarations = value["declared_projections"]
        mode = next(iter(declarations)) if len(declarations) == 1 else width_weighted
        source = "rollout_csv_curve_declaration" if declarations else "saved_run_projection"
        if len(declarations) > 1:
            mode, source = None, "conflicting_curve_declarations"
            warnings.append(f"Conflicting projection declarations for rollout curve {key}; reconstruction omitted.")
        fits.append({"round": key[0], "policy_mode": key[1], "stage": key[2],
                     "source_lines": value["source_lines"], "context": value["context"],
                     "same_context_for_all_points": value["same_context_for_all_points"],
                     "projection_source": source,
                     "raw_samples": [{"fleet": fleet, "residual_continuation": sample}
                                     for fleet, sample in sorted(value["samples"].items())],
                     "fit": projected_fit(value["samples"], mode)})
    counts = {}
    for item in quality:
        status = item.get("status") or "unknown"
        counts[status] = counts.get(status, 0) + 1
    return {"sample_rows": len(rows), "groups": fits,
            "by_round": {label: {**count, "recorded_quality": quality_summary(round_quality.get(label, []), "rollout_csv"),
                                 "inference_note": "Quarter decisions in successful saved paths; legacy analytic zero-fleet shortcuts can make this exceed actual MILP calls. Excludes failed/interrupted paths and LP."}
                         for label, count in round_counts.items()},
            "reward_identity_max_abs_error": max(invariant_errors, default=None),
            "residual_target_max_abs_error": max(residual_errors, default=None),
            "current_reward_objective_max_abs_error": max(reward_objective_errors, default=None),
            "recorded_forward_reward_coefficient_max_abs_error": max(coefficient_errors, default=None),
            "reward_coefficient_checks": len(coefficient_errors),
            "quality": {"available": bool(quality), "quarter_solves_recorded": len(quality),
                        "status_counts": counts,
                        "relative_gap": summary_statistics(item.get("mip_gap") for item in quality),
                        "absolute_proxy_gap": summary_statistics(item.get("absolute_gap") for item in quality),
                        "solve_time_seconds": summary_statistics(item.get("solve_time_sec") for item in quality),
                        "gap_bases": sorted({str(item.get("mip_gap_basis")) for item in quality}),
                        "interpretation": "Bounds/gaps describe each proxy stage objective, not a bound on 12-quarter real profit."}}


def value_snapshots(path):
    if not path.is_file():
        return []
    output = []
    iteration, phase, stage = None, None, None
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        match = re.match(r"--- 迭代 (\d+) \(([^)]+)\)", line)
        if match:
            iteration, phase = int(match[1]), match[2]
        match = re.match(r"=== 阶段 (\d+)", line)
        if match:
            stage = int(match[1])
        match = re.search(r"\[ω=(\d+)\] 车队斜率: (.+)", line)
        if match:
            slopes = [float(item) for item in ast.literal_eval(match[2])]
            output.append({"iteration": iteration, "phase": phase, "stage": stage,
                           "omega": int(match[1]), "slopes": slopes, "source_line": line_number,
                           "timing": "post_update; not necessarily the policy used by this iteration's forward pass"})
    return output


def scalar_record(item, n_stages, gamma, credit, source, finance_profile=None):
    """Use the runner's exact, atomic scalar records, including pending logs."""
    scalar_stages = item.get("stage_records", [])
    if len(scalar_stages) != n_stages or item.get("iteration") is None:
        return None
    mapping = {"fleet": "fleet_size", "profit": "objective", "demand": "total_demand",
               "served": "total_served", "unmet": "total_unmet", "choice_probability": "avg_choice_prob"}
    stages = [{"stage": int(stage.get("stage", index)), "label": stage_label(index),
               **{key: value for key, value in stage.items()},
               **{key: number(stage.get(value)) for key, value in mapping.items()}}
              for index, stage in enumerate(scalar_stages)]
    profits = [stage["profit"] for stage in stages]
    if any(profit is None for profit in profits):
        return None
    funding_error = None
    try:
        funding = funding_from_stage_records(stages, credit, finance_profile)
    except ValueError as exc:
        funding, funding_error = None, str(exc)
    if funding and not finance_profile:
        # Retain exact recorded state; draw/after-state values are derived from it.
        state_errors = []
        for stage, reconstructed in zip(stages, funding["stages"]):
            for key in ("budget", "cash_before", "remaining_credit_before"):
                actual = number(stage.get(key))
                if actual is not None:
                    state_errors.append(abs(actual - reconstructed[key]))
        funding["max_recorded_state_reconstruction_error"] = max(state_errors, default=None)
    total = number(item.get("total_profit"))
    total = sum(profits) if total is None else total
    return {"iteration": int(item["iteration"]), "phase": item.get("phase_label", "unknown"),
            "total_profit": total,
            **({"discounted_total_profit": sum(gamma ** index * profit for index, profit in enumerate(profits))}
               if reports_discounted_profit(finance_profile) else {}),
            "reported_sum_difference": total - sum(profits), "complete_stage_profit": True,
            "wall_time_seconds": number(item.get("wall_time")), "source": source,
            "stages": stages, "funding": funding, "funding_unavailable_reason": funding_error}


def merge_scalar_records(records, payload, n_stages, gamma, credit, source, finance_profile=None):
    if not payload:
        return records
    exact = {}
    # Logged wall-time takes precedence over the pre-backward forward snapshot.
    for collection in ("forwards", "logs"):
        for item in payload.get(collection, []):
            record = scalar_record(item, n_stages, gamma, credit, source + ":" + collection, finance_profile)
            if record:
                exact[(record["iteration"], record["phase"])] = record
    output = {(record["iteration"], record["phase"]): record for record in records}
    for key, record in exact.items():
        previous = output.get(key)
        if previous:
            for field in ("wall_time_seconds", "source_row", "source_line", "forward_time_seconds"):
                if record.get(field) is None and previous.get(field) is not None:
                    record[field] = previous[field]
        output[key] = record
    return list(output.values())


def quality_summary(quality, source):
    counts = {}
    for item in quality:
        status = item.get("status") or "unknown"
        counts[status] = counts.get(status, 0) + 1
    return {"available": bool(quality), "source": source, "quarter_rows_recorded": len(quality),
            "status_counts": counts,
            "relative_gap": summary_statistics(item.get("mip_gap") for item in quality),
            "absolute_proxy_gap": summary_statistics(item.get("absolute_gap") for item in quality),
            "solve_time_seconds": summary_statistics(item.get("solve_time_sec", item.get("solve_time")) for item in quality),
            "gap_bases": sorted({str(item.get("mip_gap_basis")) for item in quality}),
            "interpretation": ("Successful saved rollout paths only; excludes failed/interrupted paths and LP solves."
                               if source == "rollout_csv" else
                               "Forward/selected trajectory rows can repeat saved solves; do not interpret this row count as distinct MILP calls.")}


def analyze_run(directory, prefix, baseline=False):
    warnings = []
    manifest = read_json(directory / "run_manifest.json", warnings)
    state = read_json(directory / "run_state.json", warnings)
    prefix = prefix or (manifest or {}).get("file_prefix", "test_adp")
    selected_dir = directory
    if state and state.get("selected_results_dir"):
        selected_dir = Path(state["selected_results_dir"]).resolve()
        if not selected_dir.is_dir():
            warnings.append(f"Selected-results directory not yet present: {selected_dir}")
            selected_dir = directory
    config = read_config(directory / f"{prefix}_config.txt", warnings)
    if not config and selected_dir != directory:
        config = read_config(selected_dir / f"{prefix}_config.txt", warnings)
    if manifest:
        scenario = manifest.get("scenario", {})
        config.setdefault("ADP_CREDIT_LIMIT", scenario.get("credit_limit"))
        config.setdefault("P_O", scenario.get("p_o"))
    actual_financing = read_json(directory / f"{prefix}_financing_config.json", warnings)
    if not actual_financing and selected_dir != directory:
        actual_financing = read_json(selected_dir / f"{prefix}_financing_config.json", warnings)
    n_stages = int(config.get("N_STAGES", 12))
    gamma = float((actual_financing or {}).get("gamma", config.get("GAMMA", .99)))
    credit = (number(actual_financing["credit_limit"]) if actual_financing and "credit_limit" in actual_financing
              else number(config.get("ADP_CREDIT_LIMIT")))
    funding = read_json(selected_dir / f"{prefix}_funding_summary.json", warnings)
    profile = (financing_profile(config, funding, manifest, actual_financing)
               if credit is not None or config.get("PROFIT_REPORTING_VERSION") == "undiscounted_stage_sum_v1" else None)
    console_path = directory / f"{prefix}_console_output.log"
    if not console_path.is_file():
        console_path = directory / "run_stdout.log"
    console = console_path.read_text(encoding="utf-8-sig", errors="replace") if console_path.is_file() else ""
    workbook_path = directory / f"{prefix}_training_log.xlsx"
    sheets = {}
    if workbook_path.is_file():
        try:
            sheets = xlsx_sheets(workbook_path)
        except (OSError, ValueError, zipfile.BadZipFile, ET.ParseError) as exc:
            warnings.append(f"Unreadable/in-progress training workbook; completed console passes retained: {exc}")
    records = [normalize_record(row, n_stages, gamma, credit, "xlsx_training_summary", profile)
               for row in sheets.get("训练汇总", [])]
    keys = {(record["iteration"], record["phase"]) for record in records}
    records.extend(record for record in console_records(console, n_stages, gamma, credit, profile)
                   if (record["iteration"], record["phase"]) not in keys)
    stage_payload = read_json(directory / "run_stage_records.json", warnings)
    records = merge_scalar_records(records, stage_payload, n_stages, gamma, credit, "run_stage_records.json", profile)
    recovery_payload = None
    if selected_dir != directory:
        recovery_payload = read_json(selected_dir / "run_stage_records.json", warnings)
        records = merge_scalar_records(records, recovery_payload, n_stages, gamma, credit,
                                       str(selected_dir / "run_stage_records.json"), profile)
        recovery_workbook = selected_dir / f"{prefix}_training_log.xlsx"
        if recovery_workbook.is_file():
            try:
                recovery_records = [normalize_record(row, n_stages, gamma, credit, "recovery_xlsx_training_summary", profile)
                                    for row in xlsx_sheets(recovery_workbook).get("训练汇总", [])]
                existing = {(record["iteration"], record["phase"]) for record in records}
                records.extend(record for record in recovery_records if (record["iteration"], record["phase"]) not in existing)
            except (OSError, ValueError, zipfile.BadZipFile, ET.ParseError) as exc:
                warnings.append(f"Unreadable selected recovery workbook: {exc}")
    records.sort(key=lambda record: (record["iteration"], record["phase"]))
    training = [record for record in records if record["phase"] == "train" and record["total_profit"] is not None]
    running_best = None
    for index, record in enumerate(training):
        profit = record["total_profit"]
        running_best = profit if running_best is None else max(running_best, profit)
        previous = training[index - 1]["total_profit"] if index else None
        record["running_best_profit"] = running_best
        record["change_from_previous"] = profit - previous if previous is not None else None
        record["relative_change_from_previous"] = (profit - previous) / max(abs(previous), 1) if previous is not None else None
        record["drawdown_from_running_best"] = profit - running_best
    best = max(training, key=lambda record: record["total_profit"], default=None)
    best_forward = max((record for record in records
                        if record["phase"] in ("train", "greedy_init", "final_eval_candidate")
                        and record["total_profit"] is not None), key=lambda record: record["total_profit"], default=None)
    final = next((record for record in reversed(records) if record["phase"] in ("final_eval", "final_selected")), None)
    selection = read_json(selected_dir / f"{prefix}_policy_selection.json", warnings)
    selected_payload = recovery_payload or stage_payload
    if selected_payload and selected_payload.get("final_selected"):
        final_values = {"iteration": final["iteration"] if final else (selection or {}).get("selected_iteration", 0),
                        "phase_label": final["phase"] if final else "final_selected",
                        "total_profit": (selection or {}).get("selected_total_profit"),
                        "stage_records": selected_payload["final_selected"]}
        exact_final = scalar_record(final_values, n_stages, gamma, credit, "run_stage_records.json:final_selected", profile)
        if exact_final:
            if final:
                records[records.index(final)] = exact_final
            else:
                records.append(exact_final)
            final = exact_final
    diagnostics = read_json(directory / f"{prefix}_rollout_training_diagnostics.json", warnings)
    if not diagnostics and selected_dir != directory:
        diagnostics = read_json(selected_dir / f"{prefix}_rollout_training_diagnostics.json", warnings)
    quality_rows = sheets.get("求解质量明细", [])
    # Console tables also carry the final competing WOM for legacy outputs.
    competing = None
    for line in console.splitlines():
        if line.strip().startswith("WOM^o(决策后)"):
            competing = [number(cell.strip()) for cell in line.split("|")[1:]]
    selected = final or best_forward
    if final and competing and len(competing) == n_stages:
        for stage, wom in zip(final["stages"], competing):
            if number(stage.get("wom_o_post")) is None:
                stage["wom_o_post"] = wom
    funding_checks = None
    if funding and final and final["funding"]:
        funding_checks = {key: number(funding.get(key)) - final["funding"][key]
                          for key in ("total_draw", "final_cash", "final_remaining_credit", "total_interest", "outstanding_principal")
                          if number(funding.get(key)) is not None and key in final["funding"]}
    if profile:
        for record in records:
            if record.get("funding_unavailable_reason"):
                warnings.append(f"Financing unavailable ({record['phase']} {record['iteration']}): {record['funding_unavailable_reason']}")
            elif record.get("funding") and not record["funding"].get("recorded_financing_checks_passed", False):
                warnings.append(f"Financing reconciliation failed ({record['phase']} {record['iteration']}): "
                                f"{record['funding']['max_recorded_state_reconstruction_error']:.6f} yuan")
    projection = saved_projection(directory, config, manifest, diagnostics, warnings)
    scalar_quality = [stage for record in records for stage in record["stages"] if "status" in stage]
    if scalar_quality:
        forward_quality = quality_summary(scalar_quality, "atomic_scalar_stage_records")
    else:
        normalized_quality = [{"status": row.get("求解状态"), "mip_gap": row.get("相对Gap"),
                               "absolute_gap": row.get("绝对Gap(代理目标)"),
                               "solve_time_sec": row.get("求解耗时(秒)"), "mip_gap_basis": row.get("相对Gap口径")}
                              for row in quality_rows]
        forward_quality = quality_summary(normalized_quality, "xlsx_quality_sheet")
    if not forward_quality["available"] and final:
        console_metrics = {}
        for line in console.splitlines():
            key = line.split("|")[0].strip()
            if key in ("MIP Gap", "求解时间(秒)"):
                console_metrics[key] = [number(cell.strip()) for cell in line.split("|")[1:]]
        if len(console_metrics.get("MIP Gap", [])) == n_stages:
            forward_quality = quality_summary([
                {"mip_gap": console_metrics["MIP Gap"][index],
                 "solve_time_sec": (console_metrics.get("求解时间(秒)") or [None] * n_stages)[index]}
                for index in range(n_stages)], "legacy_final_console_rounded_only")
    result = {"directory": str(directory), "selected_results_directory": str(selected_dir),
              "file_prefix": prefix, "configuration": config, "manifest": manifest, "run_state": state,
              "gamma": gamma, "n_stages": n_stages, "records": records,
              "financing_profile": profile,
              "runtime_financing_config": actual_financing,
              "best_completed_training": best, "best_completed_forward": best_forward,
              "final_selected_record": final,
              "comparison_record": selected, "final_policy_selection": selection,
              "funding_summary": funding, "funding_reconciliation_errors": funding_checks,
              "training_stop": (diagnostics or {}).get("stop") or
                  ({"reason": state.get("status"), "bellman_convergence_claimed": False}
                   if state and state.get("status") in ("time_budget", "error", "hard_stop") else None),
              "local_updates": diagnostics.get("updates", []) if diagnostics else [],
              "value_projection": projection,
              "rollout": rollout_analysis(directory / f"{prefix}_rollout_all_stages.csv", gamma, projection["width_weighted"], warnings, n_stages,
                  {(record["iteration"], stage["stage"]): number(stage["wom_marginal_value"])
                   for record in records if record["phase"] in ("train", "greedy_init")
                   for stage in record["stages"] if "wom_marginal_value" in stage}, number(config.get("WOM_DECAY_RATE"))),
              "value_function_snapshots": value_snapshots(directory / f"{prefix}_value_functions.txt"),
              "forward_quality": forward_quality,
              "recorded_training_wall_seconds": sum(record["wall_time_seconds"] or 0 for record in training),
              "recorded_training_wall_note": "Workbook total excludes initialization A and final evaluation; console-only records exclude backward time.",
              "total_elapsed_seconds": number((state or {}).get("elapsed_seconds")),
              "total_completed_model_calls": (state or {}).get("solve_count"),
              "warnings": warnings, "complete_selected_trajectory": bool(selection and final),
              "completed": bool(selection and final and (not state or state.get("status") == "completed"))}
    result["source_hashes"] = {path.name: sha256(path) for path in (
        workbook_path, directory / f"{prefix}_config.txt", directory / f"{prefix}_financing_config.json",
        directory / f"{prefix}_policy_selection.json") if path.is_file()}
    return result


def comparison(old, new, partial):
    keys = sorted(set(old["configuration"]) | set(new["configuration"]))
    differences = {key: {"baseline": old["configuration"].get(key), "new": new["configuration"].get(key)}
                   for key in keys if old["configuration"].get(key) != new["configuration"].get(key)}
    warnings = ["Compare the saved versions and parameters of both runs before attributing profit changes to a particular algorithm change; configuration differences are listed separately.",
                "Historical 55/63/70 frozen-policy experiments are accepted and are not repeated by this analyzer."]
    if old.get("financing_profile") != new.get("financing_profile"):
        warnings.append("Financing conventions/rates differ: interest changes costs and cash feasibility. Profit differences do not isolate a training improvement; old net-deficit draws and new gross opening-lease draws have different meanings.")
    if not new["completed"]:
        warnings.append("The training process did not reach normal completion. A saved complete selected trajectory can be compared, but no Bellman convergence or success of unfinished training is claimed.")
    if not new["complete_selected_trajectory"]:
        warnings.append("No complete final selection: compare the best completed forward pass only; partial stages are not assigned an invented total profit.")
    old_record, new_record = old["comparison_record"], new["comparison_record"]
    deltas = None
    if old_record and new_record:
        deltas = {"total_profit": new_record["total_profit"] - old_record["total_profit"],
                  "relative_total_profit": ((new_record["total_profit"] - old_record["total_profit"]) / abs(old_record["total_profit"])
                                             if old_record["total_profit"] else None),
                  **({"discounted_total_profit": new_record["discounted_total_profit"] - old_record["discounted_total_profit"]}
                     if new_record.get("discounted_total_profit") is not None and old_record.get("discounted_total_profit") is not None else {})}
    return {"requested_partial": partial, "new_run_complete": new["completed"],
            "new_comparison_phase": new_record["phase"] if new_record else None,
            "config_differences": differences, "metric_differences": deltas, "interpretation_limits": warnings}


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def report_text(payload):
    old, new, comparison_data = payload["baseline"], payload["new_run"], payload["comparison"]
    lines = ["ADP baseline run analysis", f"Generated UTC: {payload['generated_utc']}",
             f"New run: {new['directory']}", f"Status: {'completed' if new['completed'] else (new.get('run_state') or {}).get('status', 'partial')}",
             f"P_O={new['configuration'].get('P_O')} credit={new['configuration'].get('ADP_CREDIT_LIMIT')} gamma={new['gamma']}", ""]
    for label, run in (("Historical baseline", old), ("Current run", new)):
        train = [record for record in run["records"] if record["phase"] == "train"]
        selected = run["comparison_record"]
        lines.append(f"{label}: {len(train)} completed forward passes")
        if selected:
            lines.append(f"Selected/comparison: {selected['phase']} iteration {selected['iteration']}; "
                         f"real profit={selected['total_profit'] / 10000:.4f} 万元; "
                         f"discounted={selected['discounted_total_profit'] / 10000:.4f} 万元"
                         if selected.get("discounted_total_profit") is not None else
                         f"Selected/comparison: {selected['phase']} iteration {selected['iteration']}; real profit={selected['total_profit'] / 10000:.4f} 万元")
        if train:
            last = train[-1]
            lines.append(f"Last raw training: iteration {last['iteration']}, profit={last['total_profit'] / 10000:.4f} 万元; "
                         f"drawdown={last.get('drawdown_from_running_best', 0) / 10000:.4f} 万元")
        lines.append(f"Recorded training wall time={run['recorded_training_wall_seconds']:.1f}s; "
                     "excludes A initialization/final evaluation, and pending backward work.")
        lines.append(f"Stop diagnostic: {json.dumps(run['training_stop'], ensure_ascii=False)}")
        if run.get("run_state"):
            lines.append(f"Runner status={run['run_state'].get('status')}; elapsed={run['total_elapsed_seconds']}s; "
                         f"completed model calls={run['total_completed_model_calls']}")
        lines.append(f"Rollout quality: {json.dumps(run['rollout']['quality'], ensure_ascii=False)}")
        lines.append(f"Saved projection detection: {json.dumps(run.get('value_projection'), ensure_ascii=False)}")
        lines.append(f"Forward quality: {json.dumps(run['forward_quality'], ensure_ascii=False)}")
        if selected and selected.get("funding"):
            funds = selected["funding"]
            lines.append(f"Selected funding: draw={funds['total_draw']:.2f}; "
                         f"final cash={funds['final_cash']:.2f}; unused credit={funds['final_remaining_credit']:.2f}")
            if funds.get("financing_version") == INTEREST_FINANCING_VERSION:
                lines.append(f"Financing convention={funds['financing_version']}; annual interest rate={funds.get('annual_interest_rate')}; "
                             f"period rate={funds['period_interest_rate']}; outstanding principal={funds['outstanding_principal']:.2f}; "
                             f"cash interest={funds['total_interest']:.2f}; profit before interest={funds['total_profit_before_interest']:.2f}; "
                             f"profit after interest={funds['total_profit_after_interest']:.2f}; "
                             f"reconciliation passed={funds['recorded_financing_checks_passed']}")
            elif funds.get("financing_version") == NO_INTEREST_FINANCING_VERSION:
                lines.append("Financing uses upfront lease draws without interest or principal repayment; profit is the sum of stage profits.")
            else:
                lines.append("Legacy funding measures closing net-deficit draws, without interest; it does not measure gross opening-lease borrowing.")
        elif (selected and run.get("financing_profile") and
              (run.get("runtime_financing_config") or {}).get("credit_limit", run["configuration"].get("ADP_CREDIT_LIMIT")) is not None):
            lines.append(f"Interest financing unavailable: {selected.get('funding_unavailable_reason') or 'exact lease/financing records missing'}")
        ab_fits = [group for group in run["rollout"]["groups"] if group["round"] in ("A", "B") and group["fit"]]
        if ab_fits:
            lines.append(f"A/B raw-value projection: {len(ab_fits)} stage fits; "
                         f"nonconcave raw curves={sum(group['fit']['raw_nonconcave'] for group in ab_fits)}; "
                         f"max point-value distortion={max(group['fit']['max_value_distortion'] for group in ab_fits):.2f} yuan")
        lines.append("")
    if comparison_data["metric_differences"]:
        delta = comparison_data["metric_differences"]
        relative = f"{delta['relative_total_profit']:.3%}" if delta["relative_total_profit"] is not None else "relative change unavailable (zero baseline)"
        lines.append(f"New minus historical: {delta['total_profit'] / 10000:.4f} 万元 ({relative})")
    lines.extend(["", "Interpretation limits:", *comparison_data["interpretation_limits"],
                  "Proxy objective bounds are not 12-quarter real-profit error bounds.",
                  "PAVA fit distortion is an approximation diagnostic, not proof of true concavity.",
                  "Best/final protection can hide raw iteration deterioration; both are reported separately."])
    for label, run in (("baseline", old), ("new", new)):
        lines.extend(f"Warning ({label}): {warning}" for warning in run["warnings"])
    return "\n".join(lines) + "\n"


def make_plots(payload, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show_discount = reports_discounted_profit(payload["new_run"].get("financing_profile"))
    metrics = ("total_profit", "discounted_total_profit") if show_discount else ("total_profit",)
    titles = ("Raw real profit", "Discounted real profit") if show_discount else ("Raw real profit",)
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.5 * len(metrics), 4.2), constrained_layout=True, squeeze=False)
    for label, key, color in (("Historical", "baseline", "#777777"), ("Integrated", "new_run", "#1259a5")):
        records = [record for record in payload[key]["records"] if record["phase"] == "train"]
        for axis, metric, title in zip(axes[0], metrics, titles):
            points = [(record["iteration"], record[metric] / 1e4) for record in records if record.get(metric) is not None]
            if points:
                axis.plot(*zip(*points), marker="o", ms=4, label=label, color=color)
            axis.set(xlabel="Training iteration", ylabel="Profit (10,000 CNY)", title=title)
            axis.grid(alpha=.2)
            axis.legend()
    fig.suptitle("Changed algorithm/rules; completed forward passes only")
    fig.savefig(output / "profit_iterations.png", dpi=180)
    plt.close(fig)
    new = payload["new_run"]
    updates = [(update["iteration"], row) for update in new["local_updates"]
               for row in update.get("updates", []) if row.get("stage") == 0]
    if updates:
        fig, axis = plt.subplots(figsize=(7.5, 4), constrained_layout=True)
        for field, label in (("raw_target_slope", "Raw complete-rollout target"),
                             ("smoothed_slope", "Smoothed"), ("projected_slope", "Projected")):
            axis.plot([iteration for iteration, row in updates], [row.get(field) for iteration, row in updates],
                      marker="o", ms=4, label=label)
        axis.set(xlabel="Training iteration", ylabel="Residual continuation slope (CNY / vehicle)",
                 title="VF0 operating-segment updates (segment can change)")
        axis.grid(alpha=.2)
        axis.legend()
        fig.savefig(output / "vf0_slope_updates.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--prefix", help="Default: run manifest file_prefix, or test_adp for historical files.")
    parser.add_argument("--baseline-prefix", default="test_adp", help="Historical files default to test_adp; use baseline_adp for the preserved v2 run.")
    parser.add_argument("--partial", action="store_true", help="Label deadline/in-progress analysis explicitly.")
    parser.add_argument("--plots", action="store_true", help="Optional standard matplotlib scientific figures.")
    args = parser.parse_args()
    directory, baseline_dir = args.run_dir.resolve(), args.baseline_dir.resolve()
    output = (args.output_dir or directory / "analysis").resolve()
    if output in (directory, baseline_dir):
        raise ValueError("Use a separate analysis subdirectory, never the source run directory itself.")
    output.mkdir(parents=True, exist_ok=True)
    baseline = analyze_run(baseline_dir, args.baseline_prefix, baseline=True)
    new_run = analyze_run(directory, args.prefix)
    payload = {"generated_utc": datetime.now(timezone.utc).isoformat(),
               "baseline": baseline, "new_run": new_run,
               "comparison": comparison(baseline, new_run, args.partial)}
    (output / "analysis_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    write_csv(output / "training_iterations.csv", [
        {"run": label, **record} for label, run in (("baseline", baseline), ("new", new_run))
        for record in run["records"]
    ], ["run", "iteration", "phase", "total_profit", *(["discounted_total_profit"] if reports_discounted_profit(new_run.get("financing_profile")) else []), "running_best_profit",
        "change_from_previous", "relative_change_from_previous", "drawdown_from_running_best",
        "wall_time_seconds", "forward_time_seconds", "source", "source_row", "source_line"])
    stage_rows = [{"run": label, "iteration": record["iteration"], "phase": record["phase"], **stage,
                   **((record["funding"] or {}).get("stages", [{}] * len(record["stages"]))[stage["stage"]])}
                  for label, run in (("baseline", baseline), ("new", new_run))
                  for record in run["records"] for stage in record["stages"]]
    write_csv(output / "stage_metrics.csv", stage_rows,
              ["run", "iteration", "phase", "stage", "label", "fleet", "wom_post", "wom_o_post", "profit",
               "avg_price", "demand", "served", "unmet", "choice_probability", "budget", "cash_before",
               "remaining_credit_before", "draw", "cash_after", "remaining_credit_after", "budget_after",
               "total_lease_cost", "profit_before_interest", "operating_profit_before_lease", "interest_paid",
               "period_interest_rate", "cash_after_lease", "lease_draw", "operating_draw",
               "outstanding_principal_before", "outstanding_principal_after", "cumulative_draw", "cumulative_interest",
               "wom_pre", "wom_o_pre", "wom_marginal_value", "status", "mip_gap", "proxy_objective",
               "obj_bound", "absolute_gap", "objective_offset", "mip_gap_basis", "solve_time"])
    write_csv(output / "local_slope_updates.csv", [
        {"iteration": update["iteration"], **row} for update in new_run["local_updates"] for row in update.get("updates", [])
    ], ["iteration", "stage", "omega", "segment", "sample_points", "raw_target_slope", "smoothed_slope",
        "projected_slope", "projection_max_slope_change", "context"])
    fit_points, fit_slopes = [], []
    for label, run in (("baseline", baseline), ("new", new_run)):
        for group in run["rollout"]["groups"]:
            fit = group["fit"]
            if not fit:
                continue
            context = {"run": label, "round": group["round"], "policy_mode": group["policy_mode"],
                       "stage": group["stage"], "projection": fit["projection"]}
            for index, point in enumerate(fit["sample_points"]):
                fit_points.append({**context, "fleet": point, "raw_residual_continuation": fit["raw_values"][index],
                                   "projected_residual_continuation": fit["projected_values"][index],
                                   "value_error": fit["projected_values"][index] - fit["raw_values"][index]})
            for index, slope in enumerate(fit["raw_slopes"]):
                fit_slopes.append({**context, "low_fleet": fit["sample_points"][index],
                                   "high_fleet": fit["sample_points"][index + 1],
                                   "raw_slope": slope, "projected_slope": fit["projected_slopes"][index]})
    write_csv(output / "rollout_fit_points.csv", fit_points,
              ["run", "round", "policy_mode", "stage", "projection", "fleet", "raw_residual_continuation",
               "projected_residual_continuation", "value_error"])
    write_csv(output / "rollout_fit_slopes.csv", fit_slopes,
              ["run", "round", "policy_mode", "stage", "projection", "low_fleet", "high_fleet", "raw_slope", "projected_slope"])
    (output / "analysis_report.txt").write_text(report_text(payload), encoding="utf-8")
    if args.plots:
        make_plots(payload, output)
    print(json.dumps({"analysis_dir": str(output), "completed": new_run["completed"],
                      "training_iterations": len([record for record in new_run["records"] if record["phase"] == "train"]),
                      "best_total_profit": (new_run["best_completed_training"] or {}).get("total_profit"),
                      "P_O": new_run["configuration"].get("P_O"),
                      "credit_limit": new_run["configuration"].get("ADP_CREDIT_LIMIT")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
