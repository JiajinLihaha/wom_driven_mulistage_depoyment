"""Export saved ADP quotes using frozen data/config; never import or invoke a solver."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib
import json
import math
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


class SavedObject:
    """Attribute container for historical project objects, with no live methods/defaults."""


class HistoricalUnpickler(pickle.Unpickler):
    PROJECT_TYPES = {
        ("adp_trainer", "StageRecord"), ("adp_trainer", "WOMMarginalBreakdown"),
        ("value_function", "FamilyPWLValueFunction"), ("value_function", "PiecewiseLinearVF"),
        ("funding", "FundingAccount"), ("funding", "DrawEvent"),
    }

    def find_class(self, module, name):
        if (module, name) in self.PROJECT_TYPES:
            return SavedObject
        if module == "numpy" and name == "dtype":
            return np.dtype
        if module == "numpy" and name == "ndarray":
            return np.ndarray
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name in ("scalar", "_reconstruct"):
            return getattr(self.numpy_core_module("multiarray"), name)
        if module in ("numpy.core.numeric", "numpy._core.numeric") and name == "_frombuffer":
            return self.numpy_core_module("numeric")._frombuffer
        raise pickle.UnpicklingError(f"Unsupported saved type: {module}.{name}")

    @staticmethod
    def numpy_core_module(suffix):
        """Map NumPy 1.x/2.x pickle names to the installed NumPy runtime."""
        try:
            return importlib.import_module("numpy._core." + suffix)
        except ModuleNotFoundError as error:
            if error.name not in {"numpy._core", "numpy._core." + suffix}:
                raise
            return importlib.import_module("numpy.core." + suffix)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def constants(path):
    result = {}
    for node in ast.parse(path.read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                result[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                pass
    return result


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def statistics(values, prefix):
    if len(values) == 0:
        return {prefix + key: None for key in ("mean", "min", "p25", "median", "p75", "p95", "max", "std_population")}
    return {prefix + "mean": float(np.mean(values)), prefix + "min": float(np.min(values)),
            prefix + "p25": float(np.percentile(values, 25)), prefix + "median": float(np.median(values)),
            prefix + "p75": float(np.percentile(values, 75)), prefix + "p95": float(np.percentile(values, 95)),
            prefix + "max": float(np.max(values)), prefix + "std_population": float(np.std(values))}


def selected_policy_path(run_dir, prefix):
    """Locate the formal selection export, including a protected recovery export."""
    run_dir = Path(run_dir).resolve()
    state_path = run_dir / "run_state.json"
    state = load_json(state_path) if state_path.is_file() else {}
    recorded_directory = state.get("selected_results_dir")
    if recorded_directory:
        directory = Path(recorded_directory)
        if not directory.is_absolute():
            directory = run_dir / directory
        directory = directory.resolve()
        if not directory.is_relative_to(run_dir):
            raise ValueError("Selected results directory must remain inside the frozen run directory")
    else:
        directory = run_dir
    selection_path = directory / (prefix + "_policy_selection.json")
    if not selection_path.is_file():
        raise FileNotFoundError(f"Missing formal policy selection: {selection_path}")
    return selection_path


def export(run_dir, output_dir):
    manifest = load_json(run_dir / "run_manifest.json")
    prefix = manifest["file_prefix"]
    checkpoint_path = run_dir / (prefix + "_best_policy.pkl")
    selection_path = selected_policy_path(run_dir, prefix)
    selection = load_json(selection_path)
    raw = load_json(run_dir / "run_stage_records.json")["final_selected"]
    source_dir = Path(manifest["source_dir"])
    config_path, model_path = source_dir / "config.py", source_dir / "model.py"
    network_path, demand_path = source_dir / "network.py", source_dir / "demand.py"
    data_path = Path(manifest["data_file"])
    config = constants(config_path)
    for path in (config_path, model_path, network_path, demand_path):
        if digest(path) != manifest["source_sha256"][path.name]:
            raise ValueError(f"Frozen code fingerprint mismatch: {path.name}")
    if digest(data_path) != manifest["data_sha256"]:
        raise ValueError("Frozen data fingerprint mismatch")
    # Execute only the trusted, frozen pure charging helper; no network/config imports.
    network_tree = ast.parse(network_path.read_text(encoding="utf-8-sig"))
    charging_function = next(x for x in network_tree.body if isinstance(x, ast.FunctionDef) and x.name == "charge_periods_for")
    helper_env = {"math": math, "CHARGE_POWER_KW": config["CHARGE_POWER_KW"], "ENERGY_PER_PERIOD": config["ENERGY_PER_PERIOD"]}
    exec(compile(ast.Module(body=[charging_function], type_ignores=[]), str(network_path), "exec"), helper_env)
    charging_periods_for = helper_env["charge_periods_for"]
    model_tree = ast.parse(model_path.read_text(encoding="utf-8-sig"))
    optimizer_class = next(x for x in model_tree.body if isinstance(x, ast.ClassDef) and x.name == "StageOptimizer")
    threshold = next(ast.literal_eval(x.value) for x in optimizer_class.body if isinstance(x, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == "OD_ACTIVE_THRESHOLD" for t in x.targets))
    with checkpoint_path.open("rb") as stream:
        saved = HistoricalUnpickler(stream).load()
    if saved.get("p_o") != manifest["scenario"]["p_o"] or saved.get("credit_limit") != manifest["scenario"]["credit_limit"]:
        raise ValueError("Saved policy rival price/credit differs from this frozen scenario")
    records = saved["stage_records"]
    saved_financing = saved.get("financing")
    if saved_financing is None:
        annual_interest = float(config.get("LOAN_ANNUAL_INTEREST_RATE", 0.0))
        if annual_interest != 0:
            raise ValueError("An interest-bearing checkpoint must record its financing parameters")
        financing_parameters = {"annual_interest_rate": 0.0, "funding_timing_version": "legacy_quarter_end_net_gap"}
        financing_note = "original_no_interest_checkpoint_without_financing_metadata"
        financing_description = "原无息融资版本"
    else:
        financing_parameters = saved_financing
        financing_note = "financing_parameters_read_from_saved_checkpoint"
        financing_description = "检查点保存的融资版本（具体参数见price_export_manifest.json）"
    if saved["iteration"] != selection["selected_iteration"] or saved["phase_label"] != selection["selected_phase"]:
        raise ValueError("Checkpoint does not represent the formally selected final policy")
    if len(records) != len(raw) or len(records) != config["N_STAGES"]:
        raise ValueError("Incomplete final policy")
    if abs(sum(x.objective for x in records) - selection["selected_total_profit"]) > 0.001:
        raise ValueError("Selected profit mismatch")
    with np.load(data_path, allow_pickle=False) as loaded:
        tau, market = loaded["tau"].astype(int), loaded["M"].astype(float)
    n, _, periods = market.shape
    if (n, periods) != (config["N_REGIONS"], config["T_PERIODS"]):
        raise ValueError("Frozen dimensions mismatch")
    travel = np.broadcast_to(tau[:, :, None], market.shape)
    depart = np.arange(periods)[None, None, :]
    charging = np.zeros_like(tau)
    for i in range(n):
        for j in range(n):
            if i != j and tau[i, j] > 0:
                charging[i, j] = charging_periods_for(int(tau[i, j]))
    topology = (travel > 0) & (depart + travel + charging[:, :, None] <= periods - 1)
    for i in range(n):
        topology[i, i, :] = False
    levels = np.linspace(config["P_MIN"], config["P_MAX"], config["K_PRICE_LEVELS"])
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_dir}")
    potential = np.zeros_like(market)
    full_rows, active_rows, positive_rows, summary_rows, histogram_rows = [], [], [], [], []
    prices_arrays, demand_arrays, active_arrays = [], [], []
    for z, record in enumerate(records):
        if record.stage != z or raw[z]["stage"] != z or record.fleet_size != raw[z]["fleet_size"]:
            raise ValueError("Final stage order/fleet mismatch")
        for key in ("objective", "avg_price", "total_demand", "wom_pre", "wom_o_pre"):
            if abs(getattr(record, key) - raw[z][key]) > 1e-8:
                raise ValueError(f"Checkpoint scalar differs from final selected Q{z+1}: {key}")
        prices, selected_demand = np.asarray(record.prices), np.asarray(record.od)
        if prices.shape != market.shape or selected_demand.shape != market.shape:
            raise ValueError("Missing or incompatible price/demand array")
        if not np.all(np.isfinite(prices)) or not np.all(np.isfinite(selected_demand)):
            raise ValueError("Non-finite saved matrix")
        ratio = np.divide(potential, market, out=np.zeros_like(market), where=market > 0)
        increment = np.maximum((config["BASS_P"] + config["BASS_Q"] * ratio) * (market - potential), 0)
        potential = np.minimum(potential + increment, market)
        active = topology & (potential > threshold) & (record.fleet_size > 0)
        positive = active & (selected_demand > 0)
        if not np.all(prices[~active] == config["P_MIN"]) or np.any(selected_demand[~active] != 0):
            raise ValueError("Inactive-cell reconstruction disagrees with saved matrices")
        if abs(float(selected_demand.sum()) - record.total_demand) > 1e-8:
            raise ValueError("Demand matrix does not sum to recorded stage demand")
        if not np.all(np.min(np.abs(prices[..., None] - levels), axis=-1) < 1e-8):
            raise ValueError("Saved quote is outside frozen discrete price grid")
        stage_active = []
        for i, j, t in np.ndindex(market.shape):
            valid, decision, demand_positive = bool(topology[i, j, t]), bool(active[i, j, t]), bool(positive[i, j, t])
            if decision:
                reason = "optimized_price_choice"
            elif i == j:
                reason = "default_same_region"
            elif tau[i, j] <= 0:
                reason = "default_nonpositive_travel_time"
            elif not valid:
                reason = "default_insufficient_time_to_drive_and_charge"
            elif record.fleet_size <= 0:
                reason = "default_no_operating_fleet"
            else:
                reason = "default_potential_demand_not_above_threshold"
            row = {
                "stage": z + 1, "year": z // 4 + 1, "quarter_in_year": z % 4 + 1,
                "selected_training_iteration": saved["iteration"], "fleet_vehicles": record.fleet_size,
                "origin_region": i + 1, "destination_region": j + 1, "departure_period": t + 1,
                "origin_index0": i, "destination_index0": j, "departure_index0": t,
                "departure_minutes_from_operating_day_start": t * 15,
                "travel_periods_15min": int(tau[i, j]), "travel_minutes": int(tau[i, j]) * 15,
                "required_charging_periods": int(charging[i, j]),
                "unit_price_yuan_per_15min": float(prices[i, j, t]),
                "trip_quote_yuan": float(prices[i, j, t] * tau[i, j]) if valid else None,
                "market_capacity_representative_day": float(market[i, j, t]),
                "potential_demand_before_platform_choice": float(potential[i, j, t]),
                "chosen_platform_demand_representative_day": float(selected_demand[i, j, t]),
                "topology_valid": valid, "pricing_active": decision,
                "positive_chosen_demand": demand_positive, "price_record_type": reason,
            }
            full_rows.append(row)
            if decision:
                active_rows.append(row)
                stage_active.append(row)
            if demand_positive:
                positive_rows.append(row)
        price_active, price_positive = prices[active], prices[positive]
        summary = {
            "stage": z + 1, "year": z // 4 + 1, "quarter_in_year": z % 4 + 1,
            "selected_training_iteration": saved["iteration"], "fleet_vehicles": record.fleet_size,
            "full_matrix_cells": prices.size, "topology_valid_cells": int(topology.sum()),
            "optimized_quote_cells": int(active.sum()), "positive_chosen_demand_quote_cells": int(positive.sum()),
            "optimized_zero_chosen_demand_cells": int((active & ~positive).sum()),
            "chosen_platform_demand_representative_day": float(selected_demand.sum()),
            "recorded_actual_served_representative_day": record.total_served,
            "recorded_service_weighted_mean_unit_price": record.avg_price,
            "chosen_demand_weighted_mean_unit_price": float(np.sum(prices * selected_demand) / selected_demand.sum()) if selected_demand.sum() else None,
            **statistics(price_active, "optimized_quote_unit_price_"),
            **statistics(price_positive, "positive_demand_quote_unit_price_"),
            **statistics((prices * travel)[active], "optimized_trip_quote_"),
        }
        summary_rows.append(summary)
        for price in levels:
            matches = active & np.isclose(prices, price, rtol=0, atol=1e-8)
            matches_positive = matches & positive
            demand_at_price = float(selected_demand[matches].sum())
            histogram_rows.append({
                "stage": z + 1, "unit_price_yuan_per_15min": float(price),
                "optimized_quote_cells": int(matches.sum()),
                "optimized_quote_share": float(matches.sum() / active.sum()) if active.any() else None,
                "positive_demand_quote_cells": int(matches_positive.sum()),
                "positive_demand_quote_share": float(matches_positive.sum() / positive.sum()) if positive.any() else None,
                "chosen_platform_demand_representative_day": demand_at_price,
                "chosen_platform_demand_share": demand_at_price / float(selected_demand.sum()) if selected_demand.sum() else None,
            })
        prices_arrays.append(prices)
        demand_arrays.append(selected_demand)
        active_arrays.append(active)
    output_dir.mkdir(parents=True)
    (output_dir / "by_stage").mkdir()
    write_csv(output_dir / "all_price_matrix_cells.csv", full_rows)
    write_csv(output_dir / "optimized_price_quotes.csv", active_rows)
    write_csv(output_dir / "positive_demand_price_quotes.csv", positive_rows)
    write_csv(output_dir / "stage_price_summary.csv", summary_rows)
    write_csv(output_dir / "stage_price_histogram.csv", histogram_rows)
    for z in range(len(records)):
        rows = [r for r in active_rows if r["stage"] == z + 1]
        if rows:
            write_csv(output_dir / "by_stage" / f"stage_{z+1:02d}_optimized_prices.csv", rows)
    np.savez_compressed(output_dir / "price_matrices.npz", prices=np.stack(prices_arrays),
                        chosen_demand=np.stack(demand_arrays), pricing_active=np.stack(active_arrays),
                        topology_valid=topology, tau=tau)
    readme = """# ADP最终策略逐季度定价明细

来源是2026年10月10日已完成的信用1000万元基准正式选中策略：**train第6轮、12季度、原无息融资版本**。这些价格属于该来源实验的原始完整策略，融资口径以保存的元数据为准。导出直接读取可信最佳策略检查点及冻结数据，没有重新求解、修改策略或覆盖原归档。

## 文件与绘图口径

- `optimized_price_quotes.csv`：实际优化选价的OD×时段报价长表，含选择后需求为0的报价。每行是一条报价，不是一笔完成订单。
- `positive_demand_price_quotes.csv`：选择本平台需求大于0的报价子集，适合观察有需求的报价分布；仍可能有未被服务需求。
- `all_price_matrix_cells.csv`：全部12×10×10×64矩阵位置，包括默认价格；必须先筛选 `pricing_active=True` 才能当真实选价统计。
- `by_stage/`：12份分季度的实际选价明细，与主长表一一对应。
- `stage_price_histogram.csv`：按季度和6—20元离散价位的报价数量/占比、正需求报价数量/占比、选择本平台需求量/占比，直接可绘柱状图或堆叠图。
- `stage_price_summary.csv`：12行，含原服务量加权平均价、需求加权均价、报价及正需求报价的均值/分位数/极值/标准差。
- `price_matrices.npz`：原始完整价格、选择本方需求矩阵和有效选价掩码，供Python读取。
- `price_export_manifest.json`：来源指纹、版本、统计与各导出文件指纹。

**三种分布不能混用。** 报价分布按每个OD时段等权；需求加权分布按 `chosen_platform_demand_representative_day` 加权；实际完成订单的服务量加权分布需要逐OD服务流。原策略未保存服务/调度流，不能从需求矩阵精确恢复第三种分布。`recorded_service_weighted_mean_unit_price` 是求解时已保存的平均价，保持原值；其他均值不会强行与它对齐。

模型初始化整矩阵价格为6元。对角线、不能完成行驶及充电的末端时段、潜在需求≤0.5等未选价位置保留默认6元。筛选有效服务弧时包含充电条件；实际选价后可能需求取整为0，这些报价仍标记 `pricing_active=True`。例如首季大量20元报价没有选择本平台的需求，不能解读为大量乘客付了20元。

## 字段与单位

- `stage`：季度1—12；`year`、`quarter_in_year`对应第1—3年。每季价格描述同一个64时段代表运营日，没有区分季度内90天逐日价格。
- `origin_region`、`destination_region`：矩阵区域位置1—10，不是另行匹配的地理名称；`*_index0`保留原始0—9索引。
- `departure_period`：出发时段1—64；`departure_index0`为原0—63索引。每时段15分钟；`departure_minutes_from_operating_day_start`是相对运营日起点的分钟数，原文件未保存实际几点开门，未补造钟时。
- `unit_price_yuan_per_15min`：模型单位时间报价，元/15分钟；`trip_quote_yuan`=此单价×`travel_periods_15min`。比较不同OD的单价分布用前者，行程总报价分布用后者。
- `potential_demand_before_platform_choice`：Bass渗透后、尚未选择平台的代表日潜在需求；`chosen_platform_demand_representative_day`：在本报价下选择本平台的代表日需求，包含未服务部分，不等于实际服务量。
- `topology_valid`：有服务弧，含行驶后充电时间可行；`pricing_active`：有效服务弧、潜在需求>0.5且车队>0，是真实选价；`positive_chosen_demand`：真实选价且所选本方需求>0。
- `price_record_type`：原优化选价或默认填充值的原因。所有数值保留原精度；CSV为UTF-8 BOM；空白不是0。

示例：用Python `pandas.read_csv`读取 `optimized_price_quotes.csv`，按 `stage` 分组对 `unit_price_yuan_per_15min` 做箱线图/小提琴图；如果研究有需求报价，用 `positive_demand_price_quotes.csv`。需按需求量加权时使用需求列作为权重，并在图注写“需求加权”，不要写“实际订单价格”。

以后已有完整策略时，可在项目根目录运行 `python scripts/export_adp_prices.py --run-dir <冻结运行目录> --output-dir <新的导出目录>`。脚本读取保存版本，拒绝覆盖；不启动训练。
"""
    original_intro = readme.split("\n\n")[1]
    credit_wan = float(manifest["scenario"]["credit_limit"]) / 10000
    actual_intro = (f"来源是冻结运行 `{manifest.get('run_id', run_dir.name)}` 的正式选中策略："
                    f"**{saved['phase_label']}第{saved['iteration']}轮、{len(records)}季度、信用{credit_wan:g}万元、竞争价po={saved['p_o']:g}、{financing_description}**。"
                    "这些价格来自保存的完整实验，不是按当前工作树参数重新优化的策略。"
                    "导出直接读取可信最佳策略检查点及冻结数据，没有重新求解、修改策略或覆盖原归档。")
    readme = readme.replace(original_intro, actual_intro, 1)
    (output_dir / "README.md").write_text(readme, encoding="utf-8")
    source_paths = [checkpoint_path, data_path, config_path, model_path, network_path, demand_path,
                    run_dir / "run_manifest.json", run_dir / "run_stage_records.json", selection_path]
    if (run_dir / "run_state.json").is_file():
        source_paths.append(run_dir / "run_state.json")
    forbidden_modules = [x for x in ("config", "model", "adp_trainer", "funding", "gurobipy") if x in sys.modules]
    if forbidden_modules:
        raise RuntimeError(f"Unexpected live project/solver import: {forbidden_modules}")
    result = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "run_directory": str(run_dir), "selected_iteration": saved["iteration"], "selected_phase": saved["phase_label"],
        "selected_results_directory": str(selection_path.parent),
        "selected_total_profit_yuan": saved["total_profit"], "historical_financing_note": financing_note,
        "p_o": saved["p_o"], "credit_limit_yuan": saved["credit_limit"],
        "financing_parameters": financing_parameters,
        "prices_shape": list(np.stack(prices_arrays).shape), "unit_price_unit": "CNY_per_15min",
        "full_matrix_rows": len(full_rows), "optimized_quote_rows": len(active_rows),
        "positive_demand_quote_rows": len(positive_rows),
        "optimized_quote_rows_by_stage": [x["optimized_quote_cells"] for x in summary_rows],
        "positive_demand_quote_rows_by_stage": [x["positive_chosen_demand_quote_cells"] for x in summary_rows],
        "service_flow_weights_saved": False, "original_service_weighted_means_preserved": True,
        "no_live_project_or_solver_imports": True, "no_solver_called": True,
        "sources": [{"path": str(p), "sha256": digest(p)} for p in source_paths],
        "files": [{"relative_path": p.relative_to(output_dir).as_posix(), "sha256": digest(p), "size_bytes": p.stat().st_size}
                  for p in sorted(output_dir.rglob("*")) if p.is_file()],
    }
    write_json(output_dir / "price_export_manifest.json", result)
    return {k: v for k, v in result.items() if k not in ("sources", "files")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    result = export(args.run_dir.resolve(), args.output_dir.resolve())
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
