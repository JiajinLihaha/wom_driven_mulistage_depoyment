"""Saved four-case fixtures: no research module, Gurobi, or policy pickle."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import analyze_wom_ablation_experiment as analysis


def write(path, value):
    analysis.fs_path(path).parent.mkdir(parents=True, exist_ok=True)
    analysis.fs_path(path).write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


PROFILE = {"funding_timing_version": analysis.FINANCING_VERSION, "loan_annual_interest_rate": 0.,
           "loan_period_interest_rate": 0., "loan_periods_per_year": 4, "gamma": .99,
           "profit_reporting_version": analysis.REPORTING_VERSION}
CONFIGURATION = {"N_STAGES": 12, "P_O": 10., "GAMMA": .99, "LOAN_ANNUAL_INTEREST_RATE": 0.,
    "LOAN_PERIOD_INTEREST_RATE": 0., "LOAN_PERIODS_PER_YEAR": 4, "DAYS_PER_STAGE": 90.,
    "C_LEASE_BASE": 300., "LEASE_RENEWAL_RATE": .8, "PROFIT_REPORTING_VERSION": analysis.REPORTING_VERSION,
    "FUNDING_TIMING_VERSION": analysis.FINANCING_VERSION, "WOM_FEEDBACK_ENABLED": True, "MODEL_VARIANT": "wom_feedback_on_v1",
    "WOM_DECAY_RATE": .1, "LAMBDA_1": 5., "LAMBDA_2": 15., "LAMBDA_O": 1.}


def trajectory(kind, enabled, credit, improvement=0.):
    rows = []
    cash, remaining, debt, own, rival = 0., float(credit), 0., 0., 0.
    for i in range(12):
        lease = 27000. if not i else 21600.
        profit = 60000. + improvement - lease
        draw = max(lease - cash, 0.)
        row = {"stage": i if kind == "adp" else i + 1, "fleet_size": 1, "fleet": 1,
            "r_cont": 1 if i else 0, "r_new": 0 if i else 1,
            "objective": profit, "current_profit": profit, "profit_before_interest": profit,
            "operating_profit_before_lease": profit + lease, "total_lease_cost": lease,
            "interest_paid": 0., "cash_before": cash, "remaining_credit_before": remaining,
            "outstanding_principal_before": debt, "budget": cash + remaining, "budget_before": cash + remaining,
            "cash_after_lease": cash + draw - lease, "lease_draw": draw, "operating_draw": 0., "credit_draw": draw,
            "cash_after": cash + draw + profit, "remaining_credit_after": remaining - draw,
            "outstanding_principal_after": debt + draw, "cumulative_credit_draw": debt + draw,
            "cumulative_interest_paid": 0., "wom_pre": own, "wom_o_pre": rival,
            "wom_post": .9 * own + .1 if enabled else 0., "wom_o_post": .9 * rival + .52 if enabled else 0.,
            "kappa": 100., "comp_demand_total": 50., "total_demand": 10., "total_served": 8., "total_unmet": 2.,
            "avg_price": 10., "status": "OPTIMAL", "proxy_objective": profit if kind == "fixed" else profit + 1000.,
            "mip_gap": .01, "obj_bound": profit + 2000., "solve_time": .1, "wom_marginal_value": 10. if enabled else 0.}
        rows.append(row)
        cash, remaining, debt = row["cash_after"], row["remaining_credit_after"], row["outstanding_principal_after"]
        own, rival = row["wom_post"], row["wom_o_post"]
    funding = {"credit_limit_total": credit, "total_draw": debt, "outstanding_principal": debt,
               "total_interest": 0., "final_cash": cash, "final_remaining_credit": remaining}
    return rows, funding


def capsules(directory, rows, *, indexed=False, enabled=True):
    entries = []
    for i, row in enumerate(rows):
        filename = f"selected_capsules/q{i + 1:02d}.npz" if indexed else f"q{i + 1:02d}.npz"
        path = directory / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, prices=np.full((1, 1, 1), 10.), od=np.full((1, 1, 1), 10.),
            flows=np.array([8., 1., 1.]), arc_ids=np.array([0, 1, 2]),
            arc_meta=np.array([[0, 0, 0, 0, 0, 0], [1, 4, 0, 0, 0, 0], [2, 5, 0, 0, 0, 0]]))
        digest = analysis.sha256(path)
        if indexed:
            entries.append({"stage0": i, "capsule_file": filename, "sha256": digest})
        else:
            row.update(capsule_file=filename, capsule_sha256=digest)
    if indexed:
        write(directory / "selected_capsules/index.json", {"stages": entries, "model_profile": {
            "wom_feedback_enabled": enabled, "model_variant": "wom_feedback_on_v1" if enabled else "wom_feedback_off_v1"}})


class WomAblationAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.batch = Path(self.temp.name) / "batch"
        code = self.batch / "code"
        code.mkdir(parents=True)
        (code / "config.py").write_text("# Saved fixture; never imported\n", encoding="utf-8")
        data = self.batch / "data.npz"
        data.write_bytes(b"frozen data fixture not loaded")
        self.plan = {"batch_id": "offline_four_case", "source_dir": str(code), "code_directory": str(code),
            "source_sha256": {"config.py": analysis.sha256(code / "config.py")},
            "data_file": str(data), "data_sha256": analysis.sha256(data), "configuration": CONFIGURATION,
            "financing_profile": PROFILE, "scenarios": []}
        for name, (kind, enabled, credit) in analysis.SCENARIOS.items():
            run = self.batch / name
            run.mkdir()
            scene = {"name": name, "kind": kind, "wom_feedback_enabled": enabled,
                     "model_variant": "wom_feedback_on_v1" if enabled else "wom_feedback_off_v1",
                     "credit_limit": credit, "p_o": 10., "run_directory": str(run)}
            self.plan["scenarios"].append(scene)
            cfg = {**CONFIGURATION, "WOM_FEEDBACK_ENABLED": enabled, "MODEL_VARIANT": scene["model_variant"], "ADP_CREDIT_LIMIT": credit}
            expected = {"configuration": cfg, "p_o": 10., "n_stages": 12,
                        "financing_profile": PROFILE, **{key: scene[key] for key in ("wom_feedback_enabled", "model_variant")}}
            manifest = {"scenario": scene, "configuration": cfg, "source_dir": str(code),
                "source_sha256": self.plan["source_sha256"], "data_file": str(data), "data_sha256": self.plan["data_sha256"],
                "financing_profile": PROFILE, "expected": expected}
            manifest.update(wom_feedback_enabled=enabled, model_variant=scene["model_variant"])
            write(run / "run_manifest.json", manifest)
            improvement = 20. if enabled else 0.
            selected_rows, funding = trajectory(kind, enabled, credit, improvement)
            if kind == "adp":
                capsules(run, selected_rows, indexed=True, enabled=enabled)
                forward = {"iteration": 1, "phase_label": "train", "stage_records": selected_rows,
                           "total_profit": sum(r["objective"] for r in selected_rows)}
                last_rows, _ = trajectory(kind, enabled, credit, improvement - 10.)
                last = {"iteration": 2, "phase_label": "train", "stage_records": last_rows,
                        "total_profit": sum(r["objective"] for r in last_rows)}
                selection = {"selected_phase": "train", "selected_iteration": 1, "selected_total_profit": forward["total_profit"]}
                index = analysis.read_json(run / "selected_capsules/index.json")
                write(run / "selected_capsules/index.json", {**index, **selection, "data_sha256": self.plan["data_sha256"]})
                mode = {"wom_feedback_enabled": enabled, "model_variant": scene["model_variant"]}
                write(run / "run_stage_records.json", {"forwards": [forward, last], "final_selected": selected_rows, **mode})
                write(run / "adp_policy_selection.json", selection)
                write(run / "adp_funding_summary.json", funding)
                write(run / "run_state.json", {"status": "completed", "selected_results_dir": str(run), **mode,
                    "solve_count": 100, "elapsed_seconds": 10., "training_stop_diagnostic": {"reason": "profit_plateau"}})
            else:
                candidate = run / "candidates/F0001"
                capsules(candidate, selected_rows)
                summary = {"feasible": True, "status_tag": "completed_feasible", "fixed_fleet": 1,
                    "credit_limit": credit, "p_o": 10., "stage_metrics": selected_rows,
                    "provenance": expected, "funding": funding, "financing_profile": PROFILE,
                    "three_year_profit": sum(r["current_profit"] for r in selected_rows)}
                write(candidate / "fixed_fleet_summary.json", summary)
                for i, row in enumerate(selected_rows, 1):
                    write(candidate / f"q{i:02d}.json", row)
                write(run / "search_result.json", {"status": "completed", "best_fleet": 1,
                    "best_profit": summary["three_year_profit"], "best_candidate_directory": "candidates/F0001",
                    "search_scope": "coarse_then_local_integer_refinement", "evaluated_candidates": [{"fixed_fleet": 1,
                        "feasible": True, "status_tag": "completed_feasible", "three_year_profit": summary["three_year_profit"]}]})
        write(self.batch / "batch_manifest.json", self.plan)

    def load(self, scene, filename):
        return analysis.read_json(self.batch / scene / filename)

    def test_four_cases_exact_profits_finance_wom_and_complete_artifacts(self):
        result = analysis.analyze(self.batch)
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["no_solver_or_pickle_loaded"])
        self.assertFalse(result["pure_deployment_or_synergy_claimed"])
        self.assertEqual(result["contrasts"]["wom_effect_within_adp"]["difference_yuan"], 240.)
        self.assertEqual(result["contrasts"]["wom_effect_within_fixed"]["difference_yuan"], 240.)
        self.assertEqual(result["contrasts"]["difference_between_scheme_wom_effects"]["difference_yuan"], 0.)
        for name, count in (("scenario_metrics", 4), ("quarterly_metrics", 48), ("annual_metrics", 12),
                            ("training_iterations", 4), ("execution_artifacts", 48), ("fixed_search_scan", 2)):
            with (self.batch / "analysis" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(len(list(reader)), count)
                self.assertFalse(any("discount" in key for key in reader.fieldnames))
        for row in result["results"]:
            self.assertTrue(row["valid"])
            self.assertEqual(row["total_interest_yuan"], 0.)
            self.assertEqual(row["total_credit_draw_yuan"], 27000.)
            if row["kind"] == "adp":
                self.assertEqual(row["max_train_drawdown_yuan"], 120.)
        self.assertTrue(result["scenario_diagnostics"]["fixed_wom_on"]["fixed_policy_credit30m_replay"]["feasible"])

    def test_bad_off_wom_only_invalidates_one_case(self):
        name = "adp_wom_off"
        payload = self.load(name, "run_stage_records.json")
        payload["final_selected"][0]["wom_post"] = .1
        write(self.batch / name / "run_stage_records.json", payload)
        result = analysis.analyze(self.batch)
        self.assertEqual(result["status"], "partial_or_validation_errors")
        self.assertEqual(len(result["errors"]), 1)
        self.assertEqual(sum(r["valid"] for r in result["results"]), 3)
        self.assertNotIn("wom_effect_within_adp", result["contrasts"])
        self.assertIn("wom_effect_within_fixed", result["contrasts"])

    def test_wrong_wom_recurrence_rejected_even_if_continuous(self):
        rows, funding = trajectory("adp", True, 30_000_000.)
        rows[-1]["wom_post"] += 1.
        with self.assertRaisesRegex(ValueError, "own WOM transition"):
            analysis.reconcile(rows, 30_000_000., "adp", True, CONFIGURATION, funding=funding)

    def test_upfront_rent_cannot_use_future_profit(self):
        rows, _ = trajectory("fixed", False, 80_000_000.)
        result = analysis.replay_credit(rows, credit=26999.)
        self.assertFalse(result["feasible"])
        self.assertEqual(result["first_infeasible_quarter"], 1)
        self.assertEqual(result["required_extra_credit_yuan"], 1.)

    def test_source_tamper_blocks_entire_batch_before_writes(self):
        (self.batch / "code/config.py").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Frozen source"):
            analysis.analyze(self.batch)
        self.assertFalse((self.batch / "analysis").exists())

    def test_wrong_mode_or_credit_rejected(self):
        plan = copy.deepcopy(self.plan)
        plan["scenarios"][0]["credit_limit"] = 80_000_000.
        with self.assertRaisesRegex(ValueError, "authorized credit"):
            analysis.validate_batch(self.batch, plan, {})
        plan = copy.deepcopy(self.plan)
        plan["scenarios"][1]["model_variant"] = "wom_feedback_on_v1"
        with self.assertRaisesRegex(ValueError, "WOM mode"):
            analysis.validate_batch(self.batch, plan, {})

    def test_capsule_mismatch_cannot_publish_profit(self):
        path = self.batch / "fixed_wom_on/candidates/F0001/q01.npz"
        path.write_bytes(b"tampered")
        result = analysis.analyze(self.batch)
        invalid = next(r for r in result["results"] if r["scenario"] == "fixed_wom_on")
        self.assertFalse(invalid["valid"])
        self.assertNotIn("actual_total_profit_yuan", invalid)
        self.assertIn("fingerprint", invalid["error"])

    def test_partial_and_no_overwrite(self):
        result = analysis.analyze(self.batch, partial=True)
        self.assertEqual(result["status"], "partial_or_validation_errors")
        self.assertTrue(result["explicit_partial"])
        with self.assertRaises(FileExistsError):
            analysis.analyze(self.batch)

    def test_escaped_selected_directory_rejected_per_scene(self):
        name = "adp_wom_on"
        state = self.load(name, "run_state.json")
        state["selected_results_dir"] = str(self.batch)
        write(self.batch / name / "run_state.json", state)
        result = analysis.analyze(self.batch)
        self.assertEqual(len(result["errors"]), 1)
        self.assertIn("escaped", result["errors"][0]["error"])

    def test_nonzero_interest_profile_rejected(self):
        with self.assertRaises(ValueError):
            analysis.profile({**PROFILE, "loan_annual_interest_rate": .03})

    def test_real_worker_forward_without_total_profit_and_reevaluation_iteration(self):
        name = "adp_wom_on"
        payload = self.load(name, "run_stage_records.json")
        for forward in payload["forwards"]:
            forward.pop("total_profit")
        payload["forwards"].append({"iteration": None, "phase_label": "final_eval_candidate",
                                     "stage_records": payload["final_selected"]})
        write(self.batch / name / "run_stage_records.json", payload)
        selection = self.load(name, "adp_policy_selection.json")
        selection.update(selected_phase="final_eval_candidate", selected_iteration=3)
        write(self.batch / name / "adp_policy_selection.json", selection)
        index = self.load(name, "selected_capsules/index.json")
        write(self.batch / name / "selected_capsules/index.json", {**index, **selection})
        result = analysis.analyze(self.batch)
        self.assertEqual(result["status"], "completed")
        row = next(r for r in result["results"] if r["scenario"] == name)
        self.assertEqual(row["complete_train_count"], 2)
        self.assertEqual(row["selected_phase"], "final_eval_candidate")

    def test_nonfinite_failed_quality_and_unknown_ledger_cost_are_preserved(self):
        name = "adp_wom_off"
        state = self.load(name, "run_state.json")
        state.update(solve_entry_attempt_count=2, solve_ledger_cost_may_be_incomplete=True)
        write(self.batch / name / "run_state.json", state)
        events = [{"call_id": 1, "event": "started", "kind": "LP"},
                  {"call_id": 1, "event": "no_result", "wall_seconds": .5,
                   "quality": {"mip_gap": "Infinity", "solve_time_sec": "NaN", "status": "TIME_LIMIT"}},
                  {"call_id": 2, "event": "started", "kind": "MILP", "budget_precheck_would_skip": True}]
        (self.batch / name / "solve_calls.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
        result = analysis.analyze(self.batch)
        self.assertEqual(result["status"], "completed")
        cost = result["scenario_diagnostics"][name]["solve_invocation_cost"]
        self.assertFalse(cost["is_complete_cost_accounting"])
        self.assertEqual(cost["incomplete_call_ids"], [2])
        self.assertEqual(cost["known_budget_precheck_skip_count"], 1)
        self.assertIsNone(cost["quality"]["max_recorded_proxy_mip_gap"])

    def test_fixed_scan_does_not_trust_flat_profit_without_committed_source(self):
        name = "fixed_wom_off"
        quarter = self.load(name, "candidates/F0001/q02.json")
        quarter["current_profit"] += 1.
        write(self.batch / name / "candidates/F0001/q02.json", quarter)
        result = analysis.analyze(self.batch)
        self.assertEqual(len(result["errors"]), 1)
        self.assertIn("committed quarter", result["errors"][0]["error"])

    def test_width_weighted_positive_domain_projection_preserves_distortion(self):
        result = analysis.projected_fit({1.: 0., 2.: 10., 4.: 50.})
        self.assertTrue(result["raw_nonconcave"])
        self.assertEqual(result["raw_slopes"], [10., 20.])
        self.assertAlmostEqual(result["projected_values"][-1], 50.)
        self.assertGreater(result["max_point_value_distortion_yuan"], 0.)


if __name__ == "__main__":
    unittest.main()
