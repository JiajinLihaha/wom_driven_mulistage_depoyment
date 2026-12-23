"""New reporting sums stage profits; historical reports retain saved rates."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

from scripts import analyze_baseline_run as baseline
from scripts import analyze_fixed_capital_experiment as fixed
from scripts import analyze_po_parallel_experiment as po
from tests import test_po_parallel_analysis as fixtures
from tests import test_fixed_capital_analysis as fixed_fixtures
write = fixtures.write


PROFILE = {"financing_version": "lease_upfront_no_interest_v1", "annual_interest_rate": 0.,
           "period_interest_rate": 0., "periods_per_year": 4,
           "profit_reporting_version": "undiscounted_stage_sum_v1"}


def no_interest_rows(rows, credit):
    """Reconstruct cash from operating receipts and upfront rents independently."""
    cash, remaining, debt = 0., float(credit), 0.
    output = []
    for original in rows:
        row = copy.deepcopy(original)
        lease = row["total_lease_cost"]
        draw = max(lease - cash, 0.)
        profit = row["profit_before_interest"]
        operating_draw = max(-(cash + draw + profit), 0.)
        draw_total = draw + operating_draw
        row.update(cash_before=cash, remaining_credit_before=remaining,
                   outstanding_principal_before=debt, budget=cash + remaining,
                   cash_after_lease=cash + draw - lease, lease_draw=draw,
                   operating_draw=operating_draw, credit_draw=draw_total,
                   objective=profit, interest_paid=0., cumulative_interest_paid=0.,
                   cash_after=cash + draw_total + profit, remaining_credit_after=remaining - draw_total,
                   outstanding_principal_after=debt + draw_total, cumulative_credit_draw=debt + draw_total,
                   financing_version=PROFILE["financing_version"])
        cash, remaining, debt = row["cash_after"], row["remaining_credit_after"], row["outstanding_principal_after"]
        output.append(row)
    funding = {"funding_timing_version": PROFILE["financing_version"], "annual_interest_rate": 0.,
               "periods_per_year": 4, "loan_period_interest_rate": 0., "credit_limit_total": credit,
               "total_draw": debt, "outstanding_principal": debt, "total_interest": 0.,
               "final_cash": cash, "final_remaining_credit": remaining}
    return output, funding


class NoInterestReportingAnalysisTests(unittest.TestCase):
    def test_saved_injection_run_retains_reporting_marker_without_credit_ledger(self):
        with tempfile.TemporaryDirectory() as location:
            directory = Path(location)
            configuration = {"N_STAGES": 12, "GAMMA": .99, "ADP_CREDIT_LIMIT": None,
                             "FUNDING_TIMING_VERSION": "lease_upfront_no_interest_v1",
                             "LOAN_ANNUAL_INTEREST_RATE": 0., "LOAN_PERIODS_PER_YEAR": 4,
                             "PROFIT_REPORTING_VERSION": "undiscounted_stage_sum_v1"}
            (directory / "sample_config.txt").write_text("".join(f"{k} = {v!r}\n" for k, v in configuration.items()), encoding="utf-8")
            (directory / "sample_financing_config.json").write_text(json.dumps({
                "funding_timing_version": "legacy_stage_injection", "credit_limit": None,
                "loan_annual_interest_rate": 0., "loan_period_interest_rate": 0.,
                "loan_periods_per_year": 4, "gamma": .99}), encoding="utf-8")
            rows = [{"stage": i, "objective": 100. + i, "fleet_size": i+1} for i in range(12)]
            total = sum(r["objective"] for r in rows)
            (directory / "run_stage_records.json").write_text(json.dumps({
                "logs": [{"iteration": 1, "phase_label": "train", "stage_records": rows}],
                "final_selected": rows}), encoding="utf-8")
            (directory / "sample_policy_selection.json").write_text(json.dumps({
                "selected_iteration": 1, "selected_total_profit": total}), encoding="utf-8")
            result = baseline.analyze_run(directory, "sample")
        self.assertEqual(result["financing_profile"]["financing_version"], "legacy_stage_injection")
        self.assertEqual(result["financing_profile"]["profit_reporting_version"], "undiscounted_stage_sum_v1")
        selected = result["final_selected_record"]
        self.assertEqual(selected["total_profit"], total)
        self.assertNotIn("discounted_total_profit", selected)
        self.assertIsNone(selected["funding"])
        self.assertIsNone(selected["funding_unavailable_reason"])
        self.assertFalse(any("Financing unavailable" in warning for warning in result["warnings"]))
        payload = {"baseline": result, "new_run": result, "comparison": baseline.comparison(result, result, False), "generated_utc": "test"}
        self.assertNotIn("financing unavailable", baseline.report_text(payload).lower())

    def test_new_scalar_never_uses_gamma_for_reported_profit(self):
        rows = [{"stage": i, "objective": 100. + i, "profit_before_interest": 100. + i,
                 "total_lease_cost": 50.} for i in range(12)]
        result = baseline.scalar_record({"iteration": 1, "stage_records": rows}, 12, object(), 1000., "test", PROFILE)
        self.assertEqual(result["total_profit"], sum(100. + i for i in range(12)))
        self.assertNotIn("discounted_total_profit", result)
        self.assertTrue(result["funding"]["recorded_financing_checks_passed"])
        self.assertEqual(result["funding"]["total_interest"], 0.)
        # Opening rent still requires borrowing even when the quarter is profitable.
        self.assertEqual(result["funding"]["total_draw"], 50.)

    def test_no_interest_profile_rejects_nonzero_saved_rate(self):
        with self.assertRaises(ValueError):
            baseline.funding_from_stage_records([{"profit": 100., "total_lease_cost": 50.}], 1000.,
                                               {**PROFILE, "annual_interest_rate": .03})

    def test_fixed_ledger_uses_saved_no_interest_version_and_omits_discount(self):
        original, _ = fixtures.trajectory(6, 1)
        rows, funding = no_interest_rows(original, po.CREDIT)
        for i, row in enumerate(rows):
            row.update(stage=i+1, fleet=row["fleet_size"], current_profit=row["objective"],
                       budget_before=row["budget"], proxy_objective=row["objective"])
        profile = {"funding_timing_version": PROFILE["financing_version"], "loan_annual_interest_rate": 0.,
                   "loan_period_interest_rate": 0., "loan_periods_per_year": 4, "value_function_gamma": .99,
                   "profit_reporting_version": PROFILE["profit_reporting_version"]}
        self.assertEqual(fixed.financing(profile), (.99, 0.))
        totals, quarters = fixed.reconcile(rows, po.CREDIT, funding, fixed_fleet=1, profile=profile)
        self.assertEqual(totals["actual_total_profit_yuan"], sum(r["objective"] for r in rows))
        self.assertNotIn("discounted_total_profit_yuan", totals)
        self.assertTrue(all("discounted_profit_yuan" not in r for r in quarters))
        self.assertEqual(totals["total_interest_yuan"], 0.)


class NewPoReportingTests(unittest.TestCase):
    """Reuse authenticated saved-file fixtures without executing any solver."""

    setUp = fixtures.PoParallelAnalysisTests.setUp
    def test_new_po_batch_reports_stage_sum_without_discount_columns(self):
        finance = {**po.FINANCING, "funding_timing_version": PROFILE["financing_version"],
                   "loan_annual_interest_rate": 0., "loan_period_interest_rate": 0.,
                   "profit_reporting_version": PROFILE["profit_reporting_version"]}
        self.plan["financing"] = finance
        for scene in self.plan["scenarios"]:
            name, run = scene["name"], self.batch / scene["name"]
            config = self.plan["scenario_configuration"][name]
            config.update(LOAN_ANNUAL_INTEREST_RATE=0., LOAN_PERIOD_INTEREST_RATE=0.,
                          FUNDING_TIMING_VERSION=PROFILE["financing_version"],
                          PROFIT_REPORTING_VERSION=PROFILE["profit_reporting_version"])
            manifest = po._read(run / "run_manifest.json")
            manifest.update(configuration=config, financing=finance)
            write(run / "run_manifest.json", manifest)
            (run / "adp_config.txt").write_text("".join(f"{k} = {v!r}\n" for k, v in config.items()), encoding="utf-8")
            actual = {**finance, "credit_limit": po.CREDIT, "principal_repayment": "none", "credit_revolving": False}
            write(run / "adp_financing_config.json", actual)
            payload = po._read(run / "run_stage_records.json")
            for entry in payload["forwards"]:
                entry["stage_records"], funding = no_interest_rows(entry["stage_records"], po.CREDIT)
                entry["total_profit"] = sum(r["objective"] for r in entry["stage_records"])
            selected = payload["forwards"][8]
            _, funding = no_interest_rows(selected["stage_records"], po.CREDIT)
            payload["final_selected"] = selected["stage_records"]
            selection = {**payload["selection"], "selected_total_profit": selected["total_profit"], "financing": actual}
            payload["selection"] = selection
            write(run / "run_stage_records.json", payload)
            write(run / "adp_policy_selection.json", selection)
            write(run / "adp_funding_summary.json", funding)
            collected = po._read(run / "scenario_result.json")
            collected.pop("discounted_total_profit_yuan")
            collected.update(actual_total_profit_yuan=selected["total_profit"], total_interest_yuan=0., final_cash_yuan=funding["final_cash"])
            write(run / "scenario_result.json", collected)
        write(self.batch / "batch_manifest.json", self.plan)
        result = po.analyze(self.batch)
        self.assertEqual(result["status"], "completed", result["errors"])
        for metric in result["results"]:
            self.assertNotIn("discounted_total_profit_yuan", metric)
            self.assertEqual(metric["total_interest_yuan"], 0.)
        for name in ("scenario_metrics.csv", "quarterly_metrics.csv", "annual_metrics.csv", "training_iterations.csv"):
            with (self.batch / "analysis" / name).open(encoding="utf-8-sig", newline="") as stream:
                fields = csv.DictReader(stream).fieldnames
                self.assertFalse(any("discounted" in field for field in fields), fields)
        report = (self.batch / "analysis/brief_report_zh.md").read_text(encoding="utf-8")
        self.assertNotIn("折扣利润", report)
        self.assertNotIn("名义年利率3%", report)
        self.assertIn("不计利息", report)


class NewFixedReportingTests(unittest.TestCase):
    setUp = fixed_fixtures.FixedCapitalAnalysisTests.setUp

    def test_new_fixed_batch_has_no_fabricated_interest_bearing_adp_pair(self):
        summary = copy.deepcopy(self.summary)
        rows, funding = no_interest_rows(summary["stage_metrics"], 5_000_000.)
        for row in rows:
            row.update(current_profit=row["objective"], budget_before=row["budget"], proxy_objective=row["objective"])
        finance = {"funding_timing_version": PROFILE["financing_version"], "loan_annual_interest_rate": 0.,
                   "loan_period_interest_rate": 0., "loan_periods_per_year": 4, "gamma": .99,
                   "profit_reporting_version": PROFILE["profit_reporting_version"]}
        expected = copy.deepcopy(self.expected)
        expected["financing_profile"] = finance
        expected["configuration"]["PROFIT_REPORTING_VERSION"] = PROFILE["profit_reporting_version"]
        summary.update(stage_metrics=rows, funding=funding, financing_profile=finance,
                       provenance=expected, three_year_profit=sum(r["objective"] for r in rows))
        summary.pop("discounted_profit", None)
        fixed_fixtures.common.write_json(self.candidate_dir / "fixed_fleet_summary.json", summary)
        case = fixed_fixtures.common.read_json(self.run / "run_manifest.json")
        case["expected"] = expected
        fixed_fixtures.common.write_json(self.run / "run_manifest.json", case)
        search = fixed_fixtures.common.read_json(self.run / "search_result.json")
        search["best_profit"] = summary["three_year_profit"]
        search.pop("best_discounted_profit", None)
        for row in search["evaluated_candidates"]:
            row.pop("discounted_profit", None)
            if row["fixed_fleet"] == 2:
                row["three_year_profit"] = summary["three_year_profit"]
        fixed_fixtures.common.write_json(self.run / "search_result.json", search)
        self.plan.update(adp_sources=[], financing_profile=finance)
        fixed_fixtures.common.write_json(self.batch / "batch_manifest.json", self.plan)
        result = fixed.analyze(self.batch)
        self.assertEqual(result["status"], "completed", result["errors"])
        item = result["scenarios"][0]
        self.assertFalse(item["adp_comparison_available"])
        self.assertNotIn("adp", item)
        self.assertEqual(item["fixed"]["actual_total_profit_yuan"], summary["three_year_profit"])
        self.assertNotIn("discounted_total_profit_yuan", item["fixed"])
        for name in ("scenario_totals.csv", "quarterly_metrics.csv", "search_scan.csv"):
            with fixed.fs_path(self.batch / "analysis" / name).open(encoding="utf-8-sig", newline="") as stream:
                self.assertFalse(any("discounted" in field for field in csv.DictReader(stream).fieldnames))
        report = fixed.fs_path(self.batch / "analysis/brief_report_zh.md").read_text(encoding="utf-8")
        self.assertNotIn("折扣利润", report)
        self.assertIn("不计利息", report)


if __name__ == "__main__":
    unittest.main()
