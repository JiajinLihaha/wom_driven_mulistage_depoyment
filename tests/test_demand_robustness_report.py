"""Offline tests for paired demand simulation reports."""
import csv
import math
import statistics
import tempfile
import unittest
from pathlib import Path

from demand_robustness_report import generate_report, RANDOM, SHOCKS


def trajectory(scenario="base", j=0):
    return [dict(
        scenario=scenario, path_id=f"{scenario}_{j}", replicate=j, quarter=q,
        factor=1.0, fleet_size=20, r_new=3, r_cont=17, total_lease_cost=100.0,
        current_profit=10.0, forecast_current_profit=1_000_000.0, cumulative_draw=5.0,
        total_served=85, total_unmet=15, total_demand=100, kappa=150, avg_price=12.0,
        wom_post=2.0, wom_o_post=1.0, cash_after=50.0, remaining_credit_after=25.0,
    ) for q in range(1, 13)]


class TestDemandRobustnessReport(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)

    def read(self, name):
        path = self.output / (name + ".csv")
        self.assertTrue(path.read_bytes().startswith(b"\xef\xbb\xbf"))
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def test_complete_207_paths(self):
        self._check_complete(50, 207, 145.5, 123.0, 2.009575234489209, replications=50)

    def test_default_complete_407_paths(self):
        self._check_complete(100, 407, 170.5, 125.5, 1.9842169515086827)

    def _check_complete(self, n, count, mean, tail, t, **options):
        rows = trajectory()
        for s in RANDOM:
            for j in range(1, n + 1):
                p = trajectory(s, j)
                p[0].update(current_profit=10.0 + j, total_served=84, total_unmet=16)
                p[1].update(total_demand=0, total_served=0, total_unmet=0)
                rows.extend(p)
        for s in SHOCKS:
            p, i = trajectory(s), int(s[1:3]) - 1
            p[i].update(factor=1.3 if s.endswith("p") else .7, current_profit=20.0)
            p[i + 1]["current_profit"] = 5.0
            p[i + 2]["current_profit"] = 7.0
            p[-1]["wom_o_post"] = 1.25
            if i < 9:
                p[-1]["current_profit"] = 8.0
            rows.extend(p)
        generate_report(self.output, rows[::-1], **options)
        self.assertEqual(len(self.read("01_path_totals")), count)
        base, group, *_ = self.read("02_random_summary")
        self.assertEqual(float(base["mean_profit_yuan"]), 120)
        self.assertEqual(float(base["negative_feedback_rate"]), 0)
        self.assertEqual(int(group["expected_paths"]), n)
        self.assertEqual(float(group["mean_profit_yuan"]), mean)
        self.assertEqual(float(group["lower_cvar10_yuan"]), tail)
        half = t * statistics.stdev(range(1, n + 1)) / math.sqrt(n)
        self.assertAlmostEqual(float(group["mean_profit_ci95_high_yuan"]), mean + half)
        self.assertAlmostEqual(float(group["mean_profit_ci95_low_yuan"]), mean - half)
        self.assertAlmostEqual(float(group["negative_feedback_rate"]), 1 / 11)
        self.assertAlmostEqual(float(group["mean_service_rate"]), 934 / 1100)
        shocks = self.read("03_shock_effects")
        self.assertEqual(len(shocks), 6)
        self.assertEqual(float(shocks[0]["direct_delta_yuan"]), 10.0)
        self.assertEqual(float(shocks[0]["subsequent_delta_yuan"]), -10.0)
        self.assertEqual(float(shocks[0]["next_two_delta_yuan"]), -8.0)
        self.assertEqual(float(shocks[-1]["total_delta_yuan"]), 2.0)
        self.assertEqual(float(shocks[-1]["terminal_relative_wom_delta"]), -.25)
        quarters = self.read("04_quarterly")
        self.assertEqual(len(quarters), 132)
        self.assertEqual(float(quarters[-1]["cumulative_profit_delta_yuan"]), 2.0)
        text = (self.output / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"{count}/{count}", text)
        self.assertIn(f"自由度为 {n - 1}", text)
        self.assertIn(f"最低的 {n // 10} 条路径", text)

    def test_partial_and_missing_reference(self):
        # At the halfway mark of a 100-path run, do not publish legacy 50-path statistics.
        generate_report(self.output, [r for j in range(1, 51) for r in trajectory("R05", j)])
        r = self.read("02_random_summary")[1]
        self.assertEqual(r["expected_paths"], "100")
        self.assertEqual(r["complete_paths"], "50")
        self.assertEqual(r["mean_profit_change_pct"], "")
        self.assertEqual(r["mean_profit_ci95_low_yuan"], "")
        self.assertEqual(r["lower_cvar10_yuan"], "")
        self.assertEqual(self.read("05_coverage")[0]["missing_replicates"], "0")
        self.assertIn("缺少零扰动路径", (self.output / "README.md").read_text(encoding="utf-8"))

    def test_reject_unsupported_or_mixed_modes(self):
        with self.assertRaisesRegex(ValueError, "replications"):
            generate_report(self.output, [], replications=75)
        with self.assertRaisesRegex(ValueError, "Unknown scenario or replication"):
            generate_report(self.output, trajectory("R05", 51), replications=50)

    def test_unmatched_prefix(self):
        p = trajectory("S06p")
        p[0]["current_profit"] += 100.0
        p[5]["factor"] = 1.3
        generate_report(self.output, trajectory() + p)
        row = self.read("03_shock_effects")[0]
        self.assertEqual(row["matched_prefix_and_leases"], "False")
        self.assertEqual(float(row["pre_shock_delta_yuan"]), 100.0)
        self.assertEqual(float(row["direct_delta_yuan"]), 0.0)

    def test_incomplete_input_fails_explicitly(self):
        with self.assertRaisesRegex(ValueError, "12-quarter"):
            generate_report(self.output, trajectory()[:-1])
