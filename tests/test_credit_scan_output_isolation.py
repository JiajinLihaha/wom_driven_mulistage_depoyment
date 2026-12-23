"""旧批量入口的新运行目录隔离及季度利润日志兼容，全部禁用真实子进程。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_adp_credit_scan as scan


class CreditScanOutputIsolationTests(unittest.TestCase):
    def test_each_invocation_creates_distinct_batch_and_preserves_old_summary(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            previous = root / "credit_scan_summary.csv"
            previous.write_text("historical interest result", encoding="utf-8")
            first = scan.create_scan_batch(root)
            second = scan.create_scan_batch(root)
            self.assertNotEqual(first, second)
            self.assertEqual(previous.read_text("utf-8"), "historical interest result")
            settings = json.loads((first / "experiment_settings.json").read_text("utf-8"))
            self.assertEqual(settings["loan_annual_interest_rate"], 0.)
            self.assertEqual(settings["profit_metric"], "stage_profit_sum")
            self.assertEqual(settings["value_function_gamma"], .99)

    def test_candidate_reuse_is_rejected_before_any_process_or_log_write(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = root / "credit1000"
            old.mkdir()
            log = old / "run_stdout.log"
            log.write_text("old log", encoding="utf-8")
            with patch.object(scan.subprocess, "run") as spawn:
                with self.assertRaises(FileExistsError):
                    scan.run_one(1000., root, 10., "unused-python")
                spawn.assert_not_called()
            self.assertEqual(log.read_text("utf-8"), "old log")

    def test_summary_refuses_overwriting_existing_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            summary = scan.write_summary(root, [{"credit_limit": 1000., "three_year_profit": 321.}])
            before = summary.read_bytes()
            with self.assertRaises(FileExistsError):
                scan.write_summary(root, [{"three_year_profit": 999.}])
            self.assertEqual(summary.read_bytes(), before)

    def test_profit_parser_reads_new_and_historical_sum_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            log = Path(temporary) / "console.log"
            for label in ("3年", "12季度"):
                with self.subTest(label=label):
                    log.write_text(f"  {label}累计总利润 (Sum E_Z) = -123.45\n", encoding="utf-8")
                    self.assertEqual(scan._extract_final_eval_metrics(log)["three_year_profit"], -123.45)


if __name__ == "__main__":
    unittest.main()
