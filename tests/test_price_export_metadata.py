"""Offline provenance checks for saved-policy price exports and plot captions."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.export_adp_prices import selected_policy_path
from scripts.plot_adp_demand_weighted_prices import recorded_policy_caption, sha256


ROOT = Path(__file__).resolve().parents[1]


class PriceExportMetadataTests(unittest.TestCase):
    def write_json(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def test_interest_bearing_caption_uses_saved_policy(self):
        result = recorded_policy_caption({
            "selected_phase": "train", "selected_iteration": 9,
            "financing_parameters": {"credit_limit": 20000000,
                                     "loan_annual_interest_rate": .03,
                                     "funding_timing_version": "lease_upfront_interest_v1"},
        }, ROOT)
        self.assertEqual(result["caption"], "训练第9轮选中策略；信用额度2000万元；名义年贷款利率3%")
        self.assertEqual(result["funding_timing_version"], "lease_upfront_interest_v1")

    def test_unknown_metadata_does_not_invent_no_interest(self):
        result = recorded_policy_caption({"selected_iteration": 6}, ROOT)
        self.assertIn("策略阶段未记录", result["caption"])
        self.assertIn("信用额度未记录", result["caption"])
        self.assertIn("融资利率未记录", result["caption"])
        self.assertNotIn("无息", result["caption"])

    def test_greedy_caption_does_not_claim_training(self):
        result = recorded_policy_caption({"selected_phase": "greedy_init", "selected_iteration": 0}, ROOT)
        self.assertIn("贪心初始化", result["caption"])
        self.assertNotIn("训练", result["caption"])

    def test_legacy_credit_comes_from_verified_run_manifest(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            run = Path(temporary)
            manifest_path = run / "run_manifest.json"
            self.write_json(manifest_path, {"scenario": {"credit_limit": 10000000}})
            result = recorded_policy_caption({
                "selected_phase": "train", "selected_iteration": 6,
                "historical_financing_note": "original_no_interest_completed_baseline",
                "sources": [{"path": str(manifest_path), "sha256": sha256(manifest_path)}],
            }, run / "price_export")
            self.assertIn("信用额度1000万元", result["caption"])
            self.assertIn("历史无息融资（旧记录）", result["caption"])
            self.assertEqual(result["credit_source"]["sha256"], sha256(manifest_path))

    def test_copied_adjacent_manifest_must_match_saved_hash(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            run = Path(temporary)
            manifest_path = run / "run_manifest.json"
            self.write_json(manifest_path, {"scenario": {"credit_limit": 20000000}})
            result = recorded_policy_caption({
                "sources": [{"path": str(run / "original_missing" / "run_manifest.json"),
                             "sha256": sha256(manifest_path)}],
            }, run / "price_export")
            self.assertEqual(result["credit_limit_yuan"], 20000000)

    def test_changed_original_run_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            run = Path(temporary)
            manifest_path = run / "run_manifest.json"
            self.write_json(manifest_path, {"scenario": {"credit_limit": 20000000}})
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                recorded_policy_caption({"sources": [{"path": str(manifest_path), "sha256": "wrong"}]},
                                        run / "price_export")

    def test_selection_without_state_uses_root(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            run = Path(temporary)
            target = run / "baseline_policy_selection.json"
            self.write_json(target, {"selected_iteration": 6})
            self.assertEqual(selected_policy_path(run, "baseline"), target.resolve())

    def test_recovered_selection_precedes_stale_root_selection(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            run = Path(temporary)
            self.write_json(run / "baseline_policy_selection.json", {"selected_iteration": 1})
            target = run / "recovery" / "baseline_policy_selection.json"
            self.write_json(target, {"selected_iteration": 9})
            for saved_directory in ("recovery", str(target.parent)):
                with self.subTest(saved_directory=saved_directory):
                    self.write_json(run / "run_state.json", {"selected_results_dir": saved_directory})
                    self.assertEqual(selected_policy_path(run, "baseline"), target.resolve())

    def test_selection_directory_cannot_escape_run(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            run = Path(temporary)
            for saved_directory in ("../other_run", str(run.parent)):
                with self.subTest(saved_directory=saved_directory):
                    self.write_json(run / "run_state.json", {"selected_results_dir": saved_directory})
                    with self.assertRaisesRegex(ValueError, "inside the frozen run"):
                        selected_policy_path(run, "baseline")


if __name__ == "__main__":
    unittest.main()
