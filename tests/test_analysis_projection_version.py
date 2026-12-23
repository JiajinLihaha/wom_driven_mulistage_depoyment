"""Offline projection reconstruction must follow the saved run, not its role."""
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import analyze_baseline_run as analyzer


ORIGINAL_CONFIG = {"ROLLOUT_SLOPE_WEIGHT": .7, "LOCAL_SLOPE_WEIGHT": .2,
                   "LP_SLOPE_WEIGHT": .1, "VF_WARMUP_ITERS": 1, "MIN_INITIAL_FLEET": 0}
V2_CONFIG = {"ROLLOUT_SLOPE_WEIGHT": 1., "LOCAL_SLOPE_WEIGHT": 0.,
             "LP_SLOPE_WEIGHT": 0., "VF_WARMUP_ITERS": 0, "MIN_INITIAL_FLEET": 1}
WEIGHTED_SOURCE = """raise AssertionError('Frozen code must never execute')
class ValueFunction:
    def _project_concave(self):
        blocks = [[self.slopes[i] * width, width, 1]
                  for i, width in enumerate(self.seg_widths)]
"""
LEGACY_SOURCE = """class ValueFunction:
    def _project_concave(self):
        blocks = [[slope, 1] for slope in self.slopes]
"""
MODERN_DIAGNOSTICS = {"updates": [{"selected_stages": [0, 1], "policy_version": "train_iter1",
                                     "updates": [{"raw_target_slope": 3., "smoothed_slope": 2.,
                                                  "projection_max_slope_change": .5}]}]}


class AnalysisProjectionVersionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="_tmp_analysis_projection_", dir=analyzer.ROOT)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def make_run(self, name, prefix, config, frozen=None, diagnostics=None):
        directory = self.root / name
        directory.mkdir()
        (directory / f"{prefix}_config.txt").write_text(
            "\n".join(f"{key} = {value!r}" for key, value in config.items()), encoding="utf-8")
        manifest = {"file_prefix": prefix}
        if frozen:
            snapshot = directory / "code_snapshot"
            snapshot.mkdir()
            source = snapshot / "value_function.py"
            source.write_text(frozen, encoding="utf-8")
            manifest.update({"source_dir": str(self.root / "old_location_no_longer_present"),
                             "source_sha256": {"value_function.py": hashlib.sha256(source.read_bytes()).hexdigest()}})
        (directory / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        if diagnostics:
            (directory / f"{prefix}_rollout_training_diagnostics.json").write_text(json.dumps(diagnostics), encoding="utf-8")
        self.write_samples(directory / f"{prefix}_rollout_all_stages.csv")
        return directory

    def write_samples(self, path, curve_modes=None):
        # Segment widths 1 and 3; increasing slopes 0 and 3 violate concavity.
        # Equal pooling gives 1.5; width pooling gives (0*1+3*3)/4 = 2.25.
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["round", "policy_mode", "stage_idx", "candidate_fleet",
                                                        "continuation_value", "vf_continuation_value", "projection"])
            writer.writeheader()
            for label, declarations in (curve_modes or {"A": ["", "", ""]}).items():
                for point, value, declaration in zip([0, 1, 4], [0, 0, 9], declarations):
                    writer.writerow({"round": label, "policy_mode": "frozen_adp", "stage_idx": 0,
                                     "candidate_fleet": point, "continuation_value": value,
                                     "vf_continuation_value": value, "projection": declaration})

    def test_original_remains_equal_weighted_when_treated_as_new_run(self):
        directory = self.make_run("original", "test_adp", ORIGINAL_CONFIG)
        result = analyzer.analyze_run(directory, "test_adp", baseline=False)
        fit = result["rollout"]["groups"][0]["fit"]
        self.assertEqual(fit["projection"], "unweighted_legacy")
        self.assertEqual(fit["projected_slopes"], [1.5, 1.5])
        self.assertEqual(fit["projected_values"], [0., 1.5, 6.])
        self.assertTrue(result["value_projection"]["inferred"])

    def test_verified_v2_baseline_uses_widths_and_never_executes_saved_source(self):
        directory = self.make_run("v2", "baseline_adp", V2_CONFIG, frozen=WEIGHTED_SOURCE)
        result = analyzer.analyze_run(directory, "baseline_adp", baseline=True)
        fit = result["rollout"]["groups"][0]["fit"]
        self.assertEqual(fit["projection"], "width_weighted")
        self.assertEqual(fit["projected_slopes"], [2.25, 2.25])
        self.assertEqual(fit["projected_values"], [0., 2.25, 9.])
        self.assertEqual(fit["max_value_distortion"], 2.25)
        self.assertTrue(result["value_projection"]["manifest_hash_verified"])
        same_run_as_new = analyzer.analyze_run(directory, "baseline_adp", baseline=False)
        self.assertEqual(fit, same_run_as_new["rollout"]["groups"][0]["fit"])

    def test_saved_declaration_and_legacy_source_are_respected(self):
        directory = self.make_run("legacy_source", "custom", V2_CONFIG, frozen=LEGACY_SOURCE)
        detected = analyzer.analyze_run(directory, "custom", baseline=False)
        self.assertEqual(detected["value_projection"]["projection"], "unweighted_legacy")
        manifest_path = directory / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["value_projection"] = "width_weighted"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        declared = analyzer.analyze_run(directory, "custom", baseline=True)
        self.assertEqual(declared["value_projection"]["source"], "manifest:value_projection")
        self.assertEqual(declared["rollout"]["groups"][0]["fit"]["projected_slopes"], [2.25, 2.25])

    def test_v2_fallback_requires_saved_config_and_local_diagnostics(self):
        directory = self.make_run("v2_without_source", "v2", V2_CONFIG, diagnostics=MODERN_DIAGNOSTICS)
        result = analyzer.analyze_run(directory, "v2", baseline=True)
        self.assertEqual(result["value_projection"]["source"], "saved_v2_configuration_and_local_diagnostics")
        self.assertTrue(result["value_projection"]["inferred"])
        (directory / "v2_rollout_training_diagnostics.json").unlink()
        unknown = analyzer.analyze_run(directory, "v2", baseline=False)
        self.assertEqual(unknown["value_projection"]["projection"], "unknown")
        self.assertIsNone(unknown["rollout"]["groups"][0]["fit"])
        self.assertEqual(len(unknown["rollout"]["groups"][0]["raw_samples"]), 3)

    def test_changed_frozen_source_is_not_trusted(self):
        directory = self.make_run("changed", "v2", {}, frozen=WEIGHTED_SOURCE)
        with (directory / "code_snapshot/value_function.py").open("a", encoding="utf-8") as stream:
            stream.write("\n# changed after freeze\n")
        result = analyzer.analyze_run(directory, "v2", baseline=True)
        self.assertEqual(result["value_projection"]["projection"], "unknown")
        self.assertTrue(any("hash mismatch" in warning for warning in result["warnings"]))

    def test_each_curve_can_declare_weights_and_conflicts_do_not_produce_a_fit(self):
        path = self.root / "rollouts.csv"
        self.write_samples(path, {"A": ["width_weighted"] * 3, "B": ["unweighted_legacy"] * 3,
                                  "local_iter3": ["width_weighted", "unweighted_legacy", ""]})
        warnings = []
        result = analyzer.rollout_analysis(path, .99, None, warnings)
        groups = {group["round"]: group for group in result["groups"]}
        self.assertEqual(groups["A"]["fit"]["projected_slopes"], [2.25, 2.25])
        self.assertEqual(groups["B"]["fit"]["projected_slopes"], [1.5, 1.5])
        self.assertIsNone(groups["local_iter3"]["fit"])
        self.assertIn("Conflicting projection declarations", warnings[0])

    def test_cli_explicit_baseline_prefix_reads_v2_files_and_exports_weighted_baseline(self):
        baseline = self.make_run("baseline", "baseline_adp", V2_CONFIG, frozen=WEIGHTED_SOURCE)
        new = self.make_run("new", "ample_adp", V2_CONFIG, frozen=WEIGHTED_SOURCE)
        output = self.root / "analysis"
        argv = ["analyze_baseline_run.py", "--run-dir", str(new), "--prefix", "ample_adp",
                "--baseline-dir", str(baseline), "--baseline-prefix", "baseline_adp", "--output-dir", str(output), "--partial"]
        with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
            analyzer.main()
        summary = json.loads((output / "analysis_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["baseline"]["file_prefix"], "baseline_adp")
        self.assertEqual(summary["new_run"]["file_prefix"], "ample_adp")
        with (output / "rollout_fit_slopes.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        baseline_rows = [row for row in rows if row["run"] == "baseline"]
        self.assertEqual(len(baseline_rows), 2)
        self.assertEqual({row["projection"] for row in baseline_rows}, {"width_weighted"})
        self.assertEqual([float(row["projected_slope"]) for row in baseline_rows], [2.25, 2.25])


if __name__ == "__main__":
    unittest.main()
