"""Offline tests for the ranked fixed-fleet search. No optimization models are built."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import fixed_capital_common as plan
import run_fixed_capital_experiment as exp


def row(fleet, value, status="completed_feasible"):
    return dict(fixed_fleet=fleet, three_year_profit=value, status_tag=status,
                feasible=status == "completed_feasible")


class TopFiveTests(unittest.TestCase):
    def test_endpoints_ties_clipping_and_holes(self):
        self.assertEqual(plan.middle_grid([3, 4, 5, 9, 10, 11, 12, 15]), [3, 5, 9, 10, 12, 15])
        r = [row(f, 0) for f in [6, 5, 4, 4, 3, 2, 1]] + [row(7, 500, "unresolved")]
        self.assertEqual(plan.ranked_centers(r), [1, 2, 3, 4, 5])
        self.assertEqual(plan.fine_grid([2, 4], 6), list(range(1, 7)))
        self.assertEqual(plan.edge_grid(1, {1, 2}, 60), [])
        self.assertEqual(plan.edge_grid(59, {58, 59}, 60), [*range(49, 58), 60])
        self.assertEqual(plan.ranked_centers([row(1, None, "error")]), [])

    def test_worker_phases_no_duplicates_and_interrupted_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            data = folder / "data"
            data.write_bytes(b"test fixture")
            manifest = dict(batch_id="fixture", code_directory=str(folder),
                            search_protocol=plan.SEARCH_PROTOCOL, coarse_step=50, near_fraction=.02,
                            expected=dict(source_sha256={}, data_file=str(data), data_sha256=plan.sha256(data),
                                          profit_reporting_version="undiscounted_stage_sum_v1"),
                            scenario=dict(name="tiny", credit_limit=10_000_000, initial_upper_bound=113))
            plan.write_json(folder / "run_manifest.json", manifest)
            calls = []
            def solve(fleet, *args, **kwargs):
                if fleet == 64:
                    raise KeyboardInterrupt
                self.assertNotIn(fleet, calls)
                calls.append(fleet)
                return row(fleet, 1000 - abs(fleet - 65))
            def recover(_dir, _manifest, old):
                # Authentication of the quarter commits is covered in test_fixed_capital_worker.
                return list(old.get("evaluated_candidates", []))
            with patch("fixed_capital_worker.run_candidate", side_effect=solve) as callback, \
                    patch.object(exp, "authenticated_search_rows", side_effect=recover), \
                    patch.object(exp, "verify_candidate_summary"), patch.object(exp, "publish_progress"), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(KeyboardInterrupt):
                    exp.scenario_worker(folder)
                self.assertEqual(plan.read_json(folder / "search_result.json")["status"], "cancelled")
                def finish(fleet, *args, **kwargs):
                    self.assertNotIn(fleet, calls)
                    calls.append(fleet)
                    return row(fleet, 1000 - abs(fleet - 65))
                callback.side_effect = finish
                self.assertEqual(exp.scenario_worker(folder), 0)
                self.assertEqual(exp.scenario_worker(folder), 0)
            result = plan.read_json(folder / "search_result.json")
            scope = result["search_scope"]
            self.assertEqual(scope["search_protocol"], plan.SEARCH_PROTOCOL)
            self.assertEqual(scope["evaluated_fleets"], sorted(calls))
            self.assertEqual(scope["centers"], [60, 70, 50, 80, 40])
            self.assertEqual(result["best_fleet"], 65)
            self.assertFalse(result["global_optimum_claimed"])
            manifest["search_protocol"] = "old"
            plan.write_json(folder / "run_manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "protocol"):
                exp.scenario_worker(folder)


if __name__ == "__main__":
    unittest.main()
