"""The single-scenario entry uses the shared candidate search without starting a solver."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import search_optimal_fixed_fleet as search


class SingleSearchTests(unittest.TestCase):
    def run_mock(self, upper, score):
        seen = []
        def candidate(fleet, directory, cache):
            self.assertNotIn(fleet, seen)
            seen.append(fleet)
            val = score(fleet)
            row = {"fixed_fleet": fleet, "feasible": val is not None, "three_year_profit": val,
                   "status_tag": "completed_feasible" if val is not None else "budget_precheck_infeasible"}
            cache[fleet] = row
            return row
        with tempfile.TemporaryDirectory() as td, patch.object(search, "OUTPUT_ROOT", Path(td)), \
             patch.object(search, "CREDIT_LIMIT", max(1, upper * search.DAYS_PER_STAGE * search.C_LEASE_BASE)), \
             patch.object(search, "solve_or_reuse", side_effect=candidate), contextlib.redirect_stdout(io.StringIO()):
            search.main()
            summary = json.loads((Path(td) / "optimal_fixed_fleet.json").read_text(encoding="utf-8"))
            stages = summary["evaluated_by_phase"]
            self.assertEqual(seen, sum((stages[k] for k in ("coarse", "middle", "fine", "edge")), []))
            return summary

    def test_multiple_peaks_and_no_duplicated_solves(self):
        def score(n):
            return None if n > 180 else max(4000 - abs(n - 94), 4003 - abs(n - 153))
        r = self.run_mock(220, score)
        self.assertEqual(r["best_fleet"], 153)
        self.assertEqual(r["evaluated_by_phase"]["coarse"], [1,50,100,150,200,220])
        self.assertEqual(len(r["fine_centers"]), 5)
        self.assertEqual(r["status"], "completed")
        self.assertFalse(r["global_optimum_claimed"])
        self.assertFalse(r["exhaustive_integer_coverage"])
        self.assertEqual(r["evaluated_fleets"], sorted(set(r["evaluated_fleets"])))
        self.assertEqual(r["search_protocol"], search.SEARCH_PROTOCOL)

    def test_zero_affordable_fleets_finishes_without_ranking(self):
        r = self.run_mock(0, lambda _: self.fail("unaffordable candidate submitted"))
        self.assertIsNone(r["best_fleet"])
        self.assertEqual(r["status"], "no_feasible_candidate")

    def test_demand_guard_precedes_output_and_solver(self):
        with tempfile.TemporaryDirectory() as td, patch.object(search, "OUTPUT_ROOT", Path(td) / "not_created"), \
             patch("load_data.verify_current_demand", side_effect=ValueError("wrong demand")), \
             patch.object(search, "solve_or_reuse", side_effect=AssertionError("solver called")):
            with self.assertRaisesRegex(ValueError, "wrong demand"):
                search.main()
            self.assertFalse(search.OUTPUT_ROOT.exists())
