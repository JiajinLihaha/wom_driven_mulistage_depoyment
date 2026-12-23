"""Offline checks of scenario pairing and restart behavior, without Gurobi."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_demand_robustness as run
from demand_robustness_check import check_batch


class FakeEngine:
    def __init__(self):
        self.calls = []
        self.fail_at = None

    @staticmethod
    def initial_state():
        return {"q": 0, "total": 0}

    def step(self, q, state, factor):
        if q == self.fail_at:
            raise RuntimeError("simulated stop")
        self.calls.append((q, factor))
        if state["q"] != q - 1:
            raise AssertionError("invalid incoming state")
        return ({"quarter": q, "factor": factor, "current_profit": factor},
                {"example": [q]}, {"q": q, "total": state["total"] + factor})


class RunTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.batch = Path(temp.name)
        (self.batch / "paths").mkdir()
        self.plans = {p["path_id"]: p for p in run.make_plan()}
        self.engine = FakeEngine()
        self.enterContext(patch.dict(run.os.environ))
        self.enterContext(patch.object(run, "_engine", self.engine))
        self.enterContext(patch("demand_robustness_check.check_path"))

    def test_matched_random_draws_and_exact_shocks(self):
        self.assertEqual(len(self.plans), 407)
        self.assertEqual(list(self.plans.values())[:207], run.make_plan(50))
        run.save(self.batch / "plan.json", list(self.plans.values()))
        self.assertEqual(check_batch(self.batch, partial=True)["planned"], 407)
        for rep in range(1, 101):
            for q in range(12):
                z = [(self.plans[f"R{d:02d}_{rep:02d}"]["factors"][q]-1)/(d/100)
                     for d in (5, 10, 20, 30)]
                self.assertLess(max(z)-min(z), 1e-12)
                self.assertTrue(all(abs(x) <= 1 for x in z))

    def test_extended_batch_parallelism_never_requires_progress_read(self):
        meta = {"extend_from": str(self.batch)}
        self.assertEqual(run.capacity(meta, 4), 2)
        run.save(self.batch / "state.json", {"status": "running"})
        self.assertEqual(run.capacity(meta, 4), 2)
        run.save(self.batch / "state.json", {"status": "completed"})
        self.assertEqual(run.capacity(meta, 4), 4)
        self.assertEqual(run.capacity(meta, 1), 1)

    def test_imported_base_is_identical_and_never_resolved(self):
        plan = self.plans["base"]
        run.run_path(self.batch, plan)
        child = self.batch / "new"
        (child / "paths").mkdir(parents=True)
        run.save(self.batch / "manifest.json", {})
        meta = dict(extend_from=str(self.batch),
                    prefix_manifest_sha256=run.sha(self.batch / "manifest.json"))
        with patch.object(run, "verify_batch"):
            run.import_prefix(child, meta, only_base=True)
            self.engine.calls.clear()
            self.assertEqual(run.run_path(child, plan), 12)
            self.assertEqual(self.engine.calls, [])
            with self.assertRaisesRegex(ValueError, "differs"):
                (child / "paths/base/q01.npz").write_bytes(b"changed")
                run.import_prefix(child, meta, only_base=True)

    def test_resumes_only_unfinished_quarters_and_detects_damage(self):
        plan = self.plans["R10_01"]
        self.engine.fail_at = 5
        with self.assertRaisesRegex(RuntimeError, "simulated stop"):
            run.run_path(self.batch, plan)
        self.engine.fail_at = None
        self.assertAlmostEqual(run.run_path(self.batch, plan), sum(plan["factors"]))
        run.run_path(self.batch, plan)
        self.assertEqual(self.engine.calls, list(enumerate(plan["factors"], 1)))
        (self.batch / "paths/R10_01/q03.npz").write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            run.run_path(self.batch, plan)

    def test_common_history_never_reused_after_shock(self):
        run.run_path(self.batch, self.plans["base"])
        self.engine.calls.clear()
        self.assertAlmostEqual(run.run_path(self.batch, self.plans["S10p"]), 12.3)
        self.assertEqual(self.engine.calls, [(10, 1.3), (11, 1.), (12, 1.)])
        data = json.loads((self.batch / "paths/S10p/q12.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(data["after"]["total"], 12.3)


if __name__ == "__main__":
    unittest.main()
