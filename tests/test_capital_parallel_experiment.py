"""Offline launcher acceptance: isolation, preservation, locking, and result semantics.

The subprocess tests use the standard-library interpreter and synthetic records.
No Gurobi model or ADP trainer is constructed.
"""
from __future__ import annotations

import contextlib
import copy
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

import run_capital_parallel_experiment as launcher


def synthetic_records(credit, n_stages=12):
    """Lease-first cash account, with recurring interest and full-precision WOM."""
    cash, remaining, principal = 0.0, float(credit), 0.0
    records, total_interest = [], 0.0
    for stage in range(n_stages):
        cash_before, credit_before, principal_before = cash, remaining, principal
        lease = 1_000.0
        upfront_draw = max(lease - cash, 0.0)
        cash = max(cash - lease, 0.0)
        remaining -= upfront_draw
        principal += upfront_draw
        interest = principal * 0.0075
        profit_before_interest = [-100.0, -80.0][stage] if stage < 2 else 300.0 + stage
        actual_profit = profit_before_interest - interest
        cash += profit_before_interest + lease - interest
        end_draw = max(-cash, 0.0)
        cash = max(cash, 0.0)
        remaining -= end_draw
        principal += end_draw
        total_interest += interest
        records.append({
            "stage": stage, "fleet_size": 10 + stage,
            "objective": actual_profit, "proxy_objective": 9_000_000_000.0 + stage,
            "profit_before_interest": profit_before_interest, "interest_paid": interest,
            "financing_version": "lease_upfront_interest_v1",
            "loan_annual_interest_rate": .03,
            "operating_profit_before_lease": profit_before_interest + lease,
            "budget": cash_before + credit_before, "cash_before": cash_before,
            "remaining_credit_before": credit_before, "total_lease_cost": lease,
            "lease_draw": upfront_draw, "operating_draw": end_draw,
            "credit_draw": upfront_draw + end_draw,
            "cumulative_credit_draw": principal, "outstanding_principal": principal,
            "outstanding_principal_before": principal_before,
            "outstanding_principal_after": principal,
            "cumulative_interest_paid": total_interest,
            "cash_after": cash, "remaining_credit_after": remaining,
            "total_demand": 100.0 + stage, "total_served": 80.0 + stage,
            "total_unmet": 20.0, "avg_price": 8.123456789012345 + stage / 10,
            "wom_pre": stage / 7, "wom_post": (stage + 1) / 7,
            "wom_o_pre": stage / 13, "wom_o_post": (stage + 1) / 13,
        })
    funding = {"total_draw": principal, "total_interest": total_interest,
               "final_cash": cash, "final_remaining_credit": remaining,
               "outstanding_principal": principal, "credit_limit_total": float(credit),
               "annual_interest_rate": .03, "loan_period_interest_rate": .0075}
    return records, funding


def synthetic_plan(batch, launcher_script=None):
    return {
        "batch_id": "run_synthetic", "python_executable": sys.executable,
        "launcher_script": str(launcher_script or Path(launcher.__file__).resolve()),
        "source_dir": str(batch / "code_snapshot"), "source_sha256": {"model.py": "same-code"},
        "data_file": str(batch / "real_data.npz"), "data_sha256": "same-data",
        "worker_script": str(batch / "worker.py"), "runner_sha256": "same-worker",
        "resources": {"gurobi_threads_per_scenario": launcher.THREADS_PER_SCENARIO},
        "configuration": {"N_STAGES": 12, "GUROBI_TIME_LIMIT": 1},
        "financing": {"funding_timing_version": "lease_upfront_interest_v1",
                      "loan_annual_interest_rate": .03, "loan_periods_per_year": 4,
                      "loan_period_interest_rate": .0075, "gamma": .99},
        "scenarios": [{"name": name, "credit_limit": credit, "p_o": 10.0}
                      for name, credit in launcher.SCENARIOS],
    }


class CapitalParallelAcceptanceTests(unittest.TestCase):
    def setUp(self):
        # Keep generated files in the authorized workspace; Windows sandbox TEMP
        # can create a directory whose children then cannot be accessed.
        workspace_tests = Path(__file__).resolve().parent
        self.temporary = tempfile.TemporaryDirectory(prefix="_capital_launcher_test_", dir=workspace_tests)
        self.assertTrue(Path(self.temporary.name).resolve().is_relative_to(workspace_tests))
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "outputs"
        self.output.mkdir()
        self.batch = self.root / "batch"
        self.batch.mkdir()
        self.plan = synthetic_plan(self.batch)

    def write_result(self, *, records=None, state_status="completed", returncode=0,
                     training=True, selection_phase="train", funding=None):
        run_dir = self.root / "result"
        run_dir.mkdir(exist_ok=True)
        original, original_funding = synthetic_records(10_000_000)
        records = original if records is None else records
        funding = original_funding if funding is None else funding
        selection = {"selected_iteration": 3 if selection_phase == "train" else 0,
                     "selected_phase": selection_phase,
                     "selected_total_profit": sum(x["objective"] for x in records),
                     "reevaluation_status": "completed"}
        payload = {"final_selected": records, "selection": selection,
                   "forwards": [{"phase_label": "greedy_init", "iteration": 0,
                                 "stage_records": original}], "failed_forwards": []}
        if training:
            payload["forwards"].append({"phase_label": "train", "iteration": 3,
                                        "stage_records": original})
        launcher.write_json(run_dir / "run_stage_records.json", payload)
        launcher.write_json(run_dir / "adp_funding_summary.json", funding)
        launcher.write_json(run_dir / "run_state.json", {
            "status": state_status, "selected_results_dir": str(run_dir),
            "final_policy_selection": selection,
            "has_complete_selected_policy": len(records) == 12,
        })
        return {"name": "capital_1000", "credit_limit": 10_000_000,
                "run_dir": run_dir, "returncode": returncode}, payload

    def test_three_child_environments_isolate_credit_threads_and_iis(self):
        with mock.patch.dict(os.environ, {"ADP_CREDIT_LIMIT": "stale", "ADP_OUTPUT_DIR": "foreign",
                                         "IIS_OUTPUT_DIR": "foreign", "ADP_GUROBI_THREADS": "99"}):
            before = dict(os.environ)
            environments = [launcher.child_environment(credit, self.output / name)
                            for name, credit in launcher.SCENARIOS]
            self.assertEqual(before, dict(os.environ))
        self.assertEqual(len({e["ADP_CREDIT_LIMIT"] for e in environments}), 3)
        self.assertEqual(len({e["ADP_OUTPUT_DIR"] for e in environments}), 3)
        self.assertEqual(len({e["IIS_OUTPUT_DIR"] for e in environments}), 3)
        for (name, credit), env in zip(launcher.SCENARIOS, environments):
            self.assertEqual(env["ADP_CREDIT_LIMIT"], str(credit))
            self.assertEqual(env["ADP_GUROBI_THREADS"], str(launcher.THREADS_PER_SCENARIO))
            self.assertEqual(env["IIS_OUTPUT_DIR"], str(self.output / name / "iis"))
            self.assertEqual(env["ADP_FILE_PREFIX"], "adp")
            for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
                self.assertEqual(env[key], "1")

    def test_batch_freezes_one_common_source_and_dataset_for_three_scenarios(self):
        source = self.root / "source"
        (source / "data").mkdir(parents=True)
        (source / "scripts").mkdir()
        (source / "config.py").write_text(textwrap.dedent("""\
            import os
            ADP_ENABLED = True
            N_STAGES = 12
            GUROBI_THREADS = int(os.environ['ADP_GUROBI_THREADS'])
            ADP_CREDIT_LIMIT = float(os.environ['ADP_CREDIT_LIMIT'])
            P_O = float(os.environ['P_O'])
            FUNDING_TIMING_VERSION = 'lease_upfront_no_interest_v1'
            PROFIT_REPORTING_VERSION = 'undiscounted_stage_sum_v1'
            LOAN_ANNUAL_INTEREST_RATE = 0.
            LOAN_PERIODS_PER_YEAR = 4
            LOAN_PERIOD_INTEREST_RATE = 0.
            GAMMA = .99
            """), encoding="utf-8")
        (source / "model.py").write_text("FROZEN_MODEL = True\n", encoding="utf-8")
        (source / Path(launcher.__file__).name).write_text("# frozen launcher\n", encoding="utf-8")
        (source / "data" / "real_data.npz").write_bytes(b"existing dataset; preparation does not regenerate it")
        (source / "scripts" / "run_baseline_budgeted.py").write_text("# frozen worker\n", encoding="utf-8")
        with mock.patch.object(launcher, "ROOT", source), mock.patch.object(launcher, "hardware_info", return_value={}):
            batch, plan = launcher.prepare_batch(self.output, Path(sys.executable))
        for filename, fingerprint in plan["source_sha256"].items():
            self.assertEqual(fingerprint, launcher.digest(source / filename))
            self.assertEqual(fingerprint, launcher.digest(Path(plan["source_dir"]) / filename))
        self.assertEqual(plan["data_sha256"], launcher.digest(source / "data" / "real_data.npz"))
        self.assertEqual(plan["data_sha256"], launcher.digest(plan["data_file"]))
        self.assertEqual(plan["runner_sha256"], launcher.digest(plan["worker_script"]))
        manifests = []
        for scenario in plan["scenarios"]:
            run_dir = launcher.prepare_scenario(self.output, batch, plan, scenario)
            manifests.append(launcher.read_json(run_dir / "run_manifest.json"))
        self.assertEqual(len({m["source_dir"] for m in manifests}), 1)
        self.assertTrue(all(m["source_sha256"] == plan["source_sha256"] for m in manifests))
        self.assertTrue(all(m["data_sha256"] == plan["data_sha256"] for m in manifests))
        self.assertEqual({m["scenario"]["credit_limit"] for m in manifests}, {5_000_000, 10_000_000, 15_000_000})

    def test_first_run_direct_and_repeat_preserves_original_files(self):
        scenario = self.plan["scenarios"][0]
        container = self.output / scenario["name"]
        container.mkdir()
        (container / "README.md").write_text("instructions only", encoding="utf-8")
        first = launcher.prepare_scenario(self.output, self.batch, self.plan, scenario)
        self.assertEqual(first, container)
        sentinel = container / "adp_best_policy.pkl"
        sentinel.write_bytes(b"old complete result")
        old_manifest = (container / "run_manifest.json").read_bytes()
        old_state = (container / "run_state.json").read_bytes()
        second_plan = {**self.plan, "batch_id": "run_second"}
        second = launcher.prepare_scenario(self.output, self.batch, second_plan, scenario)
        self.assertEqual(second, container / "run_second")
        self.assertEqual(sentinel.read_bytes(), b"old complete result")
        self.assertEqual((container / "run_manifest.json").read_bytes(), old_manifest)
        self.assertEqual((container / "run_state.json").read_bytes(), old_state)
        self.assertEqual(launcher.read_json(container / "latest_run.json")["run_directory"], str(second))

    def test_experiment_lock_rejects_another_process_then_releases(self):
        lock_file = self.root / "experiment.lock"
        script = textwrap.dedent("""\
            import sys
            sys.path.insert(0, sys.argv[2])
            from run_capital_parallel_experiment import ExperimentLock
            try:
                with ExperimentLock(sys.argv[1]):
                    pass
            except RuntimeError:
                raise SystemExit(23)
            """)
        command = [sys.executable, "-B", "-c", script, str(lock_file), str(Path(launcher.__file__).resolve().parent)]
        with launcher.ExperimentLock(lock_file):
            blocked = subprocess.run(command, capture_output=True, timeout=10, creationflags=launcher.child_flags())
        self.assertEqual(blocked.returncode, 23, blocked.stderr.decode(errors="replace"))
        released = subprocess.run(command, capture_output=True, timeout=10, creationflags=launcher.child_flags())
        self.assertEqual(released.returncode, 0, released.stderr.decode(errors="replace"))

    def test_collect_complete_adp_uses_actual_profit_financing_and_raw_wom(self):
        job, payload = self.write_result()
        result = launcher.collect_result(job, self.plan)
        records = payload["final_selected"]
        self.assertEqual(result["status"], "completed_ADP")
        self.assertEqual(result["successful_training_forwards"], 1)
        self.assertAlmostEqual(result["actual_total_profit_yuan"], sum(r["objective"] for r in records))
        self.assertAlmostEqual(result["discounted_total_profit_yuan"], sum(r["objective"] * .99 ** r["stage"] for r in records))
        self.assertLess(result["actual_total_profit_yuan"], 10_000)
        self.assertGreater(result["total_credit_draw_yuan"], 1_000)
        self.assertGreater(result["total_interest_yuan"], 0)
        self.assertEqual(result["total_credit_draw_yuan"], records[-1]["cumulative_credit_draw"])
        with (job["run_dir"] / "final_quarterly_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
            exported = list(csv.DictReader(stream))
        self.assertEqual(len(exported), 12)
        self.assertEqual(float(exported[0]["wom_o_post"]), records[0]["wom_o_post"])
        self.assertEqual(float(exported[0]["avg_price"]), records[0]["avg_price"])
        self.assertNotEqual(float(exported[0]["wom_o_post"]), round(records[0]["wom_o_post"], 4))

    def test_complete_greedy_only_is_baseline_not_completed_adp(self):
        job, _ = self.write_result(training=False, selection_phase="greedy_init")
        result = launcher.collect_result(job, self.plan)
        self.assertEqual(result["status"], "baseline_only")
        self.assertEqual(result["successful_training_forwards"], 0)

    def test_no_final_policy_cannot_be_a_completed_baseline(self):
        job, _ = self.write_result(records=[], training=False, selection_phase="greedy_init")
        result = launcher.collect_result(job, self.plan)
        self.assertEqual(result["status"], "invalid_result")
        self.assertFalse(result["has_complete_selected_policy"])

    def test_incomplete_or_malformed_training_is_not_counted_as_success(self):
        job, payload = self.write_result(training=True, selection_phase="greedy_init")
        original = copy.deepcopy(payload["forwards"][-1]["stage_records"])
        for defect in ["partial", "duplicate_stage", "nonfinite", "missing_profit"]:
            with self.subTest(defect=defect):
                records = copy.deepcopy(original)
                if defect == "partial":
                    records.pop()
                elif defect == "duplicate_stage":
                    records[-1]["stage"] = 0
                elif defect == "nonfinite":
                    records[-1]["objective"] = float("nan")
                else:
                    records[-1].pop("objective")
                payload["forwards"][-1]["stage_records"] = records
                # Deliberately corrupted external result; the production writer rejects NaN.
                (job["run_dir"] / "run_stage_records.json").write_text(json.dumps(payload), encoding="utf-8")
                result = launcher.collect_result(job, self.plan)
                self.assertNotEqual(result["status"], "completed_ADP")
                self.assertEqual(result["successful_training_forwards"], 0)

    def test_recovery_after_failure_never_claims_completed_training(self):
        job, _ = self.write_result(state_status="error_recovered", returncode=1)
        result = launcher.collect_result(job, self.plan)
        self.assertEqual(result["status"], "failed_recovered")
        self.assertTrue(result["has_complete_selected_policy"])
        self.assertTrue((job["run_dir"] / "final_quarterly_metrics.csv").is_file())

    def test_invalid_final_record_or_funding_cannot_be_completed_adp(self):
        original, funding = synthetic_records(10_000_000)
        for defect in ["partial", "duplicate_stage", "wrong_financing", "wrong_interest", "wrong_draw"]:
            with self.subTest(defect=defect):
                records, account = copy.deepcopy(original), copy.deepcopy(funding)
                if defect == "partial":
                    records.pop()
                elif defect == "duplicate_stage":
                    records[-1]["stage"] = 0
                elif defect == "wrong_financing":
                    records[0]["financing_version"] = "legacy_net_deficit"
                elif defect == "wrong_interest":
                    records[0]["interest_paid"] += 20.0
                else:
                    account["total_draw"] += 20.0
                job, _ = self.write_result(records=records, funding=account)
                result = launcher.collect_result(job, self.plan)
                self.assertEqual(result["status"], "invalid_result")
                self.assertIsNotNone(result["integrity_error"])

    def test_three_stub_children_start_together_and_keep_two_results_when_one_fails(self):
        assets = {}
        for scenario in self.plan["scenarios"]:
            records, funding = synthetic_records(scenario["credit_limit"])
            assets[scenario["name"]] = {"records": records, "funding": funding}
        launcher.write_json(self.batch / "stub_assets.json", assets)
        (self.batch / "barrier").mkdir()
        stub = self.batch / "stub_launcher.py"
        stub.write_text(textwrap.dedent("""\
            import json, os, sys, time
            from pathlib import Path
            batch = Path(__file__).resolve().parent
            run_dir = Path(sys.argv[sys.argv.index('--run-dir') + 1])
            manifest = json.loads((run_dir / 'run_manifest.json').read_text(encoding='utf-8'))
            name = manifest['scenario']['name']
            def write(filename, value):
                (run_dir / filename).write_text(json.dumps(value), encoding='utf-8')
            write('observed_environment.json', {key: os.environ.get(key) for key in
                  ['ADP_CREDIT_LIMIT', 'ADP_GUROBI_THREADS', 'ADP_OUTPUT_DIR', 'IIS_OUTPUT_DIR']})
            (batch / 'barrier' / (name + '.ready')).write_text(str(os.getpid()))
            deadline = time.monotonic() + 8
            while len(list((batch / 'barrier').glob('*.ready'))) < 3:
                if time.monotonic() > deadline:
                    raise RuntimeError('launcher did not start all children concurrently')
                time.sleep(.01)
            if name == 'capital_1000':
                write('run_state.json', {'status': 'error'})
                write('run_stage_records.json', {'failed_forwards': [{'iteration': 1}], 'forwards': []})
                raise SystemExit(7)
            assets = json.loads((batch / 'stub_assets.json').read_text())[name]
            records = assets['records']
            selection = {'selected_iteration': 1, 'selected_phase': 'train',
                         'selected_total_profit': sum(r['objective'] for r in records)}
            write('adp_funding_summary.json', assets['funding'])
            write('run_stage_records.json', {'final_selected': records, 'selection': selection,
                  'forwards': [{'phase_label': 'train', 'iteration': 1, 'stage_records': records}]})
            write('run_state.json', {'status': 'completed', 'has_complete_selected_policy': True,
                  'selected_results_dir': str(run_dir), 'final_policy_selection': selection})
            """), encoding="utf-8")
        plan = synthetic_plan(self.batch, launcher_script=stub)
        with mock.patch.object(launcher, "POLL_SECONDS", .01), contextlib.redirect_stdout(io.StringIO()):
            code = launcher.run_scenarios(self.output, self.batch, plan)
        self.assertEqual(code, 1)
        batch_state = launcher.read_json(self.batch / "batch_state.json")
        self.assertEqual(batch_state["status"], "completed_with_failures")
        results = {r["scenario"]: r for r in launcher.read_json(self.batch / "capital_parallel_summary.json")}
        self.assertEqual(results["capital_1000"]["status"], "failed")
        self.assertEqual(results["capital_1000"]["worker_returncode"], 7)
        self.assertEqual(results["capital_1000"]["failed_forward_count"], 1)
        for name in ["capital_500", "capital_1500"]:
            self.assertEqual(results[name]["status"], "completed_ADP")
            self.assertTrue((self.output / name / "final_quarterly_metrics.csv").is_file())
        ready = list((self.batch / "barrier").glob("*.ready"))
        self.assertEqual(len({r.read_text() for r in ready}), 3)
        for name, credit in launcher.SCENARIOS:
            env = launcher.read_json(self.output / name / "observed_environment.json")
            self.assertEqual(env["ADP_CREDIT_LIMIT"], str(credit))
            self.assertEqual(env["ADP_OUTPUT_DIR"], str(self.output / name))
            self.assertEqual(env["IIS_OUTPUT_DIR"], str(self.output / name / "iis"))
            self.assertEqual(env["ADP_GUROBI_THREADS"], str(launcher.THREADS_PER_SCENARIO))


if __name__ == "__main__":
    unittest.main()
