"""Offline acceptance for four same-credit ADP rival-price scenarios.

These tests never start a trainer or a solver. Child handles are synthetic;
fixtures stay beneath this repository's tests directory and are isolated.
"""
from __future__ import annotations

import contextlib
import copy
import io
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import run_po_parallel_experiment as launcher
from fixed_capital_common import fs_path


class ChildHandle:
    def __init__(self, pid, returncode=0):
        self.pid = pid
        self.returncode = returncode
        self.poll_count = 0
        self.terminate = mock.Mock()
        self.wait = mock.Mock(return_value=returncode)

    def poll(self):
        self.poll_count += 1
        return None if self.poll_count < 4 else self.returncode


def configuration(p_o):
    return {"ADP_ENABLED": True, "N_STAGES": 12, "GUROBI_THREADS": 6,
            "ADP_CREDIT_LIMIT": 50_000_000., "P_O": float(p_o), "GUROBI_TIME_LIMIT": 600,
            "FUNDING_TIMING_VERSION": "lease_upfront_interest_v1",
            "LOAN_ANNUAL_INTEREST_RATE": .03, "LOAN_PERIODS_PER_YEAR": 4,
            "LOAN_PERIOD_INTEREST_RATE": .0075, "GAMMA": .99}


class PoParallelControlTests(unittest.TestCase):
    def setUp(self):
        owned = Path(__file__).resolve().parent
        self.temporary = tempfile.TemporaryDirectory(prefix="_po_control_", dir=owned)
        if not Path(self.temporary.name).resolve().is_relative_to(owned):
            raise ValueError("Owned test fixture escaped repository")
        self.temporary.name = str(fs_path(Path(self.temporary.name).resolve()))
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output, self.batch = self.root / "output", self.root / "run_mock"
        self.output.mkdir()
        self.batch.mkdir()
        self.plan = {
            "batch_id": self.batch.name, "batch_directory": str(self.batch),
            "output_root": str(self.output), "python_executable": "never-executed",
            "launcher_script": "never-executed", "source_dir": str(self.batch / "code_snapshot"),
            "source_sha256": {}, "data_file": str(self.batch / "data_snapshot/real_data.npz"),
            "data_sha256": "fixture-data", "worker_script": "never-executed",
            "runner_sha256": "fixture-runner", "configuration": configuration(6),
            "financing": {"funding_timing_version": "lease_upfront_interest_v1",
                          "loan_annual_interest_rate": .03, "loan_periods_per_year": 4,
                          "loan_period_interest_rate": .0075, "gamma": .99},
            "resources": {"gurobi_threads_per_scenario": 6, "simultaneous_scenarios": 4,
                          "blas_threads_per_scenario": 1},
            "scenarios": [{"name": name, "credit_limit": 50_000_000, "p_o": p_o,
                           "configuration": configuration(p_o)} for name, p_o in launcher.SCENARIOS],
            "scenario_configuration": {name: configuration(p_o) for name, p_o in launcher.SCENARIOS},
            "time_budget": None,
        }

    def test_exact_authorized_capital_and_prices_exclude_price_10(self):
        self.assertEqual(launcher.CREDIT_LIMIT, 50_000_000)
        self.assertEqual(launcher.SCENARIOS, [("po_6", 6.), ("po_8", 8.), ("po_12", 12.), ("po_14", 14.)])
        self.assertNotIn(10, [p_o for _, p_o in launcher.SCENARIOS])
        self.assertEqual(launcher.THREADS_PER_SCENARIO, 6)

    def test_child_environment_requires_explicit_rival_price(self):
        with self.assertRaises(TypeError):
            launcher.child_environment(launcher.CREDIT_LIMIT)
        with self.assertRaises(TypeError):
            launcher.child_environment(launcher.CREDIT_LIMIT, self.batch / "po_6")

    def test_child_environment_rejects_unrequested_credit_or_price_10(self):
        for credit, p_o in ((50_000_000, 10.), (30_000_000, 6.), (50_000_000, None)):
            with self.subTest(credit=credit, p_o=p_o), self.assertRaises(ValueError):
                launcher.child_environment(credit, p_o=p_o)

    def test_four_environments_isolate_price_output_iis_and_do_not_change_parent(self):
        stale = {"P_O": "10", "ADP_CREDIT_LIMIT": "20000000", "ADP_GUROBI_THREADS": "99",
                 "ADP_OUTPUT_DIR": "foreign", "IIS_OUTPUT_DIR": "foreign"}
        with mock.patch.dict(os.environ, stale):
            before = dict(os.environ)
            environments = [launcher.child_environment(launcher.CREDIT_LIMIT, self.batch / name, p_o=p_o)
                            for name, p_o in launcher.SCENARIOS]
            self.assertEqual(dict(os.environ), before)
        self.assertEqual({float(env["P_O"]) for env in environments}, {6., 8., 12., 14.})
        self.assertEqual({float(env["ADP_CREDIT_LIMIT"]) for env in environments}, {50_000_000.})
        self.assertEqual(len({env["ADP_OUTPUT_DIR"] for env in environments}), 4)
        self.assertEqual(len({env["IIS_OUTPUT_DIR"] for env in environments}), 4)
        for (name, _), env in zip(launcher.SCENARIOS, environments):
            self.assertEqual(env["ADP_OUTPUT_DIR"], str(self.batch / name))
            self.assertEqual(env["IIS_OUTPUT_DIR"], str(self.batch / name / "iis"))
            self.assertEqual(env["ADP_FILE_PREFIX"], "adp")
            self.assertEqual(env["ADP_GUROBI_THREADS"], "6")
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                self.assertEqual(env[key], "1")

    def write_config_fixture(self, *, enabled=True, stages=12):
        source = self.root / "frozen_config_fixture"
        source.mkdir()
        (source / "config.py").write_text(
            "import os\n"
            f"ADP_ENABLED={enabled!r}\nN_STAGES={stages}\n"
            "GUROBI_THREADS=int(os.environ['ADP_GUROBI_THREADS'])\n"
            "ADP_CREDIT_LIMIT=float(os.environ['ADP_CREDIT_LIMIT'])\n"
            "P_O=float(os.environ['P_O'])\n"
            "FUNDING_TIMING_VERSION='lease_upfront_no_interest_v1'\n"
            "PROFIT_REPORTING_VERSION='undiscounted_stage_sum_v1'\n"
            "LOAN_ANNUAL_INTEREST_RATE=0.\nLOAN_PERIODS_PER_YEAR=4\n"
            "LOAN_PERIOD_INTEREST_RATE=0.\nGAMMA=.99\n",
            encoding="utf-8")
        return source

    def test_frozen_config_reads_each_explicit_price_and_restores_parent_environment(self):
        source = self.write_config_fixture()
        with mock.patch.dict(os.environ, {"P_O": "foreign-price", "ADP_CREDIT_LIMIT": "foreign-credit", "ADP_GUROBI_THREADS": "foreign-threads"}):
            before = {key: os.environ[key] for key in ("P_O", "ADP_CREDIT_LIMIT", "ADP_GUROBI_THREADS")}
            configs = [launcher.frozen_config(source, p_o) for _, p_o in launcher.SCENARIOS]
            self.assertEqual({key: os.environ[key] for key in before}, before)
        for config, (_, p_o) in zip(configs, launcher.SCENARIOS):
            self.assertEqual(config["P_O"], p_o)
            self.assertEqual(config["ADP_CREDIT_LIMIT"], 50_000_000.)
            self.assertEqual(config["GUROBI_THREADS"], 6)

    def test_invalid_frozen_config_restores_preexisting_environment_after_error(self):
        source = self.write_config_fixture(enabled=False)
        with mock.patch.dict(os.environ, {"P_O": "stale", "ADP_CREDIT_LIMIT": "stale", "ADP_GUROBI_THREADS": "stale"}):
            before = dict(os.environ)
            with self.assertRaises(ValueError):
                launcher.frozen_config(source, 6.)
            self.assertEqual(dict(os.environ), before)

    def test_prepare_scenario_uses_owned_batch_directory_and_scenario_configuration(self):
        created = [launcher.prepare_scenario(self.output, self.batch, self.plan, case)
                   for case in self.plan["scenarios"]]
        self.assertEqual(created, [self.batch / name for name, _ in launcher.SCENARIOS])
        for case, run in zip(self.plan["scenarios"], created):
            saved = launcher.read_json(run / "run_manifest.json")
            self.assertEqual(saved["scenario"]["p_o"], case["p_o"])
            self.assertEqual(saved["scenario"]["credit_limit"], 50_000_000)
            self.assertEqual(saved["configuration"], case["configuration"])
            self.assertEqual(saved["source_sha256"], self.plan["source_sha256"])
            self.assertEqual(saved["data_sha256"], self.plan["data_sha256"])
            self.assertEqual(saved["financing"], self.plan["financing"])
            self.assertIsNone(saved["soft_stop_utc"])
            self.assertIsNone(saved["hard_stop_utc"])
        self.assertFalse((self.output / "po_6").exists())

    def checkpoint_fixture(self):
        manifest = {"scenario": self.plan["scenarios"][0], "financing": self.plan["financing"]}
        financing = {**manifest["financing"], "credit_limit": 50_000_000,
                     "policy_selection_metric": "undiscounted_net_profit_after_interest",
                     "principal_repayment": "none", "credit_revolving": False}
        records = [SimpleNamespace(stage=i, objective=100. + i) for i in range(12)]
        checkpoint = {"p_o": 6., "credit_limit": 50_000_000, "n_stages": 12,
                      "financing": financing, "stage_records": records,
                      "total_profit": sum(row.objective for row in records)}
        return checkpoint, manifest

    def test_checkpoint_accepts_only_complete_same_price_capital_and_financing(self):
        checkpoint, manifest = self.checkpoint_fixture()
        launcher.verify_checkpoint_identity(checkpoint, manifest)
        for key, value in (("p_o", 8.), ("credit_limit", 30_000_000), ("n_stages", 11)):
            changed = copy.deepcopy(checkpoint)
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                launcher.verify_checkpoint_identity(changed, manifest)

    def test_checkpoint_rejects_interest_drift_partial_quarters_and_nonfinite_profit(self):
        checkpoint, manifest = self.checkpoint_fixture()
        changed = copy.deepcopy(checkpoint)
        changed["financing"]["loan_annual_interest_rate"] = .04
        with self.assertRaises(ValueError):
            launcher.verify_checkpoint_identity(changed, manifest)
        for records in (checkpoint["stage_records"][:-1], list(reversed(checkpoint["stage_records"])),
                        [SimpleNamespace(stage=i, objective=float("nan") if i == 0 else 100.) for i in range(12)]):
            changed = {**checkpoint, "stage_records": records}
            with self.subTest(records=records), self.assertRaises(ValueError):
                launcher.verify_checkpoint_identity(changed, manifest)
        changed = {**checkpoint, "total_profit": checkpoint["total_profit"] + 1}
        with self.assertRaises(ValueError):
            launcher.verify_checkpoint_identity(changed, manifest)

    def freeze_fixture(self):
        """Copy fixtures, not run artifacts; every process launch stays mocked."""
        source = self.root / "src"
        source.mkdir()
        (source / "data").mkdir()
        (source / "scripts").mkdir()
        actual_root = Path(launcher.__file__).resolve().parent
        for path in actual_root.glob("*.py"):
            shutil.copy2(fs_path(path), source / path.name)
        for path in (actual_root / "scripts").glob("*.py"):
            shutil.copy2(fs_path(path), source / "scripts" / path.name)
        # A separately owned report implementation can still be in progress;
        # preparation/control tests need its byte fingerprint, not execution.
        for relative in launcher.TOOL_SOURCES.values():
            target = source / relative
            if not target.exists():
                target.write_text("# Offline tool fixture; never executed\n", encoding="utf-8")
        (source / "data/real_data.npz").write_bytes(b"offline dataset never opened by any optimizer")
        with mock.patch.object(launcher, "ROOT", source), \
             mock.patch.object(launcher, "research_reference", return_value={"mock_only": True}), \
             mock.patch.object(launcher, "frozen_config", side_effect=lambda directory, p_o: configuration(p_o)):
            batch, plan = launcher.prepare_batch(self.output, Path(sys.executable))
        return source, batch, plan

    def test_preparation_freezes_shared_source_data_tools_and_four_individual_prices(self):
        source, batch, plan = self.freeze_fixture()
        self.assertEqual([case["name"] for case in plan["scenarios"]], [name for name, _ in launcher.SCENARIOS])
        self.assertEqual([case["credit_limit"] for case in plan["scenarios"]], [50_000_000] * 4)
        self.assertEqual([case["p_o"] for case in plan["scenarios"]], [6., 8., 12., 14.])
        for case in plan["scenarios"]:
            self.assertEqual(case["configuration"]["P_O"], case["p_o"])
            self.assertEqual(case["configuration"], plan["scenario_configuration"][case["name"]])
        for name, wanted in plan["source_sha256"].items():
            self.assertEqual(launcher.digest(source / name), wanted)
            self.assertEqual(launcher.digest(Path(plan["source_dir"]) / name), wanted)
        self.assertEqual(launcher.digest(source / "data/real_data.npz"), plan["data_sha256"])
        self.assertEqual(launcher.digest(plan["data_file"]), plan["data_sha256"])
        for filename, wanted in plan["tools_sha256"].items():
            self.assertEqual(launcher.digest(batch / "tool_snapshot" / filename), wanted)
        for filename, wanted in plan["dependencies_sha256"].items():
            self.assertEqual(launcher.digest(batch / filename), wanted)
        self.assertEqual(plan["resources"]["simultaneous_scenarios"], 4)
        self.assertEqual(plan["resources"]["gurobi_threads_per_scenario"], 6)
        self.assertIsNone(plan["time_budget"])
        launcher.verify_frozen_batch(batch, plan)

    def test_frozen_source_data_and_owned_tool_mutations_are_rejected(self):
        _, batch, plan = self.freeze_fixture()
        targets = [Path(plan["source_dir"]) / "model.py", Path(plan["data_file"]),
                   batch / "tool_snapshot" / next(iter(plan["tools_sha256"]))]
        for path in targets:
            original = path.read_bytes()
            path.write_bytes(original + b"\ncorrupted fixture\n")
            with self.subTest(path=path), self.assertRaises((ValueError, RuntimeError)):
                launcher.verify_frozen_batch(batch, plan)
            path.write_bytes(original)

    def test_frozen_price_capital_and_nonprice_parameters_cannot_drift(self):
        _, batch, plan = self.freeze_fixture()
        for key, value in (("p_o", 10.), ("credit_limit", 30_000_000)):
            changed = copy.deepcopy(plan)
            changed["scenarios"][0][key] = value
            with self.subTest(key=key), self.assertRaises((ValueError, RuntimeError)):
                launcher.verify_frozen_batch(batch, changed)
        changed = copy.deepcopy(plan)
        changed["scenarios"][1]["configuration"]["GAMMA"] = .97
        changed["scenario_configuration"]["po_8"]["GAMMA"] = .97
        with self.assertRaises((ValueError, RuntimeError)):
            launcher.verify_frozen_batch(batch, changed)

    def test_frozen_dependency_cannot_escape_batch_even_with_matching_hash(self):
        _, batch, plan = self.freeze_fixture()
        outside = batch.parent / "escape_dependency.py"
        outside.write_text("# owned test but outside frozen batch\n", encoding="utf-8")
        changed = copy.deepcopy(plan)
        changed["dependencies_sha256"]["../escape_dependency.py"] = launcher.digest(outside)
        with self.assertRaises((ValueError, RuntimeError)):
            launcher.verify_frozen_batch(batch, changed)

    def test_frozen_tool_cannot_escape_batch_even_with_matching_hash(self):
        _, batch, plan = self.freeze_fixture()
        outside = batch.parent / "escape_tool.py"
        outside.write_text("# outside artifact tool\n", encoding="utf-8")
        changed = copy.deepcopy(plan)
        changed["tools_sha256"]["../../escape_tool.py"] = launcher.digest(outside)
        with self.assertRaises((ValueError, RuntimeError)):
            launcher.verify_frozen_batch(batch, changed)

    def preflight_fixture(self, failing=None):
        launcher.write_json(self.batch / "batch_manifest.json", self.plan)
        original_manifest = (self.batch / "batch_manifest.json").read_bytes()
        jobs, spawns = [], []
        def spawn(command, **kwargs):
            directory = Path(command[command.index("--probe-dir") + 1])
            slot = command[command.index("--probe-slot") + 1]
            launcher.write_json(directory / (slot + ".json"),
                                {"status": "error" if slot == failing else "ready", "scenario": slot})
            child = ChildHandle(20000 + len(jobs))
            jobs.append(child)
            spawns.append((command, kwargs))
            return child
        with mock.patch.object(launcher, "verify_frozen_batch"), \
             mock.patch.object(launcher.subprocess, "Popen", side_effect=spawn), \
             mock.patch.object(launcher.time, "sleep"), \
             contextlib.redirect_stdout(io.StringIO()):
            if failing:
                with self.assertRaises(RuntimeError):
                    launcher.run_preflight(self.batch, self.plan)
            else:
                launcher.run_preflight(self.batch, self.plan)
        self.assertEqual((self.batch / "batch_manifest.json").read_bytes(), original_manifest)
        return jobs, spawns, launcher.read_json(self.batch / "preflight_result.json")

    def test_four_preflight_environments_are_held_concurrently_then_released(self):
        jobs, spawns, result = self.preflight_fixture()
        self.assertEqual(len(jobs), 4)
        self.assertEqual(result["status"], "passed")
        self.assertFalse(result["ADP_training_started"])
        self.assertEqual(len(result["results"]), 4)
        self.assertEqual({float(kwargs["env"]["P_O"]) for _, kwargs in spawns}, {6., 8., 12., 14.})
        self.assertTrue((self.batch / "preflight/release").exists())
        for child in jobs:
            child.wait.assert_called_once()
            child.terminate.assert_not_called()

    def test_one_failed_probe_releases_all_four_and_never_trains(self):
        jobs, spawns, result = self.preflight_fixture(failing="po_8")
        self.assertEqual(len(spawns), 4)
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["ADP_training_started"])
        for child in jobs:
            child.wait.assert_called_once()

    def run_control_fixture(self, *, failing_launch=None, failing_export=None, inaccessible_progress=False,
                            progress_write_failure=False, export_error_write_failure=False):
        run_dirs = []
        for name, _ in launcher.SCENARIOS:
            run = self.batch / name
            run.mkdir()
            run_dirs.append(run)
        launcher.write_json(self.batch / "batch_manifest.json", self.plan)
        original_manifest = (self.batch / "batch_manifest.json").read_bytes()
        children, spawn_commands, collections = [], [], []
        next_index = 0

        def spawn(command, **kwargs):
            nonlocal next_index
            index = next_index
            next_index += 1
            spawn_commands.append((command, kwargs))
            if index == failing_launch:
                raise OSError("mock one-scenario launch failure")
            child = ChildHandle(10000 + index)
            children.append(child)
            return child

        def collect(job, plan):
            collections.append(job["name"])
            if job["name"] == failing_export:
                raise ValueError("mock one-scenario export failure")
            return {"scenario": job["name"], "credit_limit_yuan": job["credit_limit"],
                    "p_o": job["p_o"], "status": "completed_ADP", "run_directory": str(job["run_dir"])}

        def process_identity(pid=None):
            return type("Identity", (), {"pid": pid or 9999, "create_time": lambda self: 123.456,
                                         "cmdline": lambda self: ["authenticated-mock-command"]})()

        original_reader = launcher.read_json
        def reader(path, default=None):
            if inaccessible_progress and Path(path).name in ("run_state.json", "search_state.json", "candidate_state.json"):
                raise PermissionError("mock optional progress file locked")
            return original_reader(path, default)

        original_writer = launcher.write_json
        def writer(path, payload):
            basename = Path(path).name
            if progress_write_failure and (basename == "process_identity.json" or
                                           (basename == "batch_state.json" and payload.get("status") == "running")):
                raise PermissionError("mock optional status publication locked")
            if export_error_write_failure and basename == "scenario_result_error.json":
                raise PermissionError("mock failed result error publication locked")
            return original_writer(path, payload)

        with mock.patch.object(launcher, "prepare_scenario", side_effect=run_dirs), \
             mock.patch.object(launcher.subprocess, "Popen", side_effect=spawn), \
             mock.patch.object(launcher, "read_json", side_effect=reader), \
             mock.patch.object(launcher, "write_json", side_effect=writer), \
             mock.patch.object(launcher, "request_stop") as stop, \
             mock.patch.object(launcher, "try_recover"), \
             mock.patch.object(launcher, "collect_result", side_effect=collect), \
             mock.patch("psutil.Process", side_effect=process_identity), \
             mock.patch.object(launcher.time, "sleep"), \
             contextlib.redirect_stdout(io.StringIO()):
            code = launcher.run_scenarios(self.output, self.batch, self.plan)
        self.assertEqual((self.batch / "batch_manifest.json").read_bytes(), original_manifest)
        return code, launcher.read_json(self.batch / "batch_state.json"), children, spawn_commands, collections, stop

    def test_four_workers_run_once_with_matching_prices_and_authenticated_identity(self):
        code, state, children, spawns, collections, stop = self.run_control_fixture()
        self.assertEqual(code, 0)
        self.assertEqual(state["status"], "completed")
        self.assertEqual(len(spawns), 4)
        self.assertEqual(set(collections), {name for name, _ in launcher.SCENARIOS})
        self.assertEqual([float(kwargs["env"]["P_O"]) for _, kwargs in spawns], [6., 8., 12., 14.])
        for name, _ in launcher.SCENARIOS:
            saved = launcher.read_json(self.batch / name / "process_identity.json")
            self.assertEqual(saved["create_time"], 123.456)
            self.assertTrue(saved["command"])
            self.assertIn(saved["pid"], [child.pid for child in children])
        stop.assert_not_called()
        for child in children:
            child.terminate.assert_not_called()
            child.wait.assert_called_once()

    def test_optional_progress_read_failure_never_cancels_healthy_workers(self):
        code, state, children, spawns, _, stop = self.run_control_fixture(inaccessible_progress=True)
        self.assertEqual(code, 0)
        self.assertEqual(state["status"], "completed")
        self.assertEqual(len(spawns), 4)
        stop.assert_not_called()
        for child in children:
            child.terminate.assert_not_called()

    def test_optional_progress_write_failure_never_cancels_healthy_workers(self):
        code, state, children, spawns, collections, stop = self.run_control_fixture(progress_write_failure=True)
        self.assertEqual(code, 0)
        self.assertEqual(state["status"], "completed")
        self.assertEqual(len(spawns), 4)
        self.assertEqual(len(collections), 4)
        stop.assert_not_called()
        for child in children:
            child.terminate.assert_not_called()

    def test_one_launch_failure_preserves_other_three_without_extra_retry(self):
        code, state, children, spawns, collections, stop = self.run_control_fixture(failing_launch=1)
        self.assertNotEqual(code, 0)
        self.assertEqual(state["status"], "completed_with_failures")
        self.assertEqual(len(spawns), 4)
        self.assertEqual(len(children), 3)
        self.assertEqual(set(collections), {"po_6", "po_12", "po_14"})
        stop.assert_not_called()
        for child in children:
            child.terminate.assert_not_called()

    def test_one_export_failure_preserves_remaining_results(self):
        code, state, children, spawns, collections, stop = self.run_control_fixture(failing_export="po_8")
        self.assertNotEqual(code, 0)
        self.assertEqual(state["status"], "completed_with_failures")
        self.assertEqual(len(spawns), 4)
        self.assertEqual(len(collections), 4)
        failures = [row for row in state["results"] if row["status"] != "completed_ADP"]
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["scenario"], "po_8")
        stop.assert_not_called()
        for child in children:
            child.terminate.assert_not_called()

    def test_export_error_publication_failure_does_not_skip_other_results(self):
        code, state, children, spawns, collections, stop = self.run_control_fixture(
            failing_export="po_8", export_error_write_failure=True)
        self.assertNotEqual(code, 0)
        self.assertEqual(state["status"], "completed_with_failures")
        self.assertEqual(len(spawns), 4)
        self.assertEqual(len(collections), 4)
        failures = [row for row in state["results"] if row["status"] != "completed_ADP"]
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["scenario"], "po_8")
        stop.assert_not_called()
        for child in children:
            child.terminate.assert_not_called()

    def test_prepare_only_makes_no_probe_or_training_call(self):
        with mock.patch.object(launcher, "OUTPUT_ROOT", self.output), \
             mock.patch.object(launcher, "resolve_python", return_value=Path(sys.executable)), \
             mock.patch.object(launcher, "check_previous_workers", create=True), \
             mock.patch.object(launcher, "prepare_batch", return_value=(self.batch, self.plan)) as prepare, \
             mock.patch.object(launcher, "verify_frozen_batch"), \
             mock.patch.object(launcher, "run_preflight") as preflight, \
             mock.patch.object(launcher, "run_scenarios") as train, \
             mock.patch.object(sys, "argv", ["po-entry", "--prepare-only"]), \
             contextlib.redirect_stdout(io.StringIO()):
            result = launcher.main()
        self.assertEqual(result, 0)
        prepare.assert_called_once()
        preflight.assert_not_called()
        train.assert_not_called()

    def prerequisite_fixture(self):
        fixed = self.root / "prerequisite_fixed"
        fixed.mkdir()
        launcher.write_json(fixed / "batch_manifest.json", {"batch_id": "owned-prerequisite-fixture"})
        plan = {**self.plan, "start_after_fixed_batch": str(fixed),
                "prerequisite_fixed_manifest_sha256": launcher.digest(fixed / "batch_manifest.json")}
        return fixed, plan

    def test_running_or_unanalyzed_fixed_prerequisite_blocks_identity_probe_and_training(self):
        fixed, plan = self.prerequisite_fixture()
        for state in ({"status": "running"}, {"status": "completed", "analysis_returncode": 1},
                      {"status": "completed"}):
            launcher.write_json(fixed / "batch_state.json", state)
            with self.subTest(state=state), \
                 mock.patch.object(launcher, "OUTPUT_ROOT", self.output), \
                 mock.patch.object(launcher, "resolve_python", return_value=Path(sys.executable)), \
                 mock.patch.object(launcher, "check_previous_workers"), \
                 mock.patch.object(launcher, "prepare_batch", return_value=(self.batch, plan)), \
                 mock.patch.object(launcher, "run_preflight") as preflight, \
                 mock.patch.object(launcher, "run_scenarios") as train, \
                 mock.patch.object(launcher.subprocess, "Popen") as popen, \
                 mock.patch("psutil.Process") as identity, \
                 mock.patch.object(sys, "argv", ["po-entry"]), \
                 self.assertRaisesRegex(RuntimeError, "no ADP started"):
                launcher.main()
            identity.assert_not_called()
            preflight.assert_not_called()
            train.assert_not_called()
            popen.assert_not_called()
            self.assertFalse((self.batch / "process_identity.json").exists())

    def test_preflight_only_can_check_dependencies_while_fixed_prerequisite_runs(self):
        fixed, plan = self.prerequisite_fixture()
        launcher.write_json(fixed / "batch_state.json", {"status": "running"})
        with mock.patch.object(launcher, "OUTPUT_ROOT", self.output), \
             mock.patch.object(launcher, "resolve_python", return_value=Path(sys.executable)), \
             mock.patch.object(launcher, "check_previous_workers"), \
             mock.patch.object(launcher, "prepare_batch", return_value=(self.batch, plan)), \
             mock.patch.object(launcher, "run_preflight") as preflight, \
             mock.patch.object(launcher, "run_scenarios") as train, \
             mock.patch.object(launcher, "postprocess") as postprocess, \
             mock.patch.object(sys, "argv", ["po-entry", "--preflight-only"]), \
             contextlib.redirect_stdout(io.StringIO()):
            result = launcher.main()
        self.assertEqual(result, 0)
        preflight.assert_called_once()
        train.assert_not_called()
        postprocess.assert_not_called()

    def test_resume_uses_prepared_frozen_batch_once_without_mutating_manifest(self):
        batch = self.output / "batches/run_resume"
        batch.mkdir(parents=True)
        plan = {**self.plan, "batch_id": batch.name, "batch_directory": str(batch), "status": "prepared"}
        launcher.write_json(batch / "batch_manifest.json", plan)
        original = (batch / "batch_manifest.json").read_bytes()
        def completed(output, selected_batch, frozen_plan):
            launcher.write_json(selected_batch / "batch_state.json", {"status": "completed"})
            return 0
        with mock.patch.object(launcher, "OUTPUT_ROOT", self.output), \
             mock.patch.object(launcher, "check_previous_workers", create=True), \
             mock.patch.object(launcher, "prepare_batch") as prepare, \
             mock.patch.object(launcher, "verify_frozen_batch") as verify, \
             mock.patch.object(launcher, "run_preflight") as preflight, \
             mock.patch.object(launcher, "run_scenarios", side_effect=completed) as train, \
             mock.patch.object(launcher, "postprocess", return_value=0), \
             mock.patch.object(sys, "argv", ["po-entry", "--resume-batch", str(batch)]), \
             contextlib.redirect_stdout(io.StringIO()):
            result = launcher.main()
        self.assertEqual(result, 0)
        prepare.assert_not_called()
        verify.assert_called()
        preflight.assert_called_once()
        train.assert_called_once()
        self.assertEqual(train.call_args.args[1], batch)
        self.assertEqual(train.call_args.args[2]["scenarios"], plan["scenarios"])
        self.assertEqual((batch / "batch_manifest.json").read_bytes(), original)

    def test_resume_cannot_change_python_or_reprepare(self):
        for extras in (["--python", "foreign-python.exe"], ["--prepare-only"]):
            with self.subTest(extras=extras), \
                 mock.patch.object(sys, "argv", ["po-entry", "--resume-batch", str(self.batch), *extras]), \
                 mock.patch.object(launcher, "run_preflight") as preflight, \
                 mock.patch.object(launcher, "run_scenarios") as train, \
                 self.assertRaisesRegex(ValueError, "frozen parameters"):
                launcher.main()
            preflight.assert_not_called()
            train.assert_not_called()

    def test_resume_refuses_existing_process_identity_instead_of_relaunching(self):
        batch = self.output / "batches/run_resume"
        batch.mkdir(parents=True)
        plan = {**self.plan, "batch_id": batch.name, "batch_directory": str(batch), "status": "prepared"}
        launcher.write_json(batch / "batch_manifest.json", plan)
        launcher.write_json(batch / "process_identity.json", {"pid": 12345, "create_time": 123., "command": ["existing-batch"]})
        with mock.patch.object(launcher, "OUTPUT_ROOT", self.output), \
             mock.patch.object(launcher, "check_previous_workers"), \
             mock.patch.object(launcher, "verify_frozen_batch"), \
             mock.patch.object(launcher, "run_preflight") as preflight, \
             mock.patch.object(launcher, "run_scenarios") as train, \
             mock.patch.object(sys, "argv", ["po-entry", "--resume-batch", str(batch)]), \
             self.assertRaisesRegex(RuntimeError, "already exists"):
            launcher.main()
        preflight.assert_not_called()
        train.assert_not_called()

    def test_preflight_only_never_starts_training(self):
        with mock.patch.object(launcher, "OUTPUT_ROOT", self.output), \
             mock.patch.object(launcher, "resolve_python", return_value=Path(sys.executable)), \
             mock.patch.object(launcher, "check_previous_workers", create=True), \
             mock.patch.object(launcher, "prepare_batch", return_value=(self.batch, self.plan)), \
             mock.patch.object(launcher, "verify_frozen_batch"), \
             mock.patch.object(launcher, "run_preflight") as preflight, \
             mock.patch.object(launcher, "run_scenarios") as train, \
             mock.patch.object(sys, "argv", ["po-entry", "--preflight-only"]), \
             contextlib.redirect_stdout(io.StringIO()):
            result = launcher.main()
        self.assertEqual(result, 0)
        preflight.assert_called_once()
        train.assert_not_called()


if __name__ == "__main__":
    unittest.main()
