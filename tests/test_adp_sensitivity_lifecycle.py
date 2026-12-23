"""Real child-process queue lifecycle with disposable stubs, never a model."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock

import fixed_capital_common as common
import run_adp_sensitivity_experiment as launcher


DISPATCHER = """\
import argparse
from pathlib import Path
import runpy
p = argparse.ArgumentParser()
p.add_argument('--scenario-worker', action='store_true')
p.add_argument('--run-dir', required=True, type=Path)
p.add_argument('--launch-token', required=True)
a = p.parse_args()
if not a.scenario_worker:
    raise SystemExit('Only the disposable stub worker is supported')
runpy.run_path(str(a.run_dir / 'stub_worker.py'), run_name='__main__')
"""


def stub_source(name, project_root):
    return textwrap.dedent("""\
        import argparse
        import json
        import os
        from pathlib import Path
        import sys
        import time
        sys.path.insert(0, PROJECT_ROOT)
        import fixed_capital_common as common
        import run_adp_sensitivity_experiment as launcher
        p = argparse.ArgumentParser()
        p.add_argument('--scenario-worker', action='store_true')
        p.add_argument('--run-dir', required=True, type=Path)
        p.add_argument('--launch-token', required=True)
        a = p.parse_args()
        directory = a.run_dir.resolve()
        manifest = common.read_json(directory / 'run_manifest.json')
        assert manifest['scenario']['name'] == STUB_NAME
        with common.ExperimentLock(directory / 'scenario.lock'):
            claim = launcher._control.consume_launch_claim(directory, manifest, a.launch_token)
            common.write_json(directory / 'worker_start_identity.json', claim)
            started = time.monotonic_ns()
            with (directory / 'stub_started_once.json').open('x', encoding='utf-8') as f:
                json.dump({'pid': os.getpid(), 'started_monotonic_ns': started}, f)
            environment = {key: os.environ.get(key) for key in (
                'P_O', 'ADP_CREDIT_LIMIT', 'ADP_WOM_FEEDBACK_ENABLED', 'ADP_GUROBI_THREADS',
                'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS', 'ADP_OUTPUT_DIR', 'ADP_FILE_PREFIX', 'IIS_OUTPUT_DIR')}
            time.sleep(.30)
            ended = time.monotonic_ns()
            proof = {'scenario': STUB_NAME, 'pid': os.getpid(), 'parent_pid': os.getppid(),
                     'started_monotonic_ns': started, 'ended_monotonic_ns': ended,
                     'environment': environment, 'launch_token': a.launch_token,
                     'research_or_solver_modules_loaded': [name for name in (
                         'gurobipy', 'adp_trainer', 'model', 'demand', 'funding', 'network', 'config')
                         if name in sys.modules]}
            with (directory / 'stub_observation.json').open('x', encoding='utf-8') as f:
                json.dump(proof, f)
        raise SystemExit(common.read_json(directory / 'stub_exit.json')['returncode'])
        """).replace("PROJECT_ROOT", repr(str(project_root))).replace("STUB_NAME", repr(name))


class RealQueueLifecycleTests(unittest.TestCase):
    def run_queue(self, fail_case=None):
        real_popen = launcher._control.subprocess.Popen
        real_sleep = time.sleep
        children, spawn_names = [], []
        with tempfile.TemporaryDirectory(prefix="adp_queue_stub_") as temporary:
            batch = Path(temporary).resolve()
            dispatcher = batch / "stub_dispatcher.py"
            dispatcher.write_text(DISPATCHER, encoding="utf-8")
            scenes = []
            for name, series, credit, po in launcher.SCENARIOS:
                directory = batch / name
                directory.mkdir()
                scene = {"name": name, "series": series, "kind": "adp", "credit_limit": credit,
                         "p_o": po, "run_directory": str(directory), **launcher.model_profile(True)}
                scenes.append(scene)
                common.write_json(directory / "run_manifest.json", {"batch_id": "real_stub_lifecycle", "scenario": scene})
                common.write_json(directory / "stub_exit.json", {"returncode": int(name == fail_case)})
                (directory / "stub_worker.py").write_text(stub_source(name, launcher.ROOT), encoding="utf-8")
            plan = {"batch_id": "real_stub_lifecycle", "scenarios": scenes,
                    "python_executable": sys.executable, "launcher_script": str(dispatcher)}

            def popen(command, **kwargs):
                child = real_popen(command, **kwargs)
                # A failing stub must not cause its siblings to be terminated.
                child.terminate = mock.Mock(side_effect=AssertionError("Unexpected terminate in normal queue lifecycle"))
                child.kill = mock.Mock(side_effect=AssertionError("Unexpected kill in normal queue lifecycle"))
                children.append(child)
                spawn_names.append(Path(command[command.index("--run-dir") + 1]).name)
                return child

            def collect(directory, scene, plan, code):
                return {"scenario": scene["name"], "status": "completed_ADP" if code == 0 else "failed",
                        "worker_returncode": code, "p_o": scene["p_o"], "credit_limit": scene["credit_limit"]}

            with mock.patch.object(launcher._control.subprocess, "Popen", side_effect=popen), \
                 mock.patch.object(launcher._control, "collect_result", side_effect=collect), \
                 mock.patch.object(launcher._control.time, "sleep", side_effect=lambda seconds: real_sleep(min(seconds, .01))), \
                 mock.patch.object(launcher._control, "request_stop", side_effect=AssertionError("No stop is requested")) as stop, \
                 mock.patch.dict(os.environ, {"ADP_OUTPUT_DIR": "inherited", "ADP_FILE_PREFIX": "old", "IIS_OUTPUT_DIR": "old"}), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 common.ExperimentLock(batch / "batch.lock"):
                try:
                    code = launcher.run_scenarios(batch, plan)
                    initial_bytes = {scene["name"]: (Path(scene["run_directory"]) / "stub_observation.json").read_bytes() for scene in scenes}
                    # A second collection is allowed; a second launch is not.
                    repeated_code = launcher.run_scenarios(batch, plan)
                    self.assertEqual(repeated_code, code)
                    for scene in scenes:
                        self.assertEqual((Path(scene["run_directory"]) / "stub_observation.json").read_bytes(), initial_bytes[scene["name"]])
                finally:
                    # Stubs have a finite .30s body. Never kill them as cleanup.
                    for child in children:
                        child.wait(timeout=15)
                stop.assert_not_called()
            state = common.read_json(batch / "batch_state.json")
            observations, events, tokens = [], [], set()
            for scene in scenes:
                directory = Path(scene["run_directory"])
                proof = common.read_json(directory / "stub_observation.json")
                intent = common.read_json(directory / "launch_intent.json")
                receipt = common.read_json(directory / "launch_receipt.json")
                claim = common.read_json(directory / "launch_claim.json")
                start = common.read_json(directory / "worker_start_identity.json")
                self.assertEqual(intent["launch_count"], 1)
                self.assertEqual(intent["launch_token"], proof["launch_token"])
                self.assertEqual(intent["launch_token"], claim["launch_token"])
                self.assertEqual(intent["launch_token"], start["launch_token"])
                tokens.add(intent["launch_token"])
                for key in ("pid", "create_time", "command", "parent_pid"):
                    self.assertEqual(receipt[key], claim[key])
                    self.assertEqual(receipt[key], start[key])
                self.assertEqual(receipt["status"], "exited")
                self.assertEqual(receipt["returncode"], int(scene["name"] == fail_case))
                self.assertEqual(receipt["pid"], proof["pid"])
                self.assertEqual(proof["parent_pid"], os.getpid())
                self.assertTrue(receipt["create_time"] > 0)
                self.assertEqual(proof["research_or_solver_modules_loaded"], [])
                env = proof["environment"]
                self.assertEqual(float(env["P_O"]), scene["p_o"])
                self.assertEqual(float(env["ADP_CREDIT_LIMIT"]), scene["credit_limit"])
                self.assertEqual((env["ADP_WOM_FEEDBACK_ENABLED"], env["ADP_GUROBI_THREADS"]), ("1", "6"))
                for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
                    self.assertEqual(env[key], "1")
                for key in ("ADP_OUTPUT_DIR", "ADP_FILE_PREFIX", "IIS_OUTPUT_DIR"):
                    self.assertIsNone(env[key])
                self.assertLess(proof["started_monotonic_ns"], proof["ended_monotonic_ns"])
                events.extend([(proof["started_monotonic_ns"], 1), (proof["ended_monotonic_ns"], -1)])
                observations.append(proof)
                # Real worker locks are released; this is not a mocked lock API.
                with common.ExperimentLock(directory / "scenario.lock"):
                    pass
            active = peak = 0
            for _, change in sorted(events):
                active += change
                peak = max(peak, active)
                self.assertLessEqual(active, 2)
            self.assertEqual((active, peak, len(tokens)), (0, 2, 10))
            self.assertEqual(spawn_names, [scene["name"] for scene in scenes])
            self.assertEqual(len(children), 10)
            for child in children:
                child.terminate.assert_not_called()
                child.kill.assert_not_called()
            by_name = {row["scenario"]: row for row in observations}
            self.assertEqual(float(by_name["po_6"]["environment"]["P_O"]), 6.)
            self.assertEqual(float(by_name["po_14"]["environment"]["P_O"]), 14.)
            self.assertEqual(float(by_name["po_14"]["environment"]["ADP_CREDIT_LIMIT"]), 50000000.)
            return code, state

    def test_ten_real_stubs_complete_once_with_two_processes(self):
        code, state = self.run_queue()
        self.assertEqual(code, 0)
        self.assertEqual(state["status"], "completed")
        self.assertEqual(len(state["results"]), 10)
        self.assertTrue(all(row["status"] == "completed_ADP" for row in state["results"]))

    def test_one_real_stub_exit1_does_not_stop_other_nine(self):
        code, state = self.run_queue("capital_1000")
        self.assertEqual(code, 1)
        self.assertEqual(state["status"], "completed_with_failures")
        self.assertEqual(len(state["results"]), 10)
        self.assertEqual(sum(row["status"] == "completed_ADP" for row in state["results"]), 9)
        self.assertEqual(next(row for row in state["results"] if row["scenario"] == "capital_1000")["worker_returncode"], 1)


if __name__ == "__main__":
    unittest.main()
