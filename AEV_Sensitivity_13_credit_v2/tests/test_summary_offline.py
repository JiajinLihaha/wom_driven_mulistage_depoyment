"""Temporary fixture only. No optimization libraries or real result folders."""

import csv
import importlib.util
import json
import tempfile
import unittest
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from launcher_support import reuse
spec = importlib.util.spec_from_file_location("sensitivity_summary", ROOT / "summarize.py")
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


class OfflineSummary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.results = Path(tmp.name).resolve()
        self.out = self.results / "_summary"
        self.plan = summary.read(ROOT / "plan.json")

    def fixture(self, scenario, release=reuse.NEW):
        sid = scenario["id"]
        folder = self.results / sid
        model = self.plan["model"]
        credit = scenario["credit_yuan"]
        plan = folder / "run_manifest.json"
        save(plan, dict(scenario=dict(id=sid, credit_limit=credit, p_o=scenario["price"],
                                      **{k: scenario[k] for k in summary.PARAMETERS[2:]}),
                        data_sha256=model["data_sha256"], vfa_variant=model["variant"],
                        profit_reporting_version=model["actual_profit_reporting"]))
        checkpoint = folder / "adp_best_policy.pkl"
        checkpoint.write_bytes(b"test fixture only, never unpickle")
        save(folder / "run_state.json", dict(status="completed", has_complete_selected_policy=True,
                                             successful_train_forward_count=14))
        stages = []
        cash = principal = 0
        for z in range(12):
            draw = max(0, 100 - cash)
            profit = scenario["price"] * 10
            stages.append(dict(stage=z, fleet_size=z+1, r_new=1, r_cont=z, total_lease_cost=100, objective=profit,
                               total_demand=10, total_served=9, total_unmet=1, avg_price=11, wom_pre=z,
                               wom_post=z+1, wom_o_pre=z, wom_o_post=z+1, interest_paid=0,
                               cash_before=cash, remaining_credit_before=credit, outstanding_principal_before=principal,
                               lease_draw=draw, operating_draw=0, credit_draw=draw, cash_after=cash+draw+profit,
                               outstanding_principal_after=principal+draw, remaining_credit_after=credit-draw))
            principal += draw
            credit -= draw
            cash += draw + profit
        selected = dict(selected_phase="train", selected_iteration=7)
        save(folder / "run_stage_records.json", dict(final_selected=stages,
                                                     selection=dict(selected_total_profit=cash-principal, **selected)))
        m = summary.read(ROOT / "engine/g5_reference.json")
        m["configuration"].update(ADP_CREDIT_LIMIT=scenario["credit_yuan"], P_O=scenario["price"],
                                  LAMBDA_1=scenario["lambda_1"], LAMBDA_2=scenario["lambda_2"])
        m["scenario"].update(id=sid, credit_limit=scenario["credit_yuan"], p_o=scenario["price"],
                             run_directory="D:/original_host/now_moved/" + sid,
                             **{k: scenario[k] for k in summary.PARAMETERS[2:]})
        m.update(batch_id=release, portable_sha256=reuse.OLD_PORTABLE if release==reuse.OLD else reuse.portable(ROOT))
        save(plan, m)
        capsule = folder / "selected_capsules"
        capsule.mkdir()
        items = []
        for i in range(12):
            name = f"selected_capsules/q{i+1:02d}.npz"
            (folder / name).write_bytes(bytes([i]))
            items.append(dict(stage=i, capsule_file=name, sha256=summary.sha(folder / name)))
        save(capsule / "index.json", dict(stages=items, selected_total_profit=cash-principal, **selected,
             experiment_identity={k:m[k] for k in ("batch_id","scenario","configuration","source_sha256","data_sha256","model_profile")}))
        (folder / "adp_greedy_policy.pkl").write_bytes(b"simulated greedy output")
        save(folder / "completion.json", dict(**scenario, scenario_id=sid, status="completed", complete_train_count=14,
                                               actual_total_profit_yuan=cash-principal, run_manifest_sha256=summary.sha(plan),
                                               files_sha256={f: summary.sha(folder / f) for f in reuse.REQUIRED},
                                               checkpoint_sha256=summary.sha(checkpoint), **selected))

    def test_full_batch_uses_one_baseline_and_keeps_best_iteration(self):
        for scenario in self.plan["scenarios"]:
            self.fixture(scenario)
        save(self.results / "_launcher/BASE.exit.json", dict(status="completed", scenario_id="BASE",
                                                             returncode=None, recovered=True))
        report = summary.summarize(self.results)
        self.assertEqual((report["status"], report["completed_count"]), ("completed", 13))
        self.assertEqual(len(rows(self.out / "quarterly.csv")), 156)
        self.assertEqual(len(rows(self.out / "scenarios.csv")), 13)
        for table in ("credit", "price", "threshold"):
            data = rows(self.out / f"{table}.csv")
            self.assertEqual(len(data), 5)
            base, = [x for x in data if x["scenario_id"] == "BASE"]
            self.assertEqual(base["source_records"], "BASE/run_stage_records.json")
            self.assertEqual(base["selected_iteration"], "7")
            self.assertEqual(base["complete_train_count"], "14")
            self.assertEqual(float(base["actual_total_profit_yuan"]), 1200.)

    def test_history_failed_incomplete_and_bad_checkpoint_stay_out(self):
        for case in self.plan["scenarios"][:3]:
            self.fixture(case)
        (self.results / "_history").mkdir()
        (self.results / "BASE").rename(self.results / "_history/BASE_previous")
        save(self.results / "_launcher/C300.exit.json", dict(scenario_id="C300", status="failed", returncode=1))
        (self.results / "C500/adp_best_policy.pkl").write_bytes(b"changed")
        (self.results / "P6").mkdir()
        report = summary.summarize(self.results)
        self.assertEqual(report["completed_count"], 0)
        self.assertEqual(report["pending"]["BASE"]["status"], "missing")
        self.assertEqual(report["pending"]["C300"]["status"], "failed")
        self.assertEqual(report["pending"]["C500"]["status"], "invalid")
        self.assertEqual(report["pending"]["P6"]["status"], "incomplete")
        self.assertEqual(rows(self.out / "quarterly.csv"), [])

    def test_stale_tables_are_replaced_when_funding_breaks(self):
        self.fixture(next(s for s in self.plan["scenarios"] if s["id"] == "BASE"))
        self.assertEqual(summary.summarize(self.results)["completed_count"], 1)
        path = self.results / "BASE/run_stage_records.json"
        raw = summary.read(path)
        raw["final_selected"][0]["cash_after"] += 3
        save(path, raw)
        marker = path.with_name("completion.json")
        done = summary.read(marker)
        done["files_sha256"][path.name] = summary.sha(path)
        save(marker, done)
        self.assertEqual(summary.summarize(self.results)["pending"]["BASE"]["status"], "invalid")
        self.assertTrue(all(not r["actual_total_profit_yuan"] for r in rows(self.out / "credit.csv")))
        self.assertEqual(rows(self.out / "quarterly.csv"), [])


if __name__ == "__main__":
    unittest.main()
