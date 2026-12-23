"""Temporary synthetic scenarios. No solver, real result writes or external runtime."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import test_summary_offline as fixture_module
from test_summary_offline import ROOT, save
import run_all as queue
import summarize
from launcher_support import reuse
from launcher_support.locks import exclusive


class Incremental(unittest.TestCase):
    def setUp(self):
        tbase = str(Path(tempfile.gettempdir()).resolve())
        if os.name == "nt" and not tbase.startswith("\\\\?\\"):
            tbase = "\\\\?\\" + tbase
        self.tmp = tempfile.TemporaryDirectory(dir=tbase)
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name).resolve()
        if os.name == "nt" and not str(base).startswith("\\\\?\\"):
            base = Path("\\\\?\\" + str(base))
        self.new = base / "AEV_Sensitivity_13_credit_v2" / "AEV_Sensitivity_13_credit_v2"
        self.old = base / "AEV_Sensitivity_13" / "AEV_Sensitivity_13"
        shutil.copytree(ROOT,self.new,ignore=shutil.ignore_patterns("results","__pycache__"))
        self.plan = reuse.read(ROOT/"plan.json")
        self.rows = {r["id"]:r for r in self.plan["scenarios"]}
        self.results = self.new / "results"
        prev = deepcopy(self.plan); prev["release"]=reuse.OLD
        for a,b,m in (("C300","C100",100),("C1200","C2000",2000)):
            next(x for x in prev["scenarios"] if x["id"]==a).update(id=b,credit_yuan=m*10000)
        save(self.old/"plan.json",prev)
        self.prev = {r["id"]:r for r in prev["scenarios"]}
        self.f = SimpleNamespace(results=self.old/"results",plan=self.plan)
        self.dispatched=[]
        self.probed=[]

    def materialize(self, target, row, rel):
        self.f.results=target
        fixture_module.OfflineSummary.fixture(self.f,row,rel)

    def run_fixture(self, *args):
        def fake_dispatch(jobs,run_id):
            self.dispatched.append(list(jobs))
            for s in jobs:
                queue.archive_existing(s)
                self.materialize(self.results,self.rows[s],reuse.NEW)
            return []
        def fake_child(cmd, **kwargs):
            if any(str(s).endswith("summarize.py") for s in cmd):
                report = summarize.summarize(self.results)
                return SimpleNamespace(returncode=0 if not report["pending"] else 3)
            if "--check" not in cmd:
                raise AssertionError("simulation must never call a solver or formal process")
            return SimpleNamespace(returncode=0)
        with ExitStack() as ctx:
            ctx.enter_context(patch.dict(os.environ,{},clear=True))
            ctx.enter_context(patch.object(sys,"argv",["run_all.py",*args]))
            for k,v in dict(ROOT=self.new,RESULTS=self.results,CTRL=self.results/"_launcher",
                            runtime=lambda:dict(python_version="synthetic",packages={}),configure=lambda:None,
                            package=lambda:(list(queue.PLAN_IDS),dict(release=reuse.NEW,verified_files=0)),
                            check_license=lambda n:self.probed.append(n),dispatch=fake_dispatch).items():
                ctx.enter_context(patch.object(queue,k,v))
            ctx.enter_context(patch.object(reuse,"package_match",lambda *a:None))  # temporary fixture has no first-edition binary
            ctx.enter_context(patch.object(queue.subprocess,"run",fake_child))
            return queue.main()

    def test_import11_run2_restore_and_skip_on_restart(self):
        for s in reuse.OLD_IDS:
            self.materialize(self.old/"results",self.prev[s],reuse.OLD)
        save(self.old/"results/_launcher/C100.exit.json",dict(scenario_id="C100",status="failed",returncode=1))
        for s in reuse.OLD_IDS:  # exactly the lock files left by the actual old launcher
            with exclusive(self.old/"results/_launcher"/(s+".lock")): pass
        with exclusive(self.old/"results/_launcher/queue.lock"): pass
        before={str(p.relative_to(self.old)):reuse.sha(p) for p in self.old.rglob("*") if p.is_file()}
        (self.results/"BASE").mkdir(parents=True); (self.results/"BASE/partial.log").write_bytes(b"preserve me")
        save(self.results/"_launcher/BASE.exit.json",dict(scenario_id="BASE",status="failed",returncode=1))
        self.assertEqual(self.run_fixture(),0)
        self.assertEqual(self.dispatched,[["C300","C1200"]]); self.assertEqual(self.probed,[2])
        self.assertEqual(before,{str(p.relative_to(self.old)):reuse.sha(p) for p in self.old.rglob("*") if p.is_file()})
        report=reuse.read(self.results/"_summary/summary.json")
        self.assertEqual(report["completed_count"],13)
        self.assertEqual({s for s,i in report["sources"].items() if i["origin"]=="verified_previous_package"},set(reuse.COMMON))
        self.assertFalse(any((self.results/s).exists() for s in ("C100","C2000")))
        self.assertEqual(len(list((self.results/"_history").glob("BASE_*/partial.log"))),1)
        self.assertEqual(self.run_fixture(),0); self.assertEqual(self.dispatched[-1],[]); self.assertEqual(self.probed,[2])
        (self.results/"P6/selected_capsules/q01.npz").write_bytes(b"bad")
        (self.old/"results/P6/selected_capsules/q02.npz").write_bytes(b"also bad")
        self.assertEqual(self.run_fixture(),0); self.assertEqual(self.dispatched[-1],["P6"])
        self.assertEqual(self.probed,[2,1])

    def test_old_locks_and_double_extract(self):
        self.assertEqual(reuse.discover(self.new)[0],self.old)
        self.assertEqual(reuse.discover(self.new,self.old.parent)[0],self.old)
        for held in ("queue","C100","P6"):
            with exclusive(self.old/"results/_launcher"/(held+".lock")):
                with self.assertRaisesRegex(BlockingIOError,"旧队列"):
                    self.run_fixture()
        self.assertFalse(self.dispatched or self.probed)
        # An orphan v2 worker claims the old per-scenario lock. Its mapped C300/C1200 slots are distinct.
        self.assertEqual((reuse.old_sid("C300"),reuse.old_sid("C1200")),("C100","C2000"))
        with exclusive(self.old/"results/_launcher/C100.lock"):
            with self.assertRaises(BlockingIOError):
                with reuse.guard([self.old]): pass

    def test_wrong_source_tamper_and_failed_receipt(self):
        s="BASE"; row=self.rows[s]; self.materialize(self.old/"results",row,reuse.OLD)
        src=self.old/"results"/s; self.results.mkdir()
        save(self.old/"results/_launcher/BASE.exit.json",dict(scenario_id=s,status="failed",returncode=1))
        self.assertIn("failed",reuse.import_one(self.old,self.results,row,self.plan["model"],lambda s:None))
        (self.old/"results/_launcher/BASE.exit.json").unlink()
        m=reuse.read(src/"run_manifest.json");m["configuration"]["LAMBDA_1"]=4;save(src/"run_manifest.json",m)
        c=reuse.read(src/"completion.json");c["files_sha256"]["run_manifest.json"]=c["run_manifest_sha256"]=reuse.sha(src/"run_manifest.json");save(src/"completion.json",c)
        self.assertIn("模型参数不符",reuse.import_one(self.old,self.results,row,self.plan["model"],lambda s:None))
        self.assertFalse((self.results/s).exists())
        with self.assertRaisesRegex(ValueError,"原发布清单指纹"):
            reuse.package_match(self.old,self.new,self.plan)

    def test_fresh_double_click_and_one_missing_old(self):
        self.old.rename(self.old.with_name("hidden"))
        self.assertEqual(self.run_fixture(),0)
        self.assertEqual(self.dispatched[0],list(queue.PLAN_IDS))

    def test_original_package_and_manifests_if_available(self):
        import importlib.util
        original,_ = reuse.discover(ROOT)
        if original is None:
            self.skipTest("No adjacent first-edition package")
        reuse.package_match(original,ROOT,self.plan)
        orig_plan = reuse.read(original/"plan.json")
        spec=importlib.util.spec_from_file_location("first_edition_worker_support",original/"worker_support.py")
        support=importlib.util.module_from_spec(spec);spec.loader.exec_module(support)
        for row in orig_plan["scenarios"]:
            if row["id"] not in reuse.COMMON: continue
            # Use the original released worker's real manifest builder and original model config.
            self.materialize(self.old/"results",row,reuse.OLD)
            folder=self.old/"results"/row["id"]
            with patch.dict(os.environ):
                real=support.build_manifest(orig_plan,row,Path("D:/AEV_Sensitivity_13/prior_run")/row["id"])
            save(folder/"run_manifest.json",real)
            idx=reuse.read(folder/"selected_capsules/index.json")
            idx["experiment_identity"]={k:real[k] for k in idx["experiment_identity"]}
            save(folder/"selected_capsules/index.json",idx)
            done=reuse.read(folder/"completion.json")
            for n in ("run_manifest.json","selected_capsules/index.json"):
                done["files_sha256"][n]=reuse.sha(folder/n)
            done["run_manifest_sha256"]=done["files_sha256"]["run_manifest.json"]
            save(folder/"completion.json",done)
            self.assertEqual(reuse.file_identity(folder,row,reuse.OLD),reuse.sha(folder/"completion.json"))
        self.assertEqual(self.run_fixture(),0)
        self.assertEqual(self.dispatched,[["C300","C1200"]])


if __name__=="__main__":
    unittest.main()
