"""Integration test with the analytical fixture, never a full experiment."""
import contextlib
import importlib
import io
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import publish_latest as p
import test_offline as fixture

class Publication(unittest.TestCase):
    def test_verified_release_only(self):
        z=fixture.z
        with tempfile.TemporaryDirectory(prefix="fourcell_release_") as tmp:
            base=Path(tmp);batch=base/"dp261205";out=base/"published"
            with self.assertRaises(FileNotFoundError):p.publish(batch,out)
            self.assertFalse(out.exists())
            ref=z.BASE/"analysis_base_ablation/BASE/reference.json"
            fixture.put(batch/"batch_manifest.json",dict(base_batch=z.BASE.relative_to(z.ROOT).as_posix(),
                base_reference=z.read(ref),base_reference_sha256=z.sha(ref),order=list(z.IDS[1:]),
                entry_sha256={},child_manifest_sha256={}))
            fixture.off_adp(batch);fixture.fix(batch,"FIX_ON");fixture.fix(batch,"FIX_OFF")
            src=z.analyze(batch)
            self.assertEqual(p.publish(batch,out,True),src)
            self.assertFalse(out.exists())
            self.assertEqual(p.publish(batch,out),out)
            totals=p.csvrows(out/"tables/01_scenario_totals.csv");refs=p.read(out/"provenance/selected_policy_sources.json")
            self.assertEqual(len(refs["scenarios"]),4);self.assertEqual(len(totals),4)
            self.assertEqual(len(p.csvrows(out/"tables/02_quarterly_metrics.csv")),48)
            self.assertEqual(len(p.csvrows(out/"tables/03_within_method_feedback.csv")),2)
            self.assertEqual(len(p.csvrows(out/"tables/04_cross_method_descriptive.csv")),2)
            self.assertTrue((out/"figures/01_profit_by_deployment_and_feedback.svg").is_file())
            self.assertTrue((out/"paper_tables.xlsx").is_file())
            self.assertFalse(any(out.rglob("*.npz")));self.assertFalse(any(out.rglob("*.pkl")))
            verified=p.read(out/"provenance/release_manifest.json")["published_files_sha256"]
            self.assertTrue(all(p.sha(out/k)==v for k,v in verified.items()))
            with self.assertRaisesRegex(ValueError,"拒绝覆盖"):p.publish(batch,out)
            target=src/"quarterly.csv";target.write_bytes(target.read_bytes()+b"\n")
            with self.assertRaisesRegex(ValueError,"已改变"):p.publish(batch,base/"corrupt")
            self.assertFalse((base/"corrupt").exists())

if __name__=="__main__":unittest.main()
