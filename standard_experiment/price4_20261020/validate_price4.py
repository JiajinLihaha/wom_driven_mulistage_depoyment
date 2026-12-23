"""Exercise the actual four-case frozen control with disposable OS children."""
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
BATCH = Path(json.loads((HERE / 'prepared_batch.json').read_text('utf-8'))['batch_directory'])
sys.path.insert(0, str(BATCH / 'c'))
import run_adp_sensitivity_experiment as launcher
import fixed_capital_common as common

# Only expected scene counts/failure name change in the inherited finite stub
# acceptance. It runs the actual new four-scene queue and one-use worker claim.
source = (PROJECT / 'tests/test_adp_sensitivity_lifecycle.py').read_text('utf-8')
for before, after in (
    ('(0, 2, 10)', '(0, 2, 4)'), ('len(children), 10', 'len(children), 4'),
    ('len(state["results"]), 10', 'len(state["results"]), 4'),
    ('for row in state["results"]), 9', 'for row in state["results"]), 3'),
    ('capital_1000', 'po_6')):
    assert before in source, before
    source = source.replace(before, after)
namespace = {'__name__': '_price4_actual_queue_acceptance'}
exec(compile(source, str(PROJECT / 'tests/test_adp_sensitivity_lifecycle.py') + ':four_case_expectations', 'exec'), namespace)
Inherited = namespace['RealQueueLifecycleTests']

class ScopeTests(unittest.TestCase):
    def test_exact_four_and_reference_not_queued(self):
        plan = launcher.verify_batch(BATCH)
        self.assertEqual([s['name'] for s in plan['scenarios']], ['po_6', 'po_8', 'po_12', 'po_14'])
        self.assertTrue(plan['price_comparison_reference']['read_only_reference'])
        self.assertFalse(plan['price_comparison_reference']['training_seed'])
        for scene in plan['scenarios']:
            cfg = common.read_json(Path(scene['run_directory']) / 'run_manifest.json')['configuration']
            self.assertEqual((cfg['P_O'], cfg['ADP_CREDIT_LIMIT'], cfg['N_STAGES'], cfg['N_ADP_ITER']), (scene['p_o'], 50000000, 12, 30))
            self.assertEqual((cfg['LOAN_ANNUAL_INTEREST_RATE'], cfg['GUROBI_THREADS']), (0, 6))
        self.assertTrue((Path(plan['continuation_provenance']['original_batch']) / 'stop_requested.json').exists())
        self.assertFalse((BATCH / 'stop_requested.json').exists())

    def test_progress_write_permission_error_preserves_all_children(self):
        original = launcher._control.write_json
        def fail_display_only(path, value):
            if Path(path).name == 'batch_state.json' and 'active' in value:
                raise PermissionError('synthetic display-only sharing violation')
            return original(path, value)
        with mock.patch.object(launcher._control, 'write_json', side_effect=fail_display_only):
            code, state = Inherited().run_queue()
        self.assertEqual(code, 0)
        self.assertEqual(len(state['results']), 4)

    def test_stale_or_duplicate_launch_claim_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            manifest = {'batch_id': 'stub', 'scenario': {'name': 'po_6'}}
            token = 'a' * 32
            common.write_json(path / 'launch_intent.json', {'batch_id': 'stub', 'scenario': 'po_6', 'launch_token': token})
            with self.assertRaises(ValueError):
                launcher._control.consume_launch_claim(path, manifest, 'b' * 32)
            launcher._control.consume_launch_claim(path, manifest, token)
            with self.assertRaises(FileExistsError):
                launcher._control.consume_launch_claim(path, manifest, token)

    def test_unknown_intent_blocks_instead_of_relaunch(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            common.write_json(path / 'launch_intent.json', {'launch_token': 'a' * 32})
            with self.assertRaisesRegex(RuntimeError, 'unknown'):
                launcher.assert_prior_launch_inactive(path)

suite = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(Inherited),
                           unittest.defaultTestLoader.loadTestsFromTestCase(ScopeTests)])
stream = io.StringIO()
result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
log = BATCH / 'monitoring/four_scope_control_acceptance.log'
assert not log.exists()
log.write_text(stream.getvalue(), 'utf-8')
common.write_json(BATCH / 'monitoring/four_scope_control_acceptance.json', {
    'passed': result.wasSuccessful(), 'tests_run': result.testsRun, 'skipped': len(result.skipped),
    'failures': len(result.failures), 'errors': len(result.errors),
    'actual_frozen_controller': str(launcher.__file__), 'controller_sha256': common.sha256(launcher.__file__),
    'log_sha256': common.sha256(log), 'scientific_training_started': False,
    'finite_stub_children_only': True, 'adapted_inherited_test_source_sha256': __import__('hashlib').sha256(source.encode()).hexdigest()})
print(stream.getvalue())
raise SystemExit(0 if result.wasSuccessful() else 1)
