"""Worker controls and truthful lifecycle metadata; no solver calls."""
import contextlib
from dataclasses import dataclass
import datetime as dt
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import run_baseline_budgeted as runner


@dataclass
class MicroRecord:
    stage: int
    objective: float


@dataclass
class MicroLog:
    iteration: int
    phase_label: str
    stage_records: list
    total_profit: float
    wall_time: float = 0.0


def fake_engine(run_dir, mode):
    engine = ModuleType('adp_trainer')
    engine.StageRecord = MicroRecord
    engine.IterationLog = MicroLog

    class Optimizer:
        def __init__(self, stage):
            self.stage = stage
            self.initial_budget = 1000.0

        def solve(self):
            return {'ok': True}

        def solve_lp_relaxation(self):
            return {'ok': True}

    class Trainer:
        def __init__(self, tsen, dm, output_dir, file_prefix, credit_limit):
            self.n_stages = 3
            self.output_dir = output_dir
            self.file_prefix = file_prefix
            self.credit_limit = credit_limit
            self._best_policy = None
            self.final_policy_selection = None
            self.iteration_logs = []
            self.training_stop_diagnostic = None

        def _forward_pass(self, *args, label='forward', **kwargs):
            if len(args) > 2:
                label = args[2]
            failure = label.startswith('train_iter') and mode in ('none_forward', 'partial_forward')
            records = []
            for stage in range(2 if failure else self.n_stages):
                engine.StageOptimizer(stage).solve()
                records.append(MicroRecord(stage, float(stage + (2 if label.startswith('train_iter') else 1))))
            if failure:
                return None if mode == 'none_forward' else records
            return records

        def _remember_best_policy(self, records, iteration, phase_label):
            total = sum(row.objective for row in records)
            if self._best_policy is not None and total <= self._best_policy['total_profit']:
                return False
            self._best_policy = {'iteration': iteration, 'phase_label': phase_label,
                                 'total_profit': total, 'stage_records': records}
            (run_dir / (self.file_prefix + '_best_policy.pkl')).write_bytes(b'micro complete checkpoint')
            return True

        def _restore_best_policy(self):
            return self._best_policy['stage_records']

        def _append_iteration_log(self, log):
            pass

        def _save_rollout_training_diagnostics(self):
            pass

        def _init_slopes_from_lp(self):
            engine.StageOptimizer(0).solve_lp_relaxation()

        def greedy_init(self):
            records = self._forward_pass(label='greedy_init')
            log = MicroLog(0, 'greedy_init', records, sum(row.objective for row in records))
            self.iteration_logs.append(log)
            self._append_iteration_log(log)
            if mode == 'cancel_after_best':
                runner.write_json(run_dir / 'stop_requested.json', {'reason': 'test stop'})
            self._init_slopes_from_lp()

        def train(self):
            records = self._forward_pass(label='train_iter1')
            if records is not None and len(records) == self.n_stages:
                self._remember_best_policy(records, 1, 'train')
                log = MicroLog(1, 'train', records, sum(row.objective for row in records))
                self.iteration_logs.append(log)
                self._append_iteration_log(log)
            self.training_stop_diagnostic = {'reason': 'iteration_limit', 'bellman_convergence_claimed': False}

        def evaluate(self):
            records = self._restore_best_policy()
            self.final_policy_selection = {
                'selected_iteration': self._best_policy['iteration'],
                'selected_phase': self._best_policy['phase_label'],
                'selected_total_profit': self._best_policy['total_profit'],
                'reevaluation_status': 'completed',
            }
            return records

        def save_results(self):
            runner.write_json(run_dir / 'micro_saved.json', self.final_policy_selection)

    engine.StageOptimizer = Optimizer
    engine.ADPTrainer = Trainer
    return engine


class BudgetedWorkerControlTests(unittest.TestCase):
    def run_worker(self, mode='normal', soft_stop=None, request_stop=False):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            if request_stop:
                runner.write_json(directory / 'stop_requested.json', {'reason': 'test stop before start'})
            engine = fake_engine(directory, mode)
            config = ModuleType('config')
            config.dump_config = lambda *args: None
            data_module = ModuleType('load_data')
            data_module.load_data = lambda path: {'tau': [[0]]}
            demand = ModuleType('demand')
            demand.DemandModel = lambda data: data
            network = ModuleType('network')
            network.TSEN = lambda tau: tau
            manifest = {'soft_stop_utc': soft_stop, 'file_prefix': 'micro',
                        'scenario': {'credit_limit': 1000}, 'data_file': 'unused'}
            modules = {'adp_trainer': engine, 'config': config, 'load_data': data_module,
                       'demand': demand, 'network': network}
            with patch.object(runner, 'load_engine', return_value=(manifest, engine)), \
                    patch.dict(sys.modules, modules), contextlib.redirect_stdout(io.StringIO()):
                exit_code = runner.worker(SimpleNamespace(run_dir=directory))
            state = runner.read_json(directory / 'run_state.json')
            payload = runner.read_json(directory / 'run_stage_records.json')
            selected = runner.read_json(directory / 'micro_saved.json')
            checkpoint_exists = (directory / 'micro_best_policy.pkl').is_file()
            return exit_code, state, payload, selected, checkpoint_exists

    def test_null_deadline_completes_and_records_training_count(self):
        code, state, payload, selected, checkpoint = self.run_worker()
        self.assertEqual(code, 0)
        self.assertEqual(state['status'], 'completed')
        self.assertEqual(state['solve_count'], 7)
        self.assertEqual(state['successful_train_forward_count'], 1)
        self.assertEqual(state['failed_forward_count'], 0)
        self.assertEqual(state['training_stop_diagnostic']['reason'], 'iteration_limit')
        self.assertEqual(len(payload['final_selected']), 3)
        self.assertEqual(selected['selected_phase'], 'train')
        self.assertTrue(checkpoint)

    def test_stop_before_first_solver_is_cancelled_without_invented_policy(self):
        code, state, payload, selected, checkpoint = self.run_worker(request_stop=True)
        self.assertEqual(code, 0)
        self.assertEqual(state['status'], 'cancelled')
        self.assertEqual(state['solve_count'], 0)
        self.assertFalse(state['has_complete_selected_policy'])
        self.assertIsNone(payload['final_selected'])
        self.assertIsNone(selected)
        self.assertFalse(checkpoint)

    def test_stop_after_greedy_exports_complete_fallback_without_reevaluation(self):
        code, state, payload, selected, checkpoint = self.run_worker(mode='cancel_after_best')
        self.assertEqual(code, 0)
        self.assertEqual(state['status'], 'cancelled')
        self.assertEqual(state['solve_count'], 3)
        self.assertEqual(state['successful_train_forward_count'], 0)
        self.assertTrue(state['has_complete_selected_policy'])
        self.assertEqual(len(payload['final_selected']), 3)
        self.assertEqual(selected['selected_phase'], 'greedy_init')
        self.assertEqual(selected['reevaluation_status'], 'skipped_cancelled')
        self.assertEqual(state['training_stop_diagnostic']['reason'], 'cancelled')
        self.assertTrue(checkpoint)

    def test_expired_deadline_remains_a_time_budget_stop(self):
        expired = (runner.utcnow() - dt.timedelta(seconds=1)).isoformat()
        code, state, payload, selected, checkpoint = self.run_worker(soft_stop=expired)
        self.assertEqual(code, 0)
        self.assertEqual(state['status'], 'time_budget')
        self.assertEqual(state['solve_count'], 0)
        self.assertFalse(state['has_complete_selected_policy'])

    def test_explicit_stop_is_not_relabelled_as_an_expired_deadline(self):
        expired = (runner.utcnow() - dt.timedelta(seconds=1)).isoformat()
        self.assertEqual(self.run_worker(soft_stop=expired, request_stop=True)[1]['status'], 'cancelled')

    def test_none_forward_is_reported_even_with_a_complete_greedy_selection(self):
        code, state, payload, selected, checkpoint = self.run_worker(mode='none_forward')
        self.assertEqual(code, 0)
        self.assertEqual(state['successful_train_forward_count'], 0)
        self.assertEqual(state['failed_forward_count'], 1)
        failure = payload['failed_forwards'][0]
        self.assertEqual(failure['label'], 'train_iter1')
        self.assertEqual(failure['phase'], 'train')
        self.assertEqual(failure['completed_stage_count'], 1)
        self.assertEqual(failure['last_attempted_stage'], 1)
        self.assertEqual(failure['reason'], 'no_complete_forward')
        self.assertEqual(selected['selected_phase'], 'greedy_init')

    def test_partial_forward_count_uses_returned_records(self):
        code, state, payload, selected, checkpoint = self.run_worker(mode='partial_forward')
        self.assertEqual(state['successful_train_forward_count'], 0)
        self.assertEqual(state['failed_forward_count'], 1)
        failure = payload['failed_forwards'][0]
        self.assertEqual(failure['completed_stage_count'], 2)
        self.assertEqual(failure['completed_stage_count_basis'], 'returned_records')
        self.assertEqual(failure['reason'], 'incomplete_forward')
        self.assertEqual(len(payload['final_selected']), 3)


if __name__ == '__main__':
    unittest.main()
