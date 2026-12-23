"""微型三季真实求解，联验融资、WOM、冻结Rollout及残余奖励口径。"""
import contextlib
import copy
import io
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import adp_trainer as module
import network
from adp_trainer import ADPTrainer
from demand import DemandModel
from value_function import FamilyPWLValueFunction, PiecewiseLinearVF


class RolloutSmokeTests(unittest.TestCase):
    def test_three_quarter_forward_and_local_refresh_share_consistent_states(self):
        with (tempfile.TemporaryDirectory() as output,
              patch.object(network, 'N_REGIONS', 2),
              patch.object(network, 'T_PERIODS', 5),
              patch.object(module, 'N_STAGES', 3),
              patch.object(module, 'ROLLOUT_TIME_LIMIT', 5),
              patch.object(module, 'ROLLOUT_MIP_GAP', 0),
              contextlib.redirect_stdout(io.StringIO())):
            tau = np.array([[0, 1], [1, 0]])
            market = np.zeros((2, 2, 5))
            market[0, 1, 0] = market[1, 0, 0] = 500
            trainer = ADPTrainer(network.TSEN(tau), DemandModel({'tau': tau, 'M': market}),
                                 output_dir=output, credit_limit=100000)
            trainer.family_vfs = [
                FamilyPWLValueFunction([], [PiecewiseLinearVF([0, 2], [6000.0])]),
                FamilyPWLValueFunction([], [PiecewiseLinearVF([0, 2], [6000.0])]),
                None,
            ]
            trainer.vf_bin_initialized = [[True], [True], None]
            trainer.rollout_targets = [{}, {}, {}]
            records = trainer._forward_pass(
                phase_config={'time_limit': 5, 'mip_gap': 0}, use_vf=True, label='smoke')
            self.assertEqual(len(records), 3)
            self.assertGreaterEqual(records[0].fleet_size, 1)
            for previous, current in zip(records, records[1:]):
                self.assertAlmostEqual(current.budget, previous.budget + previous.objective)
                self.assertAlmostEqual(current.wom_pre, previous.wom_post)
                self.assertAlmostEqual(current.wom_o_pre, previous.wom_o_post)
            frozen = trainer._frozen_rollout_sampler('smoke_frozen')
            frozen_slopes = copy.deepcopy([f.fleet_vfs[0].slopes if f else None
                                           for f in frozen.family_vfs])
            diagnostic = trainer._backward_update(
                records, frozen_sampler=frozen, iteration=1, stage_indices=[0, 1])
            self.assertEqual(diagnostic['applied_stages'], [0, 1])
            self.assertEqual(diagnostic['attempted_rollouts'], 4)
            self.assertEqual(diagnostic['quarter_solve_cap'], 10)
            self.assertEqual(frozen_slopes, [f.fleet_vfs[0].slopes if f else None
                                            for f in frozen.family_vfs])
            for stage in [0, 1]:
                target = trainer.rollout_targets[stage][0]
                self.assertEqual(target['context']['budget'], records[stage].budget)
                self.assertEqual(target['wom_breakdown'].scaled_total,
                                 records[stage].wom_marginal_value)
                for sample in target['samples'].values():
                    self.assertAlmostEqual(
                        sample['current_profit'] + module.GAMMA * sample['vf_continuation_value']
                        + sample['current_wom_reward'], sample['full_rollout_value'])
                    self.assertEqual(sample['current_quality']['mip_gap_basis'], 'variable_objective')
                    self.assertTrue(all(row['quality']['obj_bound'] is not None
                                        for row in sample['stage_rows']))


if __name__ == '__main__':
    unittest.main()
