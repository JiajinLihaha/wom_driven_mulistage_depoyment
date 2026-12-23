"""独立进程验证WOM开关；只使用离线或两区域微型真实模型。"""
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[1]


class WOMAblationCoreTests(unittest.TestCase):
    def run_mode(self, code, enabled="0", expected_code=0):
        env = os.environ.copy()
        env["ADP_WOM_FEEDBACK_ENABLED"] = enabled
        env["PYTHONIOENCODING"] = "utf-8"
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)], cwd=ROOT, env=env,
            capture_output=True, text=True, encoding="utf-8", timeout=60,
        )
        self.assertEqual(result.returncode, expected_code, result.stdout + result.stderr)
        return result

    def test_explicit_profiles_and_invalid_environment_fail_fast(self):
        for enabled, variant in [("0", "wom_feedback_off_v1"), ("1", "wom_feedback_on_v1")]:
            with self.subTest(enabled=enabled):
                self.run_mode(f"""
                    import config
                    assert config.WOM_FEEDBACK_ENABLED is {enabled == '1'}
                    assert config.wom_model_profile() == {{
                        'wom_feedback_enabled': {enabled == '1'}, 'model_variant': '{variant}'}}
                    assert config.GAMMA == .99
                    assert config.LOAN_ANNUAL_INTEREST_RATE == 0
                    config.validate_wom_model_profile(config.wom_model_profile(), allow_legacy_on=False)
                """, enabled)
        for invalid in ("", "true", "False", "2", " 0 "):
            with self.subTest(invalid=invalid):
                result = self.run_mode("import config", invalid, expected_code=1)
                self.assertIn("ADP_WOM_FEEDBACK_ENABLED", result.stderr)

    def test_off_demand_ignores_both_reputations_but_preserves_price_competition(self):
        self.run_mode("""
            import numpy as np
            from model import StageOptimizer
            keys=[(0,1,0)]; caps={keys[0]:1000.}; tau={keys[0]:2.}
            prices=np.array([6.,10.,20.])
            a=StageOptimizer._precompute_demands(keys,caps,tau,prices,0.,0.,10.)
            b=StageOptimizer._precompute_demands(keys,caps,tau,prices,50.,-90.,10.)
            assert a == b
            c=StageOptimizer._precompute_demands(keys,caps,tau,prices,0.,0.,14.)
            assert a != c
            assert a[1][keys[0]][0] > a[1][keys[0]][-1]
        """)

    def test_on_demand_and_service_feedback_remain_active(self):
        self.run_mode("""
            import numpy as np
            from model import StageOptimizer
            from demand import DemandModel
            keys=[(0,1,0)]; caps={keys[0]:1000.}; tau={keys[0]:2.}
            prices=np.array([6.,10.,20.])
            a=StageOptimizer._precompute_demands(keys,caps,tau,prices,0.,0.,10.)
            b=StageOptimizer._precompute_demands(keys,caps,tau,prices,5.,0.,10.)
            assert a != b
            dm=DemandModel({'tau':np.ones((1,1)), 'M':np.ones((1,1,1))})
            dm.update_wom(10,1,100)
            dm.update_wom_o(10,1,100)
            assert dm.wom == .13 and dm.wom_o == .11  # (3*10-17*1)/100
        """, "1")

    def test_off_state_resets_even_without_demand_and_bass_is_unchanged(self):
        self.run_mode("""
            import numpy as np
            from config import BASS_P, BASS_Q
            from demand import DemandModel
            dm=DemandModel({'tau':np.ones((1,1)), 'M':np.full((1,1,1),100.)})
            expected=np.zeros((1,1,1))
            for stage in range(3):
                old=expected.copy()
                expected=old+(BASS_P+BASS_Q*old/100.)*(100.-old)
                dm.compute_bass_diffusion(stage)
                np.testing.assert_array_equal(dm.UN,expected)
                dm.wom=50.; dm.wom_o=-30.
                dm.update_wom(10,0,0 if stage == 0 else 100)
                dm.update_wom_o(10,0,0 if stage == 0 else 100)
                assert dm.wom == dm.wom_o == 0.
        """)

    def test_off_single_bin_and_profile_guards_reject_foreign_vf(self):
        self.run_mode("""
            from config import validate_wom_model_profile
            from value_function import FamilyPWLValueFunction, PiecewiseLinearVF
            from adp_trainer import ADPTrainer
            vf=FamilyPWLValueFunction([], [PiecewiseLinearVF([0,10],[100.])])
            assert vf.get_wom_bin(-100) == vf.get_wom_bin(100) == 0
            assert vf.evaluate(2,-100) == vf.evaluate(2,100)
            assert ADPTrainer._suggest_bin_edges(99) == []
            for saved in [{}, {'wom_feedback_enabled':True,'model_variant':'wom_feedback_on_v1'},
                          {'wom_feedback_enabled':0,'model_variant':'wom_feedback_off_v1'}]:
                try: validate_wom_model_profile(saved)
                except ValueError: pass
                else: raise AssertionError('foreign or absent marker accepted')
            try: FamilyPWLValueFunction([0], [PiecewiseLinearVF([0,10],[1.])]*2)
            except ValueError: pass
            else: raise AssertionError('multiple bins accepted')
            vf.model_variant='wom_feedback_on_v1'
            try: vf.evaluate(2,0)
            except ValueError: pass
            else: raise AssertionError('foreign VF accepted')
        """)

    def test_off_real_micro_milp_lp_disable_state_and_reward(self):
        self.run_mode("""
            import numpy as np
            from unittest.mock import patch
            import network
            from model import StageOptimizer
            with patch.object(network,'N_REGIONS',2), patch.object(network,'T_PERIODS',5):
                tsen=network.TSEN(np.array([[0,1],[1,0]]))
                od=np.zeros((2,2,5)); od[0,1,0]=od[1,0,0]=10
                opt=StageOptimizer(tsen,0,100000,0,time_limit=5,mip_gap_override=0)
                a=opt.solve(od,wom=0,wom_o=0,fixed_fleet=2,wom_marginal_value=0)
                b=opt.solve(od,wom=50,wom_o=-90,fixed_fleet=2,wom_marginal_value=1e8)
                assert a is not None and b is not None
                assert a['wom_post'] == a['wom_o_post'] == b['wom_post'] == b['wom_o_post'] == 0
                assert abs(a['current_profit']-b['current_profit']) < 1e-5
                assert abs(b['objective']-b['current_profit']) < 1e-5
                assert b['model_variant'] == 'wom_feedback_off_v1'
                lp=opt.solve_lp_relaxation(od,wom=50,wom_o=-90,fixed_fleet=2,return_details=True)
                zero=opt.solve_lp_relaxation(od,wom=0,wom_o=0,fixed_fleet=2,return_details=True)
                assert lp['wom_post'] == 0
                assert abs(lp['profit']-zero['profit']) < 1e-5
        """)

    def test_off_lp_initialization_builds_one_real_fleet_curve_per_stage(self):
        self.run_mode("""
            import contextlib, io, tempfile
            import numpy as np
            from types import SimpleNamespace
            from unittest.mock import patch
            import adp_trainer as module
            from adp_trainer import ADPTrainer, StageRecord
            from demand import DemandModel
            with tempfile.TemporaryDirectory() as output, contextlib.redirect_stdout(io.StringIO()):
                dm=DemandModel({'tau':np.ones((1,1)), 'M':np.ones((1,1,1))})
                with patch.object(module,'N_STAGES',3):
                    trainer=ADPTrainer(SimpleNamespace(),dm,output_dir=output)
                records=[StageRecord(stage,fleet_size=2,budget=100000) for stage in range(3)]
                def slopes(stage,od,wom,budget,bps,**kwargs):
                    assert wom == 0. and kwargs['wom_o'] == 0.
                    return [10.]*(len(bps)-1)
                with patch.object(trainer,'_compute_fleet_slopes_by_lp',side_effect=slopes) as probe:
                    trainer._init_slopes_from_lp(records)
                assert probe.call_count == 2
                for fvf,initialized in zip(trainer.family_vfs[:-1],trainer.vf_bin_initialized[:-1]):
                    assert fvf.n_bins == 1 and fvf.wom_bin_edges == []
                    assert initialized == [True]
                trainer.save_results()
                import json
                from pathlib import Path
                saved=json.loads((Path(output)/'model_variant.json').read_text(encoding='utf-8'))
                assert saved == {'wom_feedback_enabled':False,'model_variant':'wom_feedback_off_v1'}
        """)

    def test_off_three_quarter_forward_rollout_checkpoint_and_raw_evidence(self):
        self.run_mode("""
            import contextlib, copy, io, pickle, tempfile
            import numpy as np
            from unittest.mock import patch
            import network, adp_trainer as module
            from adp_trainer import ADPTrainer
            from demand import DemandModel
            from value_function import FamilyPWLValueFunction, PiecewiseLinearVF
            with (tempfile.TemporaryDirectory() as output,
                  patch.object(network,'N_REGIONS',2),patch.object(network,'T_PERIODS',5),
                  patch.object(module,'N_STAGES',3),patch.object(module,'ROLLOUT_TIME_LIMIT',5),
                  patch.object(module,'ROLLOUT_MIP_GAP',0),contextlib.redirect_stdout(io.StringIO())):
                tau=np.array([[0,1],[1,0]])
                market=np.zeros((2,2,5));market[0,1,0]=market[1,0,0]=500
                trainer=ADPTrainer(network.TSEN(tau),DemandModel({'tau':tau,'M':market}),
                                   output_dir=output,credit_limit=100000)
                trainer.family_vfs=[FamilyPWLValueFunction([], [PiecewiseLinearVF([0,2],[6000.])])
                                    for _ in range(2)]+[None]
                trainer.vf_bin_initialized=[[True],[True],None]
                trainer.rollout_targets=[{},{},{}]
                records=trainer._forward_pass(phase_config={'time_limit':5,'mip_gap':0},use_vf=True,label='off')
                assert len(records) == 3
                assert trainer._compute_total_profit(records) == sum(r.objective for r in records)
                for rec in records:
                    assert rec.wom_pre == rec.wom_post == rec.wom_o_pre == rec.wom_o_post == 0
                    assert rec.wom_marginal_value == 0
                    assert rec.kappa is not None and rec.comp_demand_total is not None
                    assert rec.flows is not None
                assert trainer._get_wom_marginal_value(1,100,2) == 0
                diag=trainer._backward_update(records,iteration=1,stage_indices=[0,1])
                assert diag['applied_stages'] == [0,1]
                for stage in [0,1]:
                    target=trainer.rollout_targets[stage][0]
                    assert target['wom_feedback_enabled'] is False
                    assert target['wom_breakdown'].scaled_total == 0
                    for sample in target['samples'].values():
                        assert sample['current_wom_reward'] == 0
                        assert sample['vf_continuation_value'] == sample['continuation_value']
                        assert abs(sample['full_rollout_value']-sample['current_profit']
                                   -module.GAMMA*sample['continuation_value']) < 1e-8
                trainer._remember_best_policy(records,1,'train')
                assert trainer._best_policy['model_variant'] == 'wom_feedback_off_v1'
                assert len(trainer._restore_best_policy()) == 3
                trainer._best_policy['wom_feedback_enabled']=True
                try: trainer._restore_best_policy()
                except ValueError: pass
                else: raise AssertionError('cross mode checkpoint accepted')
        """)


if __name__ == '__main__':
    unittest.main()
