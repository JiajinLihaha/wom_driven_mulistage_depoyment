"""Validate each VFA arm in an isolated process using a real two-zone, three-quarter model."""
import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCHIVE = ROOT / "ParaTestResult" / "wa261017_181948_d59d" / "c"
ARMS = ("single_no_linear", "indexed_no_linear", "single_demand", "indexed_full")
VERSION = "shared_rollout_v5_stop_0p5pct_20261204"


def near(a, b):
    assert math.isclose(a, b, rel_tol=1e-10, abs_tol=2e-6), (a, b)


def verify_child(arm, engine, scratch):
    import numpy as np

    sys.path.insert(0, str(ARCHIVE))
    sys.path.insert(0, str(engine))
    import config as c

    assert c.WOM_FEEDBACK_ENABLED and c.GAMMA == .99 and c.LOAN_ANNUAL_INTEREST_RATE == 0.
    # Override dimensions and numerical limits only in this micro process.
    c.N_REGIONS, c.T_PERIODS, c.N_STAGES = 2, 8, 3
    c.E_GIVE = [0, 0, 0]
    c.GUROBI_THREADS = 1
    c.N_ADP_ITER, c.ADP_MIN_ITER = 7, 1
    c.ADP_CONVERGENCE_TOL, c.ADP_CONVERGENCE_PATIENCE = 1e6, 1
    c.ROLLOUT_TIME_LIMIT = 5
    c.ROLLOUT_MIP_GAP = 0
    c.MIN_FLEET_RANGE, c.HARD_MAX_FLEET = 4, 6
    c.MIN_INIT_SEGMENTS, c.TARGET_INIT_SEG_WIDTH = 2, 2
    c.ROLLOUT_BOOTSTRAP_STAGES = 2
    c.ROLLOUT_STAGE0_FLEET_POINTS = [1, 2, 3]
    c.ROLLOUT_STAGE_MAX_FLEET = [2, 2]
    c.ROLLOUT_STAGE_STEPS = [1, 1]
    from adp_trainer import ADPTrainer
    from demand import DemandModel
    from model import StageOptimizer
    from network import TSEN

    assert c.vfa_model_profile()["vfa_variant"] == arm and c.VFA_VERSION == VERSION
    assert not c.VF_LAZY_BIN_INIT
    indexed, linear = arm in (ARMS[1], ARMS[3]), arm in ARMS[2:]
    assert (c.VFA_INDEXED, c.VFA_LINEAR) == (indexed, linear)
    calls = {"LP": 0, "MILP": 0}
    def forbidden(*args, **kwargs):
        calls["LP"] += 1
        raise AssertionError("unexpected LP call")
    original = StageOptimizer.solve
    def counted(*args, **kwargs):
        calls["MILP"] += 1
        return original(*args, **kwargs)
    StageOptimizer.solve_lp_relaxation, StageOptimizer.solve = forbidden, counted
    tau = np.array([[0, 2], [2, 0]])
    market = np.zeros((2, 2, 8))
    market[0, 1, 0] = market[1, 0, 0] = 600
    trainer = ADPTrainer(TSEN(tau), DemandModel({"tau": tau, "M": market}),
                         output_dir=str(scratch), credit_limit=100000., file_prefix="micro")
    od = (0, 1, 0)
    demands = lambda rep, rival: StageOptimizer._precompute_demands(
        [od], {od: 1000.}, {od: 2.}, np.array([8., 10.]), rep, rival, 10.)
    assert demands(2., 0.) != demands(0., 0.) != demands(0., 2.)

    for stage in range(c.N_STAGES):
        op = StageOptimizer(trainer.tsen, stage=stage, initial_budget=100000., time_limit=5, mip_gap_override=0)
        fixed = op.solve(trainer._get_bass_un(stage), wom=.25, wom_o=-.1,
                         fixed_fleet=2, wom_marginal_value=900.)
        decision_increment = fixed["wom_post"] - (1. - c.WOM_DECAY_RATE) * .25
        assert abs(decision_increment) > 1e-6
        near(fixed["objective"] - fixed["current_profit"],
             900. * decision_increment if linear and stage < c.N_STAGES - 1 else 0.)

    settings = {"time_limit": 5, "mip_gap": 0}
    trainer.greedy_init()
    greedy = trainer.greedy_records
    assert len(greedy) == 3 and greedy[0].fleet_size >= 1 and sum(r.total_served for r in greedy) > 0
    assert all(r.wom_marginal_value == 0. for r in greedy)
    assert [v.n_bins for v in trainer.family_vfs[:-1]] == [1, 5 if indexed else 1]
    family = trainer.family_vfs[1]
    assert (family.get_wom_bin(-100.) != family.get_wom_bin(100.)) == indexed
    indexed_edges = list(family.wom_bin_edges)
    a_shapes = []
    for z, f in enumerate(trainer.family_vfs[:-1]):
        a_shapes.append([(list(v.breakpoints), list(v.slopes), v.intercept) for v in f.fleet_vfs])
        assert all(curve == a_shapes[z][0] for curve in a_shapes[z])
        assert len(set(id(v.slopes) for v in f.fleet_vfs)) == f.n_bins
        target = trainer.rollout_targets[z][f.get_wom_bin(greedy[z].wom_pre)]
        assert len(target["samples"]) >= 2
        for sample in target["samples"].values():
            near(sample["current_wom_reward"], 0.)
            near(sample["vf_continuation_value"], sample["continuation_value"])
    assert not trainer._active_bins_ready(greedy)
    # The identical reference trajectory/market provides an independent demand-only coefficient.
    probe_rep, probe_rival = .65, -.45
    probe_coefficients = []
    for stage in range(2):
        coefficient = trainer._get_wom_marginal_value(stage, probe_rep, 1., wom_o=probe_rival,
                                                      return_breakdown=True, refresh=True)
        price = greedy[stage].avg_price if greedy[stage].avg_price > 1e-9 else c.P_MIN
        probability = np.clip(1. / (1. + math.exp(c.DELTA * (c.BETA_1 * (c.P_O - price) * 2 +
                                                             c.BETA_2 * (probe_rival - probe_rep)))), .01, .99)
        expected = (trainer._get_bass_un(stage+1).sum() * c.GAMMA * c.DELTA * c.BETA_2 *
                    probability * (1. - probability) * (price * 2. - c.C_A) * c.DAYS_PER_STAGE)
        assert expected > 0
        near(coefficient.demand_marginal_discounted, expected if linear else 0.)
        near(coefficient.base_marginal, 0.)
        near(coefficient.scaled_total, expected if linear else 0.)
        probe_coefficients.append(coefficient.scaled_total)
    near(trainer._get_wom_marginal_value(2, 0., 1., refresh=True), 0.)
    with patch.object(trainer, "_new_demand_model_at_stage", return_value=SimpleNamespace(UN=np.zeros_like(market))):
        near(trainer._get_wom_marginal_value(0, 0., 0., refresh=True), 0.)

    records = trainer._forward_pass(settings, use_vf=True, label="micro_train")
    assert len(records) == 3 and records[0].fleet_size >= 1
    assert records[0].wom_marginal_value == records[2].wom_marginal_value == 0.
    assert (records[1].wom_marginal_value > 0) == (linear)
    total = 0.
    for i, row in enumerate(records):
        total += row.objective
        near(row.operating_profit_before_lease - row.total_lease_cost, row.objective)
        near(row.lease_draw, max(0., row.total_lease_cost - row.cash_before))
        near(row.interest_paid, 0.)
        near(row.cash_after - row.outstanding_principal_after, total)
        near(row.wom_post, (1 - c.WOM_DECAY_RATE) * row.wom_pre +
             (c.LAMBDA_1 * row.total_served - c.LAMBDA_2 * row.total_unmet) / row.kappa)
        near(row.wom_o_post, (1 - c.WOM_DECAY_RATE) * row.wom_o_pre +
             c.LAMBDA_O * (row.comp_demand_total + row.total_unmet) / row.kappa)
        if i:
            near(row.wom_pre, records[i-1].wom_post)
            near(row.budget, records[i-1].budget + records[i-1].objective)
    assert any(abs(r.wom_post) > 0 for r in records)
    near(trainer._compute_total_profit(records), total)

    trainer._remember_best_policy(records, 1, "train")
    # A failed endpoint pair leaves both the coefficient and the curve intact.
    a_points = set(trainer.rollout_targets[0][0]["samples"])
    assert len(a_points) >= 3
    a_q1 = copy.deepcopy(trainer.rollout_targets[0][0])
    a_slopes = list(trainer.family_vfs[0].fleet_vfs[0].slopes)
    family_before = pickle.dumps((trainer.family_vfs[0], trainer.rollout_targets[0]))
    rejected = trainer._frozen_rollout_sampler("failed_q1_pair")
    rejected._rollout_stage_sample = lambda **kwargs: None
    failed = trainer._backward_update(records, iteration=1, stage_indices=[0], frozen_sampler=rejected)
    assert failed["failures"] and not failed["applied_stages"]
    assert pickle.dumps((trainer.family_vfs[0], trainer.rollout_targets[0])) == family_before
    near(trainer._get_wom_marginal_value(0, 0., 0.), 0.)
    # The first successful paired update may now activate Q1 even before B.
    early = trainer._backward_update(records, iteration=1, stage_indices=[0])
    assert early["applied_stages"] == [0]
    paired_q1 = trainer.rollout_targets[0][0]
    assert a_points.difference(paired_q1["sample_points"])
    mu_first = paired_q1["context"]["sample_wom_coefficient"]
    assert (mu_first > 0) == linear
    near(trainer._get_wom_marginal_value(0, 0., 0.), mu_first)
    if linear:
        rebase = paired_q1["q1_coefficient_rebase"]
        near(rebase["old_mu"], 0.)
        near(rebase["new_mu"], mu_first)
        assert set(rebase["source_points"]) == a_points
        for f in a_points.difference(paired_q1["sample_points"]):
            assert paired_q1["q1_reputation_anchors"][f] == a_q1["q1_reputation_anchors"][f]
        for k, delta in enumerate(rebase["slope_adjustments"]):
            if k != paired_q1["segment"]:
                near(paired_q1["assigned_slopes"][k], a_slopes[k] + delta)
        verify_q1_rebase_hand_calculation(trainer, c)
    for sample in paired_q1["samples"].values():
        reward = mu_first * (sample["wom_post"] - (1. - c.WOM_DECAY_RATE)*records[0].wom_pre)
        near(sample["current_wom_reward"], reward)
        near(sample["vf_continuation_value"], sample["continuation_value"] - reward/c.GAMMA)
    trainer._bootstrap_all_vfs_by_rollout(records, use_vf_policy=True, round_label="B")
    first_b = trainer.rollout_targets[0][0]
    mu_b = first_b["context"]["sample_wom_coefficient"]
    assert (mu_b > 0.) == linear
    for sample in first_b["samples"].values():
        reward = sample["current_wom_reward"]
        delta = sample["wom_post"] - (1.-c.WOM_DECAY_RATE)*records[0].wom_pre
        near(reward, mu_b * delta)
        near(sample["vf_continuation_value"], sample["continuation_value"] - reward/c.GAMMA)
    after_b = trainer._forward_pass(settings, use_vf=True, label="paired_q1")
    q1 = after_b[0]
    near(q1.wom_marginal_value, mu_b)
    near(q1.proxy_objective, q1.objective + c.GAMMA * trainer.family_vfs[0].evaluate(q1.fleet_size, q1.wom_pre)
         + mu_b * (q1.wom_post - (1.-c.WOM_DECAY_RATE)*q1.wom_pre))
    near(after_b[-1].wom_marginal_value, 0.)
    if linear:
        # Restore the disk snapshot in isolation, including the active coefficient
        # and data required by the next residual refresh. No further solve is needed.
        snapshot = trainer._frozen_rollout_sampler("checkpoint_probe")
        snapshot.file_prefix, snapshot._best_policy = "paired_q1", None
        assert snapshot._remember_best_policy(after_b, 2, "train")
        with (scratch / "paired_q1_best_policy.pkl").open("rb") as stream:
            snapshot._best_policy = pickle.load(stream)
        snapshot.rollout_targets[0] = {}
        before_restore = calls.copy()
        restored = snapshot._restore_best_policy()
        near(restored[0].wom_marginal_value, mu_b)
        near(snapshot._get_wom_marginal_value(0, 0., 0.), mu_b)
        assert snapshot.rollout_targets[0][0]["q1_update_history"] == first_b["q1_update_history"]
        assert before_restore == calls
    assert trainer._active_bins_ready(records)
    b_modes = {str(k): v["policy_mode"] for k, v in trainer.rollout_targets[1].items()}
    if indexed:
        assert "shared_base" in b_modes.values()
    else:
        assert list(b_modes.values()) == ["downstream_vf"]
    diag = trainer._backward_update(records, iteration=3, stage_indices=[0, 1])
    assert diag["applied_stages"] == [0, 1]
    observed_rewards = [[], []]
    for stage in range(2):
        active = trainer.family_vfs[stage].get_wom_bin(records[stage].wom_pre)
        target = trainer.rollout_targets[stage][active]
        if not linear:
            assert not target.get("wom_breakdown") or target["wom_breakdown"].scaled_total == 0.
        if stage == 0:
            mu_local = target["context"]["sample_wom_coefficient"]
            assert (mu_local > 0.) == linear
            near(trainer._get_wom_marginal_value(0, 0., 0.), mu_local)
        for sample in target["samples"].values():
            rows = sample["stage_rows"]
            continuation = sum(c.GAMMA**i * r["profit"] for i, r in enumerate(rows))
            near(sample["continuation_value"], continuation)
            reward = sample["current_wom_reward"]
            near(sample["vf_continuation_value"], continuation - reward / c.GAMMA)
            near(sample["current_profit"] + c.GAMMA * sample["vf_continuation_value"] + reward,
                 sample["full_rollout_value"])
            if stage == 0:
                delta = sample["wom_post"] - (1.-c.WOM_DECAY_RATE)*records[0].wom_pre
                near(reward, mu_local * delta)
            observed_rewards[stage].append(reward)
            for r in rows:
                if not linear or r["stage"] == 2:
                    near(r["wom_marginal_value"], 0.)
    assert all(any(abs(r) > 1e-7 for r in batch) == linear for batch in observed_rewards)
    extra = verify_updates(trainer, records, indexed, linear, c)
    with (scratch / "micro_best_policy.pkl").open("rb") as stream:
        saved = pickle.load(stream)
    near(saved["total_profit"], total)
    prior = calls.copy()
    assert len(trainer._restore_best_policy()) == 3
    assert calls == prior
    for field, wrong in [("vfa_variant", a) for a in [None, *ARMS] if a != arm] + [
        ("vfa_version", None), ("vfa_version", "shared_rollout_v2_20261203"),
        ("financing", {}), ("wom_feedback_enabled", False)]:
        trainer._best_policy = dict(saved)
        if wrong is None:
            trainer._best_policy.pop(field)
        else:
            trainer._best_policy[field] = wrong
        try:
            trainer._restore_best_policy()
        except ValueError:
            continue
        raise AssertionError(f"Checkpoint {field}={wrong} accepted in {arm}")
    lifecycle = ADPTrainer(TSEN(tau), DemandModel({"tau": tau, "M": market}),
                           output_dir=str(scratch), credit_limit=100000., file_prefix="cycle")
    lifecycle.greedy_init()
    lifecycle.train()
    stop = lifecycle.training_stop_diagnostic
    assert stop["iteration"] >= 4 and stop["reason"] in ("profit_plateau", "declining_plateau"), stop
    assert stop["active_bins_ready"] and stop["rotation_complete"] and not stop["bellman_convergence_claimed"]
    results = lifecycle.evaluate()
    assert len(results) == 3
    selected = lifecycle.final_policy_selection["selected_total_profit"]
    near(selected, sum(r.objective for r in results))
    assert all(log.total_profit <= selected+1e-4 for log in lifecycle.iteration_logs if log.phase_label == "train")
    assert calls["LP"] == 0 and calls["MILP"] > 10
    return {"arm": arm, "greedy_trajectories": [[r.fleet_size, r.avg_price, r.wom_post, r.objective]
                                                  for r in greedy], "A_shared_curve": [x[0] for x in a_shapes],
            "second_quarter_edges": indexed_edges, "probe_demand_component": probe_coefficients[1],
            "q1_probe_demand_component": probe_coefficients[0], "q1_paired_B_coefficient": mu_b,
            "q1_first_local_coefficient": mu_first,
            "forward_coefficients": [r.wom_marginal_value for r in records],
            "forward_coefficients_after_B": [r.wom_marginal_value for r in after_b],
            "local_q1_rewards": observed_rewards[0], "local_q2_rewards": observed_rewards[1],
            "three_quarter_profit": total, "calls": calls, "B_modes_q2": b_modes, "stop": stop,
            "real_micro_lifecycle_profit": selected, "probes": extra}


def verify_q1_rebase_hand_calculation(trainer, c):
    """Use the production commit path to check both unvisited segments and earlier smoothing."""
    from adp_trainer import WOMMarginalBreakdown
    from value_function import FamilyPWLValueFunction, PiecewiseLinearVF

    def independent_case(points):
        probe = trainer._frozen_rollout_sampler("synthetic")
        vf = PiecewiseLinearVF(points, [0.]*(len(points)-1), alpha_init=1.)
        vf.visit_counts = [0]*vf.n_segments  # A increments to 1; first local step is then 1/2.
        probe.family_vfs[0] = FamilyPWLValueFunction([], [vf])
        probe.rollout_targets[0] = {}
        return probe, vf

    def commit(probe, vf, label, mu, observations, slopes, segment=None):
        full = segment is None
        coef = WOMMarginalBreakdown(stage=0, omega=0, scaled_total=mu)
        samples = {f: {"continuation_value": g, "wom_post": delta,
                       "vf_continuation_value": g - mu*delta/c.GAMMA,
                       "current_wom_reward": mu*delta} for f, (g, delta) in observations.items()}
        target = {**c.vfa_model_profile(), "kind": "full_grid_rollout" if full else "local_full_rollout",
                  "policy_mode": "greedy" if label=="A" else "downstream_vf",
                  "wom_breakdown": coef, "slopes": slopes, "breakpoints": list(vf.breakpoints),
                  "samples": samples, "sample_points": sorted(samples),
                  "context": {"wom": 0., "policy_version": label, "operating_fleet": 1}}
        if not full:
            target.update(segment=segment, updated_mask=[i==segment for i in range(len(slopes))],
                          raw_target_slope=slopes[segment])
        return probe._commit_rollout(0, target)

    # g has slope .02 on [1,2] and .07 on [2,4]. Concavity holds at both
    # coefficients, so a switch by gamma*100 changes residual slopes by -2 and -7.
    probe, vf = independent_case([1., 2., 4.])
    commit(probe, vf, "A", 0., {1:(500.,.02), 2:(800.,.04), 4:(1200.,.18)}, [300.,200.])
    previous = copy.deepcopy(probe.rollout_targets[0][0]["q1_reputation_anchors"])
    diag, = commit(probe, vf, "local1", c.GAMMA*100., {1:(550.,.06), 2:(900.,.08)},
                   [348., 200.], segment=0)
    near(diag["mixed_before"], 298.)
    near(vf.slopes[1], 193.)
    assert probe.rollout_targets[0][0]["q1_reputation_anchors"][4] == previous[4]

    # A's contribution was retained with weight 1/2 when local1 committed.
    # Valuing the *latest* endpoints at mu=2 and adding their full change
    # would move the slope to -15/gamma. Revaluing the actual history gives -10/gamma.
    probe, vf = independent_case([1.,2.])
    commit(probe, vf, "A", 0., {1:(0.,0.), 2:(0.,0.)}, [0.])
    commit(probe, vf, "local1", 1., {1:(0.,0.), 2:(0.,10.)}, [-10./c.GAMMA], segment=0)
    near(vf.slopes[0], -5./c.GAMMA)
    diag, = commit(probe, vf, "local2", 2., {1:(0.,0.), 2:(0.,10.)}, [-20./c.GAMMA], segment=0)
    near(diag["mixed_before"], -10./c.GAMMA)
    near(vf.slopes[0], -(2./3.*10.+1./3.*20.)/c.GAMMA)


def verify_updates(trainer, records, indexed, linear, c):
    """Stress a known interior knot and, if indexed, force entry in two additional bins.

    These synthetic states and the controlled positive price-of-reputation contrast
    are isolated from the separate end-to-end lifecycle. Endpoint returns and the
    final fixed-fleet objective use the actual micro MILP.
    """
    from model import StageOptimizer
    from value_function import PiecewiseLinearVF
    records = copy.deepcopy(records)
    records[0].fleet_size = records[1].fleet_size = 1
    family, targets = trainer.family_vfs[1], trainer.rollout_targets[1]
    trainer._knot_visits = {}
    family.fleet_vfs[:] = [
        PiecewiseLinearVF([0., 1., 2.], [100.+i*2., 50.+i]) for i in range(family.n_bins)]
    if indexed:
        edges = family.wom_bin_edges
        edge = edges[3]
        half = (edge-edges[2])*c.WOM_BOUNDARY_BLEND_FRACTION
        assert family.active_weights(edge-half) == {3: 1.}
        assert family.active_weights(edge+half) == {4: 1.}
        for weight in family.active_weights(edge).values():
            near(weight, .5)
        records[1].wom_pre = edge-half/2
        weights = {3: .75, 4: .25}
        # Probe previously unseen bins, then a boundary with only the nominal bin ready.
        for i in weights:
            targets[i] = {**c.vfa_model_profile(), "policy_mode": "shared_base",
                          "own_support": [], "samples": {}, "wom_breakdown": None}
        targets[3]["policy_mode"] = "downstream_vf"
        assert not trainer._active_bins_ready(records)
        targets[3]["policy_mode"] = "shared_base"
    else:
        weights = {0: 1.}
    for i, w in weights.items():
        near(family.active_weights(records[1].wom_pre)[i], w)
    first = next(iter(weights))
    def frozen_state():
        return pickle.dumps((family, targets, trainer._knot_visits))
    before = frozen_state()
    sampler = trainer._frozen_rollout_sampler("partial_pair")
    solve = sampler._rollout_stage_sample
    sampler._rollout_stage_sample = lambda **kwargs: (
        solve(**kwargs) if kwargs["candidate_fleet"] == 0 else None)
    failed = trainer._backward_update(records, iteration=4, stage_indices=[1], frozen_sampler=sampler)
    assert not failed["applied_stages"] and failed["failures"] and frozen_state() == before
    knot_sides = []
    for j in range(2):
        old = copy.deepcopy(family.fleet_vfs)
        diag = trainer._backward_update(records, iteration=5+j, stage_indices=[1])
        assert diag["applied_stages"] == [1] and diag["attempted_rollouts"] == 2, diag
        assert len(diag["updates"]) == len(weights)
        assert trainer._active_bins_ready(records)
        knot_sides.append(targets[first]["sample_points"])
        mixed = sum(w*old[i].slopes[j] for i,w in weights.items())
        norm2 = sum(w*w for w in weights.values())
        slope = targets[first]["raw_target_slope"]
        for i, v in enumerate(family.fleet_vfs):
            if i not in weights:
                assert v.slopes == old[i].slopes and v.visit_counts == old[i].visit_counts
                continue
            t = targets[i]
            assert t["segment"] == j and t["policy_mode"] == "downstream_vf"
            assert v.visit_counts[j] == old[i].visit_counts[j]+1
            near(t["assigned_slopes"][j], old[i].slopes[j]+weights[i]*(slope-mixed)/norm2)
            for sample in t["samples"].values():
                near(sample["vf_continuation_value"], sample["continuation_value"]-
                     sample["current_wom_reward"]/c.GAMMA)
        near(sum(w*targets[i]["assigned_slopes"][j] for i,w in weights.items()), slope)
    assert knot_sides == [[0,1],[1,2]]
    outcome = {"controlled_knot_sides": knot_sides, "entry_weights": weights,
               "failed_pair_unchanged": True, "controlled_cross_component": 0.}
    if not indexed:
        return outcome
    assert len(targets[3]["own_support"]) == 2 and not targets[4]["own_support"]
    assert not trainer._comparable_pair(1,3,1.)
    # A second independent entry from the far side establishes comparability.
    records[1].wom_pre = edge+2*half
    assert trainer._backward_update(records, iteration=7, stage_indices=[1])["applied_stages"] == [1]
    assert trainer._comparable_pair(1,3,1.) and not trainer._comparable_pair(1,3,1.5)
    # Prescribe a positive difference to isolate activation from realized profit.
    family.fleet_vfs[3].slopes[:] = [100., 60.]
    family.fleet_vfs[4].slopes[:] = [200., 70.]
    records[1].wom_pre = edge-half/2
    expected = .75*100./(trainer._get_wom_centers(edges)[4]-trainer._get_wom_centers(edges)[3])
    fresh = trainer._fresh_wom_breakdown(records, 1)
    near(fresh.base_marginal, expected if linear else 0.)
    assert fresh.adjacent_bins_ready == linear
    near(fresh.scaled_total, c.WOM_MARGINAL_SCALE*(fresh.demand_marginal_discounted+c.GAMMA*fresh.base_marginal))
    assert trainer._backward_update(records, iteration=8, stage_indices=[1])["applied_stages"] == [1]
    fixed_coef = trainer._get_wom_marginal_value(1, records[1].wom_pre, 1., records[1].wom_o_pre)
    near(fixed_coef, fresh.scaled_total)
    near(sum(w*targets[i]["wom_breakdown"].base_marginal for i,w in weights.items()), fresh.base_marginal)
    near(targets[4]["wom_breakdown"].base_marginal, 0.)
    for i in weights:
        near(targets[i]["sample_wom_breakdown"].base_marginal, fresh.base_marginal)
        near(targets[i]["context"]["sample_wom_coefficient"], fixed_coef)
        for sample in targets[i]["samples"].values():
            near(sample["vf_continuation_value"]*c.GAMMA + sample["current_wom_reward"],
                 sample["continuation_value"]*c.GAMMA)
    op = StageOptimizer(trainer.tsen, stage=1, initial_budget=100000., time_limit=5, mip_gap_override=0)
    r = op.solve(trainer._get_bass_un(1), wom=records[1].wom_pre, wom_o=records[1].wom_o_pre,
                 fixed_fleet=1, stage_vf=family, gamma=c.GAMMA, wom_marginal_value=fixed_coef)
    increment = r["wom_post"]-(1.-c.WOM_DECAY_RATE)*records[1].wom_pre
    expected_vf = sum(w*family.fleet_vfs[i].evaluate(1.) for i,w in weights.items())
    near(r["objective"]-r["current_profit"], c.GAMMA*expected_vf+fixed_coef*increment)
    outcome.update(controlled_cross_component=fresh.base_marginal,
                   controlled_cross_reward_in_milp=c.GAMMA*fresh.base_marginal*increment,
                   independent_entries_required=True)
    if linear:
        assert abs(outcome["controlled_cross_reward_in_milp"]) > 1e-6
    return outcome


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O for verification")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=HERE.parent / "engine")
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--child", choices=ARMS)
    parser.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    if args.child:
        report = verify_child(args.child, args.engine, args.scratch)
        (args.scratch / "out.json").write_text(json.dumps(report), encoding="utf-8")
        return
    def hashes():
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(args.engine.glob("*.py"))}
    tested_hashes = hashes()
    assert {"config.py","adp_trainer.py","model.py","value_function.py"} <= set(tested_hashes)
    arms = []
    for arm in ARMS:
        with tempfile.TemporaryDirectory(prefix="vfa_micro_", dir=HERE) as temporary:
            path = Path(temporary)
            env = {k: v for k, v in os.environ.items() if not k.startswith(("ADP_", "AEV_"))}
            env.update(ADP_GUROBI_THREADS="1", ADP_WOM_FEEDBACK_ENABLED="1", AEV_VFA_VARIANT=arm,
                       P_O="10", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
            child = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                                    "--engine", str(args.engine.resolve()), "--child", arm,
                                    "--scratch", str(path)], cwd=path, env=env, capture_output=True,
                                   text=True, encoding="utf-8", timeout=100)
            if child.returncode != 0:
                raise RuntimeError(f"{arm}\n{child.stdout[-2000:]}\n{child.stderr}")
            arms.append(json.loads((path / "out.json").read_text(encoding="utf-8")))
    for arm in arms[1:]:
        assert arm["greedy_trajectories"] == arms[0]["greedy_trajectories"]
        assert arm["A_shared_curve"] == arms[0]["A_shared_curve"]
    assert arms[3]["second_quarter_edges"] == arms[1]["second_quarter_edges"]
    near(arms[3]["probe_demand_component"], arms[2]["probe_demand_component"])
    assert hashes() == tested_hashes, "Engine modified during validation"
    evidence = {"end_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "status": "passed",
                "control_source": str(ARCHIVE), "engine": str(args.engine.resolve()), "arms": arms,
                "test_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "tested_engine_sha256": tested_hashes}
    if args.receipt:
        with args.receipt.open("x", encoding="utf-8") as stream:
            json.dump(evidence, stream, ensure_ascii=False, indent=2)
    print("Greedy and four VFA variants passed micro validation.")


if __name__ == "__main__":
    main()
