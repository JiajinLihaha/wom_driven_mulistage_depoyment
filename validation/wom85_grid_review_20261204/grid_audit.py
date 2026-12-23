"""Audit archived G5 calibration points and cost without importing the optimizer or running it."""
import ast
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / "ParaTestResult/vfs261203"
GROUP = ARCHIVE / "g5"
ENGINE = ROOT / "standard_experiment/vfa_shared_20261203/engine"


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def function_ast(p, name):
    node, = (n for n in ast.walk(ast.parse(p.read_text(encoding="utf-8-sig")))
             if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.dump(node, include_attributes=False)


def config_literal(path, key):
    for node in ast.parse(path.read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == key for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(key)


def summarize(calls):
    return dict(entries=len(calls), results=sum(t["event"] == "returned_result" for t in calls),
                opening_budget_prechecks_without_result=sum(t["event"] == "no_result" and t.get("budget_precheck_would_skip", False) for t in calls),
                statuses=dict(Counter(t["quality"]["status"] for t in calls if t["event"] == "returned_result")),
                call_wall_seconds=math.fsum(t["wall_seconds"] for t in calls),
                solver_runtime_seconds=math.fsum(t["quality"]["solve_time_sec"] for t in calls if t["event"] == "returned_result"))


def audit():
    batch, manifest = read(ARCHIVE / "batch_manifest.json"), read(GROUP / "run_manifest.json")
    cfg = manifest["configuration"]
    assert digest(GROUP / "run_manifest.json") == batch["run_manifest_sha256"]["g5"]
    assert cfg["VFA_VARIANT"] == "single_demand" and (cfg["LAMBDA_1"], cfg["LAMBDA_2"]) == (5, 15)
    for file in ("adp_trainer.py", "config.py", "model.py"):
        assert digest(ARCHIVE / "c" / file) == manifest["source_sha256"][file]
    grid_keys = ("ROLLOUT_STAGE0_FLEET_POINTS", "ROLLOUT_STAGE_MAX_FLEET", "ROLLOUT_STAGE_STEPS", "HARD_MAX_FLEET")
    assert all(config_literal(ENGINE / "config.py", key) == cfg[key] for key in grid_keys)
    for fn in ("_rollout_candidate_points", "_bootstrap_all_vfs_by_rollout"):
        assert function_ast(ARCHIVE / "c/adp_trainer.py", fn) == function_ast(ENGINE / "adp_trainer.py", fn)
    # Join start and end events before grouping so failed prechecks stay visible.
    ledger = [json.loads(s) for s in (GROUP / "solve_calls.jsonl").read_text(encoding="utf-8").splitlines()]
    started, terminals = {}, {}
    for x in ledger:
        target = started if x["event"] == "started" else terminals
        assert x["call_id"] not in target and x["kind"] == "MILP"
        target[x["call_id"]] = x
    assert set(started) == set(terminals)
    calls = [terminals[k] for k in sorted(terminals)]
    with (GROUP / "adp_rollout_all_stages.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    raw = read(GROUP / "run_stage_records.json")
    forward = {(r["phase_label"], r["iteration"]): r["stage_records"] for r in raw["forwards"]}
    elapsed = read(GROUP / "run_state.json")["elapsed_seconds"]
    actual_phases = {}
    grouped = defaultdict(list)
    for call in calls:
        grouped[call["phase"]].append(call)
    for phase, group in grouped.items():
        actual_phases[phase] = summarize(group)
    abcalls = [t for t in calls if t["phase"] in ("bootstrap_A", "bootstrap_B")]
    all_ab = summarize(abcalls)
    grow = next(ast.literal_eval(n.value) for n in ast.walk(ast.parse((ARCHIVE / "c/model.py").read_text(encoding="utf-8")))
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MAX_DELTA_FLEET" for t in n.targets))
    evidence = dict(archive="ParaTestResult/vfs261203/g5", lambda_served=cfg["LAMBDA_1"], lambda_unmet=cfg["LAMBDA_2"],
                    regional_day_balance=False, status="Historical archived evidence only; no new-model performance test",
                    source_hashes={p.name:digest(p) for p in [GROUP/"solve_calls.jsonl", GROUP/"run_manifest.json", GROUP/"run_state.json",
                        GROUP/"adp_rollout_all_stages.csv", GROUP/"run_stage_records.json"]}, current_grid_matches_archive=True,
                    grid_settings={k:cfg[k] for k in grid_keys}, stage_count=cfg["N_STAGES"], workflow_elapsed_seconds=elapsed,
                    all_phases=actual_phases, all_calls=summarize(calls), full_grid_AB=all_ab,
                    AB_fraction_of_workflow_time=all_ab["call_wall_seconds"]/elapsed, phases={})
    for rnd, refkey in (("A",("greedy_init",0)), ("B",("train",2))):
        prof = forward[refkey]
        chains = defaultdict(list)
        for t in grouped["bootstrap_" + rnd]:
            if t["fixed_fleet"] is not None:
                key = (int(t["stage"]), int(t["fixed_fleet"]))
                assert key not in chains
            chains[key].append(t)
        results = {(int(r["stage_idx"]),int(r["candidate_fleet"])):r for r in rows if r["round"]==rnd}
        detail = []
        for z in range(cfg["N_STAGES"] - 1):
            ref = prof[z]
            fleet = ref["fleet_size"]
            prev = prof[z-1]["fleet_size"] if z else 0
            budget = ref["budget"]
            if z:
                s = cfg["ROLLOUT_STAGE_STEPS"][z]
                points = set(range(0, max(fleet,cfg["ROLLOUT_STAGE_MAX_FLEET"][z])+1, s)) | {fleet}
                points = {f for f in points if f<=cfg["HARD_MAX_FLEET"]}
            else:
                points = set(cfg["ROLLOUT_STAGE0_FLEET_POINTS"])
            if rnd=="B":
                points |= {fleet,prev}
            if z==0:
                points = {f for f in points if f>=cfg["MIN_INITIAL_FLEET"]}
            assert points == {f for zz,f in chains if zz==z}
            sampled = sorted(f for zz,f in results if zz==z)
            rejected = sorted(points - set(sampled))
            new = cfg["DAYS_PER_STAGE"]*cfg["C_LEASE_BASE"]
            renewal = new*cfg["LEASE_RENEWAL_RATE"]
            def rent(n):
                return min(n,prev)*renewal + max(0,n-prev)*new
            limit = (math.floor((budget + cfg["FLOOR_EPSILON"])/renewal) if budget < prev*renewal
                     else prev + math.floor((budget - prev*renewal + cfg["FLOOR_EPSILON"])/new))
            assert rent(limit)<=budget+cfg["FLOOR_EPSILON"]<rent(limit+1)
            assert rejected == sorted(f for f in points if f>limit)
            for f in sampled:
                chain = chains[(z,f)]
                assert [t["stage"] for t in chain] == list(range(z,cfg["N_STAGES"]))
                assert all(t["event"] == "returned_result" for t in chain)
                assert int(results[(z,f)]["reference_fleet"])==fleet
                assert abs(float(results[(z,f)]["reference_budget"])-budget)<1e-5
            for f in rejected:
                t, = chains[(z,f)]
                assert t["event"]=="no_result" and t["budget_precheck_would_skip"] and t["wall_seconds"]==0
            all_st = [t for f in points for t in chains[(z,f)]]
            selected = int(raw["final_selected"][z]["fleet_size"])
            trained = [r[z]["fleet_size"] for (tag,i),r in forward.items() if tag=="train"]
            over = sorted(f for f in sampled if f>prev+grow)
            detail.append(dict(quarter=z+1, reference_fleet=fleet, previous_fleet=prev,
                sampled_reference_fleet=fleet in sampled, train_range=[min(trained),max(trained)],
                final_selected_fleet=selected, final_fleet_bracket=[max((f for f in sampled if f<=selected),default=None),
                                                                   min((f for f in sampled if f>=selected),default=None)],
                entry_budget_yuan=budget, highest_opening_rent_payable_fleet=limit,
                free_decision_max_after_rent_and_growth=min(limit,prev+grow), grid=sorted(points), completed=sampled,
                rejected_by_rent_precheck=rejected, completed_above_free_growth_limit=over,
                above_free_growth_call_wall_seconds=sum(t["wall_seconds"] for f in over for t in chains[(z,f)]),
                accounting=summarize(all_st), highest_full_rollout_return_fleet=max(sampled,key=lambda f:float(results[z,f]["full_rollout_value"]))))
        evidence["phases"][rnd]=dict(candidate_count=len(chains),complete_trajectories=len(results),
             above_free_growth_complete_trajectories=sum(len(a["completed_above_free_growth_limit"]) for a in detail),
             stages=detail)
    return evidence


if __name__ == "__main__":
    (HERE / "grid_evidence.json").write_text(json.dumps(audit(), ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
