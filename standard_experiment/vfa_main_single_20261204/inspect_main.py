"""Verify the archived G5 reference from before Eq. (15g). Never runs a solver."""
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified(path, fingerprint):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != fingerprint:
            raise ValueError(f"Archived file changed: {path}")
    return path


def inspect():
    here = Path(__file__).resolve().parent
    main = read(here / "main_experiment.json")
    archive = here.parents[1] / main["archive"]
    group = archive / main["run"]
    batch = read(verified(archive / "batch_manifest.json", main["archive_manifest_sha256"]))
    for rel, sha in batch["frozen_sha256"].items():
        verified(archive / rel, sha)
    audited = read(verified(archive / main["audit_file"], main["audit_sha256"]))
    for rel, sha in audited["files_sha256"].items():
        verified(group / rel, sha)
    manifest = read(verified(group / "run_manifest.json", batch["run_manifest_sha256"][main["run"]]))
    cfg = manifest["configuration"]
    if [cfg["LAMBDA_1"], cfg["LAMBDA_2"]] != main["archive_feedback_coefficients"]:
        raise ValueError("The archived service feedback coefficients do not match the reference")
    if not (main["method"] == cfg["VFA_VARIANT"] == manifest["vfa_variant"] == audited["variant"] == "single_demand"
            and cfg["WOM_FEEDBACK_ENABLED"] and cfg["VFA_LINEAR"] and not cfg["VFA_INDEXED"]
            and not cfg["VF_LAZY_BIN_INIT"] and cfg["LOAN_ANNUAL_INTEREST_RATE"] == 0
            and audited["status"] == "verified" and audited["max_cross_bin_component"] == 0):
        raise ValueError("The archive does not match the declared main method")
    n = cfg["N_STAGES"]
    if audited["selected_architecture_curve_counts_by_quarter"] != [1] * (n - 1) + [0]:
        raise ValueError("Unexpected number of fleet curves")
    raw = read(group / "run_stage_records.json")
    selected = raw["final_selected"]
    total = sum(r["objective"] for r in selected)
    if ([r["stage"] for r in selected] != list(range(n)) or
            any(not math.isclose(total, val, abs_tol=.01, rel_tol=0)
                for val in (raw["selection"]["selected_total_profit"], audited["profit_yuan"]))):
        raise ValueError("Selected trajectory does not reconcile with its reported total")
    return dict(method=main["method"], result_directory=str(group), scenario=manifest["scenario"]["name"],
                designation=main["designation"],
                archive_enforces_regional_day_balance=main["archive_enforces_regional_day_balance"],
                current_model_requires_regional_day_balance=main["current_model_requires_regional_day_balance"],
                archived_feedback_coefficients=main["archive_feedback_coefficients"],
                current_feedback_coefficients=main["current_feedback_coefficients"],
                fleet_curves_by_quarter=audited["selected_architecture_curve_counts_by_quarter"],
                wom_feedback=True, wom_indexed_curves=False, linear_term="next_stage_demand",
                positive_demand_term_quarters=[r["stage"] + 1 for r in selected if r["wom_demand_marginal"] > 0],
                standalone_lp_entries=audited["ledger"]["entries_by_kind"].get("LP", 0),
                credit_limit_yuan=cfg["ADP_CREDIT_LIMIT"], competitor_price=cfg["P_O"],
                demand_total=batch["demand_total"], demand_file=str(archive / "c/data/real_data.npz"),
                selected_iteration=raw["selection"]["selected_iteration"], actual_profit_yuan=total)


if __name__ == "__main__":
    print(json.dumps(inspect(), ensure_ascii=False, indent=2))
