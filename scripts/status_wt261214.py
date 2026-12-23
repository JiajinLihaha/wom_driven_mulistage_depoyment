"""Point-in-time read-only experiment 5 status. No training imports or process control."""
import collections
import datetime as dt
import json
from pathlib import Path
import time

from audit_wt261214 import audit, BATCH, BASE, NEW, CASES


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "ParaTestResult" / BATCH
CONTROL = SOURCE / "dispatch"


def read(path):
    for attempt in range(4):
        try:
            return json.loads(path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return {}
        except (PermissionError, json.JSONDecodeError):
            if attempt == 3:
                raise
            time.sleep(.2)


def snapshot(sid):
    folder = SOURCE / sid
    launch, end = (read(CONTROL / f"{sid}_{tag}.json") for tag in ("launch", "exit"))
    if not launch and not end and not folder.exists():
        return dict(status="not_started")
    state, raw, done, run = (read(folder / file) for file in
        ("run_state.json", "run_stage_records.json", "completion.json", "run_manifest.json"))
    rounds = [row["iteration"] for row in raw.get("forwards", []) if row["phase_label"] == "train"
              and [x["stage"] for x in row["stage_records"]] == list(range(12))]
    info = dict(status=state.get("status","starting"), phase=state.get("phase"),
                updated_utc=state.get("updated_at_utc"), complete_rounds=len(rounds),
                completion_receipt=bool(done), successful_exit=end.get("ok"))
    if end.get("ok") is False:
        info.update(status="failed", error=end.get("error"))
    if run:
        c = run["configuration"]
        info["configuration_ok"] = (run["batch_id"] == "local_threshold4_" + BATCH
            and run["scenario"]["id"] == sid and c["ADP_CREDIT_LIMIT"] == CASES[sid]["credit_yuan"]
            and c["P_O"] == 10 and c["LAMBDA_1"] == CASES[sid]["lambda_1"]
            and c["LAMBDA_2"] == CASES[sid]["lambda_2"])
    calls = folder / "solve_calls.jsonl"
    if calls.is_file():
        counts = collections.Counter()
        with calls.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                event = json.loads(line)
                kind = event["event"]
                if kind == "no_result" and event.get("budget_precheck_would_skip"):
                    kind = "budget_skip"
                elif kind == "returned_result":
                    kind = event.get("quality",{}).get("status",kind)
                counts[kind] += 1
                info["last_solver_event_utc"] = event["at_utc"]
        info["calls"] = counts
    log = CONTROL / (sid + ".log")
    if log.is_file():
        lines = log.read_text(encoding="utf-8",errors="replace").splitlines()
        info["last_log"] = next((s[:115] for s in reversed(lines) if s.strip()), "")
        info["errors"] = [s[:200] for s in lines if any(t in s for t in
            ("Traceback (most recent call last)", "PermissionError", "GurobiError", "RuntimeError:"))][-3:]
    return info


def main():
    batch_end = read(SOURCE / "batch_exit.json")
    progress = {}
    for sid in NEW:
        try:
            progress[sid] = snapshot(sid)
        except (OSError, ValueError, KeyError) as exc:
            progress[sid] = dict(status="read_error", detail=str(exc))
    print(json.dumps(dict(at=dt.datetime.now().astimezone().isoformat(), batch=BATCH,
        batch_success=batch_end.get("all_completed"), progress=progress), ensure_ascii=False, indent=2))
    completed = [s for s in NEW if progress[s].get("successful_exit") is True]
    ids = sorted([BASE, *completed])
    if len(completed)==4 and not batch_end:
        print("Waiting for the batch receipt.")
        return
    records = audit(ROOT,ids)["scenarios"]
    for sid, r in records.items():
        print(sid, "verified", "profit_wan=%.4f" % (r["actual_profit_yuan"]/10000),
              "draw_wan=%.4f" % (r["credit_draw_yuan"]/10000), "source_round", r["selected_iteration"])
    archive = read(ROOT / "Latest_Result/experiments_5/provenance/release_manifest.json")
    print("published_batch",archive.get("batch"))


if __name__ == "__main__":
    main()
