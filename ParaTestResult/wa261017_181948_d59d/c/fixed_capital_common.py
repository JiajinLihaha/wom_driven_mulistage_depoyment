"""File and validation helpers for isolated fixed-fleet experiments; no solver imports."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid


def fs_path(path):
    value = os.fspath(path)
    if os.name == "nt" and not value.startswith("\\\\?\\"):
        value = os.path.abspath(value)
        value = "\\\\?\\UNC\\" + value[2:] if value.startswith("\\\\") else "\\\\?\\" + value
    return Path(value)


def read_json(path, default=None):
    try:
        return json.loads(fs_path(path).read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return default


def atomic_replace(temporary, target):
    deadline = time.monotonic() + 5.0
    delay = .05
    while True:
        try:
            os.replace(fs_path(temporary), fs_path(target))
            return
        except OSError as error:
            remaining = deadline - time.monotonic()
            if getattr(error, "winerror", None) not in (5, 32, 33) or remaining <= 0:
                error.add_note(f"Staged output retained at {temporary}")
                raise
            time.sleep(min(delay, remaining))
            delay = min(.5, 2 * delay)


def temporary_path(path):
    target = fs_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target.parent / f".t{os.getpid()}_{uuid.uuid4().hex[:12]}.tmp"


def write_json(path, value):
    temporary = temporary_path(path)
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    atomic_replace(temporary, path)


def write_csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or (list(rows[0]) if rows else [])
    temporary = temporary_path(path)
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    atomic_replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with fs_path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ExperimentLock:
    def __init__(self, path):
        self.path, self.handle = Path(path), None

    def __enter__(self):
        fs_path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.handle = fs_path(self.path).open("a+b")
        if self.handle.seek(0, 2) == 0:
            self.handle.write(b"0")
            self.handle.flush()
        self.handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.handle.close()
            self.handle = None
            raise RuntimeError(f"Experiment is already active: {self.path}") from None
        return self

    def __exit__(self, *args):
        if self.handle:
            self.handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle, fcntl.LOCK_UN)
            self.handle.close()
            self.handle = None


def finite(value, label):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite {label}")
    return value


def close(actual, expected, label):
    actual, expected = finite(actual, label), finite(expected, label)
    if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-3):
        raise ValueError(f"{label} mismatch: {actual} != {expected}")


def verify_model_profile(actual, expected):
    """Require an exact ablation identity when the experiment declares one."""
    if "wom_feedback_enabled" not in expected and "model_variant" not in expected:
        return
    enabled = expected.get("wom_feedback_enabled")
    variant = "wom_feedback_on_v1" if enabled is True else "wom_feedback_off_v1"
    if not isinstance(enabled, bool) or expected.get("model_variant") != variant:
        raise ValueError("Invalid frozen WOM model identity")
    if type(actual.get("wom_feedback_enabled")) is not bool or any(
        actual.get(key) != expected[key] for key in ("wom_feedback_enabled", "model_variant")
    ):
        raise ValueError("WOM model identity differs from the frozen experiment")


def verify_candidate_summary(summary, expected, *, fleet=None, credit_limit=None):
    """Accept only a complete same-experiment trajectory with independent cash reconciliation."""
    if summary.get("status_tag") != "completed_feasible" or summary.get("feasible") is not True:
        raise ValueError("Candidate has no complete feasible trajectory")
    if summary.get("provenance") != expected:
        raise ValueError("Candidate provenance differs from frozen experiment")
    verify_model_profile(summary, expected)
    n = int(expected.get("n_stages", 12))
    rows = summary.get("stage_metrics", [])
    if len(rows) != n or [row.get("stage") for row in rows] != list(range(1, n + 1)):
        raise ValueError("Candidate quarters incomplete, repeated, or unordered")
    fleet = int(summary["fixed_fleet"] if fleet is None else fleet)
    credit = finite(summary["credit_limit"] if credit_limit is None else credit_limit, "credit")
    if int(summary["fixed_fleet"]) != fleet or credit <= 0:
        raise ValueError("Candidate F/credit invalid")
    close(summary["credit_limit"], credit, "credit")
    close(summary["p_o"], expected.get("p_o", 10), "p_o")
    finance = expected.get("financing_profile", {})
    rate = float(finance.get("loan_period_interest_rate", .0075))
    cash, remaining, principal, interest, profit = 0., credit, 0., 0., 0.
    for index, row in enumerate(rows):
        verify_model_profile(row, expected)
        if expected.get("wom_feedback_enabled") is False:
            for key in ("wom_pre", "wom_o_pre", "wom_post", "wom_o_post"):
                close(row[key], 0., "disabled " + key)
        if int(row["fleet"]) != fleet:
            raise ValueError("Fixed fleet changes across quarters")
        close(row["cash_before"], cash, "opening cash")
        close(row["remaining_credit_before"], remaining, "opening credit")
        close(row["outstanding_principal_before"], principal, "opening principal")
        close(row["budget_before"], cash + remaining, "upfront budget")
        lease = finite(row["total_lease_cost"], "lease")
        if lease > cash + remaining + 1e-3:
            raise ValueError("Upfront lease is unaffordable")
        lease_draw = max(lease - cash, 0.)
        close(row["lease_draw"], lease_draw, "lease drawing")
        this_interest = (principal + lease_draw) * rate
        close(row["interest_paid"], this_interest, "interest")
        current = finite(row["profit_before_interest"], "profit before interest") - this_interest
        close(row["current_profit"], current, "net profit")
        close(row["operating_profit_before_lease"], current + lease + this_interest, "operating profit")
        close(row["cash_after_lease"], cash + lease_draw - lease, "cash after lease")
        operating_draw = max(-(cash + lease_draw + current), 0.)
        close(row["operating_draw"], operating_draw, "end drawing")
        drawing = lease_draw + operating_draw
        close(row["credit_draw"], drawing, "total quarter drawing")
        cash += drawing + current
        remaining -= drawing
        principal += drawing
        if cash < -1e-3 or remaining < -1e-3:
            raise ValueError("Cash or undrawn credit becomes negative")
        close(row["cash_after"], cash, "closing cash")
        close(row["remaining_credit_after"], remaining, "closing credit")
        close(row["outstanding_principal_after"], principal, "closing principal")
        if index:
            close(row["wom_pre"], rows[index - 1]["wom_post"], "own WOM continuity")
            close(row["wom_o_pre"], rows[index - 1]["wom_o_post"], "rival WOM continuity")
        interest += this_interest
        profit += current
    close(summary["three_year_profit"], profit, "total profit")
    # Historical summaries retain their saved discounted metric. New experiments
    # authenticate the direct stage sum and do not require or calculate it.
    marker = expected.get("profit_reporting_version", expected.get("configuration", {}).get("PROFIT_REPORTING_VERSION"))
    if marker is not None and marker != "undiscounted_stage_sum_v1":
        raise ValueError(f"Unknown profit reporting version: {marker}")
    if marker is not None:
        if summary.get("profit_reporting_version") != marker:
            raise ValueError("Candidate profit reporting version differs from frozen experiment")
        if "discounted_profit" in summary:
            raise ValueError("Current candidate must not contain a discounted profit result")
    if marker is None:
        gamma = float(finance.get("gamma", .99))
        close(summary["discounted_profit"], sum(gamma ** i * row["current_profit"] for i, row in enumerate(rows)), "discounted profit")
    funding = summary["funding"]
    close(funding["total_draw"], principal, "cumulative drawing")
    close(funding["outstanding_principal"], principal, "final principal")
    close(funding["total_interest"], interest, "cumulative interest")
    close(funding["final_cash"], cash, "final cash")
    close(funding["final_remaining_credit"], remaining, "final credit")
    return True
