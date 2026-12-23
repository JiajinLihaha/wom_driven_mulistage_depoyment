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


SEARCH_PROTOCOL = "fixed_fleet_coarse50_middle10_top5_radius10_v1"
COARSE_STEP = 50
NEAR_FRACTION = .02
MIDDLE_STEP = 10
TOP_COUNT = 5
FINE_RADIUS = 10


def fixed_market_profile():
    """The break-even fraction describes operating feedback when enabled."""
    from config import LAMBDA_1, LAMBDA_2, wom_model_profile
    return {**wom_model_profile(), "lambda_1": LAMBDA_1, "lambda_2": LAMBDA_2,
            "operating_feedback_break_even_fraction": LAMBDA_2 / (LAMBDA_1 + LAMBDA_2)}


def fixed_market_tag():
    market = fixed_market_profile()
    prefix = "wom" if market["wom_feedback_enabled"] else "wom_off"
    return f"{prefix}{100 * market['operating_feedback_break_even_fraction']:g}"


def select_best(rows):
    valid = []
    for row in rows:
        try:
            profit = float(row["three_year_profit"])
            if row.get("feasible") is True and row.get("status_tag") == "completed_feasible" and math.isfinite(profit):
                valid.append(row)
        except (KeyError, TypeError, ValueError):
            continue
    return max(valid, key=lambda row: (float(row["three_year_profit"]), -int(row["fixed_fleet"]))) if valid else None


def initial_grid(max_fleet, step=COARSE_STEP):
    maximum, step = int(max_fleet), int(step)
    if maximum < 1 or step < 1:
        raise ValueError("Positive fleet bound and step required")
    return sorted({1, maximum, *range(step, maximum + 1, step)})


def refinement_grid(rows, max_fleet, near_fraction=NEAR_FRACTION, half_window=COARSE_STEP):
    maximum = int(max_fleet)
    points = sorted({int(row["fixed_fleet"]): row for row in rows}.values(), key=lambda row: int(row["fixed_fleet"]))
    best = select_best(points)
    target = {1, maximum}
    if best is None:
        target.update(range(1, min(maximum, 2 * int(half_window)) + 1))
    cutoff = None if best is None else float(best["three_year_profit"]) - abs(float(best["three_year_profit"])) * near_fraction

    def profit(row):
        return float(row["three_year_profit"]) if select_best([row]) is not None else None

    def add_interval(left, right):
        target.update(range(max(1, int(left)), min(maximum, int(right)) + 1))

    for index, row in enumerate(points):
        fleet = int(row["fixed_fleet"])
        left = int(points[index - 1]["fixed_fleet"]) if index else 1
        right = int(points[index + 1]["fixed_fleet"]) if index + 1 < len(points) else maximum
        value = profit(row)
        adjacent = [profit(points[j]) for j in (index - 1, index + 1) if 0 <= j < len(points)]
        peak = value is not None and all(other is None or value >= other for other in adjacent)
        unknown = row.get("status_tag") in ("unresolved", "error", "unknown", "failed")
        if peak or unknown or (value is not None and value >= cutoff):
            add_interval(min(left, fleet - half_window), max(right, fleet + half_window))
        if index:
            previous = points[index - 1]
            if (profit(previous) is not None) != (value is not None):
                add_interval(int(previous["fixed_fleet"]), fleet)
    return sorted(target)


def middle_grid(window, step=MIDDLE_STEP):
    """Sample multiples of step and both endpoints of every consecutive region."""
    if step < 1:
        raise ValueError("Middle step must be positive")
    values = set(window)
    return sorted(f for f in values if f % step == 0 or f - 1 not in values or f + 1 not in values)


def ranked_centers(screened_rows, count=TOP_COUNT):
    """Rank only completed feasible coarse/middle candidates. Break ties towards smaller F."""
    if count < 1:
        raise ValueError("At least one center required")
    scores = {}
    for row in screened_rows:
        if select_best([row]) is not None:
            fleet = int(row["fixed_fleet"])
            score = float(row["three_year_profit"])
            if fleet in scores and scores[fleet] != score:
                raise ValueError("Conflicting scores for the same screened fleet")
            scores[fleet] = score
    return sorted(scores, key=lambda f: (-scores[f], f))[:count]


def fine_grid(centers, max_fleet, radius=FINE_RADIUS):
    """Return the union of clipped integer neighborhoods of the leading fleets."""
    if max_fleet < 1 or radius < 1:
        raise ValueError("Positive fleet bound and fine radius required")
    return sorted({n for f in centers for n in range(max(1, f-radius), min(max_fleet, f+radius)+1)})


def edge_grid(winner, evaluated, max_fleet, radius=FINE_RADIUS):
    """Extend around a winner only when an immediate in-domain neighbor is untested."""
    if winner is None:
        return []
    known = set(evaluated)
    if any(n not in known for n in (winner-1, winner+1) if 1 <= n <= max_fleet):
        return sorted(set(fine_grid([winner], max_fleet, radius)) - known)
    return []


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
    rate = float(finance["loan_period_interest_rate"])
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
