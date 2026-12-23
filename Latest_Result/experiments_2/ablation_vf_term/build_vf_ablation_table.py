"""Build the ablation comparison workbook from ../tables CSVs.

Sheet 'Table' holds formulas only; 'Quarterly', 'Runs' and 'Training' hold the source values.
Output: vf_ablation_table.xlsx (next to this script). Recalculate with LibreOffice/Excel afterwards.
"""
import csv
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent
TABLES = ROOT.parent / "tables"
IDS = ("GREEDY", "ADP_CURVE", "BASE")
FONT = "Arial"
BLUE, BLACK, GREEN, GREY = "0000FF", "000000", "008000", "7F7F7F"


def read(name):
    with (TABLES / name).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def f(color=BLACK, bold=False, size=10, italic=False):
    return Font(name=FONT, color=color, bold=bold, size=size, italic=italic)


thin = Side(style="thin", color="000000")
hair = Side(style="hair", color="BFBFBF")
wb = Workbook()

# ---------------- source sheets ----------------
Q_COLS = [("scenario_id", "scenario_id", str), ("quarter", "quarter", int), ("fleet", "fleet", int),
          ("actual_profit_yuan", "actual_profit_yuan", float),
          ("total_lease_cost_yuan", "total_lease_cost_yuan", float),
          ("credit_draw_yuan", "credit_draw_yuan", float),
          ("demand_rep_day", "total_demand_representative_day", float),
          ("served_rep_day", "total_served_representative_day", float),
          ("served_weighted_price_yuan_per_15min", "service_weighted_avg_price_yuan_per_15min", float),
          ("wom_own_post", "wom_post", float), ("wom_competitor_post", "wom_o_post", float),
          ("stage_solve_time_sec", "solve_time_sec", float)]
qrows = sorted(read("02_quarterly_metrics.csv"), key=lambda r: (IDS.index(r["scenario_id"]), int(r["quarter"])))
assert len(qrows) == 36
wq = wb.active
wq.title = "Quarterly"
for j, (head, _, _) in enumerate(Q_COLS, 1):
    wq.cell(1, j, head).font = f(bold=True)
for i, r in enumerate(qrows, 2):
    for j, (_, src, cast) in enumerate(Q_COLS, 1):
        c = wq.cell(i, j, cast(r[src]))
        c.font = f(BLUE if j > 2 else BLACK)
QN = len(qrows) + 1
note_row = QN + 2
wq.cell(note_row, 1, "Source: tables/02_quarterly_metrics.csv (experiment 2, batch vfs261204_w85_q1_gap_stop0p5). "
        "Blue = values copied from the CSV. Demand and served trips are representative-day counts.").font = f(GREY, italic=True, size=9)
for j in range(1, len(Q_COLS) + 1):
    wq.column_dimensions[get_column_letter(j)].width = 16
wq.freeze_panes = "A2"

totals = {r["scenario_id"]: r for r in read("01_scenario_totals.csv")}
wr = wb.create_sheet("Runs")
R_COLS = [("scenario_id", None), ("training_rounds", "complete_train_count"),
          ("selected_round", "selected_iteration"), ("run_elapsed_seconds", "elapsed_seconds"),
          ("solve_count", "solve_count"), ("stop_reason", "stop_reason")]
for j, (head, _) in enumerate(R_COLS, 1):
    wr.cell(1, j, head).font = f(bold=True)
for i, s in enumerate(IDS, 2):
    wr.cell(i, 1, s).font = f()
    for j, (_, src) in enumerate(R_COLS[1:], 2):
        raw = totals[s][src]
        val = None if raw == "" else (raw if src == "stop_reason" else float(raw))
        if s == "GREEDY" and src in ("complete_train_count", "selected_iteration"):
            val = 0
        wr.cell(i, j, val).font = f(BLUE)
wr.cell(6, 1, "Source: tables/01_scenario_totals.csv. Greedy has no training run; its computation time in "
        "'Table' is the Gurobi runtime of its 12 stage MILPs (Quarterly sheet). ADP elapsed time is the "
        "wall-clock time of the whole run, including greedy initialization and calibration.").font = f(GREY, italic=True, size=9)
for j in range(1, len(R_COLS) + 1):
    wr.column_dimensions[get_column_letter(j)].width = 20

wt = wb.create_sheet("Training")
trows = read("05_adp_training_iterations.csv")
wt.cell(1, 1, "round").font = f(bold=True)
wt.cell(1, 2, "ADP_CURVE_profit_yuan").font = f(bold=True)
wt.cell(1, 3, "BASE_profit_yuan").font = f(bold=True)
wt.cell(1, 4, "GREEDY_profit_yuan (benchmark)").font = f(bold=True)
for k in range(1, 14):
    wt.cell(k + 1, 1, k).font = f()
    for j, s in ((2, "ADP_CURVE"), (3, "BASE")):
        v = [float(r["actual_total_profit_yuan"]) for r in trows if r["scenario_id"] == s and int(r["iteration"]) == k]
        assert len(v) == 1
        wt.cell(k + 1, j, v[0]).font = f(BLUE)
        wt.cell(k + 1, j).number_format = "#,##0"
    wt.cell(k + 1, 4, f"=SUMIFS(Quarterly!$D$2:$D${QN},Quarterly!$A$2:$A${QN},\"GREEDY\")").font = f(GREEN)
    wt.cell(k + 1, 4).number_format = "#,##0"
wt.cell(16, 1, "Source: tables/05_adp_training_iterations.csv; data behind 06_vf_ablation_iterations.png.").font = f(GREY, italic=True, size=9)
for j in range(1, 5):
    wt.column_dimensions[get_column_letter(j)].width = 26

# ---------------- main table ----------------
ws = wb.create_sheet("Table", 0)
ws.cell(1, 1, "Table X. Ablation of the value function approximation: cumulative results over 12 quarters").font = f(bold=True, size=11)
ws.cell(2, 1, "Chengdu baseline: credit limit CNY 30 million, competitor price CNY 10 per 15 min, "
        "reputation feedback threshold 85%. All three policies face the same reputation-driven demand.").font = f(GREY, italic=True, size=9)
heads = ["Metric", "Unit", "(1) Greedy", "(2) ADP: fleet-value curve only",
         "(3) ADP: fleet-value curve + reputation term", "(3) − (2)"]
for j, h in enumerate(heads, 1):
    c = ws.cell(3, j, h)
    c.font = f(bold=True)
    c.alignment = Alignment(horizontal="center" if j > 2 else "left", vertical="center", wrap_text=True)
    c.border = Border(top=thin, bottom=thin)
for j, s in enumerate(IDS, 3):
    c = ws.cell(4, j, s)
    c.font = f(GREY, size=8)
    c.alignment = Alignment(horizontal="center")
ws.cell(4, 1, "scenario ID (lookup key)").font = f(GREY, size=8)

Q = lambda col: f"Quarterly!${col}$2:${col}${QN}"
ID, QTR = Q("A"), Q("B")


def sumq(col, key, extra=""):
    return f"SUMIFS({Q(col)},{ID},{key}{extra})"


def run(col, key):
    return f"INDEX(Runs!${col}$2:${col}$4,MATCH({key},Runs!$A$2:$A$4,0))"


Q0 = '"'


def year(col, key, lo, hi):
    """SUMIFS over the quarters of one year."""
    bounds = "," + QTR + "," + Q0 + ">=" + str(lo) + Q0 + "," + QTR + "," + Q0 + "<=" + str(hi) + Q0
    return sumq(col, key, bounds)


def at_quarter(col, key, q):
    return sumq(col, key, "," + QTR + "," + str(q))


# (label, unit, formula builder(key) or None for section, number format, diff kind)
ROWS = [
    ("Profit", None, None, None, None),
    ("Cumulative actual profit", "CNY million", lambda k: f"={sumq('D', k)}/1000000", "#,##0.00", "diff"),
    ("Profit gain over greedy", "%", lambda k: f"=IFERROR(({sumq('D', k)}-{sumq('D', '$C$4')})/ABS({sumq('D', '$C$4')}),0)", "0.0%;-0.0%;\"–\"", None),
    ("Year 1 profit (quarters 1–4)", "CNY million", lambda k: "=" + year("D", k, 1, 4) + "/1000000", "#,##0.00", "diff"),
    ("Year 2 profit (quarters 5–8)", "CNY million", lambda k: "=" + year("D", k, 5, 8) + "/1000000", "#,##0.00", "diff"),
    ("Year 3 profit (quarters 9–12)", "CNY million", lambda k: "=" + year("D", k, 9, 12) + "/1000000", "#,##0.00", "diff"),
    ("Service and market", None, None, None, None),
    ("Platform demand", "thousand trips", lambda k: f"={sumq('G', k)}/1000", "#,##0.0", "diff"),
    ("Served trips", "thousand trips", lambda k: f"={sumq('H', k)}/1000", "#,##0.0", "diff"),
    ("Service rate", "%", lambda k: f"=IFERROR({sumq('H', k)}/{sumq('G', k)},0)", "0.00%", "pp"),
    ("Service-weighted average price", "CNY per 15 min",
     lambda k: f"=IFERROR(SUMPRODUCT(({ID}={k})*{Q('H')}*{Q('I')})/{sumq('H', k)},0)", "0.00", "diff"),
    ("Final reputation, focal platform", "–", lambda k: "=" + at_quarter("J", k, 12), "0.00", "diff"),
    ("Final reputation, competitor", "–", lambda k: "=" + at_quarter("K", k, 12), "0.00", "diff"),
    ("Fleet and capital", None, None, None, None),
    ("Fleet in quarter 1", "vehicles", lambda k: "=" + at_quarter("C", k, 1), "#,##0", "diff"),
    ("Fleet in quarter 12", "vehicles", lambda k: "=" + at_quarter("C", k, 12), "#,##0", "diff"),
    ("Total leasing cost", "CNY million", lambda k: f"={sumq('E', k)}/1000000", "#,##0.00", "diff"),
    ("Total credit drawn", "CNY million", lambda k: f"={sumq('F', k)}/1000000", "#,##0.00", "diff"),
    ("Computation", None, None, None, None),
    ("Training rounds", "–", lambda k: f"={run('B', k)}", "0;-0;\"–\"", None),
    ("Selected round", "–", lambda k: f"={run('C', k)}", "0;-0;\"–\"", None),
    ("Computation time", "h",
     lambda k: f"=IF({k}=\"GREEDY\",{sumq('L', k)},{run('D', k)})/3600", "0.00", None),
]

r = 5
for label, unit, build, fmt, diff in ROWS:
    if build is None:
        c = ws.cell(r, 1, label)
        c.font = f(bold=True, italic=True)
        r += 1
        continue
    ws.cell(r, 1, label).font = f()
    ws.cell(r, 2, unit).font = f()
    for j in (3, 4, 5):
        key = f"{get_column_letter(j)}$4"
        c = ws.cell(r, j, build(key))
        c.font = f(GREEN)
        c.number_format = fmt
        c.alignment = Alignment(horizontal="center")
    if diff:
        c = ws.cell(r, 6, f"=E{r}-D{r}" if diff == "diff" else f"=(E{r}-D{r})*100")
        c.font = f()
        c.number_format = (fmt.replace("%", "") if diff == "diff" else "+0.00\" pp\";-0.00\" pp\"")
        if diff == "diff":
            base = fmt.split(";")[0]
            c.number_format = "+" + base + ";-" + base + ";0"
        c.alignment = Alignment(horizontal="center")
    for j in range(1, 7):
        ws.cell(r, j).border = Border(bottom=hair)
    r += 1
for j in range(1, 7):
    ws.cell(r - 1, j).border = Border(bottom=thin)

notes = [
    "Notes. (1) solves each quarter myopically without a continuation value. (2) and (3) use one concave piecewise-linear "
    "fleet-value curve per nonterminal quarter (no reputation intervals); (2) sets the reputation coefficient μ_s = 0, "
    "(3) adds the linear term μ_s r_{s+1}. Reported ADP results are the selected training round (highest 12-quarter profit).",
    "Profit is the undiscounted sum of 12 quarterly actual profits (90 days per quarter); credit draws are not counted as profit. "
    "Demand and served trips are sums over the 12 representative days (one per quarter) and include unmet demand.",
    "Service rate = served trips / platform demand. Prices are weighted by served trips. Reputation values are end-of-quarter-12 levels.",
    "Computation time: greedy = Gurobi runtime of its 12 stage MILPs; ADP = wall-clock time of the full run including initialization "
    "and calibration. Stage MIP gap 0.5% (forward) and 1% (rollouts).",
    "Colour code: green = formulas linked to the 'Quarterly' and 'Runs' sheets; blue (on those sheets) = values copied from the experiment CSVs.",
]
r += 1
for n in notes:
    c = ws.cell(r, 1, n)
    c.font = f(GREY, italic=True, size=9)
    c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=6)
    ws.row_dimensions[r].height = 38
    r += 1

for col, w in zip("ABCDEF", (36, 16, 14, 22, 26, 14)):
    ws.column_dimensions[col].width = w
ws.row_dimensions[3].height = 44
ws.freeze_panes = "C5"
ws.page_setup.orientation = "landscape"
ws.page_setup.fitToWidth = 1
ws.page_setup.fitToHeight = 0
ws.sheet_properties.pageSetUpPr.fitToPage = True
wb.save(ROOT / "vf_ablation_table.xlsx")
print("saved", ROOT / "vf_ablation_table.xlsx")
