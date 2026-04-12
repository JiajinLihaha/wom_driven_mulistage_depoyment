# -*- coding: utf-8 -*-
"""
Diagnose infeasibility
"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import os
import numpy as np
import math

from config import (
    C_A, C_V, P_MIN, P_MAX, GUROBI_TIME_LIMIT,
    BETA_1, BETA_2, DELTA, V_O_VAL, BPS_POINTS,
    FLOOR_EPSILON, MIP_GAP, STAGE1_INITIAL_BUDGET,
    N_REGIONS, T_PERIODS
)
from data_generator import generate_dummy_data, load_data, DATA_PATH
from demand import DemandModel
from network import TSEN
from model import bps_points

if not os.path.exists(DATA_PATH):
    generate_dummy_data()
data = load_data()

tsen = TSEN(data["tau"])
dm = DemandModel(data)
dm.compute_bass_diffusion(0)

od_upper = dm.UN.copy()

print("=" * 60)
print("Diagnose: check constraint feasibility")
print("=" * 60)

# 1. od_upper range
print(f"\n--- od_upper range ---")
print(f"  min: {od_upper.min():.6f}")
print(f"  max: {od_upper.max():.6f}")
print(f"  sum: {od_upper.sum():.2f}")
nonzero = od_upper[od_upper > 1e-9]
print(f"  nonzero count: {len(nonzero)}")
if len(nonzero) > 0:
    print(f"  nonzero min: {nonzero.min():.6f}")
    print(f"  nonzero max: {nonzero.max():.6f}")

# 2. breakpoints
points_x, points_y = bps_points(BPS_POINTS)
print(f"\n--- OIA breakpoints ---")
print(f"  px: {[f'{x:.4f}' for x in points_x]}")

# 3. Utility analysis
print(f"\n--- Utility analysis ---")
print(f"  BETA_1={BETA_1}, BETA_2={BETA_2}, DELTA={DELTA}, V_o={V_O_VAL}")
print(f"  P_MIN={P_MIN}, P_MAX={P_MAX}")
print(f"  WOM=0 (stage 1)")
tau_vals = data["tau"]
tau_nonzero = tau_vals[tau_vals > 0]
print(f"  tau range (nonzero): [{tau_nonzero.min()}, {tau_nonzero.max()}]")

# V_a = BETA_1 * price * tau + BETA_2 * wom
# BETA_1 is NEGATIVE (-0.5), so higher price*tau -> more negative V_a
V_a_min = BETA_1 * P_MAX * tau_nonzero.max() + BETA_2 * 0  # most negative
V_a_max = BETA_1 * P_MIN * tau_nonzero.min() + BETA_2 * 0  # least negative
print(f"  V_a range: [{V_a_min:.2f}, {V_a_max:.2f}]")

# logit(P) = delta * (V_a - V_o)
logit_need_min = DELTA * (V_a_min - V_O_VAL)
logit_need_max = DELTA * (V_a_max - V_O_VAL)
print(f"  delta*(V_a - V_o) range: [{logit_need_min:.4f}, {logit_need_max:.4f}]")

# logit(P) available from OIA
px_min = min(points_x)
px_max = max(points_x)
# P must be in [px_min, 1-px_min] (due to both P and 1-P SOS2 constraints)
P_feasible_lo = px_min
P_feasible_hi = 1 - px_min
logit_avail_lo = math.log(P_feasible_lo) - math.log(1 - P_feasible_lo)
logit_avail_hi = math.log(P_feasible_hi) - math.log(1 - P_feasible_hi)
print(f"\n  P feasible range: [{P_feasible_lo:.4f}, {P_feasible_hi:.4f}]")
print(f"  logit(P) available range: [{logit_avail_lo:.4f}, {logit_avail_hi:.4f}]")
print(f"  logit(P) NEEDED   range: [{logit_need_min:.4f}, {logit_need_max:.4f}]")

print(f"\n--- CORE DIAGNOSIS ---")
if logit_need_max < logit_avail_lo:
    print(f"  INFEASIBLE!")
    print(f"    Required logit upper bound ({logit_need_max:.4f}) < Available logit lower bound ({logit_avail_lo:.4f})")
    print(f"    The utility delta*(V_a - V_o) is far too negative to be representable by OIA breakpoints.")
    needed_P_max = 1.0 / (1.0 + np.exp(-logit_need_max))
    needed_P_min = 1.0 / (1.0 + np.exp(-logit_need_min))
    print(f"    Implied P range from utility: [{needed_P_min:.6f}, {needed_P_max:.6f}]")
    print(f"    But OIA requires P >= {px_min:.4f}")
    print(f"\n    ROOT CAUSE: V_a = BETA_1 * price * tau is very negative because:")
    print(f"      BETA_1={BETA_1} (negative) * price=[{P_MIN},{P_MAX}] * tau=[{tau_nonzero.min()},{tau_nonzero.max()}]")
    print(f"      gives V_a in [{V_a_min:.2f}, {V_a_max:.2f}], all << V_o={V_O_VAL}")
elif logit_need_min > logit_avail_hi:
    print(f"  INFEASIBLE!")
    print(f"    Required logit lower bound ({logit_need_min:.4f}) > Available logit upper bound ({logit_avail_hi:.4f})")
else:
    overlap_lo = max(logit_need_min, logit_avail_lo)
    overlap_hi = min(logit_need_max, logit_avail_hi)
    if overlap_lo <= overlap_hi:
        print(f"  FEASIBLE: logit overlap [{overlap_lo:.4f}, {overlap_hi:.4f}]")
    else:
        print(f"  INFEASIBLE: no overlap")

# Per-OD check
print(f"\n--- Per OD feasibility check ---")
infeasible_count = 0
feasible_count = 0
for i in range(N_REGIONS):
    for j in range(N_REGIONS):
        for t in range(T_PERIODS):
            cap = float(od_upper[i, j, t])
            if cap <= 1e-9:
                continue
            tau_ij = float(data["tau"][i, j])
            if tau_ij <= 0:
                continue
            va_lo = BETA_1 * P_MAX * tau_ij
            va_hi = BETA_1 * P_MIN * tau_ij
            logit_lo = DELTA * (va_lo - V_O_VAL)
            logit_hi = DELTA * (va_hi - V_O_VAL)
            
            overlap = max(logit_lo, logit_avail_lo) <= min(logit_hi, logit_avail_hi)
            if not overlap:
                infeasible_count += 1
                if infeasible_count <= 3:
                    print(f"  X OD({i},{j},{t}): tau={tau_ij}, logit_needed=[{logit_lo:.2f},{logit_hi:.2f}], logit_avail=[{logit_avail_lo:.2f},{logit_avail_hi:.2f}]")
            else:
                feasible_count += 1

print(f"\n  Feasible OD count: {feasible_count}")
print(f"  Infeasible OD count: {infeasible_count}")
print(f"  Total active OD count: {feasible_count + infeasible_count}")
