"""诊断脚本：对比不同价格区间下的MNL需求和收入差异"""
import sys
sys.stdout.reconfigure(line_buffering=True)

import math
import numpy as np

# 从 config.py 读取参数
BETA_1 = -0.28
BETA_2 = 0.16
DELTA = 0.4
C_V = 150.0

# 模拟典型 OD 参数
tau_ij = 2.0   # 典型行程时长（时段数）
wom = 0.0      # 初始 WOM
cap = 3.0      # 典型 OD 需求上限 UN_ijt

print("=" * 70)
print("MNL 需求和单次服务收入对比：旧区间 [5,15] vs 新区间 [6,12]")
print("=" * 70)
print(f"\n参数：β₁={BETA_1}, β₂={BETA_2}, δ={DELTA}, τ={tau_ij}, WOM={wom}, cap={cap}")
print(f"       C_V={C_V}/辆")

print(f"\n{'价格p':>8} | {'V_a':>8} | {'P_choice':>10} | {'需求d_k':>8} | {'⌊d_k⌋':>6} | {'单位收入τ×p':>12} | {'利润/辆(τ×p×d-C_V)':>18}")
print("-" * 90)

for p in np.arange(5.0, 15.5, 0.5):
    V_a = BETA_1 * p * tau_ij + BETA_2 * wom
    P_choice = math.exp(DELTA * V_a)
    P_choice = max(0.01, min(P_choice, 1.0))
    dk = cap * P_choice
    dk_floor = int(math.floor(dk))
    rev_per_unit = tau_ij * p
    profit_per_vehicle = rev_per_unit * dk - C_V  # 简化：每辆车的期望利润
    
    marker = ""
    if p == 6.0: marker = " ← P_MIN(新)"
    if p == 5.0: marker = " ← P_MIN(旧)"
    if p == 12.0: marker = " ← P_MAX(新)"
    if p == 15.0: marker = " ← P_MAX(旧)"
    
    print(f"{p:>8.1f} | {V_a:>8.3f} | {P_choice:>10.6f} | {dk:>8.4f} | {dk_floor:>6d} | {rev_per_unit:>12.1f} | {profit_per_vehicle:>18.2f}{marker}")

# 关键对比：不同区间的离散价格水平
print("\n" + "=" * 70)
print("离散价格水平对比")
print("=" * 70)

for label, p_min, p_max, K in [("旧[5,15] K=20(连续近似)", 5, 15, 20),
                                  ("新[6,12] K=6", 6, 12, 6),
                                  ("新[6,12] K=7", 6, 12, 7),
                                  ("旧区间[5,15] K=7", 5, 15, 7)]:
    prices = np.linspace(p_min, p_max, K)
    max_profit = -999
    best_p = 0
    for p in prices:
        V_a = BETA_1 * p * tau_ij + BETA_2 * wom
        P_choice = math.exp(DELTA * V_a)
        P_choice = max(0.01, min(P_choice, 1.0))
        dk = cap * P_choice
        profit = tau_ij * p * dk - C_V
        if profit > max_profit:
            max_profit = profit
            best_p = p
    print(f"\n  {label}:")
    print(f"    价格候选: {[f'{x:.2f}' for x in prices]}")
    print(f"    最佳价格: p={best_p:.2f}, 期望利润/辆: {max_profit:.2f}")

# 关键诊断：不同tau值下的盈利可行性
print("\n" + "=" * 70)
print("不同行程时长 τ 下的盈利可行性对比（价格=最优）")
print("=" * 70)

for tau in [1.0, 1.5, 2.0, 3.0, 4.0, 5.0]:
    # 旧区间最优
    best_old = -999
    for p in np.arange(5.0, 15.1, 0.1):
        V_a = BETA_1 * p * tau + BETA_2 * wom
        P_choice = math.exp(DELTA * V_a)
        P_choice = max(0.01, min(P_choice, 1.0))
        dk = cap * P_choice
        profit = tau * p * dk - C_V
        best_old = max(best_old, profit)
    
    # 新区间K=6最优
    best_new = -999
    for p in np.linspace(6.0, 12.0, 6):
        V_a = BETA_1 * p * tau + BETA_2 * wom
        P_choice = math.exp(DELTA * V_a)
        P_choice = max(0.01, min(P_choice, 1.0))
        dk = cap * P_choice
        profit = tau * p * dk - C_V
        best_new = max(best_new, profit)
    
    status_old = "盈利" if best_old > 0 else "亏损"
    status_new = "盈利" if best_new > 0 else "亏损"
    print(f"  τ={tau:.1f}: 旧[5,15]最佳利润={best_old:>8.2f} ({status_old}) | 新[6,12]最佳利润={best_new:>8.2f} ({status_new}) | 差异={best_old-best_new:>8.2f}")
