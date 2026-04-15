"""
Entry point: solve only stage-1 operation profit optimization.
"""

from __future__ import annotations

import os
import numpy as np

from config import STAGE1_INITIAL_BUDGET, LAMBDA_1, LAMBDA_2, BASS_P, BASS_Q
from data_generator import generate_dummy_data, load_data, DATA_PATH
from demand import DemandModel
from model import StageOptimizer
from network import TSEN


def main():
    print("=" * 60)
    print("AV 第一阶段运营利润优化（非线性重构 MILP）")
    print("=" * 60)

    if not os.path.exists(DATA_PATH):
        generate_dummy_data()
    data = load_data()

    tsen = TSEN(data["tau"])
    dm = DemandModel(data)

    # First stage (Z=0): Bass diffusion from zero state.
    stage = 0
    dm.compute_bass_diffusion(stage)

    # ---------- 输出第一阶段 Bass 扩散 & WOM 初始结果 ----------
    print("\n" + "-" * 60)
    print("第一阶段 — Bass 扩散 & WOM（口碑）初始状态")
    print("-" * 60)
    un_total = float(np.sum(dm.UN))
    m_total = float(np.sum(dm.M))
    print(f"Bass 参数          : p={BASS_P}, q={BASS_Q}")
    print(f"总市场容量 M       : {m_total:.2f}")
    print(f"当前渗透量 UN(总)  : {un_total:.2f}")
    print(f"渗透率             : {un_total / m_total * 100:.2f}%" if m_total > 0 else "渗透率             : N/A")
    print(f"WOM 参数           : λ₁={LAMBDA_1}, λ₂={LAMBDA_2}")
    print(f"当前 WOM 值        : {dm.wom:.4f}")

    # OD upper bound for stage-1 comes from current penetration level UN.
    od_upper = dm.UN.copy()

    optimizer = StageOptimizer(
        tsen=tsen,
        stage=stage,
        initial_budget=STAGE1_INITIAL_BUDGET,
    )
    result = optimizer.solve(od_upper=od_upper, wom=dm.wom)

    if result is None:
        print("✗ 第一阶段模型无可行解")
        return

    flows = result["flows"]
    prices = result["prices"]
    od = result["od"]
    obj = result["objective"]
    optimal_fleet = result["fleet_size"]

    total_served = sum(flows[aid] for aid in tsen.service_arcs)
    total_demand = float(np.sum(od))
    total_unmet = max(0.0, total_demand - total_served)

    # WOM 状态转移（公式14）：根据本阶段运营表现更新口碑
    wom_before = dm.wom
    dm.update_wom(total_served, total_unmet)

    weighted_price_total = 0.0
    for aid in tsen.service_arcs:
        served = float(flows[aid])
        if served <= 1e-9:
            continue
        arc = tsen.arcs[aid]
        weighted_price_total += prices[arc.origin, arc.dest, arc.time_start] * served
    avg_price = weighted_price_total / total_served if total_served > 1e-9 else 0.0


    print("\n" + "=" * 60)
    print("第一阶段求解结果")
    print("=" * 60)
    print(f"求解状态      : {result['status']}")
    print(f"MIP Gap       : {result['mip_gap']:.4f}")
    print(f"求解时间(秒)  : {result['solve_time_sec']:.2f}")
    print(f"目标值(利润)  : {obj:.2f}")
    print(f"初始资金上界  : {STAGE1_INITIAL_BUDGET:.2f}")
    print(f"最优车队规模  : {optimal_fleet}")
    print(f"总服务量      : {total_served:.0f}")
    print(f"总需求量(od)  : {total_demand:.2f}")
    print(f"未满足需求    : {total_unmet:.2f}")
    print(f"活跃OD数量    : {result['active_od_count']}")
    print(f"平均价格      : {avg_price:.2f}")

    print("\n" + "-" * 60)
    print("第一阶段 — WOM（口碑）状态转移结果")
    print("-" * 60)
    print(f"本阶段求解前 WOM   : {wom_before:.4f}")
    print(f"本阶段总服务量     : {total_served:.2f}")
    print(f"本阶段未满足需求   : {total_unmet:.2f}")
    print(f"WOM 正反馈 (λ₁×S)  : {LAMBDA_1 * total_served:.4f}")
    print(f"WOM 负惩罚 (λ₂×U)  : {LAMBDA_2 * total_unmet:.4f}")
    print(f"WOM 增量           : {dm.wom - wom_before:.4f}")
    print(f"WOM 累计值(下阶段) : {dm.wom:.4f}")


if __name__ == "__main__":
    main()
