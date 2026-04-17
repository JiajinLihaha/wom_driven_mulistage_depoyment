"""
Entry point: multi-stage rolling AEV deployment & dynamic pricing.

按阶段顺序求解，每阶段结束后将 车队规模/WOM/资金/Bass渗透 传递给下一阶段。
"""

from __future__ import annotations

import os
import numpy as np

from config import (
    N_STAGES, C_V, E_GIVE,
    LAMBDA_1, LAMBDA_2, BASS_P, BASS_Q,
)
from data_generator import generate_dummy_data, load_data, DATA_PATH
from demand import DemandModel
from model import StageOptimizer
from network import TSEN


def main():
    print("=" * 60)
    print(f"AV 多阶段滚动求解（共 {N_STAGES} 阶段）")
    print("=" * 60)

    # ==================== 数据加载 ====================
    if not os.path.exists(DATA_PATH):
        generate_dummy_data()
    data = load_data()

    tsen = TSEN(data["tau"])
    dm = DemandModel(data)

    # ==================== 初始状态 ====================
    F_prev = 0                     # 上一阶段累计车队规模 F_0 = 0
    budget = float(E_GIVE[0])      # 第一阶段初始资金 B_1 = E_give^1

    # ==================== 多阶段循环 ====================
    for stage in range(N_STAGES):
        print("\n" + "█" * 60)
        print(f"  第 {stage + 1} / {N_STAGES} 阶段开始求解")
        print("█" * 60)

        # ---------- 1. Bass 扩散：更新渗透量 UN（公式15-16）----------
        dm.compute_bass_diffusion(stage)

        un_total = float(np.sum(dm.UN))
        m_total = float(np.sum(dm.M))
        print(f"\n[Bass 扩散]  p={BASS_P}, q={BASS_Q}")
        print(f"  总市场容量 M    : {m_total:.2f}")
        print(f"  当前渗透量 UN   : {un_total:.2f}")
        print(f"  渗透率          : {un_total / m_total * 100:.2f}%" if m_total > 0 else "  渗透率          : N/A")

        # ---------- 2. 当前阶段可用资金 & WOM ----------
        print(f"\n[阶段输入]")
        print(f"  可用资金 B      : {budget:.2f}")
        print(f"  上阶段累计车队  : {F_prev}")
        print(f"  当前 WOM        : {dm.wom:.4f}")

        # ---------- 3. 构建优化器并求解 ----------
        od_upper = dm.UN.copy()

        optimizer = StageOptimizer(
            tsen=tsen,
            stage=stage,
            initial_budget=budget,
            prev_fleet=F_prev,
        )
        result = optimizer.solve(od_upper=od_upper, wom=dm.wom)

        if result is None:
            print(f"✗ 第 {stage + 1} 阶段模型无可行解，终止求解。")
            return

        # ---------- 4. 提取结果 ----------
        flows = result["flows"]
        prices = result["prices"]
        od = result["od"]
        obj = result["objective"]
        optimal_fleet = result["fleet_size"]   # F_Z（本阶段最优累计车队）
        delta_F = optimal_fleet - F_prev       # ΔF_Z（本阶段新增车辆）

        total_served = sum(flows[aid] for aid in tsen.service_arcs)
        total_demand = float(np.sum(od))
        total_unmet = max(0.0, total_demand - total_served)

        # 加权平均价格
        weighted_price_total = 0.0
        for aid in tsen.service_arcs:
            served = float(flows[aid])
            if served <= 1e-9:
                continue
            arc = tsen.arcs[aid]
            weighted_price_total += prices[arc.origin, arc.dest, arc.time_start] * served
        avg_price = weighted_price_total / total_served if total_served > 1e-9 else 0.0

        # ---------- 5. 输出本阶段结果 ----------
        print(f"\n{'=' * 60}")
        print(f"第 {stage + 1} 阶段求解结果")
        print("=" * 60)
        print(f"  求解状态      : {result['status']}")
        print(f"  MIP Gap       : {result['mip_gap']:.4f}")
        print(f"  求解时间(秒)  : {result['solve_time_sec']:.2f}")
        print(f"  目标值(利润)  : {obj:.2f}")
        print(f"  可用资金 B    : {budget:.2f}")
        print(f"  新增车辆 ΔF   : {delta_F}")
        print(f"  累计车队 F    : {optimal_fleet}")
        print(f"  总服务量      : {total_served:.0f}")
        print(f"  总需求量(od)  : {total_demand:.2f}")
        print(f"  未满足需求    : {total_unmet:.2f}")
        print(f"  活跃OD数量    : {result['active_od_count']}")
        print(f"  平均价格      : {avg_price:.2f}")

        # ---------- 6. WOM 状态转移（公式14）----------
        wom_before = dm.wom
        dm.update_wom(total_served, total_unmet)

        print(f"\n[WOM 口碑状态转移]")
        print(f"  求解前 WOM       : {wom_before:.4f}")
        print(f"  总服务量         : {total_served:.2f}")
        print(f"  未满足需求       : {total_unmet:.2f}")
        print(f"  WOM 正反馈(λ₁×S) : {LAMBDA_1 * total_served:.4f}")
        print(f"  WOM 负惩罚(λ₂×U) : {LAMBDA_2 * total_unmet:.4f}")
        print(f"  WOM 增量         : {dm.wom - wom_before:.4f}")
        print(f"  WOM 累计值       : {dm.wom:.4f}")

        # ---------- 7. 资金状态转移（公式4）----------
        # B_{Z+1} = (B_Z - c_v · ΔF_Z) + E_Z + E_give^{Z+1}
        if stage < N_STAGES - 1:
            budget_old = budget
            e_give_next = float(E_GIVE[stage + 1]) if (stage + 1) < len(E_GIVE) else 0.0
            budget = (budget - C_V * delta_F) + obj + e_give_next

            print(f"\n[资金状态转移]")
            print(f"  上阶段资金 B    : {budget_old:.2f}")
            print(f"  车辆购置支出    : {C_V * delta_F:.2f}")
            print(f"  运营利润 E      : {obj:.2f}")
            print(f"  下阶段新注入    : {e_give_next:.2f}")
            print(f"  下阶段资金 B    : {budget:.2f}")

        # ---------- 8. 更新 F_prev ----------
        F_prev = optimal_fleet

    # ==================== 全部阶段完成 ====================
    print("\n" + "█" * 60)
    print(f"  全部 {N_STAGES} 阶段求解完成！")
    print("█" * 60)


if __name__ == "__main__":
    main()
