"""
Entry point: multi-stage rolling AEV deployment & dynamic pricing.

支持两种模式：
  1. 贪心模式（ADP_ENABLED=False）：逐阶段贪心求解（原始逻辑）
  2. ADP 模式（ADP_ENABLED=True）：近似动态规划训练 + 策略评估
"""

from __future__ import annotations

import os
import sys
import numpy as np


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def setup_log_redirect():
    output_dir = os.environ.get("ADP_OUTPUT_DIR", "adp_results")
    file_prefix = os.environ.get("ADP_FILE_PREFIX", "")
    os.makedirs(output_dir, exist_ok=True)
    log_filename = f"{file_prefix}_console_output.log" if file_prefix else "console_output.log"
    log_path = os.path.join(output_dir, log_filename)
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)


# 强制将控制台标准输出设为 UTF-8，防止重定向到 log 文件时出现中文乱码
sys.stdout.reconfigure(encoding='utf-8')

from config import (
    N_STAGES, C_LEASE_BASE, LEASE_RENEWAL_RATE, E_GIVE,
    LAMBDA_1, LAMBDA_2, BASS_P, BASS_Q,
    ADP_ENABLED,
)
from data_generator import generate_data, load_data, DATA_PATH
from demand import DemandModel
from model import StageOptimizer
from network import TSEN


def run_greedy(tsen: TSEN, dm: DemandModel):
    """原始贪心模式：逐阶段求解，每阶段仅最大化当期利润。"""
    print("=" * 60)
    print(f"AV 多阶段滚动求解 — 贪心模式（共 {N_STAGES} 阶段）")
    print("=" * 60)

    F_prev = 0
    budget = float(E_GIVE[0])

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
        optimal_fleet = result["fleet_size"]   # F_Z（本阶段车队总量）
        delta_F = optimal_fleet - F_prev       # ΔF_Z（净变化 = 新租 - 退还）

        total_served = result["total_served"]
        total_demand = float(np.sum(od))
        total_unmet = result["total_unmet"]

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
        print(f"  新租车辆      : {result['r_new']}")
        print(f"  续租车辆      : {result['r_cont']}")
        print(f"  退还车辆      : {F_prev - result['r_cont']}")
        print(f"  累计车队 F    : {optimal_fleet}")
        print(f"  总租金        : {result['total_lease_cost']:.2f}")
        print(f"  总服务量      : {total_served:.0f}")
        print(f"  总需求量(od)  : {total_demand:.2f}")
        print(f"  未满足需求    : {total_unmet:.2f}")
        print(f"  活跃OD数量    : {result['active_od_count']}")
        print(f"  平均价格      : {avg_price:.2f}")

        # ---------- 6. WOM 状态转移（公式14）----------
        wom_before = dm.wom
        dm.wom = result["wom_post"]  # 使用 MILP 内部计算的 WOM

        print(f"\n[WOM 口碑状态转移]")
        print(f"  求解前 WOM       : {wom_before:.4f}")
        print(f"  总服务量         : {total_served:.2f}")
        print(f"  未满足需求       : {total_unmet:.2f}")
        print(f"  WOM 正反馈(L1*S) : {LAMBDA_1 * total_served:.4f}")
        print(f"  WOM 负惩罚(L2*U) : {LAMBDA_2 * total_unmet:.4f}")
        print(f"  WOM 增量         : {dm.wom - wom_before:.4f}")
        print(f"  WOM 累计值       : {dm.wom:.4f}")

        # ---------- 7. 资金状态转移 ----------
        # B_{Z+1} = B_Z + E_profit - C_lease + E_give^{Z+1}
        if stage < N_STAGES - 1:
            budget_old = budget
            e_give_next = float(E_GIVE[stage + 1]) if (stage + 1) < len(E_GIVE) else 0.0
            current_profit = result["current_profit"]
            # current_profit = 运营利润 - 总租金（已包含租金扣除）
            budget = budget + current_profit + e_give_next

            print(f"\n[资金状态转移]")
            print(f"  上阶段资金 B    : {budget_old:.2f}")
            print(f"  总租金          : {result['total_lease_cost']:.2f}")
            print(f"  净利润 E        : {current_profit:.2f}")
            print(f"  下阶段新注入    : {e_give_next:.2f}")
            print(f"  下阶段资金 B    : {budget:.2f}")

        # ---------- 8. 更新 F_prev ----------
        F_prev = optimal_fleet

    # ==================== 全部阶段完成 ====================
    print("\n" + "█" * 60)
    print(f"  全部 {N_STAGES} 阶段求解完成！")
    print("█" * 60)


def run_adp(tsen: TSEN, dm: DemandModel):
    """ADP 模式：近似动态规划训练 + 最终策略评估。"""
    from adp_trainer import ADPTrainer

    print("=" * 60)
    print(f"AV 多阶段部署 — ADP 训练模式（共 {N_STAGES} 阶段）")
    print("=" * 60)

    output_dir = os.environ.get("ADP_OUTPUT_DIR", "adp_results")
    file_prefix = os.environ.get("ADP_FILE_PREFIX", "")
    trainer = ADPTrainer(tsen, dm, output_dir=output_dir, file_prefix=file_prefix)

    # 1. 贪心初始化
    trainer.greedy_init()

    # 2. 分阶段训练
    trainer.train()

    # 3. 最终策略评估
    trainer.evaluate()

    # 4. 保存结果
    trainer.save_results()


def main():
    # 根据是否启用 ADP 设置日志文件前缀
    if "ADP_FILE_PREFIX" not in os.environ:
        if ADP_ENABLED:
            os.environ["ADP_FILE_PREFIX"] = "test_adp"
        else:
            os.environ["ADP_FILE_PREFIX"] = "test_greedy"

    # ==================== 日志重定向 ====================
    setup_log_redirect()

    # ==================== 数据加载 ====================
    if not os.path.exists(DATA_PATH):
        generate_data()
    data = load_data()

    tsen = TSEN(data["tau"])
    dm = DemandModel(data)

    if ADP_ENABLED:
        run_adp(tsen, dm)
    else:
        run_greedy(tsen, dm)


if __name__ == "__main__":
    main()

