"""
ADP 训练引擎
===============
实现近似动态规划的前向求解—反向更新双循环训练框架。

核心流程：
  1. 贪心初始化 —— 用原始贪心解的边际利润估计初始斜率
  2. 分阶段训练 —— small → medium → final 三阶段递进
  3. 每次迭代：前向求解 4 阶段 → 反向更新价值函数斜率
  4. 最终策略评估 —— 用训练好的 VF 做一次完整前向求解
"""

from __future__ import annotations

import copy
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from config import (
    N_STAGES,
    C_V,
    E_GIVE,
    GAMMA,
    ALPHA_INIT,
    ALPHA_DECAY,
    C_RESID,
    LAMBDA_1,
    LAMBDA_2,
    VF_FLEET_SEGMENTS,
    VF_WOM_SEGMENTS,
    VF_FLEET_RANGE,
    VF_WOM_RANGE,
    TRAINING_PHASES,
)
from demand import DemandModel
from model import StageOptimizer
from network import TSEN
from value_function import (
    PiecewiseLinearVF,
    StageValueFunction,
    create_uniform_breakpoints,
)


@dataclass
class StageRecord:
    """单阶段求解结果记录"""
    stage: int
    fleet_size: int = 0
    delta_fleet: int = 0
    wom_pre: float = 0.0
    wom_post: float = 0.0
    objective: float = 0.0        # 当期运营利润 E_Z
    total_served: float = 0.0
    total_unmet: float = 0.0
    budget: float = 0.0
    status: str = ""
    mip_gap: float = 0.0
    solve_time: float = 0.0


@dataclass
class IterationLog:
    """单次 ADP 迭代记录"""
    iteration: int
    phase_label: str
    stage_records: List[StageRecord] = field(default_factory=list)
    total_profit: float = 0.0     # sum(E_Z)
    wall_time: float = 0.0


class ADPTrainer:
    """ADP 训练引擎

    管理价值函数的初始化、训练迭代和最终评估。
    """

    def __init__(self, tsen: TSEN, demand_model: DemandModel,
                 output_dir: str = "adp_results"):
        self.tsen = tsen
        self.dm_template = demand_model     # 用于每次迭代时克隆重置
        self.n_stages = N_STAGES
        self.output_dir = output_dir

        # 为阶段 0, 1, 2 创建价值函数（阶段 3 = 最后阶段用终端残值）
        self.value_functions: List[Optional[StageValueFunction]] = [
            None for _ in range(self.n_stages)
        ]

        # 训练日志
        self.iteration_logs: List[IterationLog] = []

        # 贪心基准解（用于初始化和对比）
        self.greedy_records: Optional[List[StageRecord]] = None

        # 初始化输出目录和日志文件表头
        os.makedirs(self.output_dir, exist_ok=True)
        log_path = os.path.join(self.output_dir, "training_log.txt")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("迭代,阶段,总利润,阶段1利润,阶段2利润,阶段3利润,阶段4利润,耗时(秒)\n")
        # 清空价值函数快照文件
        vf_path = os.path.join(self.output_dir, "value_functions.txt")
        with open(vf_path, "w", encoding="utf-8") as f:
            f.write("")

    # ======================== 贪心初始化 ========================

    def greedy_init(self):
        """运行一轮贪心求解，用结果启发式初始化价值函数斜率。"""
        print("\n" + "=" * 60)
        print("  [ADP] 贪心初始化：运行无 ADP 的基准求解")
        print("=" * 60)

        records = self._forward_pass(
            phase_config=None,
            use_vf=False,
            label="greedy_init",
        )
        self.greedy_records = records

        if records is None or len(records) < self.n_stages:
            print("  [ADP] 贪心初始化失败，使用零斜率初始化。")
            self._zero_init()
            return

        # 用贪心解估计边际价值
        self._init_slopes_from_greedy(records)

        # 打印初始化结果
        for z in range(self.n_stages - 1):
            vf = self.value_functions[z]
            if vf is not None:
                print(f"  [VF-{z}] 车队斜率: {[f'{s:.2f}' for s in vf.vf_fleet.slopes]}")
                print(f"  [VF-{z}] 口碑斜率: {[f'{s:.2f}' for s in vf.vf_wom.slopes]}")

    def _zero_init(self):
        """零斜率初始化（后备方案）"""
        for z in range(self.n_stages - 1):
            fleet_bps = create_uniform_breakpoints(VF_FLEET_RANGE, VF_FLEET_SEGMENTS)
            wom_bps = create_uniform_breakpoints(VF_WOM_RANGE, VF_WOM_SEGMENTS)
            self.value_functions[z] = StageValueFunction(
                vf_fleet=PiecewiseLinearVF(fleet_bps),
                vf_wom=PiecewiseLinearVF(wom_bps),
            )

    def _init_slopes_from_greedy(self, records: List[StageRecord]):
        """基于贪心解的边际利润估计初始斜率。

        车队边际价值 ≈ E_{z+1} / F_{z+1}（每辆车的平均利润贡献），递减排列。
        口碑边际价值 ≈ ΔE / ΔWOM（利润对口碑的敏感度），递减排列。
        """
        fleet_bps = create_uniform_breakpoints(VF_FLEET_RANGE, VF_FLEET_SEGMENTS)
        wom_bps = create_uniform_breakpoints(VF_WOM_RANGE, VF_WOM_SEGMENTS)

        for z in range(self.n_stages - 1):
        
            # FIXME:车队边际价值估计
            future_profits = sum(r.objective for r in records[z + 1:])
            future_fleet = records[-1].fleet_size
            avg_marginal_fleet = (
                future_profits / max(future_fleet, 1)
            )
            # 计算车队递减斜率
            fleet_slopes = self._make_decreasing_slopes(
                avg_marginal_fleet, VF_FLEET_SEGMENTS
            )

            # FIXME:口碑边际价值估计
            if z + 1 < len(records):
                next_r = records[z + 1]
                delta_wom = next_r.wom_post - next_r.wom_pre
                if abs(delta_wom) > 1e-6:
                    avg_marginal_wom = next_r.objective / max(abs(delta_wom), 0.1)
                else:
                    avg_marginal_wom = next_r.objective * 0.1
            else:
                avg_marginal_wom = 0.0
            # 计算口碑递减斜率
            wom_slopes = self._make_decreasing_slopes(
                max(avg_marginal_wom, 0.0), VF_WOM_SEGMENTS
            )

            self.value_functions[z] = StageValueFunction(
                vf_fleet=PiecewiseLinearVF(fleet_bps, fleet_slopes),
                vf_wom=PiecewiseLinearVF(wom_bps, wom_slopes),
            )

    @staticmethod
    def _make_decreasing_slopes(avg: float, n_seg: int) -> List[float]:
        """生成以 avg 为中心、线性递减的斜率序列。"""
        # HACK: 线性递减斜率生成方式有待改进
        if n_seg == 1:
            return [avg]
        slopes = []
        for k in range(n_seg):
            ratio = 1.5 - k * (1.0 / (n_seg - 1))  # 1.5 → 0.5
            slopes.append(max(0.0, avg * ratio))
        return slopes

    # ======================== 训练主循环 ========================

    def train(self):
        """执行分阶段 ADP 训练。"""
        print("\n" + "=" * 60)
        print("  [ADP] 开始分阶段训练")
        print("=" * 60)

        global_iter = 0
        for phase in TRAINING_PHASES:
            label = phase["label"]
            n_iter = phase["n_iter"]
            print(f"\n{'─' * 50}")
            print(f"  训练阶段: {label} ({n_iter} 次迭代)")
            print(f"  TimeLimit={phase['time_limit']}s, BPS={phase['bps']}, MIPGap={phase['mip_gap']}")
            print(f"{'─' * 50}")

            for it in range(n_iter):
                global_iter += 1
                alpha = self._get_alpha(global_iter)

                t_start = time.time()

                # 前向求解
                records = self._forward_pass(
                    phase_config=phase,
                    use_vf=True,
                    label=f"{label}_iter{it+1}",
                )

                if records is None:
                    print(f"  [迭代 {global_iter}] 前向求解失败，跳过。")
                    continue

                # 反向更新
                self._backward_update(records, alpha)

                wall_time = time.time() - t_start
                total_profit = sum(r.objective for r in records)

                # 记录日志
                log = IterationLog(
                    iteration=global_iter,
                    phase_label=label,
                    stage_records=records,
                    total_profit=total_profit,
                    wall_time=wall_time,
                )
                self.iteration_logs.append(log)

                # 增量保存：每次迭代后立即追加日志和价值函数快照
                self._append_iteration_log(log)
                self._save_vf_snapshot(global_iter, label)

                self._print_iteration_summary(global_iter, label, records, wall_time, alpha)

    # ======================== 前向求解 ========================
    def _forward_pass(
        self,
        phase_config: dict | None,
        use_vf: bool,
        label: str,
    ) -> Optional[List[StageRecord]]:
        """前向顺序求解 4 个阶段。

        Args:
            phase_config: 训练阶段配置（覆盖 Gurobi 参数），None 则使用默认值
            use_vf:       是否在目标函数中嵌入价值函数
            label:        标签（用于日志）

        Returns:
            4 个阶段的结果记录列表，若任何阶段无解则返回 None
        """
        # 重置 DemandModel 状态
        dm = DemandModel({"tau": self.dm_template.tau, "M": self.dm_template.M})

        F_prev = 0
        budget = float(E_GIVE[0])
        records = []
        print(f"  [{label}] 初始预算={budget:.1f}")

        for stage in range(self.n_stages):
            # Bass 扩散
            dm.compute_bass_diffusion(stage)
            od_upper = dm.UN.copy()

            # 构建优化器（可能覆盖 Gurobi 参数）
            opt_kwargs = {
                "tsen": self.tsen,
                "stage": stage,
                "initial_budget": budget,
                "prev_fleet": F_prev,
            }
            if phase_config is not None:
                opt_kwargs["time_limit"] = phase_config["time_limit"]
                opt_kwargs["bps_override"] = phase_config["bps"]
                opt_kwargs["mip_gap_override"] = phase_config["mip_gap"]

            optimizer = StageOptimizer(**opt_kwargs)

            # 决定是否嵌入 VF / 终端残值
            solve_kwargs = {
                "od_upper": od_upper,
                "wom": dm.wom,
            }
            if use_vf:
                solve_kwargs["gamma"] = GAMMA
                if stage < self.n_stages - 1 and self.value_functions[stage] is not None:
                    solve_kwargs["stage_vf"] = self.value_functions[stage]
                elif stage == self.n_stages - 1:
                    # 最后阶段使用终端残值
                    solve_kwargs["terminal_resid"] = True

            result = optimizer.solve(**solve_kwargs)
            if result is None:
                print(f"  [{label}] 阶段 {stage+1} 无可行解。")
                return None

            optimal_fleet = result["fleet_size"]
            delta_F = optimal_fleet - F_prev

            rec = StageRecord(
                stage=stage,
                fleet_size=optimal_fleet,
                delta_fleet=delta_F,
                wom_pre=dm.wom,
                wom_post=result["wom_post"],
                objective=result["current_profit"],  # NOTE: Ez纯当期运营利润
                total_served=result["total_served"],
                total_unmet=result["total_unmet"],
                budget=budget,
                status=result["status"],
                mip_gap=result["mip_gap"],
                solve_time=result["solve_time_sec"],
            )
            records.append(rec)

            # 状态转移
            dm.wom = result["wom_post"]  # 使用 MILP 内部计算的 WOM

            if stage < self.n_stages - 1:
                e_give_next = float(E_GIVE[stage + 1]) if (stage + 1) < len(E_GIVE) else 0.0
                # current_profit = revenue - move_cost - C_V*fleet_size，已包含全部车队持有成本
                # 不需要再额外扣除 C_V * delta_F（否则新增车辆成本会被重复扣除）
                budget_old = budget
                budget = budget + result["current_profit"] + e_give_next  # NOTE: 
                print(f"  [{label}] 阶段{stage+1}→{stage+2}: "
                      f"budget {budget_old:.1f} + profit {result['current_profit']:.1f} "
                      f"+ E_give {e_give_next:.1f} = {budget:.1f}")

            F_prev = optimal_fleet

        return records

    # ======================== 反向更新 ========================

    def _backward_update(self, records: List[StageRecord], alpha: float):
        """反向更新价值函数斜率（阶段 N-2 → 0）。

        对每个阶段 z：
          1. 计算观测价值：v_hat = E_{z+1} + gamma * V_{z+1}(S_{z+1}^post)
          2. 估计边际价值（有限差分近似）
          3. 平滑更新 + 凹性投影
        """
        for z in range(self.n_stages - 2, -1, -1):
            vf = self.value_functions[z]
            if vf is None:
                continue

            rec_next = records[z + 1]  # 下一阶段的记录

            # HACK:计算阶段 z+1 的总价值（运营利润 + 后续 VF 估计）
            if z + 1 < self.n_stages - 1 and self.value_functions[z + 1] is not None:
                future_val = self.value_functions[z + 1].evaluate(
                    rec_next.fleet_size, rec_next.wom_post
                )
            elif z + 1 == self.n_stages - 1:
                future_val = C_RESID * rec_next.fleet_size
            else:
                future_val = 0.0

            observed_total_value = rec_next.objective + GAMMA * future_val ###NOTE:

            # ---- 车队维度：边际价值估计 ----
            fleet_marginals = self._estimate_fleet_marginals(
                observed_total_value, rec_next.fleet_size, vf.vf_fleet
            )
            vf.vf_fleet.update_slopes(fleet_marginals, alpha)

            # ---- 口碑维度：边际价值估计 ----
            wom_marginals = self._estimate_wom_marginals(
                observed_total_value, records[z].wom_post, vf.vf_wom
            )
            vf.vf_wom.update_slopes(wom_marginals, alpha)

    def _estimate_fleet_marginals(
        self,
        total_value: float,
        fleet_val: float,
        vf: PiecewiseLinearVF,
    ) -> List[float]:
        """估计车队各段的边际价值。

        使用简化方法：假设总价值与车队大小近似成凹关系，
        按当前车队落在的分段位置分配边际价值。
        """
        n = vf.n_segments
        marginals = []
        avg_marginal = total_value / max(fleet_val, 1.0)

        #FIXME: fleet_marginals 和 wom_marginals 的分段分配方法
        for k in range(n):
            seg_center = (vf.breakpoints[k] + vf.breakpoints[k + 1]) / 2.0
            if fleet_val > 1e-6:
                # 边际递减：靠近原点的段边际更高
                ratio = max(0.1, 1.0 - seg_center / max(fleet_val * 2, 1.0))
            else:
                ratio = 1.0 / (k + 1)
            marginals.append(avg_marginal * ratio)

        return marginals

    def _estimate_wom_marginals(
        self,
        total_value: float,
        wom_val: float,
        vf: PiecewiseLinearVF,
    ) -> List[float]:
        """估计口碑各段的边际价值。"""
        n = vf.n_segments
        marginals = []
        
        # FIXME:口碑对利润的敏感度：粗略估计
        wom_range = vf.breakpoints[-1] - vf.breakpoints[0]
        avg_marginal = total_value / max(wom_range, 1.0) * 0.5   
        #NOTE:除以 wom_range（口碑的最大值减最小值，即全量程），口碑每提升 1 个全量程的单位，平均能带来多少总利润
        
        #ANCHOR:0.5这是一个纯粹的经验“阻尼”系数（调节敏感度）。
        # 因为直接把巨大的总利润平摊给范围很窄的口碑（比如口碑范围可能只有 -5 到 5），
        # 会导致算出来的边际价值大得离谱。乘以 0.5 是为了让“口碑”对未来预估的影响稍微弱一点，
        # 防止模型因为口碑的一点点变化就产生剧烈波动。

        for k in range(n):
            seg_center = (vf.breakpoints[k] + vf.breakpoints[k + 1]) / 2.0
            # 正口碑区域边际值较高，NOTE:负口碑区域边际值较低
            if seg_center > 0:
                ratio = max(0.1, 1.0 - seg_center / max(wom_range, 1.0))
            else:
                ratio = 0.5
            marginals.append(max(0.0, avg_marginal * ratio))

        return marginals

    # ======================== 学习率 ========================

    def _get_alpha(self, n: int) -> float:
        """计算第 n 次迭代的学习率。"""
        if ALPHA_DECAY == "harmonic":
            return ALPHA_INIT / n  #NOTE:调和级数衰减：初始值（0.5）除以迭代次数（n）
        else:
            return ALPHA_INIT

    # ======================== 最终评估 ========================

    def evaluate(self) -> Optional[List[StageRecord]]:
        """用训练好的价值函数做一次完整前向求解。"""
        print("\n" + "=" * 60)
        print("  [ADP] 最终策略评估")
        print("=" * 60)

        # 使用 final 阶段配置
        final_phase = TRAINING_PHASES[-1] if TRAINING_PHASES else None

        records = self._forward_pass(
            phase_config=final_phase,
            use_vf=True,
            label="final_eval",
        )

        if records is not None:
            self._print_evaluation_summary(records)

        return records

    # ======================== 增量保存 ========================

    def _append_iteration_log(self, log: IterationLog):
        """追加单条迭代日志到 training_log.txt（每次迭代后调用）。"""
        log_path = os.path.join(self.output_dir, "training_log.txt")
        with open(log_path, "a", encoding="utf-8") as f:
            profits = [r.objective for r in log.stage_records]
            while len(profits) < self.n_stages:
                profits.append(0.0)
            f.write(
                f"{log.iteration},{log.phase_label},"
                f"{log.total_profit:.2f},"
                f"{','.join(f'{p:.2f}' for p in profits)},"
                f"{log.wall_time:.1f}\n"
            )

    def _save_vf_snapshot(self, iteration: int, phase_label: str):
        """追加当前迭代的价值函数斜率快照到 value_functions.txt。"""
        vf_path = os.path.join(self.output_dir, "value_functions.txt")
        with open(vf_path, "a", encoding="utf-8") as f:
            f.write(f"--- 迭代 {iteration} ({phase_label}) ---\n")
            for z in range(self.n_stages - 1):
                vf = self.value_functions[z]
                if vf is None:
                    continue
                f.write(f"=== 阶段 {z} 价值函数 ===\n")
                f.write(f"车队断点: {vf.vf_fleet.breakpoints}\n")
                f.write(f"车队斜率: {[f'{s:.4f}' for s in vf.vf_fleet.slopes]}\n")
                f.write(f"口碑断点: {vf.vf_wom.breakpoints}\n")
                f.write(f"口碑斜率: {[f'{s:.4f}' for s in vf.vf_wom.slopes]}\n")
            f.write("\n")

    # ======================== 最终汇总保存 ========================

    def save_results(self):
        """保存最终价值函数（训练结束后调用）。

        注意：training_log.txt 和 value_functions.txt 已在每次迭代后增量写入，
        此方法额外保存一份最终价值函数的独立文件，方便快速查看最终结果。
        """
        final_vf_path = os.path.join(self.output_dir, "value_functions_final.txt")
        with open(final_vf_path, "w", encoding="utf-8") as f:
            for z in range(self.n_stages - 1):
                vf = self.value_functions[z]
                if vf is None:
                    continue
                f.write(f"=== 阶段 {z} 价值函数 ===\n")
                f.write(f"车队断点: {vf.vf_fleet.breakpoints}\n")
                f.write(f"车队斜率: {[f'{s:.4f}' for s in vf.vf_fleet.slopes]}\n")
                f.write(f"口碑断点: {vf.vf_wom.breakpoints}\n")
                f.write(f"口碑斜率: {[f'{s:.4f}' for s in vf.vf_wom.slopes]}\n\n")

        print(f"  [ADP] 结果已保存至 {self.output_dir}/")

    # ======================== 打印工具 ========================

    def _print_iteration_summary(
        self, iteration, phase, records, wall_time, alpha
    ):
        """打印单次迭代摘要。"""
        total_profit = sum(r.objective for r in records)
        fleets = [r.fleet_size for r in records]
        woms = [r.wom_post for r in records]
        print(
            f"  [迭代 {iteration:3d} | {phase}] "
            f"总利润={total_profit:8.1f}  "
            f"车队={fleets}  WOM=[{', '.join(f'{w:.3f}' for w in woms)}]  "
            f"alpha={alpha:.4f}  耗时={wall_time:.1f}s"
        )

    def _print_evaluation_summary(self, records: List[StageRecord]):
        """打印最终评估结果。"""
        print("\n" + "─" * 60)
        print(f"{'指标':<14} | " + " | ".join(f"{'阶段'+str(z+1):>8}" for z in range(self.n_stages)))
        print("─" * 60)

        rows = [
            ("运营利润 E", [f"{r.objective:.1f}" for r in records]),
            ("累计车队 F", [f"{r.fleet_size}" for r in records]),
            ("新增车辆 dF", [f"{r.delta_fleet}" for r in records]),
            ("WOM(决策后)", [f"{r.wom_post:.4f}" for r in records]),
            ("总服务量", [f"{r.total_served:.0f}" for r in records]),
            ("未满足需求", [f"{r.total_unmet:.0f}" for r in records]),
            ("MIP Gap", [f"{r.mip_gap:.4f}" for r in records]),
            ("求解时间(秒)", [f"{r.solve_time:.1f}" for r in records]),
        ]
        for label, vals in rows:
            print(f"{label:<14} | " + " | ".join(f"{v:>8}" for v in vals))

        total_profit = sum(r.objective for r in records)
        print("─" * 60)
        print(f"  总利润 (Sigma E_Z) = {total_profit:.2f}")

        if self.greedy_records is not None:
            greedy_total = sum(r.objective for r in self.greedy_records)
            improvement = (total_profit - greedy_total) / abs(greedy_total) * 100
            print(f"  贪心基准总利润      = {greedy_total:.2f}")
            print(f"  ADP 提升            = {improvement:+.2f}%")
