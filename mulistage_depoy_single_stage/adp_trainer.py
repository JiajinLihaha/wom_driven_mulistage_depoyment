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
import math
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from config import (
    N_STAGES,
    C_V,
    C_A,
    E_GIVE,
    GAMMA,
    ALPHA_INIT,
    ALPHA_DECAY,
    C_RESID,
    LAMBDA_1,
    LAMBDA_2,
    BETA_1,
    BETA_2,
    DELTA,
    P_MIN,
    VF_FLEET_SEGMENTS,
    VF_WOM_SEGMENTS,
    VF_FLEET_RANGE,
    VF_WOM_RANGE,
    TRAINING_PHASES,
    VF_INIT_CONSERVATIVE,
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
    total_demand: float = 0.0     # 总需求量（od 矩阵之和）
    avg_price: float = 0.0        # 加权平均定价（按服务量加权）
    budget: float = 0.0
    status: str = ""
    mip_gap: float = 0.0
    solve_time: float = 0.0
    # 用于解析梯度计算口碑边际价值
    prices: np.ndarray = field(default=None, repr=False)   # 定价矩阵 p[i,j,t]
    od: np.ndarray = field(default=None, repr=False)       # 需求矩阵 od[i,j,t]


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
            f.write("迭代,阶段,总利润,"
                    "阶段1利润,阶段2利润,阶段3利润,阶段4利润,"
                    "阶段1均价,阶段2均价,阶段3均价,阶段4均价,"
                    "阶段1需求,阶段2需求,阶段3需求,阶段4需求,"
                    "阶段1服务,阶段2服务,阶段3服务,阶段4服务,"
                    "阶段1未满足,阶段2未满足,阶段3未满足,阶段4未满足,"
                    "耗时(秒)\n")
        # 清空价值函数快照文件
        vf_path = os.path.join(self.output_dir, "value_functions.txt")
        with open(vf_path, "w", encoding="utf-8") as f:
            f.write("")

    # ======================== 贪心初始化 ========================

    def greedy_init(self):        # NOTE:看文献有没有相关初始化价值函数斜率的参考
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

        # 打印贪心初始化结果（与 ADP 迭代格式一致）
        total_profit = sum(r.objective for r in records)
        fleets = [r.fleet_size for r in records]
        woms = [r.wom_post for r in records]
        print(
            f"\n  [贪心基准 | greedy_init] "
            f"总利润={total_profit:8.1f}  "
            f"车队={fleets}  WOM=[{', '.join(f'{w:.3f}' for w in woms)}]"
        )
        header = f"  {'阶段':<6} | {'平均定价':>8} | {'总需求量':>8} | {'总服务量':>8} | {'未满足需求':>10} | {'运营利润':>10}"
        print(header)
        print(f"  {'─' * len(header)}")
        for r in records:
            print(
                f"  阶段{r.stage+1:<3} | "
                f"{r.avg_price:>8.2f} | "
                f"{r.total_demand:>8.1f} | "
                f"{r.total_served:>8.0f} | "
                f"{r.total_unmet:>10.1f} | "
                f"{r.objective:>10.1f}"
            )

        # 写入日志文件（作为第 0 次迭代）
        greedy_log = IterationLog(
            iteration=0,
            phase_label="greedy_init",
            stage_records=records,
            total_profit=total_profit,
            wall_time=0.0,
        )
        self._append_iteration_log(greedy_log)

        # 用 LP 松弛的有限差分法估计边际价值
        self._init_slopes_from_lp_dual(records)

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

    def _init_slopes_from_lp_dual(self, records: List[StageRecord]):
        """基于 LP 有限差分 + MNL 解析梯度估计初始斜率。

        车队维度：LP 松弛有限差分（fleet 直接影响 LP 目标）
        口碑维度：MNL 解析梯度（LP 差分对口碑无效，改用需求模型导数）
        """
        fleet_bps = create_uniform_breakpoints(VF_FLEET_RANGE, VF_FLEET_SEGMENTS)
        wom_bps = create_uniform_breakpoints(VF_WOM_RANGE, VF_WOM_SEGMENTS)

        for z in range(self.n_stages - 1):
            next_r = records[z + 1]
            stage_idx = z + 1  # 要求解的下一阶段

            # ---- 准备 LP 求解所需的需求模型状态 ----
            dm = DemandModel({"tau": self.dm_template.tau, "M": self.dm_template.M})
            for s in range(stage_idx + 1):
                dm.compute_bass_diffusion(s)
            od_upper = dm.UN.copy()

            # 贪心解的操作点
            greedy_fleet = float(next_r.fleet_size)
            greedy_wom = float(records[z].wom_post)  # 进入阶段 z+1 的 WOM
            greedy_budget = float(next_r.budget)

            print(f"  [LP-Init] 阶段 {z}: 求解 LP 松弛估计边际价值 "
                  f"(fleet={greedy_fleet}, wom={greedy_wom:.3f}, budget={greedy_budget:.0f})")

            # ---- 车队维度：在断点处逐段求 LP ----
            fleet_slopes = self._compute_fleet_slopes_by_lp(
                stage_idx, od_upper, greedy_wom, greedy_budget, fleet_bps
            )
            print(f"    车队原始斜率: {[f'{s:.2f}' for s in fleet_slopes]}")

            # ---- 口碑维度：多阶段前向模拟差分 ----
            wom_slopes = self._compute_wom_slopes_by_simulation(
                stage_z=z,
                records=records,
                wom_bps=wom_bps,
            )
            print(f"    口碑模拟斜率: {[f'{s:.2f}' for s in wom_slopes]}")

            # 乘以折扣因子 γ（价值函数代表折扣后的未来价值）
            fleet_slopes = [s * GAMMA for s in fleet_slopes]
            wom_slopes = [s * GAMMA for s in wom_slopes]

            # 乘以保守因子（LP 松弛估计偏乐观，抑制前几轮过度扩张）
            fleet_slopes = [s * VF_INIT_CONSERVATIVE for s in fleet_slopes]
            wom_slopes = [s * VF_INIT_CONSERVATIVE for s in wom_slopes]

            self.value_functions[z] = StageValueFunction(
                vf_fleet=PiecewiseLinearVF(fleet_bps, fleet_slopes),
                vf_wom=PiecewiseLinearVF(wom_bps, wom_slopes),
            )
            # 凹性投影（确保斜率单调递减）
            self.value_functions[z].vf_fleet._project_concave()
            self.value_functions[z].vf_wom._project_concave()

    def _compute_fleet_slopes_by_lp(
        self,
        stage_idx: int,
        od_upper: np.ndarray,
        wom: float,
        budget: float,
        fleet_bps: List[float],
    ) -> List[float]:
        """通过 LP 有限差分计算车队各段斜率。

        在相邻断点处分别求解 LP，用目标值之差除以段宽得到斜率。
        """
        n_seg = len(fleet_bps) - 1
        # 在每个断点处求解 LP（固定车队、固定 WOM）
        bp_objectives = []
        for bp_val in fleet_bps:
            # 检查预算可行性
            if bp_val * C_V > budget + 1e-3:
                bp_objectives.append(None)  # 预算不足，不可行
                continue
            opt = StageOptimizer(
                tsen=self.tsen, stage=stage_idx,
                initial_budget=budget, prev_fleet=0,
            )
            obj = opt.solve_lp_relaxation(
                od_upper=od_upper, wom=wom, fixed_fleet=bp_val
            )
            bp_objectives.append(obj)

        # 计算各段斜率
        slopes = []
        for k in range(n_seg):
            obj_low = bp_objectives[k]
            obj_high = bp_objectives[k + 1]
            seg_width = fleet_bps[k + 1] - fleet_bps[k]
            if obj_low is not None and obj_high is not None and seg_width > 1e-6:
                slope = (obj_high - obj_low) / seg_width
            elif obj_low is not None and obj_high is None:
                # 高端不可行：边际价值为 0（超出预算范围）
                slope = 0.0
            else:
                # 低端也不可行：使用前一段的斜率或默认值
                slope = slopes[-1] if slopes else 0.0
            slopes.append(max(slope, 0.0))  # 非负约束

        return slopes

    # def _compute_wom_slopes_analytical(
    #     self,
    #     od_upper: np.ndarray,
    #     prices: np.ndarray,
    #     fleet: float,
    #     wom_bps: List[float],
    # ) -> List[float]:
    #     """用 MNL 解析梯度计算口碑各段斜率。

    #     对每个 WOM 分段，在中点处计算：
    #       ∂V/∂WOM = Σ_{i,j,t} ∂D_{ijt}/∂WOM · (p·τ - c_a·τ) · 服务能力系数

    #     其中 ∂D/∂WOM = UN_{ijt} · P_{ijt} · δ · β₂
    #          P_{ijt} = exp(δ · (β₁·p·τ + β₂·WOM))

    #     服务能力系数 = min(fleet / Σ demand, 1) 用于折扣因车队容量不足
    #     而无法服务的需求增量。
    #     """
    #     n_seg = len(wom_bps) - 1

    #     # 构建活跃 OD 列表和对应参数
    #     active_ods = []  # [(i, j, t, UN, p, tau), ...]
    #     for aid in self.tsen.service_arcs:
    #         a = self.tsen.arcs[aid]
    #         i, j, t = a.origin, a.dest, a.time_start
    #         un_val = float(od_upper[i, j, t])
    #         if un_val <= 0.5:  # OD_ACTIVE_THRESHOLD
    #             continue
    #         p_val = float(prices[i, j, t]) if prices is not None else P_MIN
    #         tau_val = float(self.tsen.tau[i, j])
    #         active_ods.append((i, j, t, un_val, p_val, tau_val))

    #     slopes = []
    #     for k in range(n_seg):
    #         wom_mid = (wom_bps[k] + wom_bps[k + 1]) / 2.0

    #         total_grad = 0.0
    #         total_demand = 0.0

    #         for (i, j, t, un_val, p_val, tau_val) in active_ods:
    #             # MNL 选择概率：P = exp(δ · (β₁·p·τ + β₂·WOM))
    #             V_a = BETA_1 * p_val * tau_val + BETA_2 * wom_mid
    #             P_val = math.exp(DELTA * V_a)
    #             P_val = min(P_val, 1.0)  # 裁剪到 [0, 1]

    #             # 需求量
    #             demand = un_val * P_val
    #             total_demand += demand

    #             # ∂D/∂WOM = UN · P · δ · β₂
    #             dD_dWOM = un_val * P_val * DELTA * BETA_2

    #             # 每单位服务的净收入
    #             net_rev_per_unit = p_val * tau_val - C_A * tau_val
    #             if net_rev_per_unit <= 0:
    #                 continue

    #             total_grad += dD_dWOM * net_rev_per_unit

    #         # 服务能力折扣：当总需求 > 车队容量时，
    #         # 并非所有需求增量都能被服务
    #         if total_demand > 0 and fleet > 0:
    #             service_ratio = min(1.0, fleet / total_demand)   #FIXME:荒谬至极
    #         else:
    #             service_ratio = 0.0

    #         slope = total_grad * service_ratio
    #         slopes.append(max(slope, 0.0))  # 非负约束

    #     return slopes

    def _compute_fleet_slopes_by_milp(
        self,
        stage_idx: int,
        od_upper: np.ndarray,
        wom: float,
        budget: float,
        fleet_bps: List[float],
        operating_fleet: float,
        current_slopes: List[float],
    ) -> List[float]:
        """通过 MILP 有限差分计算操作点附近的车队各段斜率。

        只在操作点所在分段及相邻分段做真实 MILP 求解获取样本斜率，
        远端分段保持当前斜率不变（通过返回当前值实现 no-op 更新）。

        返回的斜率已乘以折扣因子 γ（与 current_slopes 尺度一致）。

        Args:
            stage_idx:       目标阶段索引
            od_upper:        OD 上界矩阵
            wom:             进入该阶段的口碑值
            budget:          该阶段的预算
            fleet_bps:       车队 VF 断点列表
            operating_fleet: 前向解的操作点车队规模
            current_slopes:  当前 VF 各段斜率（已含 γ，未探测段直接返回）

        Returns:
            各段目标斜率列表（已含 γ）
        """
        n_seg = len(fleet_bps) - 1

        # ---- 1. 找到操作点所在分段 k* ----
        k_star = n_seg - 1  # 默认最后一段
        for k in range(n_seg):
            if operating_fleet <= fleet_bps[k + 1] + 1e-6:
                k_star = k
                break

        # ---- 2. 确定需要探测的断点索引 ----
        # 操作点分段两端 + 相邻分段的外端
        probe_bp_indices = {k_star, k_star + 1}
        if k_star > 0:
            probe_bp_indices.add(k_star - 1)
        if k_star + 2 <= n_seg:
            probe_bp_indices.add(k_star + 2)
        probe_bp_indices = sorted(probe_bp_indices)

        # ---- 3. 在探测断点处求解 MILP ----
        bp_profits: dict = {}  # {断点索引: 利润 or None}
        for bp_idx in probe_bp_indices:
            bp_val = fleet_bps[bp_idx]
            # 预算可行性检查
            if bp_val * C_V > budget + 1e-3:
                bp_profits[bp_idx] = None
                continue
            # 构建优化器（探测专用参数：短时间、宽精度）
            opt = StageOptimizer(
                tsen=self.tsen,
                stage=stage_idx,
                initial_budget=budget,
                prev_fleet=int(operating_fleet),
                time_limit=180,            # 探测用 90s
                mip_gap_override=0.05,    # 精度放宽
            )
            result = opt.solve(
                od_upper=od_upper,
                wom=wom,
                fixed_fleet=bp_val,       # 固定车队规模
            )
            if result is not None:
                bp_profits[bp_idx] = result["current_profit"]
            else:
                bp_profits[bp_idx] = None

        # ---- 4. 计算有样本的分段斜率，无样本段保持当前值 ----
        target_slopes = list(current_slopes)  # 默认保持当前斜率（已含 γ）
        for k in range(n_seg):
            if k in bp_profits and (k + 1) in bp_profits:
                obj_low = bp_profits[k]
                obj_high = bp_profits[k + 1]
                seg_width = fleet_bps[k + 1] - fleet_bps[k]
                if obj_low is not None and obj_high is not None and seg_width > 1e-6:
                    # 新样本斜率 × γ
                    target_slopes[k] = max((obj_high - obj_low) / seg_width, 0.0) * GAMMA
                elif obj_low is not None and obj_high is None:
                    target_slopes[k] = 0.0  # 高端不可行

        return target_slopes

    # ======================== WOM 多阶段模拟差分 ========================

    def _simulate_forward_lp(
        self,
        start_stage: int,
        wom_init: float,
        records: List[StageRecord],
    ) -> float | None:
        """从给定阶段和 WOM 状态开始，用 LP 松弛前向模拟到最后阶段。

        固定各阶段的车队规模和预算（取自 records），仅让 WOM 自然传播。
        返回累计折扣利润 Σ γ^t · profit_t。

        Args:
            start_stage: 模拟起始阶段索引
            wom_init:    起始 WOM 值
            records:     当前前向解的各阶段记录（提供 fleet/budget）

        Returns:
            累计折扣利润（float），任何阶段无解时返回 None
        """
        wom = wom_init
        total_discounted_profit = 0.0

        for s in range(start_stage, self.n_stages):
            # 重建阶段 s 的需求模型
            dm = DemandModel({"tau": self.dm_template.tau, "M": self.dm_template.M})
            for ss in range(s + 1):
                dm.compute_bass_diffusion(ss)
            od_upper = dm.UN.copy()

            fleet_s = float(records[s].fleet_size)
            budget_s = float(records[s].budget)

            # LP 松弛求解（固定车队，变化 WOM）
            opt = StageOptimizer(
                tsen=self.tsen, stage=s,
                initial_budget=budget_s, prev_fleet=0,
            )
            result = opt.solve_lp_relaxation(
                od_upper=od_upper, wom=wom, fixed_fleet=fleet_s,
                return_details=True,
            )
            if result is None:
                return None

            # 累计折扣利润
            gamma_power = GAMMA ** (s - start_stage)
            total_discounted_profit += gamma_power * result['profit']

            # WOM 状态转移
            wom = result['wom_post']

        return total_discounted_profit

    def _compute_wom_slopes_by_simulation(
        self,
        stage_z: int,
        records: List[StageRecord],
        wom_bps: List[float],
    ) -> List[float]:
        """多阶段前向模拟法计算 WOM 各段斜率。

        对每个 WOM 断点值，从阶段 z+1 前向模拟到阶段 N，
        让 WOM 自然传播（WOM → 需求 → 服务/未满足 → 新 WOM），
        累计折扣利润的差分即为各段斜率。

        Args:
            stage_z:  VF 所属阶段索引（VF[z] 指导阶段 z+1 的决策）
            records:  当前前向解的各阶段记录
            wom_bps:  WOM 价值函数断点列表

        Returns:
            各段斜率列表（未含 γ，调用方需自行乘以 GAMMA）
        """
        n_seg = len(wom_bps) - 1
        start_stage = stage_z + 1

        # 在每个 WOM 断点处模拟
        bp_values = []
        for wom_start in wom_bps:
            val = self._simulate_forward_lp(
                start_stage=start_stage,
                wom_init=wom_start,
                records=records,
            )
            bp_values.append(val)

        # 计算各段斜率
        slopes = []
        for k in range(n_seg):
            v_low = bp_values[k]
            v_high = bp_values[k + 1]
            seg_width = wom_bps[k + 1] - wom_bps[k]
            if v_low is not None and v_high is not None and seg_width > 1e-6:
                slope = (v_high - v_low) / seg_width
            elif v_low is not None and v_high is None:
                slope = 0.0
            else:
                slope = slopes[-1] if slopes else 0.0
            slopes.append(max(slope, 0.0))  # 非负约束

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

            # 计算加权平均定价（与单阶段输出一致）
            flows = result["flows"]
            weighted_price_total = 0.0
            for aid in self.tsen.service_arcs:
                served = float(flows[aid])
                if served <= 1e-9:
                    continue
                arc = self.tsen.arcs[aid]
                weighted_price_total += result["prices"][arc.origin, arc.dest, arc.time_start] * served
            avg_price = weighted_price_total / result["total_served"] if result["total_served"] > 1e-9 else 0.0
            total_demand = float(np.sum(result["od"]))

            rec = StageRecord(
                stage=stage,
                fleet_size=optimal_fleet,
                delta_fleet=delta_F,
                wom_pre=dm.wom,
                wom_post=result["wom_post"],
                objective=result["current_profit"],  # NOTE: Ez纯当期运营利润
                total_served=result["total_served"],
                total_unmet=result["total_unmet"],
                total_demand=total_demand,
                avg_price=avg_price,
                budget=budget,
                status=result["status"],
                mip_gap=result["mip_gap"],
                solve_time=result["solve_time_sec"],
                prices=result["prices"],              # 定价矩阵
                od=result["od"],                       # 需求矩阵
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

        车队维度：MILP 有限差分（操作点附近真实 MILP 求解）
        口碑维度：MNL 解析梯度估计分段边际

        具体流程：
          1. 重建阶段 z+1 的需求模型，获取 OD 上界矩阵
          2. 车队：在操作点附近用真实 MILP 差分计算边际价值
          3. 口碑：利用前向解的价格和需求，解析计算梯度
          4. 平滑更新 → PAVA 凹性投影
        """
        for z in range(self.n_stages - 2, -1, -1):
            vf = self.value_functions[z]
            if vf is None:
                continue

            rec_next = records[z + 1]
            rec_curr = records[z]
            stage_idx = z + 1

            # ---- 重建阶段 z+1 的需求模型 ----
            dm = DemandModel({"tau": self.dm_template.tau, "M": self.dm_template.M})
            for s in range(stage_idx + 1):
                dm.compute_bass_diffusion(s)
            od_upper = dm.UN.copy()

            budget = rec_next.budget
            greedy_fleet = float(rec_next.fleet_size)
            greedy_wom = float(rec_curr.wom_post)  # 进入阶段 z+1 的 WOM

            # ---- 车队维度：MILP 有限差分估计分段边际 ----
            fleet_marginals = self._compute_fleet_slopes_by_milp(
                stage_idx, od_upper, greedy_wom, budget,
                list(vf.vf_fleet.breakpoints),
                operating_fleet=greedy_fleet,
                current_slopes=list(vf.vf_fleet.slopes),
            )
            # fleet_marginals 已含 γ 且未探测段为当前值（no-op）
            vf.vf_fleet.update_slopes(fleet_marginals, alpha)

            # ---- 口碑维度：多阶段前向模拟差分 ----
            wom_marginals = self._compute_wom_slopes_by_simulation(
                stage_z=z,
                records=records,
                wom_bps=list(vf.vf_wom.breakpoints),
            )
            wom_marginals = [m * GAMMA for m in wom_marginals]
            vf.vf_wom.update_slopes(wom_marginals, alpha)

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
            avg_prices = [r.avg_price for r in log.stage_records]
            demands = [r.total_demand for r in log.stage_records]
            serveds = [r.total_served for r in log.stage_records]
            unmets = [r.total_unmet for r in log.stage_records]
            # 补齐到 n_stages 长度
            while len(profits) < self.n_stages:
                profits.append(0.0)
                avg_prices.append(0.0)
                demands.append(0.0)
                serveds.append(0.0)
                unmets.append(0.0)
            f.write(
                f"{log.iteration},{log.phase_label},"
                f"{log.total_profit:.2f},"
                f"{','.join(f'{p:.2f}' for p in profits)},"
                f"{','.join(f'{p:.2f}' for p in avg_prices)},"
                f"{','.join(f'{d:.1f}' for d in demands)},"
                f"{','.join(f'{s:.0f}' for s in serveds)},"
                f"{','.join(f'{u:.1f}' for u in unmets)},"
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
        """打印单次迭代摘要（含各阶段运营指标明细）。"""
        total_profit = sum(r.objective for r in records)
        fleets = [r.fleet_size for r in records]
        woms = [r.wom_post for r in records]
        print(
            f"\n  [迭代 {iteration:3d} | {phase}] "
            f"总利润={total_profit:8.1f}  "
            f"车队={fleets}  WOM=[{', '.join(f'{w:.3f}' for w in woms)}]  "
            f"alpha={alpha:.4f}  耗时={wall_time:.1f}s"
        )
        # 各阶段运营指标明细表
        header = f"  {'阶段':<6} | {'平均定价':>8} | {'总需求量':>8} | {'总服务量':>8} | {'未满足需求':>10} | {'运营利润':>10}"
        print(header)
        print(f"  {'─' * len(header)}")
        for r in records:
            print(
                f"  阶段{r.stage+1:<3} | "
                f"{r.avg_price:>8.2f} | "
                f"{r.total_demand:>8.1f} | "
                f"{r.total_served:>8.0f} | "
                f"{r.total_unmet:>10.1f} | "
                f"{r.objective:>10.1f}"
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
            ("平均定价", [f"{r.avg_price:.2f}" for r in records]),
            ("总需求量", [f"{r.total_demand:.1f}" for r in records]),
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
