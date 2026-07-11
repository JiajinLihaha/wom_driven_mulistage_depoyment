"""
ADP 训练引擎
===============
实现近似动态规划的前向求解—反向更新双循环训练框架。

核心流程：
  1. 贪心初始化 —— 用原始贪心解的边际利润估计初始斜率
  2. 分阶段训练 —— small → medium → final 三阶段递进
  3. 每次迭代：前向求解 4 阶段 → 反向更新价值函数斜率
  4. 最终策略评估 —— 用训练好的 VF 做一次完整前向求解

价值函数架构（Family of PWL）：
  - V̄_z(F, WOM) = V̄_z^{ω}(F)，其中 ω = bin(WOM)
  - 每阶段维护 M 个 WOM 区间，每个区间一套车队 PWL
  - WOM 作为 pre-decision 已知参数索引，不参与 MILP 优化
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
    C_A,
    DAYS_PER_STAGE,
    E_GIVE,
    GAMMA,
    ALPHA_INIT,
    ALPHA_DECAY,
    LAMBDA_1,
    LAMBDA_2,
    BETA_1,
    BETA_2,
    DELTA,
    P_MIN,
    TRAINING_PHASES,
    VF_INIT_CONSERVATIVE,
    VF_WARMUP_ITERS,
    N_WOM_BINS,
    WOM_BIN_EDGES_BY_STAGE,
    # 自适应断点参数
    TARGET_INIT_SEG_WIDTH,
    MIN_INIT_SEGMENTS,
    FLEET_RANGE_MULTIPLIER,
    MIN_FLEET_RANGE,
    HARD_MAX_FLEET,
    RANGE_EXTEND_TRIGGER,
    RANGE_EXTEND_SEGMENTS,
    ADAPTIVE_BP_SLOPE_THRESHOLD,
    ADAPTIVE_BP_MAX_SEGMENTS,
    ADAPTIVE_BP_MIN_WIDTH,
)
from demand import DemandModel
from model import StageOptimizer
from network import TSEN
from value_function import (
    PiecewiseLinearVF,
    FamilyPWLValueFunction,
    create_uniform_breakpoints,
    create_adaptive_breakpoints,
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
    avg_choice_prob: float = 0.0  # 加权平均选择概率（按服务量加权）
    budget: float = 0.0
    status: str = ""
    mip_gap: float = 0.0
    solve_time: float = 0.0
    r_new: int = 0                   # 新租车辆数
    r_cont: int = 0                  # 续租车辆数
    total_lease_cost: float = 0.0    # 总租金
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
    """ADP 训练引擎（Family of PWL 版本）

    管理 Family of PWL 价值函数的初始化、训练迭代和最终评估。
    每阶段维护 M 个 WOM 区间，每个区间一套车队分段线性价值函数。
    """

    def __init__(self, tsen: TSEN, demand_model: DemandModel,
                 output_dir: str = "adp_results", file_prefix: str = ""):
        self.tsen = tsen
        self.dm_template = demand_model     # 用于每次迭代时克隆重置
        self.n_stages = N_STAGES
        self.output_dir = output_dir
        self.file_prefix = file_prefix

        # Family of PWL 价值函数（阶段 0 ~ N-2，最后阶段无 VF）
        self.family_vfs: List[Optional[FamilyPWLValueFunction]] = [
            None for _ in range(self.n_stages)
        ]

        # 训练日志
        self.iteration_logs: List[IterationLog] = []

        # 贪心基准解（用于初始化和对比）
        self.greedy_records: Optional[List[StageRecord]] = None

        # 初始化输出目录和日志文件表头
        os.makedirs(self.output_dir, exist_ok=True)
        log_filename = f"{self.file_prefix}_training_log.txt" if self.file_prefix else "training_log.txt"
        log_path = os.path.join(self.output_dir, log_filename)
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("迭代,阶段,总利润,"
                    "阶段1利润,阶段2利润,阶段3利润,阶段4利润,阶段5利润,阶段6利润,"
                    "阶段1均价,阶段2均价,阶段3均价,阶段4均价,阶段5均价,阶段6均价,"
                    "阶段1需求,阶段2需求,阶段3需求,阶段4需求,阶段5需求,阶段6需求,"
                    "阶段1服务,阶段2服务,阶段3服务,阶段4服务,阶段5服务,阶段6服务,"
                    "阶段1未满足,阶段2未满足,阶段3未满足,阶段4未满足,阶段5未满足,阶段6未满足,"
                    "阶段1选择概率,阶段2选择概率,阶段3选择概率,阶段4选择概率,阶段5选择概率,阶段6选择概率,"
                    "耗时(秒)\n")
        # 清空价值函数快照文件
        vf_filename = f"{self.file_prefix}_value_functions.txt" if self.file_prefix else "value_functions.txt"
        vf_path = os.path.join(self.output_dir, vf_filename)
        with open(vf_path, "w", encoding="utf-8") as f:
            f.write("")

    # ======================== 总利润计算 ========================

    def _compute_total_profit(self, records: List[StageRecord]) -> float:
        """计算总运营利润 Sum(E_Z)（租赁模式，无终端残值）。"""
        return sum(r.objective for r in records)           #NOTE：目前每个阶段只计算一天的利润，总利润的计算可以换成阶段90天的总利润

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

        # 打印贪心初始化结果（与 ADP 迭代格式一致）
        total_profit = self._compute_total_profit(records)
        fleets = [r.fleet_size for r in records]
        woms = [r.wom_post for r in records]
        print(
            f"\n  [贪心基准 | greedy_init] "
            f"总利润={total_profit:8.1f}  "
            f"车队={fleets}  WOM=[{', '.join(f'{w:.3f}' for w in woms)}]"
        )
        header = f"  {'阶段':<6} | {'平均定价':>8} | {'选择概率':>8} | {'总需求量':>8} | {'总服务量':>8} | {'未满足需求':>10} | {'运营利润':>10}"
        print(header)
        print(f"  {'─' * len(header)}")
        for r in records:
            print(
                f"  阶段{r.stage+1:<3} | "
                f"{r.avg_price:>8.2f} | "
                f"{r.avg_choice_prob:>7.1%} | "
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

        # 用 LP 松弛差分法对每个 WOM 区间估计车队边际价值
        self._init_slopes_from_lp(records)

        # 打印初始化结果
        for z in range(self.n_stages - 1):
            fvf = self.family_vfs[z]
            if fvf is not None:
                print(f"  [FamilyVF-{z}] WOM 分割点: {fvf.wom_bin_edges}")
                for omega in range(fvf.n_bins):
                    vf = fvf.fleet_vfs[omega]
                    print(f"    [ω={omega}] 车队斜率: {[f'{s:.2f}' for s in vf.slopes]}")

    def _init_slopes_from_lp(self, records: List[StageRecord]):
        """基于 LP 有限差分对每个 WOM 区间估计车队初始斜率。

        逐阶段自适应断点范围：
          - 根据贪心结果的车队规模计算各阶段的断点上限
          - F_max_z = max(F_greedy[z+1] * FLEET_RANGE_MULTIPLIER, MIN_FLEET_RANGE)
          - 段数由目标段宽 TARGET_INIT_SEG_WIDTH 自动计算

        对每个阶段 z 的每个 WOM 区间 ω：
          1. 取该区间的代表 WOM 值（区间中心）
          2. 在该 WOM 下用 LP 差分计算车队各段斜率
          3. 乘以折扣因子 γ 和保守因子
        """
        for z in range(self.n_stages - 1):
            next_r = records[z + 1]
            stage_idx = z + 1  # 要求解的下一阶段

            # ---- 逐阶段自适应断点范围 ----
            greedy_fleet = float(next_r.fleet_size)
            fleet_max_z = max(
                greedy_fleet * FLEET_RANGE_MULTIPLIER,
                MIN_FLEET_RANGE,
            )
            fleet_max_z = min(fleet_max_z, HARD_MAX_FLEET)  # 硬上限
            fleet_bps = create_adaptive_breakpoints(
                fleet_max=fleet_max_z,
                target_seg_width=TARGET_INIT_SEG_WIDTH,
                min_segments=MIN_INIT_SEGMENTS,
            )
            n_seg = len(fleet_bps) - 1
            print(f"\n  [LP-Init] 阶段 {z}: 贪心车队={greedy_fleet:.0f}, "
                  f"断点范围=[0, {fleet_max_z:.0f}], 段数={n_seg}, "
                  f"段宽={fleet_max_z / n_seg:.1f}")

            # ---- 准备 LP 求解所需的需求模型状态 ----
            dm = DemandModel({"tau": self.dm_template.tau, "M": self.dm_template.M})
            for s in range(stage_idx + 1):
                dm.compute_bass_diffusion(s)
            od_upper = dm.UN.copy()

            greedy_budget = float(next_r.budget)

            # ---- WOM 区间配置 ----
            bin_edges = WOM_BIN_EDGES_BY_STAGE[z]
            n_bins_z = len(bin_edges) + 1  # 从分割点推导 bin 数（VF[0] 为 1）
            # 计算每个区间的代表 WOM 值
            wom_centers = self._get_wom_centers(bin_edges)

            print(f"  [LP-Init] 阶段 {z}: 对 {n_bins_z} 个 WOM 区间分别估计车队斜率")

            fleet_vfs = []
            for omega, wom_c in enumerate(wom_centers):
                print(f"    [ω={omega}] WOM代表值={wom_c:.2f}, budget={greedy_budget:.0f}")

                # 在该 WOM 值下计算车队各段斜率
                fleet_slopes = self._compute_fleet_slopes_by_lp(
                    stage_idx, od_upper, wom_c, greedy_budget, fleet_bps
                )
                print(f"    [ω={omega}] 原始车队斜率: {[f'{s:.2f}' for s in fleet_slopes]}")

                # 乘以折扣因子 γ 和保守因子
                fleet_slopes = [
                    s * GAMMA * VF_INIT_CONSERVATIVE for s in fleet_slopes
                ]

                vf = PiecewiseLinearVF(
                    list(fleet_bps), fleet_slopes, alpha_init=ALPHA_INIT,
                )
                vf._project_concave()
                fleet_vfs.append(vf)

            self.family_vfs[z] = FamilyPWLValueFunction(bin_edges, fleet_vfs)

    @staticmethod
    def _get_wom_centers(bin_edges: List[float]) -> List[float]:
        """计算每个 WOM 区间的代表值（用于 LP 差分初始化）。

        对 M-1 个分割点 [w1, w2, ..., w_{M-1}]，区间定义为：
            ω=0:     (-∞, w1)   → 代表值 = w1 - 0.5
            ω=k:     [w_k, w_{k+1}) → 代表值 = (w_k + w_{k+1}) / 2
            ω=M-1:   [w_{M-1}, +∞)  → 代表值 = w_{M-1} + 1.0

        Args:
            bin_edges: M-1 个内部分割点

        Returns:
            M 个代表值列表
        """
        if not bin_edges:
            return [0.0]
            
        n_bins = len(bin_edges) + 1
        centers = []
        for omega in range(n_bins):
            if omega == 0:
                # 第一个区间：(-∞, w1)
                centers.append(bin_edges[0] - 0.5)
            elif omega == n_bins - 1:
                # 最后一个区间：[w_{M-1}, +∞)
                centers.append(bin_edges[-1] + 1.0)
            else:
                # 中间区间：[w_k, w_{k+1})
                centers.append((bin_edges[omega - 1] + bin_edges[omega]) / 2.0)
        return centers

    def _get_wom_marginal_value(self, stage_idx: int, wom: float, eval_f: float) -> float:
        """估计在给定状态下的 WOM 边际价值。
        
        WOM 的边际价值由两部分组成：
          1. 基础边际价值：相邻 WOM 区间的车队价值函数差值
          2. 需求放大效应：WOM 提升带来的需求增加 × 单位需求利润
        
        这使得 ADP 能够捕捉"前期低价抢占市场积累口碑，后期抬升价格"的策略。
        """
        if stage_idx >= self.n_stages - 1 or self.family_vfs[stage_idx] is None:
            return 0.0
        
        fvf = self.family_vfs[stage_idx]
        omega = fvf.get_wom_bin(wom)
        
        base_marginal = 0.0
        if omega < len(fvf.fleet_vfs) - 1:
            vf_curr = fvf.fleet_vfs[omega]
            vf_next = fvf.fleet_vfs[omega + 1]
            val_curr = vf_curr.evaluate(eval_f)
            val_next = vf_next.evaluate(eval_f)
            wom_centers = self._get_wom_centers(fvf.wom_bin_edges)
            w_curr = wom_centers[omega]
            w_next = wom_centers[omega + 1]
            if w_next > w_curr:
                base_marginal = (val_next - val_curr) / (w_next - w_curr)
        
        demand_lift_per_wom = BETA_2 / DELTA
        
        dm = DemandModel({"tau": self.dm_template.tau, "M": self.dm_template.M})
        for s in range(stage_idx + 2):
            dm.compute_bass_diffusion(s)
        avg_future_demand = float(np.mean(dm.UN))
        
        avg_tau = float(np.mean(self.tsen.tau))
        avg_profit_per_demand = P_MIN * avg_tau - C_A
        
        wom_demand_value = demand_lift_per_wom * avg_future_demand * avg_profit_per_demand
        
        total_marginal = max(0.0, base_marginal + GAMMA * wom_demand_value)
        
        return total_marginal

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
            opt = StageOptimizer(
                tsen=self.tsen, stage=stage_idx,
                initial_budget=budget, prev_fleet=int(bp_val),  #NOTE:pre_fleet
            )
            obj = opt.solve_lp_relaxation(
                od_upper=od_upper, wom=wom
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

    def _compute_fleet_slopes_by_milp(
        self,
        stage_idx: int,              # z+1阶段：目标阶段索引，在阶段z+1求解MILP
        od_upper: np.ndarray,        # z+1阶段：OD上界矩阵，根据stage_idx重建的需求
        wom: float,                  # z阶段：进入阶段z时的口碑值（pre-decision WOM）
        budget: float,               # z+1阶段：阶段z+1的预算约束
        fleet_bps: List[float],      # z阶段：当前价值函数family_vfs[z]的车队断点
        operating_fleet: float,      # z+1阶段：前向解在z+1阶段的车队规模（操作点）
        current_slopes: List[float], # z阶段：当前价值函数family_vfs[z]的各段斜率
        stage_vf=None,               # z+1阶段：阶段z+1的价值函数，嵌入到MILP中
    ) -> tuple:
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
            (target_slopes, updated_mask) 元组：
              - target_slopes: 各段目标斜率列表（已含 γ）
              - updated_mask:  各段是否有新 MILP 样本的布尔列表
        """
        n_seg = len(fleet_bps) - 1

        # ---- 1. 找到操作点所在分段 k* ----
        k_star = n_seg - 1  # 默认最后一段
        for k in range(n_seg):
            if operating_fleet <= fleet_bps[k + 1] + 1e-6:
                k_star = k
                break

        # ---- 2. 确定需要探测的断点索引 ----
        # 操作点分段两端 + 相邻分段的外端（扩大至±3个分段）
        probe_bp_indices = {k_star, k_star + 1}
        for offset in range(1, 4):
            if k_star - offset >= 0:
                probe_bp_indices.add(k_star - offset)
            if k_star + 1 + offset <= n_seg:
                probe_bp_indices.add(k_star + 1 + offset)
        probe_bp_indices = sorted(probe_bp_indices)

        # ---- 3. 在探测断点处求解 MILP ----
        bp_profits: dict = {}  # {断点索引: 利润 or None}
        for bp_idx in probe_bp_indices:
            bp_val = fleet_bps[bp_idx]
            # 构建优化器（探测专用参数：短时间、宽精度）
            opt = StageOptimizer(
                tsen=self.tsen,
                stage=stage_idx,              # z+1阶段：在阶段z+1求解
                initial_budget=budget,        # z+1阶段：阶段z+1的预算
                prev_fleet=int(bp_val),       # z阶段：断点值，作为上阶段车队规模（固定车队决策）
                time_limit=300,            # 探测用 300s
                mip_gap_override=0.01,    # 精度放宽
            )
            # 我们需要计算该WOM点的 marginal value 传给 solve
            wom_marginal_value = self._get_wom_marginal_value(stage_idx, wom, bp_val)

            result = opt.solve(
                od_upper=od_upper,                # z+1阶段：阶段z+1的OD需求上界矩阵
                wom=wom,                          # z阶段：进入阶段z时的口碑值
                stage_vf=stage_vf,                # z+1阶段：阶段z+1的价值函数
                gamma=GAMMA,
                wom_marginal_value=wom_marginal_value
            )
            if result is not None:
                bp_profits[bp_idx] = result["objective"]
            else:
                bp_profits[bp_idx] = None

        # ---- 4. 计算有样本的分段斜率，无样本段保持当前值 ----
        target_slopes = list(current_slopes)  # 默认保持当前斜率（已含 γ）
        updated_mask = [False] * n_seg  # 标识哪些段有新的 MILP 样本
        for k in range(n_seg):
            if k in bp_profits and (k + 1) in bp_profits:
                obj_low = bp_profits[k]
                obj_high = bp_profits[k + 1]
                seg_width = fleet_bps[k + 1] - fleet_bps[k]
                if obj_low is not None and obj_high is not None and seg_width > 1e-6:
                    # 新样本斜率 × γ
                    target_slopes[k] = max((obj_high - obj_low) / seg_width, 0.0) * GAMMA
                    updated_mask[k] = True
                elif obj_low is not None and obj_high is None:
                    target_slopes[k] = 0.0  # 高端不可行
                    updated_mask[k] = True

        return target_slopes, updated_mask

    # ======================== 训练主循环 ========================

    def train(self):
        """执行分阶段 ADP 训练（自适应断点 + 分段局部步长）。"""
        print("\n" + "=" * 60)
        print("  [ADP] 开始分阶段训练（Family of PWL，自适应断点 + 局部步长）")
        print("=" * 60)

        global_iter = 0
        for phase in TRAINING_PHASES:
            label = phase["label"]
            n_iter = phase["n_iter"]
            print(f"\n{'─' * 50}")
            print(f"  训练阶段: {label} ({n_iter} 次迭代)")
            print(f"  TimeLimit={phase['time_limit']}s, MIPGap={phase['mip_gap']}")
            print(f"{'─' * 50}")

            last_records = None  # 记录本阶段最后一次成功的 records（用于断点细化）

            for it in range(n_iter):
                global_iter += 1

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

                last_records = records

                # 反向更新（分段局部步长，无需全局 alpha）
                # 预热阶段不嵌入下游 VF，待收敛后再嵌入
                use_downstream = global_iter > VF_WARMUP_ITERS
                self._backward_update(records, use_downstream_vf=use_downstream)

                # ---- 动态范围扩展：检查操作点是否接近上限 ----
                self._maybe_extend_ranges(records)

                wall_time = time.time() - t_start
                total_profit = self._compute_total_profit(records)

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

                self._print_iteration_summary(global_iter, label, records, wall_time)

            # ---- 训练阶段结束后：曲率自适应断点细化 ----
            self._refine_all_breakpoints(label)

    # ======================== 前向求解 ========================
    def _forward_pass(
        self,
        phase_config: dict | None,
        use_vf: bool,
        label: str,
    ) -> Optional[List[StageRecord]]:
        """前向顺序求解各阶段。

        Args:
            phase_config: 训练阶段配置（覆盖 Gurobi 参数），None 则使用默认值
            use_vf:       是否在目标函数中嵌入价值函数
            label:        标签（用于日志）

        Returns:
            各阶段的结果记录列表，若任何阶段无解则返回 None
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
                opt_kwargs["mip_gap_override"] = phase_config["mip_gap"]

            optimizer = StageOptimizer(**opt_kwargs)

            # 计算 WOM 的 marginal value
            wom_marginal_value = 0.0
            if use_vf:
                wom_marginal_value = self._get_wom_marginal_value(stage, dm.wom, F_prev)

            # 决定是否嵌入 VF
            solve_kwargs = {
                "od_upper": od_upper,
                "wom": dm.wom,
                "wom_marginal_value": wom_marginal_value,
            }
            if use_vf:
                solve_kwargs["gamma"] = GAMMA
                if stage < self.n_stages - 1 and self.family_vfs[stage] is not None:
                    solve_kwargs["stage_vf"] = self.family_vfs[stage]
                # 租赁模式：最后阶段无终端残值，不嵌入 terminal_resid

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
                weighted_price_total += result["prices"][arc.origin, arc.dest, arc.time_start] * served   #单位时间定价
            avg_price = weighted_price_total / result["total_served"] if result["total_served"] > 1e-9 else 0.0
            total_demand = float(np.sum(result["od"]))

            # 记录当前 WOM 区间信息
            if use_vf and stage < self.n_stages - 1 and self.family_vfs[stage] is not None:
                fvf = self.family_vfs[stage]
                omega = fvf.get_wom_bin(dm.wom)
                print(f"  [{label}] 阶段{stage+1}: WOM={dm.wom:.4f} → 区间ω={omega}")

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
                avg_choice_prob=result.get("avg_choice_prob", 0.0),
                budget=budget,
                status=result["status"],
                mip_gap=result["mip_gap"],
                solve_time=result["solve_time_sec"],
                prices=result["prices"],              # 定价矩阵
                od=result["od"],                       # 需求矩阵
                r_new=result.get("r_new", 0),          # 新增车辆数
                r_cont=result.get("r_cont", 0),         # 续租车辆数
                total_lease_cost=result.get("total_lease_cost", 0.0),
            )
            records.append(rec)

            # 状态转移
            dm.wom = result["wom_post"]  # 使用 MILP 内部计算的 WOM

            if stage < self.n_stages - 1:
                e_give_next = float(E_GIVE[stage + 1]) if (stage + 1) < len(E_GIVE) else 0.0
                
                budget_old = budget
                budget = budget + result["current_profit"] + e_give_next  # NOTE: 当前阶段运营利润 + 新增预算
                print(f"  [{label}] 阶段{stage+1}→{stage+2}: "
                      f"budget {budget_old:.1f} + profit {result['current_profit']:.1f} "
                      f"+ E_give {e_give_next:.1f} = {budget:.1f}")

            F_prev = optimal_fleet

        return records

    # ======================== 反向更新 ========================

    def _backward_update(self, records: List[StageRecord], use_downstream_vf: bool = True):
        """反向更新价值函数斜率（阶段 N-2 → 0），使用分段局部步长。

        Family of PWL 更新逻辑：
          1. 确定当前轨迹落入的 WOM 区间 ω
          2. 只更新该区间 ω 对应的车队 PWL 斜率
          3. 其余区间保持不变（lazy update）
          4. 每段独立维护 visit_counts，步长 alpha_k = alpha0 / n_k

        车队维度：MILP 有限差分（操作点附近真实 MILP 求解）
        """
        for z in range(self.n_stages - 2, -1, -1):
            fvf = self.family_vfs[z]
            if fvf is None:
                continue

            rec_next = records[z + 1]
            rec_curr = records[z]
            stage_idx = z + 1

            # ---- 确定当前 WOM 区间 ----
            # 使用进入阶段 z 时的 pre-decision WOM（与前向求解嵌入 VF 时一致）
            wom_pre = float(rec_curr.wom_pre)  # 阶段 z 的 WOM：用于确定价值函数区间
            wom_for_milp = float(rec_next.wom_pre)  # 阶段 z+1 的 WOM：用于 MILP 求解
            omega = fvf.get_wom_bin(wom_pre)
            active_vf = fvf.fleet_vfs[omega]

            print(f"  [反向更新] 阶段{z}: WOM={wom_pre:.4f} → 区间ω={omega}, "
                  f"分段局部步长 (alpha0={active_vf.alpha_init:.4f})")

            # ---- 重建阶段 z+1 的需求模型 ----
            dm = DemandModel({"tau": self.dm_template.tau, "M": self.dm_template.M})
            for s in range(stage_idx + 1):
                dm.compute_bass_diffusion(s)
            od_upper = dm.UN.copy()

            budget = rec_next.budget
            greedy_fleet = float(rec_curr.fleet_size)  # 使用阶段 z 的车队规模作为操作点

            # ---- 车队维度：MILP 有限差分估计分段边际 ----
            if use_downstream_vf:
                next_stage_vf = self.family_vfs[stage_idx] if stage_idx < self.n_stages - 1 else None
            else:
                next_stage_vf = None
            fleet_marginals, updated_mask = self._compute_fleet_slopes_by_milp(
                stage_idx, od_upper, wom_for_milp, budget,
                list(active_vf.breakpoints),
                operating_fleet=greedy_fleet,
                current_slopes=list(active_vf.slopes),
                stage_vf=next_stage_vf,
            )
            # fleet_marginals 已含 γ；updated_mask 标识哪些段有新样本
            active_vf.update_slopes(fleet_marginals, updated_mask)

    # ======================== 动态范围扩展 ========================

    def _maybe_extend_ranges(self, records: List[StageRecord]):
        """检查各阶段操作点是否接近断点上限，必要时自动扩展。"""
        for z in range(self.n_stages - 1):
            fvf = self.family_vfs[z]
            if fvf is None:
                continue

            operating_fleet = float(records[z + 1].fleet_size)

            for omega in range(fvf.n_bins):
                vf = fvf.fleet_vfs[omega]
                current_max = vf.breakpoints[-1]

                if operating_fleet > current_max * RANGE_EXTEND_TRIGGER:
                    # 操作点接近上限，扩展范围
                    new_max = min(
                        operating_fleet * FLEET_RANGE_MULTIPLIER,
                        HARD_MAX_FLEET,
                    )
                    if new_max > current_max:
                        vf.extend_range(new_max, RANGE_EXTEND_SEGMENTS)
                        print(f"  [范围扩展] VF[{z}] ω={omega}: "
                              f"操作点={operating_fleet:.0f}, "
                              f"上限 {current_max:.0f} → {new_max:.0f}, "
                              f"段数 → {vf.n_segments}")

    # ======================== 曲率自适应断点细化 ========================

    def _refine_all_breakpoints(self, phase_label: str):
        """对所有价值函数执行曲率自适应断点细化（每个训练阶段结束后调用）。"""
        total_inserted = 0
        for z in range(self.n_stages - 1):
            fvf = self.family_vfs[z]
            if fvf is None:
                continue
            for omega in range(fvf.n_bins):
                vf = fvf.fleet_vfs[omega]
                n_inserted = vf.refine_breakpoints(
                    slope_diff_threshold=ADAPTIVE_BP_SLOPE_THRESHOLD,
                    max_segments=ADAPTIVE_BP_MAX_SEGMENTS,
                    min_seg_width=ADAPTIVE_BP_MIN_WIDTH,
                )
                if n_inserted > 0:
                    print(f"  [断点细化] VF[{z}] ω={omega}: "
                          f"插入 {n_inserted} 个新断点, 总段数 → {vf.n_segments}")
                    total_inserted += n_inserted

        if total_inserted > 0:
            print(f"  [断点细化] 阶段 {phase_label} 结束, 共插入 {total_inserted} 个新断点")
        else:
            print(f"  [断点细化] 阶段 {phase_label} 结束, 无需细化")

    # ======================== 学习率（日志用） ========================

    def _get_alpha(self, n: int) -> float:
        """计算第 n 次迭代的全局参考学习率（仅用于日志显示，实际更新用分段局部步长）。"""
        if ALPHA_DECAY == "harmonic":
            return ALPHA_INIT / n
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
        log_filename = f"{self.file_prefix}_training_log.txt" if self.file_prefix else "training_log.txt"
        log_path = os.path.join(self.output_dir, log_filename)
        with open(log_path, "a", encoding="utf-8") as f:
            profits = [r.objective for r in log.stage_records]
            avg_prices = [r.avg_price for r in log.stage_records]
            demands = [r.total_demand for r in log.stage_records]
            serveds = [r.total_served for r in log.stage_records]
            unmets = [r.total_unmet for r in log.stage_records]
            choice_probs = [r.avg_choice_prob for r in log.stage_records]
            # 补齐到 n_stages 长度
            while len(profits) < self.n_stages:
                profits.append(0.0)
                avg_prices.append(0.0)
                demands.append(0.0)
                serveds.append(0.0)
                unmets.append(0.0)
                choice_probs.append(0.0)
            f.write(
                f"{log.iteration},{log.phase_label},"
                f"{log.total_profit:.2f},"
                f"{','.join(f'{p:.2f}' for p in profits)},"
                f"{','.join(f'{p:.2f}' for p in avg_prices)},"
                f"{','.join(f'{d:.1f}' for d in demands)},"
                f"{','.join(f'{s:.0f}' for s in serveds)},"
                f"{','.join(f'{u:.1f}' for u in unmets)},"
                f"{','.join(f'{cp:.4f}' for cp in choice_probs)},"
                f"{log.wall_time:.1f}\n"
            )

    def _save_vf_snapshot(self, iteration: int, phase_label: str):
        """追加当前迭代的价值函数斜率快照到 value_functions.txt。"""
        vf_filename = f"{self.file_prefix}_value_functions.txt" if self.file_prefix else "value_functions.txt"
        vf_path = os.path.join(self.output_dir, vf_filename)
        with open(vf_path, "a", encoding="utf-8") as f:
            f.write(f"--- 迭代 {iteration} ({phase_label}) ---\n")
            for z in range(self.n_stages - 1):
                fvf = self.family_vfs[z]
                if fvf is None:
                    continue
                f.write(f"=== 阶段 {z} Family VFA ===\n")
                f.write(f"WOM 分割点: {fvf.wom_bin_edges}\n")
                for omega in range(fvf.n_bins):
                    vf = fvf.fleet_vfs[omega]
                    f.write(f"  [ω={omega}] 断点范围: [{vf.breakpoints[0]:.0f}, {vf.breakpoints[-1]:.0f}], "
                            f"段数: {vf.n_segments}\n")
                    f.write(f"  [ω={omega}] 车队斜率: "
                            f"{[f'{s:.4f}' for s in vf.slopes]}\n")
                    f.write(f"  [ω={omega}] 访问计数: "
                            f"{vf.visit_counts}\n")
            f.write("\n")

    # ======================== 最终汇总保存 ========================

    def save_results(self):
        """保存最终价值函数（训练结束后调用）。

        注意：training_log.txt 和 value_functions.txt 已在每次迭代后增量写入，
        此方法额外保存一份最终价值函数的独立文件，方便快速查看最终结果。
        """
        final_vf_filename = f"{self.file_prefix}_value_functions_final.txt" if self.file_prefix else "value_functions_final.txt"
        final_vf_path = os.path.join(self.output_dir, final_vf_filename)
        with open(final_vf_path, "w", encoding="utf-8") as f:
            for z in range(self.n_stages - 1):
                fvf = self.family_vfs[z]
                if fvf is None:
                    continue
                f.write(f"=== 阶段 {z} Family VFA ===\n")
                f.write(f"WOM 分割点: {fvf.wom_bin_edges}\n")
                for omega in range(fvf.n_bins):
                    vf = fvf.fleet_vfs[omega]
                    f.write(f"  [ω={omega}] 断点范围: [{vf.breakpoints[0]:.0f}, {vf.breakpoints[-1]:.0f}], "
                            f"段数: {vf.n_segments}\n")
                    f.write(f"  [ω={omega}] 车队断点: "
                            f"{[f'{b:.1f}' for b in vf.breakpoints]}\n")
                    f.write(f"  [ω={omega}] 车队斜率: "
                            f"{[f'{s:.4f}' for s in vf.slopes]}\n")
                    f.write(f"  [ω={omega}] 访问计数: "
                            f"{vf.visit_counts}\n")
                f.write("\n")

        print(f"  [ADP] 结果已保存至 {self.output_dir}/")

    # ======================== 打印工具 ========================

    def _print_iteration_summary(
        self, iteration, phase, records, wall_time
    ):
        """打印单次迭代摘要（含各阶段运营指标明细）。"""
        total_profit = self._compute_total_profit(records)
        fleets = [r.fleet_size for r in records]
        woms = [r.wom_post for r in records]
        print(
            f"\n  [迭代 {iteration:3d} | {phase}] "
            f"总利润={total_profit:8.1f}  "
            f"车队={fleets}  WOM=[{', '.join(f'{w:.3f}' for w in woms)}]  "
            f"耗时={wall_time:.1f}s"
        )
        # 各阶段运营指标明细表
        header = f"  {'阶段':<6} | {'平均定价':>8} | {'选择概率':>8} | {'总需求量':>8} | {'总服务量':>8} | {'未满足需求':>10} | {'运营利润':>10}"
        print(header)
        print(f"  {'─' * len(header)}")
        for r in records:
            print(
                f"  阶段{r.stage+1:<3} | "
                f"{r.avg_price:>8.2f} | "
                f"{r.avg_choice_prob:>7.1%} | "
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
            ("选择概率", [f"{r.avg_choice_prob:.1%}" for r in records]),
            ("总需求量", [f"{r.total_demand:.1f}" for r in records]),
            ("WOM(决策后)", [f"{r.wom_post:.4f}" for r in records]),
            ("总服务量", [f"{r.total_served:.0f}" for r in records]),
            ("未满足需求", [f"{r.total_unmet:.0f}" for r in records]),
            ("MIP Gap", [f"{r.mip_gap:.4f}" for r in records]),
            ("求解时间(秒)", [f"{r.solve_time:.1f}" for r in records]),
        ]
        for label, vals in rows:
            print(f"{label:<14} | " + " | ".join(f"{v:>8}" for v in vals))

        total_profit = self._compute_total_profit(records)
        print("─" * 60)
        print(f"  总利润 (Sum E_Z) = {total_profit:.2f}")

        if self.greedy_records is not None:
            greedy_total = self._compute_total_profit(self.greedy_records)
            improvement = (total_profit - greedy_total) / abs(greedy_total) * 100
            print(f"  贪心基准总利润      = {greedy_total:.2f}")
            print(f"  ADP 提升            = {improvement:+.2f}%")
