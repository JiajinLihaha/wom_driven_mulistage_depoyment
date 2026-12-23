"""
ADP 训练引擎
===============
实现近似动态规划的前向求解—反向更新双循环训练框架。

核心流程：
  1. 用贪心策略的阶段 A 完整回放拟合同一季度的共享基础曲线
  2. 前向求解全部季度，立即保存最佳完整方案
  3. 冻结本轮决策策略，首期加一个轮转季度做两端完整Rollout更新
  4. 阶段B仅一次完整校准；最终重评并保留已验证利润最高的方案

价值函数架构（Family of PWL）：
  - WOM 边界按同一组权重混合车队曲线和配套口碑奖励
  - 每阶段维护 M 个 WOM 区间，每个区间一套车队 PWL
  - WOM 作为 pre-decision 已知参数索引，不参与 MILP 优化
"""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import pickle
import shutil
import time
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from config import (
    N_STAGES,
    C_A,
    DAYS_PER_STAGE,
    E_GIVE,
    stage_label,
    GAMMA,
    LOAN_ANNUAL_INTEREST_RATE,
    LOAN_PERIODS_PER_YEAR,
    FUNDING_TIMING_VERSION,
    ALPHA_INIT,
    ALPHA_DECAY,
    BETA_1,
    BETA_2,
    BETA_3,
    DELTA,
    P_MIN,
    P_O,
    N_ADP_ITER,
    ADP_CONVERGENCE_TOL,
    ADP_CONVERGENCE_PATIENCE,
    ADP_MIN_ITER,
    WOM_MARGINAL_SCALE,
    WOM_APPLY_LOGIT_DEMAND_LIFT,
    WOM_FEEDBACK_ENABLED,
    WOM_DECAY_RATE,
    VFA_INDEXED,
    VFA_LINEAR,
    vfa_model_profile,
    validate_vfa_model_profile,
    # 自适应断点参数
    TARGET_INIT_SEG_WIDTH,
    MIN_INIT_SEGMENTS,
    FLEET_RANGE_MULTIPLIER,
    MIN_FLEET_RANGE,
    MIN_INITIAL_FLEET,
    HARD_MAX_FLEET,
    RANGE_EXTEND_TRIGGER,
    RANGE_EXTEND_SEGMENTS,
    ADAPTIVE_BP_SLOPE_THRESHOLD,
    ADAPTIVE_BP_MAX_SEGMENTS,
    ADAPTIVE_BP_MIN_WIDTH,
    WOM_BIN_STEP_FRAC,
    WOM_BIN_MIN_STEP,
    VF_ENABLE_FINAL_REFINEMENT,
    # rollout 价值校准
    ROLLOUT_VF_BOOTSTRAP_ENABLED,
    ROLLOUT_BOOTSTRAP_STAGES,
    ROLLOUT_STAGE0_FLEET_POINTS,
    ROLLOUT_STAGE_MAX_FLEET,
    ROLLOUT_STAGE_STEPS,
    ROLLOUT_TIME_LIMIT,
    ROLLOUT_MIP_GAP,
    ROLLOUT_BOOTSTRAP_BLEND,
)
from demand import DemandModel
from model import StageOptimizer
from network import TSEN
from value_function import (
    PiecewiseLinearVF,
    FamilyPWLValueFunction,
    create_adaptive_breakpoints,
)
from funding import FundingAccount

try:
    from config import ADP_CREDIT_LIMIT
except ImportError:
    ADP_CREDIT_LIMIT = None


@dataclass
class StageRecord:
    """单阶段求解结果记录"""
    stage: int
    fleet_size: int = 0
    delta_fleet: int = 0
    wom_pre: float = 0.0
    wom_post: float = 0.0
    wom_o_pre: float = 0.0    # 进入该阶段的竞争平台口碑 WOM^o（pre-decision）
    wom_o_post: float = 0.0   # 该阶段决策后的竞争平台口碑 WOM^o
    objective: float = 0.0        # 当期实际净利润 E_Z；当前无息实验只扣运营成本及租金
    total_served: float = 0.0
    total_unmet: float = 0.0
    total_demand: float = 0.0     # 总需求量（od 矩阵之和）
    kappa: Optional[float] = None  # 求解器实际使用的口碑归一化分母
    comp_demand_total: Optional[float] = None
    avg_price: float = 0.0        # 加权平均定价（按服务量加权）
    avg_choice_prob: float = 0.0  # 加权平均选择概率（按服务量加权）
    budget: float = 0.0
    # 信用额度模式下的资金拆分（现金 / 剩余额度）；旧 E_GIVE 模式下不使用，
    # 未使用融资模式时保持旧的固定注资分支。
    cash_before: float = 0.0
    remaining_credit_before: float = 0.0
    # None 表示旧记录未存本金；新记录显式保存0也具有确定含义。
    outstanding_principal_before: Optional[float] = None
    profit_before_interest: float = 0.0
    operating_profit_before_lease: float = 0.0
    interest_paid: float = 0.0
    lease_draw: float = 0.0
    operating_draw: float = 0.0
    credit_draw: float = 0.0
    cash_after_lease: float = 0.0
    cash_after: float = 0.0
    remaining_credit_after: float = 0.0
    outstanding_principal_after: float = 0.0
    cumulative_credit_draw: float = 0.0
    cumulative_interest_paid: float = 0.0
    financing_version: Optional[str] = None
    loan_annual_interest_rate: float = 0.0
    status: str = ""
    mip_gap: float = 0.0
    proxy_objective: Optional[float] = None
    obj_bound: Optional[float] = None
    absolute_gap: Optional[float] = None
    objective_offset: float = 0.0
    mip_gap_basis: Optional[str] = None
    solve_time: float = 0.0
    r_new: int = 0                   # 新租车辆数
    r_cont: int = 0                  # 续租车辆数
    total_lease_cost: float = 0.0    # 总租金
    # WOM 边际价值分解（元 / 单位 WOM）
    wom_base_marginal: float = 0.0
    wom_demand_marginal: float = 0.0       # 已乘折扣因子 gamma
    wom_marginal_unscaled: float = 0.0     # 非负截断后、放大前
    wom_marginal_value: float = 0.0        # 最终传入 MILP 的数值
    wom_reference_choice_prob: float = 0.0
    wom_demand_lift_per_wom: float = 0.0
    wom_effective_demand_lift: float = 0.0
    wom_bin: int = -1
    wom_adjacent_bins_ready: bool = False
    wom_avg_future_demand: float = 0.0
    wom_avg_tau: float = 0.0
    wom_avg_profit_per_demand: float = 0.0
    wom_combined_before_clip: float = 0.0
    wom_breakdown: Optional[WOMMarginalBreakdown] = field(default=None, repr=False)
    # 用于解析梯度计算口碑边际价值
    prices: np.ndarray = field(default=None, repr=False)   # 定价矩阵 p[i,j,t]
    od: np.ndarray = field(default=None, repr=False)       # 需求矩阵 od[i,j,t]
    flows: Optional[dict[int, float]] = field(default=None, repr=False)


@dataclass
class IterationLog:
    """单次 ADP 迭代记录"""
    iteration: int
    phase_label: str
    stage_records: List[StageRecord] = field(default_factory=list)
    total_profit: float = 0.0     # sum(E_Z)
    wall_time: float = 0.0


@dataclass
class WOMMarginalBreakdown:
    """WOM 边际价值的可追踪分解。"""
    stage: int
    omega: int = -1
    adjacent_bins_ready: bool = False
    reference_choice_prob: float = 0.0
    demand_lift_per_wom: float = 0.0
    effective_demand_lift: float = 0.0
    avg_future_demand: float = 0.0  # 兼容旧日志字段，现表示全市场潜在需求总量
    avg_tau: float = 0.0
    avg_profit_per_demand: float = 0.0
    base_marginal: float = 0.0
    demand_marginal_raw: float = 0.0
    demand_marginal_discounted: float = 0.0
    combined_before_clip: float = 0.0
    combined_after_clip: float = 0.0
    scaled_total: float = 0.0
    rollout_calibrated: bool = False  # 与Rollout扣除的基准WOM奖励使用同一系数


class ADPTrainer:
    """ADP 训练引擎（Family of PWL 版本）

    管理 Family of PWL 价值函数的初始化、训练迭代和最终评估。
    每阶段维护 M 个 WOM 区间，每个区间一套车队分段线性价值函数。
    """

    def __init__(self, tsen: TSEN, demand_model: DemandModel,
                 output_dir: str = "adp_results", file_prefix: str = "",
                 credit_limit: float | None = None,
                 annual_interest_rate: float = LOAN_ANNUAL_INTEREST_RATE):
        self.tsen = tsen
        self.dm_template = demand_model     # 用于每次迭代时克隆重置
        # Bass 扩散只依赖阶段和市场容量，不依赖车队、价格或 WOM。
        # 完整回放和反向更新会反复请求同一阶段的 OD 上界，
        # 在此做进程内缓存，避免重复复制/推进 DemandModel。
        self._bass_un_cache: dict[int, np.ndarray] = {}
        self.n_stages = N_STAGES
        self.output_dir = output_dir
        self.file_prefix = file_prefix

        # ---- 融资口径：信用额度模式（实验一新增）----
        # credit_limit 显式传入时优先生效；否则退回 config.ADP_CREDIT_LIMIT
        # （由环境变量 ADP_CREDIT_LIMIT 设置）；两者都未设置时 self.credit_limit
        # 为 None，_forward_pass / Rollout 会自动退回旧的 E_GIVE 固定注资机制，
        # 保证不传该参数的旧调用方行为完全不变。
        self.credit_limit: float | None = (
            float(credit_limit) if credit_limit is not None else ADP_CREDIT_LIMIT
        )
        self.annual_interest_rate = float(annual_interest_rate)
        if not math.isfinite(self.annual_interest_rate) or self.annual_interest_rate < 0.0:
            raise ValueError("贷款名义年利率必须是有限非负数")
        # 主前向轨迹（greedy_init/train/evaluate 共用同一账户语义，但每次
        # _forward_pass 都会新建一个账户实例，此处只保存"最近一次评估"的
        # 账户，供 save_results / 上层脚本读取资金压力诊断）。
        self.last_funding_account: Optional[FundingAccount] = None

        # Family of PWL 价值函数（阶段 0 ~ N-2，最后阶段无 VF）
        self.family_vfs: List[Optional[FamilyPWLValueFunction]] = [
            None for _ in range(self.n_stages)
        ]

        # 仅表示已具备可用曲线。独立回放证据保存在各目标 own_support。
        self._knot_visits = {}
        self.rollout_targets = [dict() for _ in range(self.n_stages)]
        self.vf_bin_initialized: List[Optional[List[bool]]] = [
            None for _ in range(self.n_stages)
        ]

        # 训练日志
        self.iteration_logs: List[IterationLog] = []

        # 贪心基准解（用于初始化和对比）
        self.greedy_records: Optional[List[StageRecord]] = None
        # 上一轮同阶段价格用于估计下一季需求增量。
        # 第一轮 ADP 使用贪心轨迹，后续使用上一轮 ADP 轨迹。
        self.reference_records: Optional[List[StageRecord]] = None

        # 最佳方案保存产生已验证利润的完整状态，独立于后续训练更新。
        self._best_policy: Optional[dict] = None
        self.final_policy_selection: Optional[dict] = None
        self.rollout_training_diagnostics: List[dict] = []
        self.training_stop_diagnostic: Optional[dict] = None
        self._rollout_refresh_coverage: set[int] = set()

        # 新参数和新模型只写新结果。即使直接调用trainer而绕过main，
        # 也不能先清空旧价值函数再发现输出目录已被使用。
        self._guard_new_output()
        # 初始化输出目录
        os.makedirs(self.output_dir, exist_ok=True)
        # 清空价值函数快照文件
        vf_filename = f"{self.file_prefix}_value_functions.txt" if self.file_prefix else "value_functions.txt"
        vf_path = os.path.join(self.output_dir, vf_filename)
        with open(vf_path, "w", encoding="utf-8") as f:
            f.write("")

    def _guard_new_output(self):
        """同目录的不同prefix可独立，但共享实验记录不能混写。"""
        prefix = f"{self.file_prefix}_" if self.file_prefix else ""
        names = [prefix + suffix for suffix in (
            "best_policy.pkl", "best_policy.pkl.tmp", "greedy_policy.pkl",
            "greedy_policy.pkl.tmp", "training_log.xlsx",
            "config.txt", "financing_config.json", "model_variant.json", "value_functions.txt",
            "value_functions_final.txt", "rollout_all_stages.csv",
            "rollout_training_diagnostics.json", "policy_selection.json",
            "funding_summary.json",
        )]
        # 包装器的季度JSON无prefix；它意味着该目录已经产生了一次轨迹。
        names.append("run_stage_records.json")
        existing = [name for name in names if os.path.lexists(os.path.join(self.output_dir, name))]
        if existing:
            raise FileExistsError(
                f"输出目录含已有实验文件，拒绝覆盖或混用融资版本：{self.output_dir}; "
                f"文件={existing}。请使用新的输出目录或无冲突前缀。"
            )

    def _get_bass_un(self, stage: int) -> np.ndarray:
        """返回指定阶段的 Bass OD 上界（缓存副本）。

        Bass 演化与车辆决策/WOM 无关，因此同一阶段的结果在整个训练
        过程中是确定且可复用的。返回副本以避免下游代码意外修改缓存。
        """
        stage = int(stage)
        cached = self._bass_un_cache.get(stage)
        if cached is None:
            dm = DemandModel({"tau": self.dm_template.tau, "M": self.dm_template.M})
            for s in range(stage + 1):
                dm.compute_bass_diffusion(s)
            cached = dm.UN.copy()
            self._bass_un_cache[stage] = cached
        return cached.copy()

    def _new_demand_model_at_stage(self, stage: int) -> DemandModel:
        """创建带有缓存 Bass 状态的 DemandModel。"""
        dm = DemandModel({"tau": self.dm_template.tau, "M": self.dm_template.M})
        dm.UN = self._get_bass_un(stage)
        return dm

    # ======================== 总利润计算 ========================

    def _compute_total_profit(self, records: List[StageRecord]) -> float:
        """直接累加各季度实际净利润；GAMMA仅用于VF训练和决策代理目标。"""
        return sum(r.objective for r in records)

    def _financing_config(self) -> dict:
        """保存本次评价口径，旧输出不会被全局新默认利率重新解释。"""
        credit_mode = self.credit_limit is not None
        annual_rate = getattr(self, "annual_interest_rate", LOAN_ANNUAL_INTEREST_RATE)
        financing_version = ("lease_upfront_interest_v1" if annual_rate > 0.0
                             else FUNDING_TIMING_VERSION)
        return {
            "funding_timing_version": financing_version if credit_mode else "legacy_stage_injection",
            "credit_limit": self.credit_limit,
            "loan_annual_interest_rate": annual_rate if credit_mode else 0.0,
            "loan_periods_per_year": LOAN_PERIODS_PER_YEAR,
            "loan_period_interest_rate": annual_rate / LOAN_PERIODS_PER_YEAR if credit_mode else 0.0,
            "gamma": GAMMA,
            "policy_selection_metric": (
                "undiscounted_net_profit_after_interest" if credit_mode and annual_rate > 0.0
                else "stage_profit_sum"
            ),
            "principal_repayment": "none",
            "credit_revolving": False,
        }

    def _funding_account_from_record(self, rec: StageRecord) -> Optional[FundingAccount]:
        """完整回放从记录的现金、未提额度和未偿本金入口开始。"""
        if self.credit_limit is None:
            return None
        principal = getattr(rec, "outstanding_principal_before", None)
        if principal is None:
            # 无还本、非循环授信时，已使用额度就是未偿本金。
            principal = max(float(self.credit_limit) - float(rec.remaining_credit_before), 0.0)
        account = FundingAccount.from_state(
            cash=float(rec.cash_before),
            remaining_credit=float(rec.remaining_credit_before),
            outstanding_principal=float(principal),
            annual_interest_rate=getattr(self, "annual_interest_rate", LOAN_ANNUAL_INTEREST_RATE),
            periods_per_year=LOAN_PERIODS_PER_YEAR,
        )
        # 新记录保存的是本季结束累计利息；回放入口恢复此前已付利息，
        # 仅用于全路径累计统计，未来利息始终按未偿本金计算。
        account.total_interest = max(
            float(getattr(rec, "cumulative_interest_paid", 0.0))
            - float(getattr(rec, "interest_paid", 0.0)), 0.0,
        )
        return account

    @staticmethod
    def _settle_stage_result(account: FundingAccount, result: dict, stage: int):
        """将融资前利润只结算一次，并核验模型与资金账户的付息口径。"""
        if "profit_before_interest" not in result:
            if account.optimizer_kwargs["loan_period_interest_rate"] > 0.0:
                raise ValueError("计息模型结果缺少 profit_before_interest，不能重复扣息或回退旧口径")
            profit_before_interest = float(result["current_profit"])
        else:
            profit_before_interest = float(result["profit_before_interest"])
        candidate_account = copy.copy(account)
        candidate_account.draw_log = list(account.draw_log)
        candidate_account.settle(
            profit_before_interest, stage_idx=stage,
            lease_cost=float(result.get("total_lease_cost", 0.0)),
        )
        event = candidate_account.draw_log[-1]
        if not math.isclose(float(result["current_profit"]), event.profit, rel_tol=1e-10, abs_tol=1e-4):
            raise ValueError("优化器净利润与融资结算不一致：可能重复扣租金/利息或缺少本金状态")
        if "interest_paid" in result and not math.isclose(
            float(result["interest_paid"]), event.interest_paid, rel_tol=1e-10, abs_tol=1e-4,
        ):
            raise ValueError("优化器利息与融资结算不一致")
        account.__dict__.update(candidate_account.__dict__)
        return event

    @staticmethod
    def _funding_event_fields(account: FundingAccount, event) -> dict:
        """逐季净利润与总提款分开记录；借入本金不计利润。"""
        return {
            "cash_before": event.cash_before,
            "remaining_credit_before": event.remaining_credit_before,
            "outstanding_principal_before": event.outstanding_principal_before,
            "profit_before_interest": event.profit_before_interest,
            "operating_profit_before_lease": event.operating_profit_before_lease,
            "total_lease_cost": event.lease_cost,
            "interest_paid": event.interest_paid,
            "lease_draw": event.lease_draw,
            "operating_draw": event.operating_draw,
            "credit_draw": event.draw,
            "cash_after_lease": event.cash_after_lease,
            "cash_after": event.cash_after,
            "remaining_credit_after": event.remaining_credit_after,
            "outstanding_principal_after": event.outstanding_principal_after,
            "cumulative_credit_draw": account.total_draw,
            "cumulative_interest_paid": account.total_interest,
            "financing_version": ("lease_upfront_interest_v1" if account.period_interest_rate > 0.0
                                  else FUNDING_TIMING_VERSION),
            "loan_annual_interest_rate": account.annual_interest_rate,
        }

    def _remember_best_policy(
        self, records: List[StageRecord], iteration: int, phase_label: str,
    ) -> bool:
        """在反向更新前保存最佳完整轨迹及配套状态；较低利润不覆盖。"""
        if len(records) != self.n_stages:
            return False
        total_profit = self._compute_total_profit(records)
        if self._best_policy is not None:
            validate_vfa_model_profile(self._best_policy)
        if self._best_policy is not None and total_profit <= self._best_policy["total_profit"]:
            return False

        snapshot = copy.deepcopy({
            **vfa_model_profile(),
            "experiment_identity": getattr(self, "experiment_identity", None),
            "iteration": iteration,
            "phase_label": phase_label,
            "total_profit": total_profit,
            "n_stages": self.n_stages,
            "credit_limit": self.credit_limit,
            "p_o": P_O,
            "financing": self._financing_config(),
            "stage_records": records,
            "state": {
                "family_vfs": self.family_vfs,
                "vf_bin_initialized": self.vf_bin_initialized,
                "rollout_targets": getattr(self, "rollout_targets", [{} for _ in range(self.n_stages)]),
                "_knot_visits": getattr(self, "_knot_visits", {}),
                # 保留本轮求解实际使用的上一轮参考价格，不能提前换成本轮轨迹。
                "reference_records": self.reference_records,
                "last_funding_account": self.last_funding_account,
            },
        })
        filename = f"{self.file_prefix}_best_policy.pkl" if self.file_prefix else "best_policy.pkl"
        path = os.path.join(self.output_dir, filename)
        with open(path + ".tmp", "wb") as stream:
            pickle.dump(snapshot, stream, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(path + ".tmp", path)
        # G5 supplies the formal greedy comparator. Preserve its complete worker
        # checkpoint before calibration or a later, more profitable forward pass.
        scenario = (snapshot["experiment_identity"] or {}).get("scenario") or {}
        if (iteration == 0 and phase_label == "greedy_init"
                and snapshot["vfa_variant"] == "single_demand" and scenario.get("group") == 5):
            greedy_name = f"{self.file_prefix}_greedy_policy.pkl" if self.file_prefix else "greedy_policy.pkl"
            greedy_path = os.path.join(self.output_dir, greedy_name)
            shutil.copyfile(path, greedy_path + ".tmp")
            os.replace(greedy_path + ".tmp", greedy_path)
        self._best_policy = snapshot
        print(f"  [最佳方案] 来源={phase_label}, 迭代={iteration}, "
              f"实际总利润={total_profit:.2f}，完整方案已保存至 {path}")
        return True

    def _restore_best_policy(self) -> List[StageRecord]:
        """同时恢复价值函数、口碑参数、参考轨迹和资金账户，避免结果错配。"""
        if self._best_policy is None:
            raise ValueError("尚无完整评估过的最佳方案")
        validate_vfa_model_profile(self._best_policy)
        saved_state = self._best_policy["state"]
        for fvf in saved_state.get("family_vfs", []):
            if fvf is not None:
                validate_vfa_model_profile(fvf.__dict__)
                if not VFA_INDEXED and (fvf.n_bins != 1 or fvf.wom_bin_edges):
                    raise ValueError("A shared fleet policy cannot restore multiple reputation bins")
        for stage_targets in saved_state.get("rollout_targets", []):
            for target in stage_targets.values():
                validate_vfa_model_profile(target)
        if self.credit_limit is not None and self._best_policy.get("financing") != self._financing_config():
            raise ValueError("最佳策略融资版本或利率与当前模型不同；旧策略请使用对应冻结版本恢复")
        for name, value in copy.deepcopy(self._best_policy["state"]).items():
            setattr(self, name, value)
        return copy.deepcopy(self._best_policy["stage_records"])

    def _frozen_rollout_sampler(self, policy_version: str) -> "ADPTrainer":
        """克隆完整决策策略；采样批次不读取随后提交的训练更新。"""
        sampler = copy.copy(self)
        for name in ("family_vfs", "vf_bin_initialized", "reference_records"):
            setattr(sampler, name, copy.deepcopy(getattr(self, name, None)))
        sampler.rollout_targets = copy.deepcopy(
            getattr(self, "rollout_targets", [{} for _ in range(self.n_stages)])
        )
        sampler._rollout_policy_version = policy_version
        # Bass 数组由 _get_bass_un 返回副本，不是可学习策略的一部分。
        sampler._bass_un_cache = getattr(self, "_bass_un_cache", {})
        return sampler

    @staticmethod
    def _record_wom_breakdown(rec: StageRecord) -> WOMMarginalBreakdown:
        """使用前向求解实际传入的系数，兼容没有完整分解的旧记录。"""
        if not VFA_LINEAR:
            return WOMMarginalBreakdown(stage=rec.stage, omega=rec.wom_bin)
        if getattr(rec, "wom_breakdown", None) is not None:
            result = copy.copy(rec.wom_breakdown)
        else:
            result = WOMMarginalBreakdown(
                stage=rec.stage, omega=rec.wom_bin,
                adjacent_bins_ready=rec.wom_adjacent_bins_ready,
                reference_choice_prob=rec.wom_reference_choice_prob,
                demand_lift_per_wom=rec.wom_demand_lift_per_wom,
                effective_demand_lift=rec.wom_effective_demand_lift,
                avg_future_demand=rec.wom_avg_future_demand,
                avg_tau=rec.wom_avg_tau,
                avg_profit_per_demand=rec.wom_avg_profit_per_demand,
                base_marginal=rec.wom_base_marginal,
                demand_marginal_discounted=rec.wom_demand_marginal,
                combined_before_clip=rec.wom_combined_before_clip,
                combined_after_clip=rec.wom_marginal_unscaled,
            )
        result.scaled_total = float(rec.wom_marginal_value)
        return result

    @staticmethod
    def _rollout_quality(result: dict) -> dict:
        """界和Gap属于阶段代理目标，不能解释为完整真实利润的界。"""
        return {
            "status": result.get("status"),
            "mip_gap": result.get("mip_gap"),
            "obj_bound": result.get("obj_bound", result.get("objective_bound")),
            "absolute_gap": result.get("absolute_gap"),
            "objective_offset": result.get("objective_offset"),
            "mip_gap_basis": result.get("mip_gap_basis"),
            "solve_time_sec": result.get("solve_time_sec"),
            "objective": result.get("objective"),
        }

    @staticmethod
    def _valid_rollout_sample(sample: dict) -> bool:
        """不完整或非有限真实回报不得进入斜率更新。"""
        try:
            validate_vfa_model_profile(sample)
            return all(math.isfinite(float(sample[key])) for key in (
                "current_profit", "wom_post", "continuation_value", "current_wom_reward",
                "vf_continuation_value", "full_rollout_value",
            )) and all(math.isfinite(float(row["profit"])) for row in sample.get("stage_rows", []))
        except (KeyError, TypeError, ValueError):
            return False

    def _rollout_context(self, records, stage, iteration, policy_version) -> dict:
        rec = records[stage]
        return {
            **vfa_model_profile(),
            "budget": float(rec.budget), "wom": float(rec.wom_pre),
            "wom_o": float(rec.wom_o_pre),
            "prev_fleet": int(records[stage - 1].fleet_size) if stage else 0,
            "operating_fleet": int(rec.fleet_size),
            "cash_before": float(rec.cash_before),
            "remaining_credit_before": float(rec.remaining_credit_before),
            "outstanding_principal_before": (
                float(rec.outstanding_principal_before)
                if getattr(rec, "outstanding_principal_before", None) is not None
                else max(float(self.credit_limit) - float(rec.remaining_credit_before), 0.0)
                if self.credit_limit is not None else 0.0
            ),
            "financing_version": self._financing_config()["funding_timing_version"],
            "loan_annual_interest_rate": self._financing_config()["loan_annual_interest_rate"],
            "cumulative_interest_before": max(
                float(getattr(rec, "cumulative_interest_paid", 0.0))
                - float(getattr(rec, "interest_paid", 0.0)), 0.0,
            ),
            "iteration": iteration, "policy_version": policy_version,
        }

    @staticmethod
    def _rollout_csv_fields() -> List[str]:
        return [
            "wom_feedback_enabled", "model_variant", "vfa_variant", "vfa_version",
            "active_weights", "sample_wom_coefficient", "sample_base_marginal",
            "sample_demand_discounted", "sample_adjacent_ready",
            "round", "policy_mode", "stage_idx", "candidate_fleet",
            "reference_fleet", "reference_budget", "reference_wom",
            "current_profit", "wom_post", "continuation_value", "full_rollout_value",
            "current_wom_reward", "vf_continuation_value", "reference_wom_o",
            "reference_prev_fleet", "cash_before", "remaining_credit_before",
            "outstanding_principal_before", "financing_version", "loan_annual_interest_rate",
            "cumulative_interest_before",
            "current_financing",
            "iteration", "policy_version", "current_quality", "stage_rows",
        ]

    @staticmethod
    def _rollout_csv_row(sample, context, round_label) -> dict:
        row = {name: sample.get(name) for name in (
            "policy_mode", "stage_idx", "candidate_fleet", "current_profit", "wom_post",
            "continuation_value", "full_rollout_value", "current_wom_reward",
            "vf_continuation_value",
        )}
        row.update({
            **vfa_model_profile(),
            "active_weights": json.dumps(context.get("active_weights", {})),
            "sample_wom_coefficient": context.get("sample_wom_coefficient", 0.0),
            "sample_base_marginal": context.get("sample_base_marginal", 0.0),
            "sample_demand_discounted": context.get("sample_demand_discounted", 0.0),
            "sample_adjacent_ready": context.get("sample_adjacent_ready", False),
            "round": round_label, "reference_fleet": context["operating_fleet"],
            "reference_budget": context["budget"], "reference_wom": context["wom"],
            "reference_wom_o": context["wom_o"],
            "reference_prev_fleet": context["prev_fleet"],
            "cash_before": context["cash_before"],
            "remaining_credit_before": context["remaining_credit_before"],
            "outstanding_principal_before": context.get("outstanding_principal_before", 0.0),
            "financing_version": context.get("financing_version"),
            "loan_annual_interest_rate": context.get("loan_annual_interest_rate", 0.0),
            "cumulative_interest_before": context.get("cumulative_interest_before", 0.0),
            "current_financing": json.dumps(sample.get("current_financing", {}), ensure_ascii=False),
            "iteration": context["iteration"], "policy_version": context["policy_version"],
            "current_quality": json.dumps(sample.get("current_quality", {}), ensure_ascii=False),
            "stage_rows": json.dumps(sample.get("stage_rows", []), ensure_ascii=False),
        })
        return row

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
            raise RuntimeError("贪心轨迹不完整，不能创建共享基础曲线")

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

        # 写入日志文件（作为第 0 次迭代）：先记入 iteration_logs，
        # 否则 _append_iteration_log 只序列化 self.iteration_logs，贪心结果不会落表。
        greedy_log = IterationLog(
            iteration=0,
            phase_label="greedy_init",
            stage_records=records,
            total_profit=total_profit,
            wall_time=0.0,
        )
        self.iteration_logs.append(greedy_log)
        self._append_iteration_log(greedy_log)

        self._init_shared_curves(records)
        self.reference_records = records

        # 对全部非终端价值函数执行阶段A：纯贪心后续策略的完整Rollout。
        # 这一步把每个阶段的多期延续价值写入对应PWL，而不再只有VF[0]获得长期信号。
        self._bootstrap_all_vfs_by_rollout(
            records=records,
            use_vf_policy=False,
            blend=ROLLOUT_BOOTSTRAP_BLEND,
        )

        # 打印初始化结果
        for z in range(self.n_stages - 1):
            fvf = self.family_vfs[z]
            if fvf is not None:
                print(f"  [FamilyVF-{z}] WOM 分割点: {fvf.wom_bin_edges}")
                for omega in range(fvf.n_bins):
                    vf = fvf.fleet_vfs[omega]
                    print(f"    [ω={omega}] 车队斜率: {[f'{s:.2f}' for s in vf.slopes]}")

    def _init_shared_curves(self, records: List[StageRecord]):
        """仅建立网格。首次非零斜率完全来自 A 的贪心策略完整回放。"""
        self.rollout_targets = [dict() for _ in range(self.n_stages)]
        self._knot_visits = {}
        for z in range(self.n_stages - 1):
            next_r = records[z + 1]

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
            print(f"\n  [Shared-Grid] 阶段 {z}: 贪心车队={greedy_fleet:.0f}, "
                  f"断点范围=[0, {fleet_max_z:.0f}], 段数={n_seg}, "
                  f"段宽={fleet_max_z / n_seg:.1f}")

            # ---- WOM 区间配置（方案 A：由贪心前向轨迹自动标定，替代 config 静态值）----
            # 逻辑同 diagnose_wom.py：用进入阶段 z 的贪心 wom_pre 构造分割点，
            # 使该阶段典型 wom_pre 落入区间 ω=1，上方区间留给 ADP 口碑增长。
            # z=0 时本平台 WOM 恒为 0 → 空列表（单 bin）。
            greedy_wom_pre = float(records[z].wom_pre)
            if z == 0 or not WOM_FEEDBACK_ENABLED:
                bin_edges = []
            else:
                bin_edges = self._suggest_bin_edges(greedy_wom_pre)
            n_bins_z = len(bin_edges) + 1  # 从分割点推导 bin 数（VF[0] 为 1）
            fleet_vfs = [PiecewiseLinearVF(fleet_bps, alpha_init=ALPHA_INIT)
                         for _ in range(n_bins_z)]
            self.family_vfs[z] = FamilyPWLValueFunction(bin_edges, fleet_vfs)
            self.vf_bin_initialized[z] = [False] * n_bins_z

    @staticmethod
    def _suggest_bin_edges(wom_pre: float) -> List[float]:
        """根据贪心轨迹的典型 wom_pre 自动构造 4 个 WOM 分割点（方案 A）。

        5 个区间 (ω=0..4) 由 4 个分割点 [w1,w2,w3,w4] 划分，设计意图：
          令 [w1,w2) straddle wom_pre 使贪心轨迹落入第二区间 ω=1，
          w3/w4 向上抬升，把 ω=2/3/4 留给 ADP 的口碑增长空间。

        采用以 wom_pre 为锚点的加性等距展开（对负 / 零 / 正口碑统一适用）：
          step  = max(|wom_pre| * WOM_BIN_STEP_FRAC, WOM_BIN_MIN_STEP)
          edges = [wom_pre - 0.5·step, wom_pre + 0.5·step,
                   wom_pre + 1.5·step, wom_pre + 2.5·step]
        step 按 |wom_pre| 缩放并设下限，wom_pre≈0（或为负）时仍能生成
        严格递增、跨过 wom_pre 的分割点，不再因符号退化为占位值。
        """
        if not VFA_INDEXED:
            return []
        step = max(abs(wom_pre) * WOM_BIN_STEP_FRAC, WOM_BIN_MIN_STEP)
        edges = [
            wom_pre - 0.5 * step,
            wom_pre + 0.5 * step,
            wom_pre + 1.5 * step,
            wom_pre + 2.5 * step,
        ]
        return [round(e, 2) for e in edges]

    @staticmethod
    def _get_wom_centers(bin_edges: List[float]) -> List[float]:
        """计算每个 WOM 区间的代表值（用于相邻曲线差商）。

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

    def _comparable_pair(self, stage: int, left: int, eval_f: float) -> bool:
        """每侧至少有一次来自本箱的成功下游策略回放，车队支持区间均覆盖评估点。"""
        fvf = self.family_vfs[stage]
        if not VFA_INDEXED or fvf is None or not 0 <= left < fvf.n_bins - 1:
            return False
        for index in (left, left + 1):
            target = self.rollout_targets[stage].get(index)
            if not target or target.get("policy_mode") != "downstream_vf":
                return False
            validate_vfa_model_profile(target)
            if not any(
                fvf.get_wom_bin(entry["wom"]) == index
                and len(entry["sample_points"]) >= 2
                and entry["sample_points"][0] <= eval_f <= entry["sample_points"][-1]
                for entry in target.get("own_support", ())
            ):
                return False
        return True

    def _active_bins_ready(self, records) -> bool:
        """共享初值不算下游策略训练；边界两个正权重分量都必须得到更新。"""
        for stage, family in enumerate(self.family_vfs[:self.n_stages - 1]):
            if family is None:
                continue
            for index in family.active_weights(records[stage].wom_pre):
                target = self.rollout_targets[stage].get(index, {})
                if target.get("policy_mode") != "downstream_vf":
                    return False
        return True


    def _get_wom_marginal_value(
        self,
        stage_idx: int,
        wom: float,
        eval_f: float,
        wom_o: float = 0.0,
        return_breakdown: bool = False,
        refresh: bool = False,
        components: Optional[dict] = None,
    ) -> float | WOMMarginalBreakdown:
        """估计在给定状态下的 WOM 边际价值。
        
        WOM 的边际价值由两部分组成：
          1. 基础边际价值：相邻 WOM 区间的车队价值函数差值
          2. 需求放大效应：WOM 提升带来的需求增加 × 单位需求利润
        
        这使得 ADP 能够捕捉"前期低价抢占市场积累口碑，后期抬升价格"的策略。
        """
        breakdown = WOMMarginalBreakdown(stage=stage_idx)
        if not WOM_FEEDBACK_ENABLED:
            return breakdown if return_breakdown else 0.0
        if stage_idx >= self.n_stages - 1 or self.family_vfs[stage_idx] is None:
            return breakdown if return_breakdown else 0.0
        
        fvf = self.family_vfs[stage_idx]
        omega = fvf.get_wom_bin(wom)
        breakdown.omega = omega

        if not VFA_LINEAR:
            return breakdown if return_breakdown else 0.0

        # 决策按同一组权重混合曲线和其配套系数。刷新时仅估计新系数，
        # 直到同批回放成功后才替换旧目标；下游决策始终使用冻结策略。
        parts = []
        targets = getattr(self, "rollout_targets", [{} for _ in range(self.n_stages)])[stage_idx]
        for index, weight in fvf.active_weights(wom).items():
            target = targets.get(index)
            if target:
                validate_vfa_model_profile(target)
            saved = target.get("wom_breakdown") if target and not refresh else None
            if stage_idx == 0 and not refresh and saved is None:
                # 首季只使用随残余车队曲线提交的系数。尚无配套样本时保留零。
                component = WOMMarginalBreakdown(stage=stage_idx, omega=index)
            elif saved is None:
                component = self._estimate_wom_component(stage_idx, index, wom, eval_f, wom_o)
            else:
                component = copy.copy(saved)
                component.rollout_calibrated = True
            if components is not None:
                components[index] = component
            parts.append((weight, component))
        for name in WOMMarginalBreakdown.__dataclass_fields__:
            if name not in {"stage", "omega", "rollout_calibrated", "adjacent_bins_ready"}:
                setattr(breakdown, name, sum(w * getattr(part, name) for w, part in parts))
        breakdown.adjacent_bins_ready = any(part.adjacent_bins_ready for _, part in parts)
        breakdown.rollout_calibrated = all(part.rollout_calibrated for _, part in parts)
        return breakdown if return_breakdown else breakdown.scaled_total

    def _estimate_wom_component(self, stage_idx, omega, wom, eval_f, wom_o):
        breakdown = WOMMarginalBreakdown(stage=stage_idx, omega=omega)
        fvf = self.family_vfs[stage_idx]
        base_marginal = 0.0
        if self._comparable_pair(stage_idx, omega, eval_f):
            breakdown.adjacent_bins_ready = True
            centers = self._get_wom_centers(fvf.wom_bin_edges)
            lower = fvf.fleet_vfs[omega].evaluate(eval_f)
            upper = fvf.fleet_vfs[omega + 1].evaluate(eval_f)
            base_marginal = max(0.0, (upper - lower) / (centers[omega + 1] - centers[omega]))

        # 优先使用上一轮同阶段的实际加权平均价格；第一轮没有参考轨迹时
        # 才退回 P_MIN。按下一阶段潜在需求加权计算参考选择概率 P。
        # Logit 导数：dP/dWOM = DELTA * BETA_2 * P * (1-P)。
        dm = self._new_demand_model_at_stage(stage_idx + 1)

        tau_3d = np.broadcast_to(self.tsen.tau[:, :, None], dm.UN.shape)
        active_mask = (dm.UN > 0.0) & (tau_3d > 0.0)
        demand_weights = np.where(active_mask, dm.UN, 0.0)
        total_weight = float(np.sum(demand_weights))

        reference_price = P_MIN
        if self.reference_records is not None and stage_idx < len(self.reference_records):
            previous_price = float(self.reference_records[stage_idx].avg_price)
            if previous_price > 1e-9:
                reference_price = previous_price

        if total_weight > 1e-9:
            v_a = BETA_1 * reference_price * tau_3d + BETA_2 * wom + BETA_3 * tau_3d
            v_o = BETA_1 * P_O * tau_3d + BETA_2 * wom_o + BETA_3 * tau_3d
            exponent = np.clip(DELTA * (v_o - v_a), -700.0, 700.0)
            choice_probs = 1.0 / (1.0 + np.exp(exponent))
            choice_probs = np.clip(choice_probs, 0.01, 0.99)
            reference_choice_prob = float(
                np.sum(demand_weights * choice_probs) / total_weight
            )
            choice_derivatives = (
                DELTA * BETA_2 * choice_probs * (1.0 - choice_probs)
            )
            demand_lift_per_wom = float(
                np.sum(demand_weights * choice_derivatives) / total_weight
            )
            avg_tau = float(np.sum(demand_weights * tau_3d) / total_weight)
            avg_future_demand = total_weight
        else:
            reference_choice_prob = 0.0
            demand_lift_per_wom = 0.0
            avg_tau = 0.0
            avg_future_demand = 0.0

        # 单需求利润按阶段口径折算（乘 DAYS_PER_STAGE），与运营利润量纲一致；
        # 原实现仅用单日利润，低估约 DAYS_PER_STAGE 倍。
        avg_profit_per_demand = (reference_price * avg_tau - C_A) * DAYS_PER_STAGE

        # 配置关闭时直接禁用解析需求项，不再用固定 1 补偿量纲。
        effective_demand_lift = (
            demand_lift_per_wom if WOM_APPLY_LOGIT_DEMAND_LIFT else 0.0
        )
        # 全市场求和：Σ UN_ijt · dP_ijt/dWOM · margin_ijt。
        # 不再使用“平均需求 × 平均导数 × 平均利润”的代理量。
        if total_weight > 1e-9:
            profit_per_demand = (
                reference_price * tau_3d - C_A
            ) * DAYS_PER_STAGE
            derivative_for_sum = (
                choice_derivatives if WOM_APPLY_LOGIT_DEMAND_LIFT
                else np.zeros_like(choice_derivatives)
            )
            wom_demand_value = float(np.sum(
                demand_weights * derivative_for_sum * profit_per_demand
            ))
        else:
            wom_demand_value = 0.0
        demand_marginal_discounted = GAMMA * wom_demand_value
        # PWL 内部存储未折扣延续价值；WOM 基础边际同样在进入当前阶段
        # 的奖励系数前只折扣一次，与需求放大项保持一致。
        combined_before_clip = GAMMA * base_marginal + demand_marginal_discounted
        combined_after_clip = max(0.0, combined_before_clip)
        scaled_total = WOM_MARGINAL_SCALE * combined_after_clip

        breakdown.reference_choice_prob = reference_choice_prob
        breakdown.demand_lift_per_wom = demand_lift_per_wom
        breakdown.effective_demand_lift = effective_demand_lift
        breakdown.avg_future_demand = avg_future_demand
        breakdown.avg_tau = avg_tau
        breakdown.avg_profit_per_demand = avg_profit_per_demand
        breakdown.base_marginal = base_marginal
        breakdown.demand_marginal_raw = wom_demand_value
        breakdown.demand_marginal_discounted = demand_marginal_discounted
        breakdown.combined_before_clip = combined_before_clip
        breakdown.combined_after_clip = combined_after_clip
        breakdown.scaled_total = scaled_total

        return breakdown

    def _fresh_wom_breakdown(self, records, stage, components=None):
        rec = records[stage]
        return self._get_wom_marginal_value(
            stage, float(rec.wom_pre), float(records[stage - 1].fleet_size) if stage else 0.0,
            wom_o=float(rec.wom_o_pre), return_breakdown=True, refresh=True, components=components,
        )

    @staticmethod
    def _sample_wom_context(family, wom, breakdown):
        return {
            "active_weights": family.active_weights(wom),
            "sample_wom_coefficient": breakdown.scaled_total if breakdown else 0.0,
            "sample_base_marginal": breakdown.base_marginal if breakdown else 0.0,
            "sample_demand_discounted": breakdown.demand_marginal_discounted if breakdown else 0.0,
            "sample_adjacent_ready": breakdown.adjacent_bins_ready if breakdown else False,
        }


    def _ensure_vf_rollout_range(
        self,
        vf: PiecewiseLinearVF,
        target_max: float,
    ) -> None:
        """确保正式 PWL 覆盖回放网格。"""
        if target_max > vf.breakpoints[-1] + 1e-9:
            vf.extend_range(
                new_max=min(float(target_max), float(HARD_MAX_FLEET)),
                n_new_segments=RANGE_EXTEND_SEGMENTS,
            )

    def _rollout_candidate_points(
        self,
        stage_idx: int,
        reference_records: List[StageRecord],
    ) -> List[int]:
        """生成阶段z的完整Rollout候选车队网格。

        阶段0从首季度最小部署量开始，其余每50辆一个点：
        [MIN_INITIAL_FLEET, 50, 100, ..., 400]。
        后续阶段从0开始，按照配置的阶段上限和步长生成网格，并把
        当前参考轨迹车队加入，保证当前操作点一定被覆盖。
        """
        if stage_idx == 0:
            return list(ROLLOUT_STAGE0_FLEET_POINTS)
        if stage_idx >= len(ROLLOUT_STAGE_MAX_FLEET):
            return []

        configured_max = int(ROLLOUT_STAGE_MAX_FLEET[stage_idx])
        step = int(ROLLOUT_STAGE_STEPS[stage_idx])
        reference_fleet = int(reference_records[stage_idx].fleet_size)
        max_fleet = max(configured_max, reference_fleet)
        points = list(range(0, max_fleet + 1, step))
        if reference_fleet >= 0:
            points.append(reference_fleet)
        return sorted(set(int(x) for x in points if 0 <= x <= HARD_MAX_FLEET))

    def _rollout_stage_sample(
        self,
        stage_idx: int,
        candidate_fleet: int,
        reference_records: List[StageRecord],
        use_vf_policy: bool,
        current_wom_marginal_value: float = 0.0,
    ) -> Optional[dict]:
        """在阶段stage_idx固定候选车队，并从该阶段向后滚动到末阶段。

        当前阶段固定车队，阶段B使用与ADP一致的WOM定价奖励；后续阶段
        根据policy_mode选择贪心或已有下游VF策略。continuation_value为供
        价值函数训练使用的折扣后续利润，仍保留GAMMA；它不是报表中的
        累计总利润。vf_continuation_value扣除已在当前目标计入的WOM奖励，
        避免完整Rollout与额外WOM奖励重复计值。
        """
        if stage_idx < 0 or stage_idx >= self.n_stages - 1:
            return None
        ref = reference_records[stage_idx]
        dm = self._new_demand_model_at_stage(stage_idx)

        prev_fleet = int(reference_records[stage_idx - 1].fleet_size) if stage_idx > 0 else 0
        budget = float(ref.budget)
        wom = float(ref.wom_pre)
        wom_o = float(ref.wom_o_pre)
        if not WOM_FEEDBACK_ENABLED:
            wom = wom_o = current_wom_marginal_value = 0.0
        if not VFA_LINEAR or not use_vf_policy:
            current_wom_marginal_value = 0.0

        # ---- 融资口径切换：信用额度模式下，从参考轨迹在该阶段入口的
        # (现金, 未提额度, 未偿本金) 状态派生独立账户，继续向后模拟；
        # 不影响主轨迹账户的统计口径。旧 E_GIVE 模式行为不变。
        rollout_account = self._funding_account_from_record(ref)
        if rollout_account is not None:
            budget = rollout_account.available_budget

        current_opt = StageOptimizer(
            tsen=self.tsen,
            stage=stage_idx,
            initial_budget=budget,
            prev_fleet=prev_fleet,
            time_limit=ROLLOUT_TIME_LIMIT,
            mip_gap_override=ROLLOUT_MIP_GAP,
            **(rollout_account.optimizer_kwargs if rollout_account is not None else {}),
        )
        current_result = current_opt.solve(
            od_upper=dm.UN.copy(),
            wom=wom,
            wom_o=wom_o,
            stage_vf=None,
            gamma=GAMMA,
            fixed_fleet=int(candidate_fleet),
            wom_marginal_value=current_wom_marginal_value,
        )
        if current_result is None:
            return None

        current_profit = float(current_result["current_profit"])
        # 固定车队采样没有嵌入当前VF，目标与当期利润之差即实际WOM奖励。
        # 直接读取目标差，也覆盖零车队时MILP奖励和事后WOM处理的差异。
        current_wom_reward = (
            float(current_result["objective"]) - current_profit if current_wom_marginal_value > 0 else 0.0
        )
        dm.wom = float(current_result["wom_post"])
        dm.wom_o = float(current_result["wom_o_post"])
        prev_fleet = int(candidate_fleet)
        current_financing = {}
        if rollout_account is not None:
            try:
                event = self._settle_stage_result(rollout_account, current_result, stage_idx)
            except ValueError as exc:
                print(f"  [Rollout融资失败] 阶段{stage_idx + 1}: {exc}")
                return None
            current_financing = self._funding_event_fields(rollout_account, event)
            budget = rollout_account.available_budget
        else:
            budget = budget + current_profit + float(E_GIVE[stage_idx + 1])

        continuation_value = 0.0
        discount = 1.0
        stage_rows = []
        for stage in range(stage_idx + 1, self.n_stages):
            dm.UN = self._get_bass_un(stage)
            optimizer = StageOptimizer(
                tsen=self.tsen,
                stage=stage,
                initial_budget=budget,
                prev_fleet=prev_fleet,
                time_limit=ROLLOUT_TIME_LIMIT,
                mip_gap_override=ROLLOUT_MIP_GAP,
                **(rollout_account.optimizer_kwargs if rollout_account is not None else {}),
            )
            stage_vf = None
            wom_marginal_value = 0.0
            if use_vf_policy and stage < self.n_stages - 1:
                stage_vf = self.family_vfs[stage]
                if stage_vf is not None:
                    wom_marginal_value = float(self._get_wom_marginal_value(
                        stage_idx=stage,
                        wom=float(dm.wom),
                        eval_f=float(prev_fleet),
                        wom_o=float(dm.wom_o),
                        return_breakdown=False,
                    ))
            result = optimizer.solve(
                od_upper=dm.UN.copy(),
                wom=float(dm.wom),
                wom_o=float(dm.wom_o),
                stage_vf=stage_vf,
                gamma=GAMMA,
                wom_marginal_value=wom_marginal_value,
            )
            if result is None:
                return None
            profit = float(result["current_profit"])
            continuation_value += discount * profit
            stage_row = {
                "stage": stage,
                "fleet": int(result["fleet_size"]),
                "profit": profit,
                "budget": float(budget),
                "prev_fleet": int(prev_fleet),
                "wom_pre": float(dm.wom),
                "wom_o_pre": float(dm.wom_o),
                "wom_post": float(result["wom_post"]),
                "wom_o_post": float(result["wom_o_post"]),
                "wom_marginal_value": float(wom_marginal_value),
                "total_lease_cost": float(result.get("total_lease_cost", 0.0)),
                "profit_before_interest": float(result.get("profit_before_interest", profit)),
                "operating_profit_before_lease": float(result.get(
                    "operating_profit_before_lease", profit + result.get("total_lease_cost", 0.0),
                )),
                "interest_paid": float(result.get("interest_paid", 0.0)),
                "quality": self._rollout_quality(result),
            }
            if rollout_account is not None:
                try:
                    event = self._settle_stage_result(rollout_account, result, stage)
                except ValueError as exc:
                    print(f"  [Rollout融资失败] 阶段{stage + 1}: {exc}")
                    return None
                stage_row.update(self._funding_event_fields(rollout_account, event))
                budget = rollout_account.available_budget
            stage_rows.append(stage_row)
            dm.wom = float(result["wom_post"])
            dm.wom_o = float(result["wom_o_post"])
            if stage < self.n_stages - 1 and rollout_account is None:
                budget = budget + profit + float(E_GIVE[stage + 1])
            prev_fleet = int(result["fleet_size"])
            discount *= GAMMA

        return {
            **vfa_model_profile(),
            "stage_idx": int(stage_idx),
            "candidate_fleet": int(candidate_fleet),
            "current_profit": current_profit,
            "wom_post": float(current_result["wom_post"]),
            "continuation_value": float(continuation_value),
            "vf_continuation_value": float(continuation_value - current_wom_reward / GAMMA),
            "current_wom_reward": current_wom_reward,
            "full_rollout_value": float(current_profit + GAMMA * continuation_value),
            "policy_mode": "downstream_vf" if use_vf_policy else "greedy",
            "current_quality": self._rollout_quality(current_result),
            "current_financing": current_financing,
            "stage_rows": stage_rows,
        }

    @staticmethod
    def _value_at_with_linear_tails(
        x: float,
        xs: List[float],
        values: List[float],
        slopes: List[float],
    ) -> float:
        """在Rollout样本值上插值；样本范围外使用相邻端点斜率线性延拓。"""
        if x <= xs[0]:
            return values[0] + (x - xs[0]) * slopes[0]
        if x >= xs[-1]:
            return values[-1] + (x - xs[-1]) * slopes[-1]
        return float(np.interp(x, np.asarray(xs), np.asarray(values)))

    def _rollout_target_on_vf_grid(
        self,
        vf: PiecewiseLinearVF,
        samples: dict,
    ) -> List[float]:
        """把候选Rollout点转换为当前正式PWL断点网格上的目标斜率。"""
        return self._rollout_fit_on_vf_grid(vf, samples)[0]

    def _rollout_fit_on_vf_grid(self, vf: PiecewiseLinearVF, samples: dict, *, log=True):
        """返回目标和完整投影诊断，保留原始采样点的价值失真。"""
        ordered = sorted(samples.items())
        xs = [float(x) for x, _ in ordered]
        ys = [float(v.get("vf_continuation_value", v["continuation_value"])) for _, v in ordered]
        if len(xs) < 2:
            return list(vf.slopes), {"sample_points": xs, "raw_values": ys,
                                     "max_value_distortion": None}
        raw_slopes = [
            (ys[k + 1] - ys[k]) / (xs[k + 1] - xs[k])
            for k in range(len(xs) - 1)
        ]
        # 用临时PWL执行与正式模型相同的凹性投影，保持现有增量变量嵌入合法。
        # 不再强制非负：rollout候选点之间真实存在的负斜率（如资金紧张
        # 场景下F=0的完整延续价值高于F=50/100，说明继续扩张车队反而
        # 更差）需要如实保留，PAVA投影只保证单调不增，不要求非负。
        sample_vf = PiecewiseLinearVF(
            breakpoints=xs,
            slopes=list(raw_slopes),
            intercept=ys[0],
            alpha_init=ALPHA_INIT,
        )
        sample_vf._project_concave()
        projected = list(sample_vf.slopes)
        projected_values = [ys[0]]
        for k, slope in enumerate(projected):
            projected_values.append(
                projected_values[-1] + (xs[k + 1] - xs[k]) * slope
            )

        targets = list(vf.slopes)
        for k in range(vf.n_segments):
            low = float(vf.breakpoints[k])
            high = float(vf.breakpoints[k + 1])
            low_value = self._value_at_with_linear_tails(
                low, xs, projected_values, projected
            )
            high_value = self._value_at_with_linear_tails(
                high, xs, projected_values, projected
            )
            slope = (high_value - low_value) / (high - low)
            targets[k] = slope
        distortion = max(abs(projected_values[k] - ys[k]) for k in range(len(xs)))
        if log:
            print(f"    [Rollout拟合诊断] 原始边际={raw_slopes}, 投影边际={projected}, "
                  f"采样点最大价值失真={distortion:.4f}")
        return targets, {
            "sample_points": xs, "raw_values": ys, "raw_slopes": raw_slopes,
            "projected_slopes": projected, "projected_values": projected_values,
            "max_value_distortion": distortion,
        }

    def _bootstrap_all_vfs_by_rollout(
        self,
        records: List[StageRecord],
        use_vf_policy: bool = False,
        blend: float = 1.0,
        stage_indices: Optional[List[int]] = None,
        round_label: str = "A",
        frozen_sampler=None,
    ) -> None:
        """对指定非终端阶段执行完整长期Rollout校准。

        对每个阶段z：
        1. 固定该阶段候选车队F_z；
        2. 从z阶段向后滚动至末阶段；
        3. 用后续完整延续价值计算Rollout斜率；
        4. 按已有blend更新完整Rollout目标，不混入不同状态导数的Local/LP。

        阶段A沿贪心轨迹启动；阶段B沿实际ADP轨迹校准。每个季度的所有
        候选及所有季度使用同一冻结策略，全部采样完成后才提交更新。

        Args:
            records:       本次校准使用的完整参考轨迹
            use_vf_policy: 是否用当前下游VF作为后续策略（阶段A为False=纯贪心）
            blend:         新完整目标的占比，剩余部分保留旧斜率
            stage_indices: None为全部非终端阶段，否则只校准指定季度
            round_label:   CSV和控制台中的校准轮次标识
        """
        if not ROLLOUT_VF_BOOTSTRAP_ENABLED or not records:
            return
        max_stage = min(int(ROLLOUT_BOOTSTRAP_STAGES), self.n_stages - 1)
        if max_stage <= 0:
            return
        if not 0.0 <= blend <= 1.0:
            raise ValueError("Rollout blend必须位于[0,1]区间")
        stages = list(range(max_stage)) if stage_indices is None else sorted(set(stage_indices))
        if any(z < 0 or z >= max_stage for z in stages):
            raise ValueError("Rollout阶段索引超出校准范围")
        if not stages:
            return

        print(
            f"  [RolloutVF] 开始{round_label}校准: "
            f"阶段={stages}, 后续策略="
            f"{'当前下游VF' if use_vf_policy else '纯贪心'}"
        )
        if not hasattr(self, "rollout_targets"):
            self.rollout_targets = [dict() for _ in range(self.n_stages)]
        sampler = frozen_sampler or self._frozen_rollout_sampler(round_label)
        policy_version = getattr(sampler, "_rollout_policy_version", round_label)
        pending_updates = []

        csv_filename = (
            f"{self.file_prefix}_rollout_all_stages.csv"
            if self.file_prefix else "rollout_all_stages.csv"
        )
        csv_path = os.path.join(self.output_dir, csv_filename)
        # A是本次训练的起点，重建日志，避免复用目录时混入旧运行/旧表头。
        # B及补校准继续追加到同一次训练的日志中。
        file_exists = round_label != "A" and os.path.exists(csv_path)
        with open(csv_path, "a" if file_exists else "w", newline="", encoding="utf-8-sig") as f:
            fieldnames = self._rollout_csv_fields()
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()

            # 遍历顺序不改变采样策略；sampler在整批提交前保持冻结。
            for z in reversed(stages):
                fvf = self.family_vfs[z]
                if fvf is None:
                    continue

                ref = records[z]
                omega = fvf.get_wom_bin(float(ref.wom_pre))
                vf = fvf.fleet_vfs[omega]
                points = self._rollout_candidate_points(z, records)
                prev_fleet = int(records[z - 1].fleet_size) if z > 0 else 0
                # A 按贪心策略回放；首季全网格当时实际使用的系数为零。
                wom_breakdown = WOMMarginalBreakdown(stage=z, omega=omega) if z == 0 else None
                components = {}
                if use_vf_policy:
                    # 加入全部续租点及当前决策，避免粗网格漏掉租金折点。
                    points = sorted(set(points + [int(ref.fleet_size), prev_fleet]))
                    wom_breakdown = self._fresh_wom_breakdown(records, z, components)
                if z == 0:
                    # 初始上一期车队为0，不能作为首季度的固定车队样本补回。
                    points = [fleet for fleet in points if fleet >= MIN_INITIAL_FLEET]
                if points:
                    for curve in fvf.fleet_vfs:
                        self._ensure_vf_rollout_range(curve, max(points))
                samples = {}
                context = self._rollout_context(
                    records, z, getattr(self, "_training_iteration", 0), policy_version
                )
                context.update(self._sample_wom_context(fvf, ref.wom_pre, wom_breakdown))
                print(
                    f"    [RolloutVF] 阶段{z}: omega={omega}, "
                    f"参考车队={ref.fleet_size}, 候选网格={points}"
                )

                for fleet in points:
                    sample = sampler._rollout_stage_sample(
                        stage_idx=z,
                        candidate_fleet=fleet,
                        reference_records=records,
                        use_vf_policy=use_vf_policy,
                        current_wom_marginal_value=(wom_breakdown.scaled_total if wom_breakdown else 0.0),
                    )
                    if sample is None or not self._valid_rollout_sample(sample):
                        print(f"      F={fleet} -> 不可行/无解")
                        continue
                    samples[fleet] = sample
                    writer.writerow(self._rollout_csv_row(sample, context, round_label))

                if len(samples) < 2:
                    if not use_vf_policy:
                        raise RuntimeError(f"阶段 {z} 无法拟合 A 共享曲线，有效样本不足两个")
                    print(f"    [RolloutVF] 阶段{z}有效样本少于2个，保留原曲线与系数")
                    continue

                target_slopes, fit_diagnostic = self._rollout_fit_on_vf_grid(vf, samples)

                target = {
                    **vfa_model_profile(),
                    "breakpoints": list(vf.breakpoints),
                    "slopes": list(target_slopes),
                    "samples": samples,
                    "policy_mode": "downstream_vf" if use_vf_policy else "greedy",
                    "wom_breakdown": copy.copy(wom_breakdown),
                    "sample_components": components,
                    "context": context,
                    "sample_points": sorted(samples),
                    "kind": "full_grid_rollout",
                    "fit_diagnostic": fit_diagnostic,
                }
                pending_updates.append((z, omega, vf, target))

                best_fleet = max(samples, key=lambda x: samples[x]["full_rollout_value"])
                best_value = samples[best_fleet]["full_rollout_value"]
                print(
                    f"    [RolloutVF] 阶段{z}: 有效样本={len(samples)}, "
                    f"最佳F={best_fleet}, 完整回报={best_value:,.1f}, "
                    "已收集完整目标，等待统一提交"
                )

        for z, omega, vf, target in pending_updates:
            self._commit_rollout(z, target, blend=blend)
            print(f"    [完整Rollout提交] VF[{z}] omega={omega}: "
                  f"目标={target['slopes']}, 投影后={vf.slopes}")

        print(f"  [RolloutVF] {round_label}校准完成")

    def _replay_q1_slopes(self, history, mu, final_grid):
        """按实际提交顺序重做数值更新，固定历史决策，只改变其显式奖励口径。"""
        def on_grid(curve, grid):
            if curve.breakpoints == grid:
                return curve
            # 原引擎只追加尾段或拆分原段；两种操作都沿用所在原段的斜率。
            if grid[0] != curve.breakpoints[0] or not set(curve.breakpoints).issubset(grid):
                raise ValueError("不能在改变既有断点的网格上重放首季学习记录")
            indices = [min(bisect_right(curve.breakpoints, x) - 1, curve.n_segments - 1)
                       for x in grid[:-1]]
            return PiecewiseLinearVF(grid, slopes=[curve.slopes[k] for k in indices])

        curve = None
        for step in history:
            grid = step["breakpoints"]
            if curve is None:
                curve = PiecewiseLinearVF(grid, slopes=step["initial_slopes"])
            else:
                curve = on_grid(curve, grid)
            # 从该样本当时实际扣除的奖励出发；同一 μ 下保留原始求解精度。
            values = {f: {"continuation_value": s["sample_residual"] -
                          (mu - step["sample_mu"]) * s["reputation_increment"] / GAMMA}
                      for f, s in step["samples"].items()}
            if step["full"]:
                fitted = self._rollout_fit_on_vf_grid(curve, values, log=False)[0]
                b = step["blend"]
                curve.slopes = [(1.0 - b) * old + b * y for old, y in zip(curve.slopes, fitted)]
            else:
                low, high = sorted(values)
                observed = (values[high]["continuation_value"] - values[low]["continuation_value"]) / (high - low)
                k, alpha = step["segment"], step["alpha"]
                curve.slopes[k] = (1.0 - alpha) * curve.slopes[k] + alpha * observed
            curve._project_concave()
        return on_grid(curve, final_grid).slopes

    def _prepare_q1_rebase(self, vf, previous, target, full, blend):
        """以既有全网格和历次接受的局部端点换算所有段，不增加求解。"""
        old_mu = previous["wom_breakdown"].scaled_total if previous else 0.0
        new_mu = target["wom_breakdown"].scaled_total
        prior = previous["q1_reputation_anchors"] if previous else {}
        if previous and previous["context"]["wom"] != target["context"]["wom"]:
            raise ValueError("首季入口口碑改变，不能混用已存首季回放")
        retained = not full or blend < 1.0
        history = list(previous["q1_update_history"]) if retained and previous else []
        adjustments = [0.0] * vf.n_segments
        if retained and new_mu != old_mu:
            if not history:
                raise ValueError("首季缺少配套回放点，不能以新系数更新旧曲线")
            fitted_old = self._replay_q1_slopes(history, old_mu, vf.breakpoints)
            fitted_new = self._replay_q1_slopes(history, new_mu, vf.breakpoints)
            adjustments = [new - old for new, old in zip(fitted_new, fitted_old)]
        retained_wom = (1.0 - WOM_DECAY_RATE) * target["context"]["wom"]
        samples = {f: {"continuation_value": s["continuation_value"],
                       "sample_residual": s["vf_continuation_value"],
                       "reputation_increment": s["wom_post"] - retained_wom,
                       "policy_version": target["context"]["policy_version"]}
                   for f, s in target["samples"].items()}
        step = {"full": full, "breakpoints": list(vf.breakpoints), "samples": samples,
                "sample_mu": new_mu}
        if not history:
            step["initial_slopes"] = list(vf.slopes)
        if full:
            step["blend"] = blend
        else:
            k = target["segment"]
            step.update(segment=k, alpha=vf.alpha_init / (vf.visit_counts[k] + 1))
        # 完全替换的全网格使更早更新的权重为零，可释放此前的历史。
        target["q1_update_history"] = history + [step]
        target["q1_reputation_anchors"] = {**(prior if retained else {}), **samples}
        target["q1_coefficient_rebase"] = {
            "old_mu": old_mu, "new_mu": new_mu, "source_points": sorted(prior) if retained else [],
            "past_updates": len(history), "slope_adjustments": adjustments,
        }
        return adjustments

    def _commit_rollout(self, stage, target, *, blend=1.0):
        """提交一组实际入口下的回放。一个边界观测不能算作两箱独立观测。

        记混合斜率 m = Σ w_i s_i，观测为 y。向各分量分配最小二范数修正
        w_i (y - m) / Σ w_j²，之后沿用原分段步长和段宽加权凹性投影。
        平滑和投影前，按原权重加总的修正恰好等于 y - m。
        """
        family = self.family_vfs[stage]
        context = target["context"]
        wom = context["wom"]
        nominal = family.get_wom_bin(wom)
        weights = family.active_weights(wom)
        curves = family.fleet_vfs
        targets = self.rollout_targets[stage]
        full = target["kind"] == "full_grid_rollout"
        is_a = full and target["policy_mode"] == "greedy"
        if any(vf.breakpoints != target["breakpoints"] for vf in curves):
            raise ValueError("口碑各箱必须使用同一车队网格")
        if stage == 0 and VFA_LINEAR and WOM_FEEDBACK_ENABLED:
            # 首季入口固定，只有一条曲线。先换算旧斜率，再按原步长合并本批
            # 残余目标；曲线投影和访问计数仍只在下面的正常提交中更新一次。
            adjustments = self._prepare_q1_rebase(curves[0], targets.get(0), target, full, blend)
            curves[0].slopes = [s + a for s, a in zip(curves[0].slopes, adjustments)]
            if not full:
                target["slopes"] = [y if take else s for y, take, s in
                                    zip(target["slopes"], target["updated_mask"], curves[0].slopes)]
        if is_a:
            # A 是共享先验；即使构造的入口恰在边界，也只计一次真实观测。
            weights = {nominal: 1.0}
        norm2 = sum(w * w for w in weights.values())
        width = len(target["slopes"])
        mixed = [sum(w * curves[i].slopes[k] for i, w in weights.items())
                 for k in range(width)]
        mask = [True] * width if full else target["updated_mask"]
        errors = [y - current if take else 0.0
                  for y, current, take in zip(target["slopes"], mixed, mask)]
        if full:
            # 共享基准取混合空间中完整拟合的曲线，不取边界某一侧的放大修正。
            shared = [old + blend * err for old, err in zip(mixed, errors)]
            for i, vf in enumerate(curves):
                if i in weights:
                    continue
                if not is_a and targets.get(i, {}).get("policy_mode") == "downstream_vf":
                    continue  # B 不抹掉其他状态此前已学习的局部差异。
                vf.slopes = list(shared)
                vf.visit_counts = [n + 1 for n in vf.visit_counts]
                vf._project_concave()
                targets[i] = {
                    **vfa_model_profile(), "policy_mode": "shared_base",
                    "kind": "shared_base", "source_round": "A" if is_a else "B",
                    "source_bin": nominal, "own_support": [],
                    "wom_breakdown": copy.copy(target["wom_breakdown"]),
                    "breakpoints": list(vf.breakpoints), "slopes": list(vf.slopes),
                    "samples": {}, "sample_points": [],
                }
            self.vf_bin_initialized[stage] = [True] * family.n_bins

        diagnostics = []
        for i, weight in weights.items():
            vf = curves[i]
            old = list(vf.slopes)
            assigned = [s + weight * err / norm2 for s, err in zip(old, errors)]
            if full:
                smoothed = [(1.0 - blend) * s + blend * y for s, y in zip(old, assigned)]
                vf.slopes = list(smoothed)
                vf.visit_counts = [n + 1 for n in vf.visit_counts]
                vf._project_concave()
            else:
                k = target["segment"]
                alpha = vf.alpha_init / (vf.visit_counts[k] + 1)
                smoothed = list(old)
                smoothed[k] = (1.0 - alpha) * old[k] + alpha * assigned[k]
                vf.update_slopes(assigned, mask)
            distortion = max(abs(a - b) for a, b in zip(smoothed, vf.slopes))
            support = list(targets.get(i, {}).get("own_support", []))
            if i == nominal and target["policy_mode"] == "downstream_vf":
                support.append({"wom": wom, "sample_points": list(target["sample_points"]),
                                "policy_version": context["policy_version"]})
            # 记录一份共同样本的来源与抽样权重。只有实际入口所属箱增加
            # 独立证据；两个校正分量和其本批次的奖励必须一起提交。
            # 原始样本按混合系数扣除奖励。保存各箱自身的分量系数，
            # 使同一状态按原权重精确复原采样系数，且不会把下箱的差商带到上箱。
            coefficient = target.get("sample_components", {}).get(i, target["wom_breakdown"])
            component = dict(target, source_bin=nominal, own_support=support,
                             active_weights=dict(weights), weight=weight,
                             assigned_slopes=assigned, smoothed_slopes=smoothed,
                             projected_slopes=list(vf.slopes),
                             projection_max_slope_change=distortion,
                             sample_wom_breakdown=copy.copy(target["wom_breakdown"]),
                             wom_breakdown=copy.copy(coefficient))
            targets[i] = component
            if not full:
                diagnostics.append({
                    "stage": stage, "omega": i, "source_bin": nominal, "segment": k,
                    "weight": weight, "active_weights": weights,
                    "sample_points": target["sample_points"], "context": context,
                    "raw_target_slope": target["raw_target_slope"],
                    "mixed_before": mixed[k], "assigned_slope": assigned[k],
                    "smoothed_slope": smoothed[k], "projected_slope": vf.slopes[k],
                    "projection_max_slope_change": distortion,
                    "wom_marginal_value": component["wom_breakdown"].scaled_total,
                    "adjacent_bins_ready": component["wom_breakdown"].adjacent_bins_ready,
                    **({"q1_coefficient_rebase": target["q1_coefficient_rebase"]}
                       if "q1_coefficient_rebase" in target else {}),
                })
                print(f"    [Rollout更新] VF[{stage}] omega={i}, 权重={weight:.5f}, "
                      f"段={k}, 混合目标={target['raw_target_slope']:.4f}, "
                      f"分摊后={assigned[k]:.4f}, 投影后={vf.slopes[k]:.4f}")
        if not full:
            operating = context["operating_fleet"]
            if operating in curves[0].breakpoints[1:-1]:
                if not hasattr(self, "_knot_visits"):
                    self._knot_visits = {}
                key = (stage, operating)
                self._knot_visits[key] = self._knot_visits.get(key, 0) + 1
        return diagnostics

    # ======================== 训练主循环 ========================

    def train(self):
        """执行分阶段 ADP 训练（自适应断点 + 分段局部步长）。"""
        print("\n" + "=" * 60)
        print("  [ADP] 开始分阶段训练（Family of PWL，自适应断点 + 局部步长）")
        print("=" * 60)

        label = "train"
        print(f"\n{'─' * 50}")
        print(f"  训练迭代次数: {N_ADP_ITER}")
        print(f"  利润平台停止标准: 相对变化 < {ADP_CONVERGENCE_TOL:.1%}，"
              f"连续 {ADP_CONVERGENCE_PATIENCE} 轮且局部刷新完成轮转；不代表Bellman收敛")
        print(f"{'─' * 50}")

        prev_profit: float | None = None
        stable_rounds = 0
        local_refresh_round = 0

        for it in range(N_ADP_ITER):
            global_iter = it + 1

            t_start = time.time()

            # 前向求解
            records = self._forward_pass(
                phase_config=None,
                use_vf=True,
                label=f"{label}_iter{global_iter}",
            )

            if records is None:
                print(f"  [迭代 {global_iter}] 前向求解失败，跳过。")
                continue

            # 必须在范围扩展、反向更新和Rollout校准前保存，才能与本轮利润对应。
            total_profit = self._compute_total_profit(records)
            self._remember_best_policy(records, global_iter, label)
            self._training_iteration = global_iter
            frozen_sampler = self._frozen_rollout_sampler(f"train_iter{global_iter}")

            # 本轮轨迹为新回放批次提供最新参考价格；下游策略仍为冻结副本。
            self.reference_records = records

            # 前向求解一结束就立即打印本次迭代结果，方便尽早查看；
            # 之后再进行反向更新，其进展会显示在结果下方。
            forward_time = time.time() - t_start
            self._print_iteration_summary(global_iter, label, records, forward_time)

            relative_change = None
            if prev_profit is not None:
                relative_change = abs(total_profit - prev_profit) / max(abs(prev_profit), 1.0)
                if global_iter >= ADP_MIN_ITER and relative_change < ADP_CONVERGENCE_TOL:
                    stable_rounds += 1
                else:
                    stable_rounds = 0
                print(f"  [利润平台检查] 总利润相对变化={relative_change:.3%}，"
                      f"稳定轮数={stable_rounds}/{ADP_CONVERGENCE_PATIENCE}")

            recalibrate_stages = []
            if ROLLOUT_VF_BOOTSTRAP_ENABLED:
                max_stage = min(int(ROLLOUT_BOOTSTRAP_STAGES), self.n_stages - 1)
                if global_iter == 2:
                    recalibrate_stages = list(range(max_stage))
            required = {z for z in range(self.n_stages - 1) if self.family_vfs[z] is not None}
            coverage = getattr(self, "_rollout_refresh_coverage", set())
            rotation_complete = required.issubset(coverage)
            active_bins_ready = self._active_bins_ready(records)
            converged = (stable_rounds >= ADP_CONVERGENCE_PATIENCE
                         and rotation_complete and active_bins_ready and not recalibrate_stages)
            print(f"  [刷新覆盖] 已覆盖={sorted(coverage)}, 完成轮转={rotation_complete}, "
                  f"当前分箱有完整策略样本={active_bins_ready}")

            if not converged:
                if recalibrate_stages:
                    self._bootstrap_all_vfs_by_rollout(
                        records=records, use_vf_policy=True,
                        blend=ROLLOUT_BOOTSTRAP_BLEND,
                        stage_indices=recalibrate_stages,
                        round_label="B", frozen_sampler=frozen_sampler,
                    )
                    # B只执行一次；不额外叠加同轮局部采样或新分箱全网格补扫。
                    stable_rounds = 0
                    self._rollout_refresh_coverage = set()
                    local_refresh_round = 0
                else:
                    # 一次B改变了全阶段策略；从预算敏感的早期季度重新轮转。
                    local_refresh_round += 1
                    stages = self._training_refresh_stages(local_refresh_round)
                    self._maybe_extend_ranges(records, stage_indices=stages)
                    self._backward_update(
                        records, use_downstream_vf=True, frozen_sampler=frozen_sampler,
                        iteration=global_iter, stage_indices=stages,
                    )

            wall_time = time.time() - t_start
            # 记录日志（wall_time 为前向+反向总耗时）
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

            if converged:
                declining = prev_profit is not None and total_profit < prev_profit
                self.training_stop_diagnostic = {
                    "iteration": global_iter,
                    "reason": "declining_plateau" if declining else "profit_plateau",
                    "rotation_complete": rotation_complete,
                    "active_bins_ready": active_bins_ready,
                    "relative_change": relative_change,
                    "total_profit": total_profit,
                    "best_total_profit": self._best_policy["total_profit"] if self._best_policy else None,
                    "bellman_convergence_claimed": False,
                }
                self._save_rollout_training_diagnostics()
                print(f"  [ADP] {'下降平台停止' if declining else '利润平台停止'}："
                      f"连续 {ADP_CONVERGENCE_PATIENCE} 轮变化低于 {ADP_CONVERGENCE_TOL:.1%}，"
                      f"第 {global_iter} 轮停止，保留最佳方案；这不代表Bellman收敛。")
                break

            prev_profit = None if recalibrate_stages else total_profit

        if self.training_stop_diagnostic is None:
            required = {z for z in range(self.n_stages - 1) if self.family_vfs[z] is not None}
            self.training_stop_diagnostic = {
                "reason": "iteration_limit", "iteration": N_ADP_ITER,
                "rotation_complete": required.issubset(self._rollout_refresh_coverage),
                "bellman_convergence_claimed": False,
            }
            self._save_rollout_training_diagnostics()

        # 训练结束后新增断点没有后续样本可训练，默认不再细化。
        if VF_ENABLE_FINAL_REFINEMENT:
            self._refine_all_breakpoints(label)
        else:
            print("  [断点细化] 已关闭最终细化，避免生成未经训练的无效分段。")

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
        # ---- 融资口径切换 ----
        # 信用额度模式（self.credit_limit 非 None）：总额度从第1阶段起全部
        # 可用，喂给优化器的预算 = 现金+剩余额度，从一开始就能撑大车队上限；
        # 季初先付租金并借足现金缺口；季度末结算扣租前运营现金流与利息，
        # 如仍缺现金再提款。未偿本金不归还，已使用额度不循环恢复。
        # 旧口径（self.credit_limit 为 None）：完全保留 E_GIVE 固定注资机制，
        # 行为与本次改动前完全一致。
        funding_account: Optional[FundingAccount] = None
        if self.credit_limit is not None:
            funding_account = FundingAccount.new(
                credit_limit=self.credit_limit,
                annual_interest_rate=getattr(self, "annual_interest_rate", LOAN_ANNUAL_INTEREST_RATE),
                periods_per_year=LOAN_PERIODS_PER_YEAR,
            )
            budget = funding_account.available_budget
        else:
            budget = float(E_GIVE[0])
        records = []
        print(f"  [{label}] 初始预算={budget:.1f}" +
              (f"（信用额度模式，总额度={self.credit_limit:.1f}）" if funding_account is not None else ""))

        for stage in range(self.n_stages):
            # Bass 扩散：OD 上界从缓存读取，WOM 状态仍由当前轨迹独立推进。
            dm.UN = self._get_bass_un(stage)
            od_upper = dm.UN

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
            if funding_account is not None:
                opt_kwargs.update(funding_account.optimizer_kwargs)

            optimizer = StageOptimizer(**opt_kwargs)

            # 计算 WOM 的 marginal value
            wom_breakdown = WOMMarginalBreakdown(stage=stage)
            wom_marginal_value = 0.0
            if use_vf:
                wom_breakdown = self._get_wom_marginal_value(
                    stage,
                    dm.wom,
                    F_prev,
                    wom_o=dm.wom_o,
                    return_breakdown=True,
                )
                wom_marginal_value = wom_breakdown.scaled_total
                print(
                    f"  [{label}] {stage_label(stage)} WOM边际价值: "
                    f"基础={wom_breakdown.base_marginal:.2f}, "
                    f"需求放大(折扣后)={wom_breakdown.demand_marginal_discounted:.2f}, "
                    f"合成(截断前)={wom_breakdown.combined_before_clip:.2f}, "
                    f"最终={wom_breakdown.scaled_total:.2f}; "
                    f"P_ref={wom_breakdown.reference_choice_prob:.4f}, "
                    f"dP/dWOM={wom_breakdown.demand_lift_per_wom:.6f}, "
                    f"有效需求系数={wom_breakdown.effective_demand_lift:.6f}, "
                    f"相邻分箱就绪={wom_breakdown.adjacent_bins_ready}"
                    + ("; 使用Rollout校准时固定的WOM奖励系数" if wom_breakdown.rollout_calibrated else "")
                )

            # 决定是否嵌入 VF
            solve_kwargs = {
                "od_upper": od_upper,
                "wom": dm.wom,
                "wom_o": dm.wom_o,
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
                print(f"  [{label}] {stage_label(stage)}: WOM={dm.wom:.4f} → 区间ω={omega}")

            rec = StageRecord(
                stage=stage,
                fleet_size=optimal_fleet,
                delta_fleet=delta_F,
                wom_pre=dm.wom,
                wom_post=result["wom_post"],
                wom_o_pre=dm.wom_o,
                wom_o_post=result["wom_o_post"],
                objective=result["current_profit"],  # 当期扣租金、付息后的净利润
                profit_before_interest=result.get("profit_before_interest", result["current_profit"]),
                operating_profit_before_lease=result.get(
                    "operating_profit_before_lease", result["current_profit"] + result.get("total_lease_cost", 0.0),
                ),
                interest_paid=result.get("interest_paid", 0.0),
                total_served=result["total_served"],
                total_unmet=result["total_unmet"],
                total_demand=total_demand,
                kappa=result.get("kappa"),
                comp_demand_total=result.get("comp_demand_total"),
                avg_price=avg_price,
                avg_choice_prob=result.get("avg_choice_prob", 0.0),
                budget=budget,
                cash_before=(funding_account.cash if funding_account is not None else 0.0),
                remaining_credit_before=(
                    funding_account.remaining_credit if funding_account is not None else 0.0
                ),
                status=result["status"],
                mip_gap=result["mip_gap"],
                proxy_objective=result.get("objective"),
                obj_bound=result.get("obj_bound"),
                absolute_gap=result.get("absolute_gap"),
                objective_offset=result.get("objective_offset", 0.0),
                mip_gap_basis=result.get("mip_gap_basis"),
                solve_time=result["solve_time_sec"],
                prices=result["prices"],              # 定价矩阵
                od=result["od"],                       # 需求矩阵
                flows=result.get("flows"),
                r_new=result.get("r_new", 0),          # 新增车辆数
                r_cont=result.get("r_cont", 0),         # 续租车辆数
                total_lease_cost=result.get("total_lease_cost", 0.0),
                wom_base_marginal=wom_breakdown.base_marginal,
                wom_demand_marginal=wom_breakdown.demand_marginal_discounted,
                wom_marginal_unscaled=wom_breakdown.combined_after_clip,
                wom_marginal_value=wom_marginal_value,
                wom_reference_choice_prob=wom_breakdown.reference_choice_prob,
                wom_demand_lift_per_wom=wom_breakdown.demand_lift_per_wom,
                wom_effective_demand_lift=wom_breakdown.effective_demand_lift,
                wom_bin=wom_breakdown.omega,
                wom_adjacent_bins_ready=wom_breakdown.adjacent_bins_ready,
                wom_avg_future_demand=wom_breakdown.avg_future_demand,
                wom_avg_tau=wom_breakdown.avg_tau,
                wom_avg_profit_per_demand=wom_breakdown.avg_profit_per_demand,
                wom_combined_before_clip=wom_breakdown.combined_before_clip,
                wom_breakdown=copy.copy(wom_breakdown),
            )
            if funding_account is not None:
                try:
                    event = self._settle_stage_result(funding_account, result, stage)
                except ValueError as exc:
                    print(f"  [{label}] {stage_label(stage)} 融资结算失败: {exc}")
                    return None
                for name, value in self._funding_event_fields(funding_account, event).items():
                    setattr(rec, name, value)
            records.append(rec)

            # 状态转移
            dm.wom = result["wom_post"]      # 本平台口碑（MILP 内部计算）
            dm.wom_o = result["wom_o_post"]  # 竞争平台口碑（事后计算，外生轨迹）

            if stage < self.n_stages - 1:
                budget_old = budget
                if funding_account is not None:
                    budget = funding_account.available_budget
                    print(f"  [{label}] {stage_label(stage)}→{stage_label(stage + 1)}: "
                          f"budget {budget_old:.1f} + 扣息净利润 {result['current_profit']:.1f} "
                          f"= {budget:.1f}；本季提款={rec.credit_draw:.1f}, 利息={rec.interest_paid:.1f}"
                          f"（现金={funding_account.cash:.1f}, 未提额度={funding_account.remaining_credit:.1f}, "
                          f"未偿本金={funding_account.outstanding_principal:.1f}）")
                else:
                    e_give_next = float(E_GIVE[stage + 1])
                    budget = budget + result["current_profit"] + e_give_next  # NOTE: 当前阶段运营利润 + 新增预算
                    print(f"  [{label}] {stage_label(stage)}→{stage_label(stage + 1)}: "
                          f"budget {budget_old:.1f} + profit {result['current_profit']:.1f} "
                          f"+ E_give {e_give_next:.1f} = {budget:.1f}")

            F_prev = optimal_fleet

        # 各季度（含末季）已逐一结算一次；保留完整账户配套最终轨迹。
        if funding_account is not None and len(records) == self.n_stages:
            self.last_funding_account = funding_account

        return records

    # ======================== 反向更新 ========================

    def _training_refresh_stages(self, iteration: int) -> List[int]:
        """固定成本：首期每轮刷新，其他非终端季度逐轮轮转。"""
        if self.n_stages < 2:
            return []
        stages = [0]
        if self.n_stages > 2:
            stages.append(1 + (max(int(iteration), 1) - 1) % (self.n_stages - 2))
        return stages

    def _local_rollout_endpoints(self, stage, vf, records):
        """操作段两端取整数；预算不足的高端退至本轮已可行操作点。"""
        operating = int(records[stage].fleet_size)
        segment = next((k for k in range(vf.n_segments)
                        if operating <= vf.breakpoints[k + 1] + 1e-6), vf.n_segments - 1)
        # 恰好落在内部断点时按成功刷新次数左右交替；首选侧受预算
        # 限制时尝试另一侧，仍然最多只求解两个可行端点。
        choices = [segment]
        if (segment < vf.n_segments - 1
                and abs(operating - vf.breakpoints[segment + 1]) <= 1e-6):
            choices.append(segment + 1)
            if getattr(self, "_knot_visits", {}).get((stage, operating), 0) % 2:
                choices.reverse()
        prev_fleet = int(records[stage - 1].fleet_size) if stage else 0
        account = self._funding_account_from_record(records[stage])
        checker = StageOptimizer(
            self.tsen, stage, float(records[stage].budget), prev_fleet,
            **(account.optimizer_kwargs if account is not None else {}),
        )
        for candidate in choices:
            low = int(math.ceil(vf.breakpoints[candidate]))
            high = max(int(math.floor(vf.breakpoints[candidate + 1])), operating)
            if stage == 0:
                low = max(low, int(MIN_INITIAL_FLEET))
            if not checker.is_fleet_budget_feasible(high):
                high = operating
            if (high > low and checker.is_fleet_budget_feasible(low)
                    and checker.is_fleet_budget_feasible(high)):
                return candidate, [low, high]
        return choices[0], []

    def _save_rollout_training_diagnostics(self):
        filename = (f"{self.file_prefix}_rollout_training_diagnostics.json"
                    if self.file_prefix else "rollout_training_diagnostics.json")
        payload = {
            **vfa_model_profile(),
            "updates": getattr(self, "rollout_training_diagnostics", []),
            "stop": getattr(self, "training_stop_diagnostic", None),
        }
        with open(os.path.join(self.output_dir, filename), "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)

    def _backward_update(self, records: List[StageRecord], use_downstream_vf: bool = True,
                         frozen_sampler=None, iteration=None, stage_indices=None):
        """同一冻结策略下收集完整残余回报，两端采完后统一平滑提交。"""
        iteration = int(iteration if iteration is not None
                        else getattr(self, "_training_iteration", 1))
        stages = (self._training_refresh_stages(iteration) if stage_indices is None
                  else sorted(set(stage_indices)))
        if any(stage < 0 or stage >= self.n_stages - 1 for stage in stages):
            raise ValueError("Rollout刷新阶段超出非终端范围")
        policy_version = f"train_iter{iteration}"
        sampler = frozen_sampler or self._frozen_rollout_sampler(policy_version)
        policy_version = getattr(sampler, "_rollout_policy_version", policy_version)
        if not hasattr(self, "rollout_targets"):
            self.rollout_targets = [dict() for _ in range(self.n_stages)]
        pending = []
        attempted_points = 0
        failures = []
        csv_rows = []
        print(f"  [完整Rollout局部刷新] 迭代={iteration}, 阶段={stages}, "
              f"冻结策略={policy_version}; 每阶段最多两个端点")
        for stage in stages:
            fvf = self.family_vfs[stage]
            if fvf is None:
                continue
            rec = records[stage]
            omega = fvf.get_wom_bin(float(rec.wom_pre))
            vf = fvf.fleet_vfs[omega]
            segment, points = self._local_rollout_endpoints(stage, vf, records)
            if len(points) != 2:
                failures.append({"stage": stage, "reason": "no_feasible_endpoint_pair"})
                print(f"    VF[{stage}] omega={omega}: 无安全可行两端，保留原斜率与奖励")
                continue
            components = {}
            breakdown = (self._fresh_wom_breakdown(records, stage, components) if use_downstream_vf
                         else WOMMarginalBreakdown(stage=stage, omega=omega))
            context = self._rollout_context(records, stage, iteration, policy_version)
            context.update(self._sample_wom_context(fvf, rec.wom_pre, breakdown))
            samples = {}
            for fleet in points:
                attempted_points += 1
                sample = sampler._rollout_stage_sample(
                    stage_idx=stage, candidate_fleet=fleet, reference_records=records,
                    use_vf_policy=use_downstream_vf,
                    current_wom_marginal_value=breakdown.scaled_total,
                )
                if sample is None or not self._valid_rollout_sample(sample):
                    continue
                value = float(sample["continuation_value"]) - float(sample["current_wom_reward"]) / GAMMA
                if not math.isfinite(value):
                    continue
                sample = dict(sample, vf_continuation_value=value)
                samples[fleet] = sample
                csv_rows.append(self._rollout_csv_row(sample, context, f"local_iter{iteration}"))
            if len(samples) != 2:
                failures.append({"stage": stage, "reason": "incomplete_rollout_pair",
                                 "requested_points": points, "successful_points": sorted(samples)})
                print(f"    VF[{stage}] omega={omega}: 端点回放不完整，保留原斜率与奖励")
                continue
            low, high = points
            raw_slope = (samples[high]["vf_continuation_value"]
                         - samples[low]["vf_continuation_value"]) / (high - low)
            target_slopes = list(vf.slopes)
            target_slopes[segment] = raw_slope
            mask = [k == segment for k in range(vf.n_segments)]
            target = {
                **vfa_model_profile(),
                "kind": "local_full_rollout", "breakpoints": list(vf.breakpoints),
                "slopes": target_slopes, "samples": samples, "updated_mask": mask,
                "sample_points": points, "raw_target_slope": raw_slope,
                "policy_mode": "downstream_vf" if use_downstream_vf else "greedy",
                "wom_breakdown": breakdown, "sample_components": components, "context": context,
                "segment": segment,
            }
            pending.append((stage, omega, vf, target))

        # 即使后来提交阶段0，其他阶段的样本已读取同一冻结快照。
        diagnostics = []
        for stage, omega, vf, target in pending:
            diagnostics.extend(self._commit_rollout(stage, target))

        if csv_rows:
            filename = (f"{self.file_prefix}_rollout_all_stages.csv"
                        if self.file_prefix else "rollout_all_stages.csv")
            path = os.path.join(self.output_dir, filename)
            exists = os.path.exists(path)
            with open(path, "a" if exists else "w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=self._rollout_csv_fields())
                if not exists:
                    writer.writeheader()
                writer.writerows(csv_rows)
        coverage = getattr(self, "_rollout_refresh_coverage", set())
        coverage.update(stage for stage, _, _, _ in pending)
        self._rollout_refresh_coverage = coverage
        required = {stage for stage in range(self.n_stages - 1)
                    if self.family_vfs[stage] is not None}
        diagnostic = {
            "iteration": iteration, "policy_version": policy_version,
            "selected_stages": stages, "applied_stages": [item[0] for item in pending],
            "attempted_rollouts": attempted_points,
            "quarter_solve_cap": sum(2 * (self.n_stages - stage) for stage in stages),
            "rotation_complete": required.issubset(coverage),
            "covered_stages": sorted(coverage), "failures": failures, "updates": diagnostics,
        }
        if not hasattr(self, "rollout_training_diagnostics"):
            self.rollout_training_diagnostics = []
        self.rollout_training_diagnostics.append(diagnostic)
        self._save_rollout_training_diagnostics()
        return diagnostic

    # ======================== 动态范围扩展 ========================

    def _maybe_extend_ranges(self, records: List[StageRecord], stage_indices=None):
        """检查各阶段操作点是否接近断点上限，必要时自动扩展。"""
        stages = range(self.n_stages - 1) if stage_indices is None else stage_indices
        for z in stages:
            fvf = self.family_vfs[z]
            if fvf is None:
                continue

            operating_fleet = float(records[z].fleet_size)

            wom_pre = float(records[z].wom_pre)
            omega = fvf.get_wom_bin(wom_pre)
            vf = fvf.fleet_vfs[omega]
            current_max = vf.breakpoints[-1]

            if operating_fleet > current_max * RANGE_EXTEND_TRIGGER:
                new_max = min(
                    operating_fleet * FLEET_RANGE_MULTIPLIER,
                    HARD_MAX_FLEET,
                )
                if new_max > current_max:
                    old_max = current_max
                    for curve in fvf.fleet_vfs:
                        curve.extend_range(new_max, RANGE_EXTEND_SEGMENTS)
                    print(f"  [范围扩展] VF[{z}] ω={omega}: "
                          f"操作点={operating_fleet:.0f}, "
                          f"上限 {old_max:.0f} → {vf.breakpoints[-1]:.0f}, "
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
        """重评最佳价值函数，并从已完整评估的方案中选用利润最高者。"""
        print("\n" + "=" * 60)
        print("  [ADP] 最终策略评估")
        print("=" * 60)

        self.final_policy_selection = None
        if self._best_policy is not None:
            self._restore_best_policy()
            print(f"  [最佳方案] 恢复 {self._best_policy['phase_label']} "
                  f"第{self._best_policy['iteration']}轮价值函数后重新评估。")

        records = self._forward_pass(
            phase_config=None,
            use_vf=True,
            label="final_eval_candidate",
        )

        # 原始重评结果单独保留；final_eval 始终表示最终选用的完整方案。
        self.iteration_logs = [
            log for log in self.iteration_logs
            if log.phase_label != "final_eval"
        ]
        next_iteration = max((log.iteration for log in self.iteration_logs), default=0) + 1
        reevaluated_profit = None
        if records is not None:
            reevaluated_profit = self._compute_total_profit(records)
            print(f"  [重新评估] 实际总利润={reevaluated_profit:.2f}")
            self.iteration_logs.append(IterationLog(
                iteration=next_iteration,
                phase_label="final_eval_candidate",
                stage_records=records,
                total_profit=reevaluated_profit,
            ))
            self._remember_best_policy(records, next_iteration, "final_eval_candidate")
            next_iteration += 1
        else:
            print("  [重新评估] 未获得完整可行轨迹，保留此前已验证方案。")

        if self._best_policy is not None:
            records = self._restore_best_policy()
            self.final_policy_selection = {
                **vfa_model_profile(),
                "selected_iteration": self._best_policy["iteration"],
                "selected_phase": self._best_policy["phase_label"],
                "selected_total_profit": self._best_policy["total_profit"],
                "reevaluated_total_profit": reevaluated_profit,
                "reevaluation_status": "completed" if reevaluated_profit is not None else "failed",
                "financing": self._financing_config(),
            }
            print(f"  [最终选用] 来源={self._best_policy['phase_label']}, "
                  f"迭代={self._best_policy['iteration']}, "
                  f"实际总利润={self._best_policy['total_profit']:.2f}")

        if records is not None:
            self._print_evaluation_summary(records)
            # 将最终评估也写入 training_log.xlsx，便于在
            # “WOM边际价值明细”工作表中直接查看最终策略。
            final_log = IterationLog(
                iteration=next_iteration,
                phase_label="final_eval",
                stage_records=records,
                total_profit=self._compute_total_profit(records),
                wall_time=0.0,
            )
            self.iteration_logs.append(final_log)
            self._append_iteration_log(final_log)

        return records

    # ======================== 增量保存 ========================

    def _append_iteration_log(self, log: IterationLog):
        """保存所有迭代日志到 training_log.xlsx（每次迭代后调用覆盖保存）。"""
        import pandas as pd
        
        log_filename = f"{self.file_prefix}_training_log.xlsx" if self.file_prefix else "training_log.xlsx"
        log_path = os.path.join(self.output_dir, log_filename)
        
        data = []
        for l in self.iteration_logs:
            fleets = [r.fleet_size for r in l.stage_records]
            woms_post = [r.wom_post for r in l.stage_records]
            profits = [r.objective for r in l.stage_records]
            avg_prices = [r.avg_price for r in l.stage_records]
            demands = [r.total_demand for r in l.stage_records]
            serveds = [r.total_served for r in l.stage_records]
            unmets = [r.total_unmet for r in l.stage_records]
            choice_probs = [r.avg_choice_prob for r in l.stage_records]
            wom_base_marginals = [r.wom_base_marginal for r in l.stage_records]
            wom_demand_marginals = [r.wom_demand_marginal for r in l.stage_records]
            wom_marginal_unscaled = [r.wom_marginal_unscaled for r in l.stage_records]
            wom_marginal_values = [r.wom_marginal_value for r in l.stage_records]
            wom_reference_probs = [r.wom_reference_choice_prob for r in l.stage_records]
            wom_demand_lifts = [r.wom_demand_lift_per_wom for r in l.stage_records]
            # 补齐到 n_stages 长度
            while len(profits) < self.n_stages:
                fleets.append(0)
                woms_post.append(0.0)
                profits.append(0.0)
                avg_prices.append(0.0)
                demands.append(0.0)
                serveds.append(0.0)
                unmets.append(0.0)
                choice_probs.append(0.0)
                wom_base_marginals.append(0.0)
                wom_demand_marginals.append(0.0)
                wom_marginal_unscaled.append(0.0)
                wom_marginal_values.append(0.0)
                wom_reference_probs.append(0.0)
                wom_demand_lifts.append(0.0)

            row = [l.iteration, l.phase_label, l.total_profit] + \
                  fleets + woms_post + \
                  profits + avg_prices + demands + serveds + unmets + choice_probs + \
                  wom_base_marginals + wom_demand_marginals + \
                  wom_marginal_unscaled + wom_marginal_values + \
                  wom_reference_probs + wom_demand_lifts + \
                  [l.wall_time]
            data.append(row)

        stage_labels = [stage_label(z) for z in range(self.n_stages)]
        columns = (
            ["迭代", "训练阶段", "总利润"]
            + [f"{s}部署车队" for s in stage_labels]
            + [f"{s}决策后口碑" for s in stage_labels]
            + [f"{s}利润" for s in stage_labels]
            + [f"{s}均价" for s in stage_labels]
            + [f"{s}需求" for s in stage_labels]
            + [f"{s}服务" for s in stage_labels]
            + [f"{s}未满足" for s in stage_labels]
            + [f"{s}选择概率" for s in stage_labels]
            + [f"{s}WOM基础边际价值" for s in stage_labels]
            + [f"{s}WOM需求放大价值" for s in stage_labels]
            + [f"{s}WOM合成价值(放大前)" for s in stage_labels]
            + [f"{s}WOM最终边际价值" for s in stage_labels]
            + [f"{s}WOM参考选择概率" for s in stage_labels]
            + [f"{s}dP_dWOM" for s in stage_labels]
            + ["耗时(秒)"]
        )
        
        df = pd.DataFrame(data, columns=columns)

        wom_detail_rows = []
        for l in self.iteration_logs:
            for r in l.stage_records:
                wom_detail_rows.append({
                    "迭代": l.iteration,
                    "训练阶段": l.phase_label,
                    "阶段": stage_label(r.stage),
                    "WOM_pre": r.wom_pre,
                    "WOM分箱": r.wom_bin,
                    "车队操作点": r.fleet_size - r.delta_fleet,
                    "相邻分箱已初始化": r.wom_adjacent_bins_ready,
                    "基础边际价值": r.wom_base_marginal,
                    "需求放大价值(折扣后)": r.wom_demand_marginal,
                    "合成价值(截断前)": r.wom_combined_before_clip,
                    "合成价值(放大前)": r.wom_marginal_unscaled,
                    "最终WOM边际价值": r.wom_marginal_value,
                    "参考选择概率P": r.wom_reference_choice_prob,
                    "dP_dWOM": r.wom_demand_lift_per_wom,
                    "有效需求放大系数": r.wom_effective_demand_lift,
                    "未来潜在需求总量": r.wom_avg_future_demand,
                    "需求加权平均行程": r.wom_avg_tau,
                    "估计单需求利润": r.wom_avg_profit_per_demand,
                    "WOM_MARGINAL_SCALE": WOM_MARGINAL_SCALE,
                    "WOM_APPLY_LOGIT_DEMAND_LIFT": WOM_APPLY_LOGIT_DEMAND_LIFT,
                })
        wom_detail_df = pd.DataFrame(wom_detail_rows)
        quality_df = pd.DataFrame([
            {
                "迭代": log.iteration, "训练阶段": log.phase_label,
                "阶段": stage_label(rec.stage), "求解状态": rec.status,
                "真实当期利润": rec.objective,
                "完整代理目标": getattr(rec, "proxy_objective", None),
                "完整代理目标上界": getattr(rec, "obj_bound", None),
                "绝对Gap(代理目标)": getattr(rec, "absolute_gap", None),
                "相对Gap": rec.mip_gap,
                "相对Gap口径": getattr(rec, "mip_gap_basis", None) or "legacy_or_unknown",
                "移除的目标常数": getattr(rec, "objective_offset", 0.0),
                "求解耗时(秒)": rec.solve_time,
            }
            for log in self.iteration_logs for rec in log.stage_records
        ])
        funding_detail_df = pd.DataFrame([
            {
                "迭代": log.iteration, "训练阶段": log.phase_label,
                "阶段": stage_label(rec.stage), "预算(现金+未提额度)": rec.budget,
                "融资时序版本": getattr(rec, "financing_version", None),
                "贷款名义年利率": getattr(rec, "loan_annual_interest_rate", 0.0),
                "季初现金": rec.cash_before, "季初未提额度": rec.remaining_credit_before,
                "季初未偿本金": getattr(rec, "outstanding_principal_before", None),
                "租金": rec.total_lease_cost,
                "扣租前运营净现金流": getattr(rec, "operating_profit_before_lease", None),
                "扣租后融资前利润": getattr(rec, "profit_before_interest", None),
                "现金支付利息": getattr(rec, "interest_paid", 0.0),
                "实际净利润": rec.objective,
                "季初租金提款": getattr(rec, "lease_draw", 0.0),
                "季末缺口提款": getattr(rec, "operating_draw", 0.0),
                "当季新增提款": getattr(rec, "credit_draw", 0.0),
                "累计提款": getattr(rec, "cumulative_credit_draw", 0.0),
                "累计利息": getattr(rec, "cumulative_interest_paid", 0.0),
                "付租后现金": getattr(rec, "cash_after_lease", 0.0),
                "季末现金": getattr(rec, "cash_after", 0.0),
                "季末未提额度": getattr(rec, "remaining_credit_after", 0.0),
                "季末未偿本金": getattr(rec, "outstanding_principal_after", 0.0),
            }
            for log in self.iteration_logs for rec in log.stage_records
        ])
        config_df = pd.DataFrame([
            {"参数": name, "值": value}
            for name, value in {**self._financing_config(), **vfa_model_profile()}.items()
        ])

        with pd.ExcelWriter(log_path) as writer:
            df.to_excel(writer, sheet_name="训练汇总", index=False)
            wom_detail_df.to_excel(writer, sheet_name="WOM边际价值明细", index=False)
            quality_df.to_excel(writer, sheet_name="求解质量明细", index=False)
            funding_detail_df.to_excel(writer, sheet_name="融资明细", index=False)
            config_df.to_excel(writer, sheet_name="模型配置", index=False)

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
                    initialized = self.vf_bin_initialized[z]
                    init_state = initialized is None or initialized[omega]
                    f.write(f"  [ω={omega}] 断点范围: [{vf.breakpoints[0]:.0f}, {vf.breakpoints[-1]:.0f}], "
                            f"段数: {vf.n_segments}, 可用: {init_state}, "
                            f"来源: {self.rollout_targets[z].get(omega, {}).get('policy_mode', 'empty')}\n")
                    f.write(f"  [ω={omega}] 截距: {vf.intercept:.4f}\n")
                    f.write(f"  [ω={omega}] 车队斜率: "
                            f"{[f'{s:.4f}' for s in vf.slopes]}\n")
                    f.write(f"  [ω={omega}] 访问计数: "
                            f"{vf.visit_counts}\n")
            f.write("\n")

    # ======================== 最终汇总保存 ========================

    def save_results(self):
        """保存最终价值函数（训练结束后调用）。

        注意：training_log.xlsx 和 value_functions.txt 已在每次迭代后写入，
        此方法额外保存一份最终价值函数的独立文件，方便快速查看最终结果。
        """
        final_vf_filename = f"{self.file_prefix}_value_functions_final.txt" if self.file_prefix else "value_functions_final.txt"
        config_filename = f"{self.file_prefix}_financing_config.json" if self.file_prefix else "financing_config.json"
        with open(os.path.join(self.output_dir, config_filename), "w", encoding="utf-8") as stream:
            json.dump(self._financing_config(), stream, ensure_ascii=False, indent=2)
        model_filename = f"{self.file_prefix}_model_variant.json" if self.file_prefix else "model_variant.json"
        with open(os.path.join(self.output_dir, model_filename), "w", encoding="utf-8") as stream:
            json.dump(vfa_model_profile(), stream, ensure_ascii=False, indent=2)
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
                    initialized = self.vf_bin_initialized[z]
                    init_state = initialized is None or initialized[omega]
                    f.write(f"  [ω={omega}] 断点范围: [{vf.breakpoints[0]:.0f}, {vf.breakpoints[-1]:.0f}], "
                            f"段数: {vf.n_segments}, 已真实初始化: {init_state}\n")
                    f.write(f"  [ω={omega}] 车队断点: "
                            f"{[f'{b:.1f}' for b in vf.breakpoints]}\n")
                    f.write(f"  [ω={omega}] 车队斜率: "
                            f"{[f'{s:.4f}' for s in vf.slopes]}\n")
                    f.write(f"  [ω={omega}] 访问计数: "
                            f"{vf.visit_counts}\n")
                f.write("\n")

        if self.final_policy_selection is not None:
            filename = f"{self.file_prefix}_policy_selection.json" if self.file_prefix else "policy_selection.json"
            with open(os.path.join(self.output_dir, filename), "w", encoding="utf-8") as stream:
                json.dump(self.final_policy_selection, stream, ensure_ascii=False, indent=2)

        # ---- 信用额度模式：额外保存最终评估的资金压力诊断（实验一新增）----
        # 只有 evaluate() 跑完（self.last_funding_account 非 None）且当前
        # 处于信用额度模式时才写入；旧 E_GIVE 模式不产生该文件，不影响
        # 已有脚本/下游解析逻辑。
        if self.credit_limit is not None and self.last_funding_account is not None:
            funding_filename = (
                f"{self.file_prefix}_funding_summary.json" if self.file_prefix
                else "funding_summary.json"
            )
            funding_path = os.path.join(self.output_dir, funding_filename)
            import json as _json
            summary = self.last_funding_account.summary()
            summary["credit_limit_input"] = self.credit_limit
            with open(funding_path, "w", encoding="utf-8") as f:
                _json.dump(summary, f, ensure_ascii=False, indent=2)
            interest_text = (f"累计现金利息={summary['total_interest']:.1f}  "
                             if summary['total_interest'] else "")
            print(
                f"  [ADP][信用额度] 总额度={summary['credit_limit_total']:.1f}  "
                f"实际提款={summary['total_draw']:.1f}  "
                f"使用率={summary['usage_rate']:.2%}  "
                f"峰值单阶段提款={summary['max_draw']:.1f}"
                f"(第{summary['max_draw_stage']}阶段)  "
                f"首次提款阶段={summary['first_draw_stage']}  "
                f"{interest_text}"
                f"未偿本金={summary['outstanding_principal']:.1f}  "
                f"→ 已写入 {funding_path}"
            )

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
        print(f"{'指标':<14} | " + " | ".join(f"{stage_label(z):>8}" for z in range(self.n_stages)))
        print("─" * 60)

        rows = [
            ("实际净利润 E", [f"{r.objective:.1f}" for r in records]),
            ("当季新增提款", [f"{getattr(r, 'credit_draw', 0.0):.1f}" for r in records]),
            ("累计车队 F", [f"{r.fleet_size}" for r in records]),
            ("新增车辆 dF", [f"{r.delta_fleet}" for r in records]),
            ("平均定价", [f"{r.avg_price:.2f}" for r in records]),
            ("选择概率", [f"{r.avg_choice_prob:.1%}" for r in records]),
            ("总需求量", [f"{r.total_demand:.1f}" for r in records]),
            ("WOM^a(决策后)", [f"{r.wom_post:.4f}" for r in records]),
            ("WOM^o(决策后)", [f"{r.wom_o_post:.4f}" for r in records]),
            ("WOM基础边际值", [f"{r.wom_base_marginal:.1f}" for r in records]),
            ("WOM需求放大值", [f"{r.wom_demand_marginal:.1f}" for r in records]),
            ("WOM最终边际值", [f"{r.wom_marginal_value:.1f}" for r in records]),
            ("总服务量", [f"{r.total_served:.0f}" for r in records]),
            ("未满足需求", [f"{r.total_unmet:.0f}" for r in records]),
            ("MIP Gap(去常数代理目标)", [f"{r.mip_gap:.4f}" for r in records]),
            ("求解时间(秒)", [f"{r.solve_time:.1f}" for r in records]),
        ]
        if any(getattr(r, "interest_paid", 0.0) for r in records):
            rows.insert(1, ("现金支付利息", [f"{getattr(r, 'interest_paid', 0.0):.1f}" for r in records]))
        for label, vals in rows:
            print(f"{label:<14} | " + " | ".join(f"{v:>8}" for v in vals))

        total_profit = self._compute_total_profit(records)
        print("─" * 60)
        print(f"  {self.n_stages}季度累计总利润 (Sum E_Z) = {total_profit:.2f}")

        if self.greedy_records is not None:
            greedy_total = self._compute_total_profit(self.greedy_records)
            improvement = (total_profit - greedy_total) / abs(greedy_total) * 100
            print(f"  贪心基准总利润      = {greedy_total:.2f}")
            print(f"  ADP 提升            = {improvement:+.2f}%")
