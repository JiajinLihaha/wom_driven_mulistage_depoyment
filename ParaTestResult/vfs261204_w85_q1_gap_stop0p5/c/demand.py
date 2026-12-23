"""
需求模型模块
=============
包含三个子模型：
  1. Bass 扩散模型  —— 宏观用户渗透增长
  2. WOM 口碑模型    —— 跨阶段服务质量反馈
  3. MNL 选择模型    —— 微观用户平台选择与需求计算
"""

import numpy as np

from config import (
    N_REGIONS, T_PERIODS,
    BETA_1, BETA_2, DELTA,
    BASS_P, BASS_Q,
    LAMBDA_1, LAMBDA_2, LAMBDA_O,
    WOM_DECAY_RATE, WOM_FEEDBACK_ENABLED,
)


class DemandModel:
    """管理需求侧全部逻辑：Bass 扩散 → WOM 口碑 → MNL 选择概率 → 需求量。"""

    def __init__(self, data: dict):
        """
            data: 包含以下键的字典:
                - tau: (N, N) 行程时间矩阵
                - M:   (N, N, T) 市场总容量
        """
        self.tau = data["tau"].astype(float)       # (N, N)
        self.M = data["M"].astype(float)           # (N, N, T)
        
        self.UN = np.zeros_like(self.M)

        self.wom: float = 0.0      # 本平台口碑 WOM^a（归一化口径）
        self.wom_o: float = 0.0    # 竞争平台口碑 WOM^o（归一化口径）

    # ======================== Bass 扩散 ========================

    def compute_bass_diffusion(self, stage: int) -> None:
        """
        更新用户渗透量 UN
        根据上一阶段状态 UN，按 Bass 方程计算当前阶段应有的渗透量
        """
        UN_prev = self.UN.copy()
        # ΔUN = (p + q · UN_prev / M) · (M - UN_prev)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(self.M > 0, UN_prev / self.M, 0.0)
        delta_UN = (BASS_P + BASS_Q * ratio) * (self.M - UN_prev)
        delta_UN = np.maximum(delta_UN, 0.0)

        self.UN = np.minimum(UN_prev + delta_UN, self.M)

    # ======================== WOM 口碑 ========================

    def update_wom(self, total_served: float, total_unmet: float, kappa: float) -> None:
        """
        本平台口碑状态转移（归一化口径，公式14'）

        在每阶段求解完成后调用，根据本阶段的运营表现更新口碑值。

        公式：WOM^a_Z = (1-ρ)·WOM^a_{Z-1}
                         + (1/κ_Z)·[λ₁ · served_{Z-1} − λ₂ · unmet_{Z-1}]
        其中 unmet = D - x（选择了平台却因运力不足未被服务的需求），
             κ_Z = Σ UN（当阶段潜在用户总数）作归一化。

        Args:
            total_served: 本阶段总服务完成量 Σx_e
            total_unmet:  本阶段未满足需求量 Σ(D - x_e)
            kappa:        归一化常数 κ_Z = Σ UN
        """
        if not WOM_FEEDBACK_ENABLED:
            self.wom = 0.0
            return
        if kappa <= 1e-9:
            return
        retention = 1.0 - WOM_DECAY_RATE
        self.wom = retention * self.wom + (
            LAMBDA_1 * total_served - LAMBDA_2 * total_unmet
        ) / kappa

    def update_wom_o(self, comp_demand_total: float, unmet_total: float, kappa: float) -> None:
        """
        竞争平台口碑状态转移（归一化口径，公式20）

        假设竞争平台需求全部被满足，且我方未满足的需求也流入竞争平台并抬升其口碑。
        只有正向累积，无未满足惩罚项。

        公式：WOM^o_Z = (1-ρ)·WOM^o_{Z-1} + (λ^o/κ_Z)·[Σ D^o + Σ U]
        其中 D^o = UN·(1−P)（选择竞争平台的需求），U = D − x（我方流失需求），
             κ_Z = Σ UN 归一化，λ^o < λ₁。

        Args:
            comp_demand_total: 本阶段竞争平台需求总量 Σ D^o
            unmet_total:       本阶段我方未满足（流失）需求量 Σ U
            kappa:             归一化常数 κ_Z = Σ UN
        """
        if not WOM_FEEDBACK_ENABLED:
            self.wom_o = 0.0
            return
        if kappa <= 1e-9:
            return
        retention = 1.0 - WOM_DECAY_RATE
        self.wom_o = retention * self.wom_o + (
            LAMBDA_O * (comp_demand_total + unmet_total) / kappa
        )
