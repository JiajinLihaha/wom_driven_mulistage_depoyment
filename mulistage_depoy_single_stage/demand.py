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
    LAMBDA_1, LAMBDA_2,
    V_O_VAL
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

        self.wom: float = 0.0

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

    def update_wom(self, total_served: float, total_unmet: float) -> None:
        """
        口碑状态转移
        在每阶段求解完成后调用，根据本阶段的运营表现更新口碑值。

        公式：WOM_Z = WOM_{Z-1} + [λ₁ · served_{Z-1} − λ₂ · unmet_{Z-1}]
        其中 unmet = D - x（选择了平台却因运力不足未被服务的需求）

        Args:
            total_served: 本阶段总服务完成量 Σx_e
            total_unmet:  本阶段未满足需求量 Σ(D - x_e)
        """
        self.wom = self.wom + LAMBDA_1 * total_served - LAMBDA_2 * total_unmet

    # ======================== MNL 选择 ========================

    def compute_demand(self, prices: np.ndarray, stage: int) -> np.ndarray:
        """
        计算需求矩阵 D[i][j][t]。

        Args:
            prices: 定价数组，shape = (N, N, T)
            stage:  当前阶段索引（0-based）
        Returns:
            D: 需求数组，shape = (N, N, T)，非负。
        """
        # 本平台效用  V^a = β₁ · p · τ + β₂ · WOM
        V_a = BETA_1 * prices * self.tau[:, :, np.newaxis] + BETA_2 * self.wom #####检查下是否OK

        # 竞品效用
        V_o = V_O_VAL

        # MNL 选择概率
        diff = DELTA * (V_a - V_o)
        prob = 1.0 / (1.0 + np.exp(-diff))   # sigmoid 形式

        # 需求 = 渗透量 × 选择概率
        D = self.UN * prob
        return np.maximum(D, 0.0)
