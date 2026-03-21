"""
需求模型模块
=============
包含三个子模型：
  1. Bass 扩散模型  —— 宏观用户渗透增长（公式14, 15）
  2. WOM 口碑模型    —— 跨阶段服务质量反馈（公式13）
  3. MNL 选择模型    —— 微观用户平台选择与需求计算（公式10, 11, 12）
"""

import numpy as np

from config import (
    N_REGIONS, T_PERIODS,
    BETA_1, BETA_2, DELTA,
    BASS_P, BASS_Q,
    LAMBDA_1, LAMBDA_2,
)


class DemandModel:
    """管理需求侧全部逻辑：Bass 扩散 → WOM 口碑 → MNL 选择概率 → 需求量。"""

    def __init__(self, data: dict):
        """
        Args:
            data: 包含以下键的字典
                - tau:     (N, N) 行程时间矩阵
                - V_o:     (N, N, T, Z) 竞品平台效用
                - M:       (N, N, T) 市场总容量
                - UN_init: (N, N, T) 初始渗透量（阶段1）
        """
        self.tau = data["tau"].astype(float)       # (N, N)
        self.V_o = data["V_o"].astype(float)       # (N, N, T, Z)
        self.M = data["M"].astype(float)           # (N, N, T)
        self.UN = data["UN_init"].astype(float).copy()  # 当前阶段渗透量

        self.wom: float = 0.0   # 当前阶段口碑值

        # 历史记录列表（WOM 需要所有历史阶段的数据）
        self._history_served: list[float] = []   # 各阶段总服务量
        self._history_unmet:  list[float] = []   # 各阶段未满足需求

    # ======================== Bass 扩散 ========================

    def compute_bass_diffusion(self, stage: int) -> None:
        """
        更新用户渗透量 UN（公式14, 15）。
        阶段 0 使用初始值，阶段 ≥1 按 Bass 方程迭代。
        """
        if stage == 0:
            return

        UN_prev = self.UN.copy()
        # ΔUN = (p + q · UN_prev / M) · (M - UN_prev)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(self.M > 0, UN_prev / self.M, 0.0)
        delta_UN = (BASS_P + BASS_Q * ratio) * (self.M - UN_prev)
        delta_UN = np.maximum(delta_UN, 0.0)

        self.UN = np.minimum(UN_prev + delta_UN, self.M)

    # ======================== WOM 口碑 ========================

    def compute_wom(self, stage: int) -> None:
        """
        更新口碑值（公式13）。
        WOM_Z = Σ_{k<Z} [ λ₁·served_k − λ₂·unmet_k ]
        """
        if stage == 0:
            self.wom = 0.0
            return

        self.wom = sum(
            LAMBDA_1 * s - LAMBDA_2 * u
            for s, u in zip(self._history_served, self._history_unmet)
        )

    def update_history(self, total_served: float, total_unmet: float) -> None:
        """记录当前阶段的服务结果，供后续阶段 WOM 计算使用。"""
        self._history_served.append(total_served)
        self._history_unmet.append(total_unmet)

    # ======================== MNL 选择 ========================

    def compute_demand(self, prices: np.ndarray, stage: int) -> np.ndarray:
        """
        计算需求矩阵 D[i][j][t]（公式10, 11, 12）。

        Args:
            prices: 定价数组，shape = (N, N, T)
            stage:  当前阶段索引（0-based）
        Returns:
            D: 需求数组，shape = (N, N, T)，非负。
        """
        # 本平台效用  V^a = β₁ · p · τ + β₂ · WOM
        V_a = BETA_1 * prices * self.tau[:, :, np.newaxis] + BETA_2 * self.wom

        # 竞品效用
        V_o = self.V_o[:, :, :, stage]

        # MNL 选择概率（数值稳定版本）
        diff = DELTA * (V_a - V_o)
        prob = 1.0 / (1.0 + np.exp(-diff))   # sigmoid 形式，等价于 MNL 二选一

        # 需求 = 渗透量 × 选择概率
        D = self.UN * prob
        return np.maximum(D, 0.0)
