"""
分段线性价值函数模块
======================
提供一维凹分段线性价值函数（PiecewiseLinearVF）及
阶段级组合价值函数（StageValueFunction）。

核心特性：
  - 可分离假设：V̄(F, WOM) = V̄^F(F) + V̄^W(WOM)
  - 凹性保证：斜率单调递减，max 问题中无需额外二元变量
  - Gurobi MILP 嵌入：通过辅助增量变量 δ_k 实现
"""

from __future__ import annotations

import copy
from typing import List, Optional

import numpy as np
import gurobipy as gp
from gurobipy import GRB


class PiecewiseLinearVF:
    """一维凹分段线性价值函数。

    函数形式：
        V(s) = v_0 + Σ_{k=1}^{K} v_k · min(s - s^{(k-1)}, s^{(k)} - s^{(k-1)})^+

    其中 breakpoints = [s^{(0)}, ..., s^{(K)}]，slopes = [v_1, ..., v_K]。
    凹性要求 v_1 >= v_2 >= ... >= v_K。
    """

    def __init__(
        self,
        breakpoints: List[float],
        slopes: Optional[List[float]] = None,
        intercept: float = 0.0,
    ):
        """
        Args:
            breakpoints: K+1 个递增断点 [s^(0), s^(1), ..., s^(K)]
            slopes:      K 个段斜率 [v_1, ..., v_K]，默认全零
            intercept:   截距 v_0
        """
        self.breakpoints = list(breakpoints)
        n_seg = len(self.breakpoints) - 1
        if n_seg < 1:
            raise ValueError("断点数必须 >= 2（至少一个分段）")

        if slopes is None:
            self.slopes = [0.0] * n_seg
        else:
            if len(slopes) != n_seg:
                raise ValueError(
                    f"斜率数量 ({len(slopes)}) 必须等于分段数 ({n_seg})"
                )
            self.slopes = list(slopes)

        self.intercept = intercept

    @property
    def n_segments(self) -> int:
        return len(self.slopes)

    @property
    def seg_widths(self) -> List[float]:
        """各段宽度 s^(k) - s^(k-1)"""
        return [
            self.breakpoints[k + 1] - self.breakpoints[k]
            for k in range(self.n_segments)
        ]

    # ======================== Gurobi 嵌入 ========================

    def add_to_model(
        self, mdl: gp.Model, state_var: gp.Var, prefix: str
    ) -> gp.LinExpr:
        """向 Gurobi 模型添加 PWL 约束并返回价值表达式。

        实现方式：
            delta_k ∈ [0, seg_width_k]
            state_var = s^(0) + Σ delta_k
            V = v_0 + Σ v_k · delta_k

        凹性 + 最大化 → Gurobi 自动贪心填充高斜率段，无需 SOS2。

        Args:
            mdl:       Gurobi 模型对象
            state_var: 代表状态变量的 Gurobi 变量
            prefix:    约束/变量命名前缀

        Returns:
            代表 V(state_var) 的线性表达式
        """
        widths = self.seg_widths
        deltas = []
        for k in range(self.n_segments):
            d = mdl.addVar(
                vtype=GRB.CONTINUOUS,
                lb=0.0,
                ub=widths[k],
                name=f"{prefix}_delta_{k}",
            )
            deltas.append(d)

        # 链接约束：state_var = s^(0) + Σ delta_k
        mdl.addConstr(
            state_var == self.breakpoints[0] + gp.quicksum(deltas),    ##########将state_var拆分
            name=f"{prefix}_link",
        )

        # 价值表达式
        value_expr = self.intercept + gp.quicksum(
            self.slopes[k] * deltas[k] for k in range(self.n_segments)
        )
        return value_expr

    # ======================== 斜率更新 ========================

    def update_slopes(self, observed_marginals: List[float], alpha: float):
        """用观测边际价值平滑更新斜率并投影保持凹性。

        更新规则：v_k^{new} = (1 - α) · v_k^{old} + α · v̂_k

        Args:
            observed_marginals: 各段观测到的边际价值 [v̂_1, ..., v̂_K]
            alpha:              步长/学习率
        """
        if len(observed_marginals) != self.n_segments:
            raise ValueError(
                f"观测值数量 ({len(observed_marginals)}) != 分段数 ({self.n_segments})"
            )
        for k in range(self.n_segments):
            self.slopes[k] = (
                (1.0 - alpha) * self.slopes[k] + alpha * observed_marginals[k]
            )
        self._project_concave()

    def _project_concave(self):
        # HACK: 确保斜率序列单调递——PAVA逆序投影 (待优化)
        """PAVA（Pool Adjacent Violators Algorithm）逆序投影 (待优化)

        确保斜率序列单调递减：v_1 >= v_2 >= ... >= v_K
        """
        n = len(self.slopes)
        if n <= 1:
            return

        # 工作副本，每个元素记录 (累积和, 计数)
        blocks = [[self.slopes[i], 1] for i in range(n)]

        # 从左到右扫描，合并违反递减的相邻块
        i = 0
        while i < len(blocks) - 1:
            if blocks[i][0] / blocks[i][1] < blocks[i + 1][0] / blocks[i + 1][1]:
                # 违反递减：合并 block[i] 和 block[i+1]
                blocks[i][0] += blocks[i + 1][0]
                blocks[i][1] += blocks[i + 1][1]
                blocks.pop(i + 1)
                # 回退检查前一个块
                if i > 0:
                    i -= 1
            else:
                i += 1

        # 将块展开回斜率数组
        result = []
        for total, count in blocks:
            avg = total / count
            result.extend([avg] * count)
        self.slopes = result

    # ======================== 纯 Python 求值 ========================

    def evaluate(self, state_val: float) -> float:
        """纯 Python 计算 V(state_val)，用于日志和调试。"""
        val = self.intercept
        for k in range(self.n_segments):
            seg_start = self.breakpoints[k]
            seg_end = self.breakpoints[k + 1]
            if state_val <= seg_start:
                break
            delta = min(state_val - seg_start, seg_end - seg_start)
            val += self.slopes[k] * delta
        return val

    def copy(self) -> "PiecewiseLinearVF":
        """深拷贝"""
        return PiecewiseLinearVF(
            breakpoints=list(self.breakpoints),
            slopes=list(self.slopes),
            intercept=self.intercept,
        )


class StageValueFunction:
    """阶段级组合价值函数：V̄_Z(F, WOM) = V̄^F(F) + V̄^W(WOM)"""

    def __init__(
        self,
        vf_fleet: PiecewiseLinearVF,
        vf_wom: PiecewiseLinearVF,
    ):
        self.vf_fleet = vf_fleet
        self.vf_wom = vf_wom

    def add_to_model(
        self,
        mdl: gp.Model,
        fleet_var: gp.Var,
        wom_var: gp.Var,
        gamma: float,
        prefix: str,
    ) -> gp.LinExpr:
        """向 Gurobi 模型追加可分离 PWL 价值函数项。

        返回 γ · [V̄^F(fleet) + V̄^W(wom)] 的线性表达式。
        """
        expr_f = self.vf_fleet.add_to_model(mdl, fleet_var, f"{prefix}_F")
        expr_w = self.vf_wom.add_to_model(mdl, wom_var, f"{prefix}_W")
        return gamma * (expr_f + expr_w)

    def evaluate(self, fleet_val: float, wom_val: float) -> float:
        """纯 Python 计算组合价值"""
        return self.vf_fleet.evaluate(fleet_val) + self.vf_wom.evaluate(wom_val)

    def copy(self) -> "StageValueFunction":
        """深拷贝"""
        return StageValueFunction(
            vf_fleet=self.vf_fleet.copy(),
            vf_wom=self.vf_wom.copy(),
        )


def create_uniform_breakpoints(
    val_range: tuple, n_segments: int
) -> List[float]:                                # HACK:待优化，看文献如何设置断点
    """创建均匀分布的断点列表。

    Args:
        val_range: (min_val, max_val) 范围
        n_segments: 分段数 K
    Returns:
        K+1 个均匀断点
    """
    return list(np.linspace(val_range[0], val_range[1], n_segments + 1))
