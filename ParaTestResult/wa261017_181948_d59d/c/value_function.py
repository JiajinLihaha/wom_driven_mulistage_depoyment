"""
分段线性价值函数模块
======================
提供一维凹分段线性价值函数（PiecewiseLinearVF）及
Family of PWL 价值函数（FamilyPWLValueFunction）。

核心特性：
  - Family of PWL：V̄_z(F, WOM) = V̄_z^{ω}(F)，其中 ω = bin(WOM)
  - WOM 作为离散区间索引选择不同的车队 PWL，而非独立维度
  - 凹性保证：每套车队 PWL 的斜率单调递减
  - Gurobi MILP 嵌入：通过辅助增量变量 δ_k 实现

增强特性（自适应断点 + 局部步长）：
  - 分段局部步长：每段独立维护访问计数 n_k，步长 α_k = α₀ / n_k
  - 曲率自适应断点细化：相邻段斜率差超阈值时在中点插入新断点
  - 动态范围扩展：操作点接近上限时自动追加高端分段
  - 目标段宽驱动的初始断点创建
"""

from __future__ import annotations

import copy
import math
from typing import List, Optional, Tuple

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from config import (
    WOM_BOUNDARY_INTERPOLATION_ENABLED,
    WOM_BOUNDARY_BLEND_FRACTION,
    WOM_FEEDBACK_ENABLED,
    wom_model_profile,
    validate_wom_model_profile,
)


class PiecewiseLinearVF:
    """一维凹分段线性价值函数。

    函数形式：
        V(s) = v_0 + Σ_{k=1}^{K} v_k · min(s - s^{(k-1)}, s^{(k)} - s^{(k-1)})^+

    其中 breakpoints = [s^{(0)}, ..., s^{(K)}]，slopes = [v_1, ..., v_K]。
    凹性要求 v_1 >= v_2 >= ... >= v_K。

    局部步长：每段维护独立访问计数 visit_counts[k]，
    步长 α_k = alpha_init / visit_counts[k]。
    """

    def __init__(
        self,
        breakpoints: List[float],
        slopes: Optional[List[float]] = None,
        intercept: float = 0.0,
        alpha_init: float = 0.5,
    ):
        """
        Args:
            breakpoints: K+1 个递增断点 [s^(0), s^(1), ..., s^(K)]
            slopes:      K 个段斜率 [v_1, ..., v_K]，默认全零
            intercept:   截距 v_0
            alpha_init:  分段局部步长的初始学习率 α₀
        """
        self.breakpoints = list(breakpoints)
        n_seg = len(self.breakpoints) - 1
        if n_seg < 1:
            raise ValueError("断点数必须 >= 2（至少一个分段）")
        if (not all(math.isfinite(float(bp)) for bp in self.breakpoints)
                or any(right <= left for left, right
                       in zip(self.breakpoints, self.breakpoints[1:]))):
            raise ValueError("断点必须为有限数且严格递增")

        if slopes is None:
            self.slopes = [0.0] * n_seg
        else:
            if len(slopes) != n_seg:
                raise ValueError(
                    f"斜率数量 ({len(slopes)}) 必须等于分段数 ({n_seg})"
                )
            self.slopes = list(slopes)

        self.intercept = intercept
        self.alpha_init = alpha_init

        # 分段局部步长：每段独立访问计数，初始为 1（避免除零）
        self.visit_counts: List[int] = [1] * n_seg

        # 保留LP初始化斜率用于溯源；训练不再将其混入完整Rollout样本。
        self.lp_slopes: List[float] = list(self.slopes)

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
            # 最后一段允许线性外推，避免尚未扩展的 PWL 范围意外成为车队硬上限。
            # fleet_var 自身仍受预算和 MAX_DELTA_FLEET 约束。
            upper_bound = GRB.INFINITY if k == self.n_segments - 1 else widths[k]
            d = mdl.addVar(
                vtype=GRB.CONTINUOUS,
                lb=0.0,
                ub=upper_bound,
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

    # ======================== 斜率更新（分段局部步长） ========================

    def update_slopes(
        self,
        observed_marginals: List[float],
        updated_mask: List[bool],
    ):
        """用观测边际价值和分段局部步长平滑更新斜率并投影保持凹性。

        只对 updated_mask[k] == True 的段执行更新：
          - 递增访问计数 n_k += 1
          - 计算局部步长 α_k = α₀ / n_k
          - 平滑更新 v_k^{new} = (1 - α_k) · v_k^{old} + α_k · v̂_k

        updated_mask[k] == False 的段不执行样本更新、不递增计数；
        若邻段产生凹性冲突，后续投影仍可能调整该段。

        Args:
            observed_marginals: 各段观测到的边际价值 [v̂_1, ..., v̂_K]
                               （未更新段的值会被忽略）
            updated_mask:       各段是否有新样本的布尔列表
        """
        if len(observed_marginals) != self.n_segments:
            raise ValueError(
                f"观测值数量 ({len(observed_marginals)}) != 分段数 ({self.n_segments})"
            )
        if len(updated_mask) != self.n_segments:
            raise ValueError(
                f"更新掩码长度 ({len(updated_mask)}) != 分段数 ({self.n_segments})"
            )

        for k in range(self.n_segments):
            if updated_mask[k]:
                # 递增访问计数
                self.visit_counts[k] += 1
                # 计算局部步长
                alpha_k = self.alpha_init / self.visit_counts[k]
                # 平滑更新
                self.slopes[k] = (
                    (1.0 - alpha_k) * self.slopes[k]
                    + alpha_k * observed_marginals[k]
                )
            # else: 保持当前斜率和计数不变

        self._project_concave()

    def _project_concave(self):
        """按段宽加权的PAVA投影，确保斜率单调递减。

        最小化 Σ width_k * (projected_k - raw_k)^2。合并区间保留
        原总价值增量，且将一段细分不会增加其投影权重。该操作仍会
        改变区间内部价值，不能消除真实非凹性造成的拟合失真。
        """
        n = len(self.slopes)
        if n <= 1:
            return

        # 每块记录 (斜率×段宽的和, 总宽度, 原始分段数)。
        blocks = [[self.slopes[i] * width, width, 1]
                  for i, width in enumerate(self.seg_widths)]

        # 从左到右扫描，合并违反递减的相邻块
        i = 0
        while i < len(blocks) - 1:
            if blocks[i][0] / blocks[i][1] < blocks[i + 1][0] / blocks[i + 1][1]:
                # 违反递减：合并 block[i] 和 block[i+1]
                blocks[i][0] += blocks[i + 1][0]
                blocks[i][1] += blocks[i + 1][1]
                blocks[i][2] += blocks[i + 1][2]
                blocks.pop(i + 1)
                # 回退检查前一个块
                if i > 0:
                    i -= 1
            else:
                i += 1

        # 将块展开回斜率数组
        result = []
        for total, width, count in blocks:
            avg = total / width
            result.extend([avg] * count)
        self.slopes = result

    # ======================== 自适应断点细化 ========================

    def refine_breakpoints(
        self,
        slope_diff_threshold: float = 5.0,
        max_segments: int = 40,
        min_seg_width: float = 3.0,
    ) -> int:
        """基于相邻段斜率差自适应插入新断点（曲率驱动细化）。

        遍历相邻段，若 |v_k - v_{k+1}| > threshold 且段宽 > 2 * min_width，
        在该段中点插入新断点。新段继承原段的斜率和访问计数。

        Args:
            slope_diff_threshold: 斜率差阈值（绝对值），超过则触发细化
            max_segments:         断点数上限，超过则停止
            min_seg_width:        最小段宽，段宽不足则不细化

        Returns:
            实际插入的新断点数量
        """
        n_inserted = 0
        k = 0
        while k < self.n_segments - 1:
            if self.n_segments >= max_segments:
                break  # 达到上限

            slope_diff = abs(self.slopes[k] - self.slopes[k + 1])
            seg_width = self.breakpoints[k + 1] - self.breakpoints[k]

            if slope_diff > slope_diff_threshold and seg_width > 2 * min_seg_width:
                # 在段 k 的中点插入新断点（取整数）
                mid_point = int(round((self.breakpoints[k] + self.breakpoints[k + 1]) / 2.0))
                # 确保中点不与已有断点重复
                if mid_point == self.breakpoints[k] or mid_point == self.breakpoints[k + 1]:
                    k += 1
                    continue
                self.breakpoints.insert(k + 1, mid_point)

                # 新段继承原段斜率（两个子段都用原斜率，PAVA 会处理）
                self.slopes.insert(k + 1, self.slopes[k])

                # 新段继承原段的访问计数和LP基准斜率
                self.visit_counts.insert(k + 1, self.visit_counts[k])
                if hasattr(self, "lp_slopes"):
                    self.lp_slopes.insert(k + 1, self.lp_slopes[k])

                n_inserted += 1
                k += 2  # 跳过新插入的段
            else:
                k += 1

        return n_inserted

    # ======================== 动态范围扩展 ========================

    def extend_range(self, new_max: float, n_new_segments: int = 5):
        """在高端追加分段，扩展断点范围。

        新追加的分段继承当前最后一段的斜率，访问计数为 1（确保首次更新用大步长）。

        Args:
            new_max:        新的上界
            n_new_segments: 追加的分段数
        """
        current_max = self.breakpoints[-1]
        
        if new_max <= current_max:
            return  # 无需扩展

        # 在 [current_max, new_max] 均匀分段（取整数）
        new_max_int = int(round(new_max))
        current_max_int = int(round(current_max))
        if new_max_int <= current_max_int:
            return
        new_bps = list(np.linspace(current_max_int, new_max_int, n_new_segments + 1))
        new_bps = sorted(set(int(round(b)) for b in new_bps))  # 去重 + 取整
        last_slope = self.slopes[-1] if self.slopes else 0.0
        lp_slopes = getattr(self, "lp_slopes", self.slopes)
        last_lp_slope = lp_slopes[-1] if lp_slopes else last_slope

        # 追加（跳过与当前最后一个重复的点）
        for bp in new_bps:
            if bp > self.breakpoints[-1]:
                self.breakpoints.append(bp)
                self.slopes.append(last_slope)
                self.visit_counts.append(1)  # 新段初始计数 = 1
                self.lp_slopes.append(last_lp_slope)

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
        if state_val > self.breakpoints[-1]:
            val += self.slopes[-1] * (state_val - self.breakpoints[-1])
        return val

    def copy(self) -> "PiecewiseLinearVF":
        """深拷贝（包括 visit_counts 和 alpha_init）"""
        new_vf = PiecewiseLinearVF(
            breakpoints=list(self.breakpoints),
            slopes=list(self.slopes),
            intercept=self.intercept,
            alpha_init=self.alpha_init,
        )
        new_vf.visit_counts = list(self.visit_counts)
        new_vf.lp_slopes = list(getattr(self, "lp_slopes", self.slopes))
        return new_vf


class FamilyPWLValueFunction:
    """Family of PWL 价值函数：按 WOM 区间索引选择不同的车队 PWL。

    V̄_z(F, WOM) = V̄_z^{ω}(F)
    其中 ω = bin_index(WOM, wom_bin_edges)

    将 WOM 域通过 M-1 个分割点划分为 M 个区间：
        (-∞, w1), [w1, w2), ..., [w_{M-1}, +∞)
    每个区间维护一套独立的车队分段线性价值函数。

    Attributes:
        wom_bin_edges: M-1 个内部分割点（排序后）
        fleet_vfs:     M 个 PiecewiseLinearVF，每个对应一个 WOM 区间
        n_bins:        WOM 区间数 M
    """

    def __init__(
        self,
        wom_bin_edges: List[float],
        fleet_vfs: List[PiecewiseLinearVF],
    ):
        """
        Args:
            wom_bin_edges: M-1 个内部分割点，如 [w1, w2] → 3 个区间
            fleet_vfs:     M 个车队 PWL，与区间一一对应
        """
        if not WOM_FEEDBACK_ENABLED and wom_bin_edges:
            raise ValueError("关闭WOM时每个阶段只允许一个车队PWL分箱")
        self.wom_feedback_enabled = WOM_FEEDBACK_ENABLED
        self.model_variant = wom_model_profile()["model_variant"]
        n_bins = len(wom_bin_edges) + 1
        if len(fleet_vfs) != n_bins:
            raise ValueError(
                f"fleet_vfs 数量 ({len(fleet_vfs)}) 必须等于区间数 "
                f"({n_bins} = {len(wom_bin_edges)} 分割点 + 1)"
            )
        self.wom_bin_edges = sorted(wom_bin_edges)
        self.fleet_vfs = fleet_vfs
        self.n_bins = n_bins

    def get_wom_bin(self, wom: float) -> int:
        """根据 WOM 值返回区间索引 ω ∈ {0, 1, ..., M-1}。

        区间定义：
            ω=0:   wom < wom_bin_edges[0]
            ω=k:   wom_bin_edges[k-1] <= wom < wom_bin_edges[k]
            ω=M-1: wom >= wom_bin_edges[-1]
        """
        validate_wom_model_profile(self.__dict__)
        for k, edge in enumerate(self.wom_bin_edges):
            if wom < edge:
                return k
        return self.n_bins - 1

    def get_active_vf(self, wom: float) -> PiecewiseLinearVF:
        """返回当前 WOM 对应的车队 PWL。"""
        return self.fleet_vfs[self.get_wom_bin(wom)]

    def add_to_model(
        self,
        mdl: gp.Model,
        fleet_var: gp.Var,
        wom: float,
        gamma: float,
        prefix: str,
    ) -> gp.LinExpr:
        """向模型嵌入 WOM 连续化后的车队价值函数。

        WOM 是 pre-decision 常量，因此可以在建模时确定当前边界及
        插值权重。在分箱边界附近，对相邻两套 PWL 做线性混合；
        混合带两端分别退化为左/右分箱函数，因而不会产生硬切换跳跃。
        """
        blend = self._boundary_blend(wom)
        if blend is None:
            omega = self.get_wom_bin(wom)
            vf = self.fleet_vfs[omega]
            expr_f = vf.add_to_model(mdl, fleet_var, f"{prefix}_w{omega}")
            return gamma * expr_f

        left_omega, right_omega, theta = blend
        left_expr = self.fleet_vfs[left_omega].add_to_model(
            mdl, fleet_var, f"{prefix}_w{left_omega}_blend_left"
        )
        right_expr = self.fleet_vfs[right_omega].add_to_model(
            mdl, fleet_var, f"{prefix}_w{right_omega}_blend_right"
        )
        return gamma * ((1.0 - theta) * left_expr + theta * right_expr)

    def _boundary_blend(
        self, wom: float
    ) -> Optional[Tuple[int, int, float]]:
        """返回边界插值信息：(左箱、右箱、右箱权重)。

        对边界 e，混合区间为 [e-h, e+h]，其中 h 是相邻边界
        间距乘 WOM_BOUNDARY_BLEND_FRACTION。区间左端权重为0，
        边界处权重为0.5，右端权重为1。
        """
        validate_wom_model_profile(self.__dict__)
        if not WOM_BOUNDARY_INTERPOLATION_ENABLED or self.n_bins < 2:
            return None
        if not 0.0 < WOM_BOUNDARY_BLEND_FRACTION < 0.5:
            return None

        edges = self.wom_bin_edges
        for idx, edge in enumerate(edges):
            left_gap = edge - edges[idx - 1] if idx > 0 else None
            right_gap = edges[idx + 1] - edge if idx + 1 < len(edges) else None
            local_gap = (
                right_gap if left_gap is None
                else left_gap if right_gap is None
                else min(left_gap, right_gap)
            )
            if local_gap is None or local_gap <= 0.0:
                continue

            half_width = local_gap * WOM_BOUNDARY_BLEND_FRACTION
            if abs(float(wom) - edge) <= half_width + 1e-12:
                theta = (float(wom) - (edge - half_width)) / (2.0 * half_width)
                return idx, idx + 1, min(1.0, max(0.0, theta))
        return None

    def evaluate(self, fleet_val: float, wom: float) -> float:
        """计算连续化后的 V(fleet, WOM)，用于日志和调试。"""
        blend = self._boundary_blend(wom)
        if blend is None:
            return self.get_active_vf(wom).evaluate(fleet_val)
        left_omega, right_omega, theta = blend
        left_value = self.fleet_vfs[left_omega].evaluate(fleet_val)
        right_value = self.fleet_vfs[right_omega].evaluate(fleet_val)
        return (1.0 - theta) * left_value + theta * right_value

    def copy(self) -> "FamilyPWLValueFunction":
        """深拷贝。"""
        validate_wom_model_profile(self.__dict__)
        return FamilyPWLValueFunction(
            wom_bin_edges=list(self.wom_bin_edges),
            fleet_vfs=[vf.copy() for vf in self.fleet_vfs],
        )


# ======================== 断点创建工具函数 ========================

def create_uniform_breakpoints(
    val_range: tuple, n_segments: int
) -> List[float]:
    """创建均匀分布的整数断点列表（后备方法）。

    Args:
        val_range: (min_val, max_val) 范围
        n_segments: 分段数 K
    Returns:
        K+1 个均匀整数断点
    """
    bps = np.linspace(val_range[0], val_range[1], n_segments + 1)
    bps = sorted(set(int(round(b)) for b in bps))  # 取整 + 去重
    return [float(b) for b in bps]


def create_adaptive_breakpoints(
    fleet_max: float,
    target_seg_width: float = 10.0,
    min_segments: int = 5,
    fleet_min: float = 0.0,
) -> List[float]:
    """目标段宽驱动的自适应断点创建。

    根据范围和目标段宽自动计算段数：
        K = max(ceil((fleet_max - fleet_min) / target_seg_width), min_segments)

    Args:
        fleet_max:        车队断点上界
        target_seg_width: 目标段宽度（辆）
        min_segments:     最小分段数
        fleet_min:        车队断点下界（默认 0）

    Returns:
        K+1 个均匀断点列表
    """
    fleet_range = fleet_max - fleet_min
    n_seg = max(math.ceil(fleet_range / target_seg_width), min_segments)
    bps = np.linspace(fleet_min, fleet_max, n_seg + 1)
    bps = sorted(set(int(round(b)) for b in bps))  # 取整 + 去重
    return [float(b) for b in bps]
