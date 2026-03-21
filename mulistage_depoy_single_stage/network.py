"""
时空扩展网络 (TSEN) 构建模块
==============================
构建单阶段的时空网络，包含服务弧、调度弧、等待弧、源弧、汇弧，
并提供节点入弧/出弧的查询接口。
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Tuple

import numpy as np

from config import N_REGIONS, T_PERIODS


# ======================== 数据结构 ========================

class ArcType(Enum):
    """弧类型枚举"""
    SERVICE   = "service"      # 服务弧：载客，有收益 + 移动成本
    REBALANCE = "rebalance"    # 调度弧：空驶重定位，仅移动成本
    WAIT      = "wait"         # 等待弧：原地等待，无成本
    SOURCE    = "source"       # 源弧：虚拟源点 → (i, 0)
    SINK      = "sink"         # 汇弧：(i, T-1) → 虚拟汇点


@dataclass
class Arc:
    """时空网络中的一条弧"""
    id: int                    # 弧编号（全局唯一）
    arc_type: ArcType          # 弧类型
    origin: int                # 起始区域 i
    dest: int                  # 目的区域 j
    time_start: int            # 起始时段 t  （源弧为 -1）
    time_end: int              # 结束时段 t' （汇弧为 -1）


# ======================== 时空网络 ========================

class TSEN:
    """
    Time-Space Expanded Network（时空扩展网络）

    节点：(区域 i, 时段 t)  +  虚拟 SOURCE / SINK
    弧  ：SERVICE, REBALANCE, WAIT, SOURCE, SINK
    """

    def __init__(self, tau: np.ndarray):
        """
        Args:
            tau: 行程时间矩阵，shape = (N, N)，tau[i][j] 为 i→j 的时段数。
        """
        self.tau = tau
        self.arcs: List[Arc] = []

        # 按类型索引弧 ID
        self.service_arcs:   List[int] = []
        self.rebalance_arcs: List[int] = []
        self.wait_arcs:      List[int] = []
        self.source_arcs:    List[int] = []
        self.sink_arcs:      List[int] = []

        # 节点 → 入弧/出弧 映射
        self.in_arcs:  Dict[Tuple[int, int], List[int]] = {}
        self.out_arcs: Dict[Tuple[int, int], List[int]] = {}

        self._build()

    # -------------------- 内部构建 --------------------

    def _build(self):
        """一次性构建完整网络。"""
        self._init_node_maps()
        aid = 0
        aid = self._add_source_arcs(aid)
        aid = self._add_sink_arcs(aid)
        aid = self._add_service_and_rebalance_arcs(aid)
        aid = self._add_wait_arcs(aid)

        print(
            f"[网络] 构建完成: 共 {len(self.arcs)} 条弧  "
            f"(服务={len(self.service_arcs)}, 调度={len(self.rebalance_arcs)}, "
            f"等待={len(self.wait_arcs)}, 源={len(self.source_arcs)}, "
            f"汇={len(self.sink_arcs)})"
        )

    def _init_node_maps(self):
        for i in range(N_REGIONS):
            for t in range(T_PERIODS):
                self.in_arcs[(i, t)] = []
                self.out_arcs[(i, t)] = []

    def _add_source_arcs(self, aid: int) -> int:
        """SOURCE → (i, 0)"""
        for i in range(N_REGIONS):
            arc = Arc(aid, ArcType.SOURCE, i, i, -1, 0)
            self.arcs.append(arc)
            self.source_arcs.append(aid)
            self.in_arcs[(i, 0)].append(aid)
            aid += 1
        return aid

    def _add_sink_arcs(self, aid: int) -> int:
        """(i, T-1) → SINK"""
        for i in range(N_REGIONS):
            arc = Arc(aid, ArcType.SINK, i, i, T_PERIODS - 1, -1)
            self.arcs.append(arc)
            self.sink_arcs.append(aid)
            self.out_arcs[(i, T_PERIODS - 1)].append(aid)
            aid += 1
        return aid

    def _add_service_and_rebalance_arcs(self, aid: int) -> int:
        """(i, t) → (j, t + τ_ij)  对每个 OD 对同时创建服务弧和调度弧。"""
        for i in range(N_REGIONS):
            for j in range(N_REGIONS):
                if i == j:
                    continue
                travel = int(self.tau[i, j])
                if travel <= 0:
                    continue
                for t in range(T_PERIODS):
                    t_end = t + travel
                    if t_end >= T_PERIODS:
                        continue

                    # 服务弧
                    arc_s = Arc(aid, ArcType.SERVICE, i, j, t, t_end)
                    self.arcs.append(arc_s)
                    self.service_arcs.append(aid)
                    self.out_arcs[(i, t)].append(aid)
                    self.in_arcs[(j, t_end)].append(aid)
                    aid += 1

                    # 调度弧（同路径，空驶）
                    arc_r = Arc(aid, ArcType.REBALANCE, i, j, t, t_end)
                    self.arcs.append(arc_r)
                    self.rebalance_arcs.append(aid)
                    self.out_arcs[(i, t)].append(aid)
                    self.in_arcs[(j, t_end)].append(aid)
                    aid += 1
        return aid

    def _add_wait_arcs(self, aid: int) -> int:
        """(i, t) → (i, t+1)"""
        for i in range(N_REGIONS):
            for t in range(T_PERIODS - 1):
                arc = Arc(aid, ArcType.WAIT, i, i, t, t + 1)
                self.arcs.append(arc)
                self.wait_arcs.append(aid)
                self.out_arcs[(i, t)].append(aid)
                self.in_arcs[(i, t + 1)].append(aid)
                aid += 1
        return aid
