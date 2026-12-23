"""
时空扩展网络 (TSEN) 构建模块
==============================
构建单阶段的时空网络，包含服务弧、调度弧、等待弧、源弧、汇弧，
并提供节点入弧/出弧的查询接口。
"""

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Tuple

import numpy as np

from config import (
    N_REGIONS,
    T_PERIODS,
    CHARGE_POWER_KW,
    ENERGY_PER_PERIOD,
)


def charge_periods_for(travel: int) -> int:
    """补回一条长度 travel 的行驶弧所需的充电时段数 D。

    行驶耗电 = ENERGY_PER_PERIOD × travel (kWh)
    每时段充电量 = CHARGE_POWER_KW × 0.25 (kWh)
    D = ceil(耗电 / 每时段充电量)，至少 1 个时段（整数时段，不可部分充电）。
    提高 CHARGE_POWER_KW 会减小 D（充得更快）→ 提高翻台率。
    """
    per_period = CHARGE_POWER_KW * 0.25
    consumed = ENERGY_PER_PERIOD * travel
    return max(1, math.ceil(consumed / per_period))


# ======================== 数据结构 ========================

class ArcType(Enum):
    """弧类型枚举"""
    SERVICE   = "service"      # 服务弧：载客，有收益 + 移动成本
    REBALANCE = "rebalance"    # 调度弧：空驶重定位，仅移动成本
    WAIT      = "wait"         # 等待弧：原地等待，无成本
    CHARGE    = "charge"       # 充电弧：post 节点 → 常规节点，强制补回上一行驶弧的耗电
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
    Time-Space Expanded Network（后驱强制充电结构）

    节点：
      - 常规节点 (区域 i, 时段 t)
      - post 中转节点 ("P", 区域 j, 到达时段 t_arr, 充电时段 D)
      - 虚拟 SOURCE / SINK
    弧：
      - SERVICE / REBALANCE：(i, t) → post 节点，即行驶后必须落到 post
      - CHARGE：post 节点 → (j, t_arr + D)，强制补回上一行驶弧的耗电
      - WAIT / SOURCE / SINK

    每条行驶弧走完被结构性强制紧跟一条匹配充电弧（D 由弧长决定），
    因此不存在全局能量池，杜绝跨车能量转移，且无需 SOC 分层。
    """

    def __init__(self, tau: np.ndarray):

        self.tau = tau
        self.arcs: List[Arc] = []

        # 按类型索引弧 ID
        self.service_arcs:   List[int] = []
        self.rebalance_arcs: List[int] = []
        self.wait_arcs:      List[int] = []
        self.charge_arcs:    List[int] = []
        self.source_arcs:    List[int] = []
        self.sink_arcs:      List[int] = []

        # 节点 → 入弧/出弧 映射（键可为 (i,t) 常规节点或 ("P",j,t_arr,D) post 节点）
        self.in_arcs:  Dict[Tuple, List[int]] = {}
        self.out_arcs: Dict[Tuple, List[int]] = {}

        # (j, t_arr, D) → 该 post 节点上唯一充电弧的 ID（用于多条行驶弧共享）
        self._charge_arc_by_post: Dict[Tuple[int, int, int], int] = {}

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
            f"等待={len(self.wait_arcs)}, 充电={len(self.charge_arcs)}, "
            f"源={len(self.source_arcs)}, 汇={len(self.sink_arcs)})"
        )

    def _init_node_maps(self):
        for i in range(N_REGIONS):
            for t in range(T_PERIODS):
                self.in_arcs[(i, t)] = []
                self.out_arcs[(i, t)] = []

    def _ensure_node(self, node: Tuple):
        """确保节点键存在于入弧/出弧映射中（用于 post 节点惰性创建）。"""
        if node not in self.in_arcs:
            self.in_arcs[node] = []
            self.out_arcs[node] = []

    def _get_or_create_charge_arc(self, aid: int, j: int, t_arr: int, D: int) -> int:
        """返回 post 节点 (j,t_arr,D) 上的充电弧 ID；不存在则创建。

        充电弧：post 节点 ("P",j,t_arr,D) → 常规节点 (j, t_arr + D)。
        多条到达同一 (j,t_arr) 且充电时段相同的行驶弧共享此充电弧。
        返回下一个可用 aid。
        """
        key = (j, t_arr, D)
        post_node = ("P", j, t_arr, D)
        self._ensure_node(post_node)
        if key in self._charge_arc_by_post:
            return aid  # 已存在，复用
        t_end = t_arr + D
        arc = Arc(aid, ArcType.CHARGE, j, j, t_arr, t_end)
        self.arcs.append(arc)
        self.charge_arcs.append(aid)
        self.out_arcs[post_node].append(aid)
        self.in_arcs[(j, t_end)].append(aid)
        self._charge_arc_by_post[key] = aid
        return aid + 1

    def _add_source_arcs(self, aid: int) -> int:
        """SOURCE → (i, 0)"""
        for i in range(N_REGIONS):
            arc = Arc(aid, ArcType.SOURCE, i, i, -1, 0)  ####是否OK
            self.arcs.append(arc)
            self.source_arcs.append(aid)
            self.in_arcs[(i, 0)].append(aid)
            aid += 1
        return aid

    def _add_sink_arcs(self, aid: int) -> int:
        """(i, T-1) → SINK"""
        for i in range(N_REGIONS):
            arc = Arc(aid, ArcType.SINK, i, i, T_PERIODS - 1, -1)  ####是否OK
            self.arcs.append(arc)
            self.sink_arcs.append(aid)
            self.out_arcs[(i, T_PERIODS - 1)].append(aid)
            aid += 1
        return aid

    def _add_service_and_rebalance_arcs(self, aid: int) -> int:
        """(i, t) → post 节点 ("P",j,t_end,D)，随后强制经充电弧到 (j, t_end + D)。

        对每个 OD 对同时创建服务弧和调度弧；两者落到同一 post 节点并共享充电弧。
        仅当 t_end + D <= T-1（有时间在收车前充完电）时才创建，否则不允许开此弧。
        """
        for i in range(N_REGIONS):
            for j in range(N_REGIONS):
                if i == j:
                    continue
                travel = int(self.tau[i, j])
                if travel <= 0:
                    continue
                D = charge_periods_for(travel)
                for t in range(T_PERIODS):
                    t_end = t + travel
                    # 需为行驶 + 充电都留出时间，且充电终点不越过收车时刻
                    if t_end + D > T_PERIODS - 1:
                        continue

                    post_node = ("P", j, t_end, D)
                    self._ensure_node(post_node)

                    # 服务弧：(i,t) → post 节点
                    arc_s = Arc(aid, ArcType.SERVICE, i, j, t, t_end)
                    self.arcs.append(arc_s)
                    self.service_arcs.append(aid)
                    self.out_arcs[(i, t)].append(aid)
                    self.in_arcs[post_node].append(aid)
                    aid += 1

                    # 调度弧（同路径，空驶）：(i,t) → post 节点
                    arc_r = Arc(aid, ArcType.REBALANCE, i, j, t, t_end)
                    self.arcs.append(arc_r)
                    self.rebalance_arcs.append(aid)
                    self.out_arcs[(i, t)].append(aid)
                    self.in_arcs[post_node].append(aid)
                    aid += 1

                    # post 节点上的匹配充电弧（多条行驶弧共享）
                    aid = self._get_or_create_charge_arc(aid, j, t_end, D)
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
