"""季度融资账户：期初先付租金，季末结算运营现金流。

当前实验不计贷款利息。不还本金、不恢复信用额度；盈利保留为现金。
显式利率参数仅保留给历史计息记录复核；名义年利率按四季度均分。
期初新借款计满本季度，期末补借款从下一季度计息。这里仍是季度内
两节点近似，没有逐日收入、调度费和电费的支付时序。

settle() 的利润输入已经扣租金、尚未扣贷款利息，避免重复扣租或扣息。
真实求解必须同时向 StageOptimizer 传入 account.optimizer_kwargs。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

from config import (
    FUNDING_TIMING_VERSION, LOAN_ANNUAL_INTEREST_RATE, LOAN_PERIODS_PER_YEAR,
)

MONEY_TOLERANCE = 1e-4


def _nonnegative(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} 必须为有限非负数。")
    return value


@dataclass
class DrawEvent:
    stage: int
    profit: float                 # 扣租金及利息后的实际利润
    cash_before: float
    draw: float                   # 期初租金提款 + 期末补提款
    cash_after: float
    remaining_credit_after: float
    profit_before_interest: float = 0.0
    operating_profit_before_lease: float = 0.0
    lease_cost: float = 0.0
    interest_paid: float = 0.0
    cash_after_lease: float = 0.0
    remaining_credit_before: float = 0.0
    lease_draw: float = 0.0
    operating_draw: float = 0.0   # 包括支付利息造成的季末缺口
    outstanding_principal_before: float = 0.0
    outstanding_principal_after: float = 0.0
    loan_period_interest_rate: float = 0.0


@dataclass
class FundingAccount:
    cash: float = 0.0
    remaining_credit: float = 0.0
    total_draw: float = 0.0
    max_draw: float = 0.0
    max_draw_stage: Optional[int] = None
    first_draw_stage: Optional[int] = None
    draw_log: List[DrawEvent] = field(default_factory=list)
    outstanding_principal: float = 0.0
    total_interest: float = 0.0
    annual_interest_rate: float = LOAN_ANNUAL_INTEREST_RATE
    periods_per_year: int = LOAN_PERIODS_PER_YEAR
    initial_cash: Optional[float] = 0.0

    def __post_init__(self):
        for name in ("cash", "remaining_credit", "total_draw", "outstanding_principal",
                     "total_interest", "annual_interest_rate"):
            setattr(self, name, _nonnegative(getattr(self, name), name))
        if isinstance(self.periods_per_year, bool) or int(self.periods_per_year) != self.periods_per_year or self.periods_per_year <= 0:
            raise ValueError("periods_per_year 必须为正整数。")
        self.periods_per_year = int(self.periods_per_year)

    @classmethod
    def new(cls, credit_limit: float, initial_cash: float = 0.0,
            annual_interest_rate: float = LOAN_ANNUAL_INTEREST_RATE,
            periods_per_year: int = LOAN_PERIODS_PER_YEAR) -> "FundingAccount":
        return cls(cash=_nonnegative(initial_cash, "initial_cash"),
                   remaining_credit=_nonnegative(credit_limit, "credit_limit"),
                   annual_interest_rate=annual_interest_rate,
                   periods_per_year=periods_per_year, initial_cash=float(initial_cash))

    @classmethod
    def from_state(cls, cash: float, remaining_credit: float,
                   outstanding_principal: Optional[float] = None,
                   annual_interest_rate: float = LOAN_ANNUAL_INTEREST_RATE,
                   periods_per_year: int = LOAN_PERIODS_PER_YEAR) -> "FundingAccount":
        """重建Rollout入口；已借本金不能因重新创建账户而清零。"""
        if outstanding_principal is None:
            raise ValueError("重建融资账户必须显式提供 outstanding_principal，不能默认抹去已有借款。")
        debt = _nonnegative(outstanding_principal, "outstanding_principal")
        return cls(cash=cash, remaining_credit=remaining_credit, total_draw=debt,
                   outstanding_principal=debt, annual_interest_rate=annual_interest_rate,
                   periods_per_year=periods_per_year, initial_cash=None)

    @property
    def period_interest_rate(self) -> float:
        return self.annual_interest_rate / self.periods_per_year

    @property
    def available_budget(self) -> float:
        return self.cash + self.remaining_credit

    @property
    def credit_limit_total(self) -> float:
        return self.remaining_credit + self.outstanding_principal

    @property
    def usage_rate(self) -> float:
        return self.outstanding_principal / self.credit_limit_total if self.credit_limit_total > 1e-9 else 0.0

    @property
    def optimizer_kwargs(self) -> dict:
        return {"cash_before": self.cash,
                "outstanding_principal": self.outstanding_principal,
                "loan_period_interest_rate": self.period_interest_rate}

    def settle(self, profit_before_interest: float, stage_idx: Optional[int] = None,
               lease_cost: float = 0.0) -> float:
        """按真实先租后运营顺序结算；不足额度时抛错且账户不变。

        P为已扣租金未扣息利润，O=P+L。I=q*(原本金+期初新借款)。
        季末补借款包括运营亏损和付息缺口，下一季度才开始计息。
        """
        profit = float(profit_before_interest)
        if not math.isfinite(profit):
            raise ValueError("profit_before_interest 必须为有限数。")
        lease = _nonnegative(lease_cost, "lease_cost")
        cash_before, remaining_before, debt_before = self.cash, self.remaining_credit, self.outstanding_principal
        lease_draw = max(lease - cash_before, 0.0)
        if lease_draw > remaining_before + MONEY_TOLERANCE:
            raise ValueError(f"期初租金资金不足：需提款{lease_draw:.6f}，剩余额度{remaining_before:.6f}。")
        lease_draw = min(lease_draw, remaining_before)
        cash_after_lease = max(0.0, cash_before + lease_draw - lease)
        interest = self.period_interest_rate * (debt_before + lease_draw)
        operating = profit + lease
        projected = cash_after_lease + operating - interest
        operating_draw = max(-projected, 0.0)
        remaining_after_lease = remaining_before - lease_draw
        if operating_draw > remaining_after_lease + MONEY_TOLERANCE:
            raise ValueError(f"季末运营及付息资金不足：需提款{operating_draw:.6f}，剩余额度{remaining_after_lease:.6f}。")
        operating_draw = min(operating_draw, remaining_after_lease)
        draw = lease_draw + operating_draw
        cash_after = max(0.0, projected + operating_draw)
        remaining_after = max(0.0, remaining_before - draw)
        debt_after = debt_before + draw
        event = DrawEvent(
            stage=stage_idx if stage_idx is not None else -1, profit=profit - interest,
            cash_before=cash_before, draw=draw, cash_after=cash_after,
            remaining_credit_after=remaining_after, profit_before_interest=profit,
            operating_profit_before_lease=operating, lease_cost=lease,
            interest_paid=interest, cash_after_lease=cash_after_lease,
            remaining_credit_before=remaining_before, lease_draw=lease_draw,
            operating_draw=operating_draw, outstanding_principal_before=debt_before,
            outstanding_principal_after=debt_after,
            loan_period_interest_rate=self.period_interest_rate,
        )
        # 全部检查通过后再提交状态，不允许不可行提款留下半更新账户。
        self.cash, self.remaining_credit = cash_after, remaining_after
        self.outstanding_principal = debt_after
        self.total_draw += draw
        self.total_interest += interest
        if draw > self.max_draw:
            self.max_draw, self.max_draw_stage = draw, stage_idx
        if draw > MONEY_TOLERANCE and self.first_draw_stage is None:
            self.first_draw_stage = stage_idx
        self.draw_log.append(event)
        return draw

    def summary(self) -> dict:
        version = "lease_upfront_interest_v1" if self.period_interest_rate > 0 else FUNDING_TIMING_VERSION
        return {"financing_version": version,
                "funding_timing_version": version,
                "annual_interest_rate": self.annual_interest_rate,
                "periods_per_year": self.periods_per_year,
                "loan_period_interest_rate": self.period_interest_rate,
                "interest_payment_timing": "none" if self.period_interest_rate == 0 else "quarter_end",
                "interest_base": "none" if self.period_interest_rate == 0 else "opening_principal_plus_lease_draw",
                "principal_repayment": "none", "credit_revolving": False,
                "initial_cash": self.initial_cash,
                "credit_limit_total": self.credit_limit_total,
                "total_draw": self.total_draw,
                "outstanding_principal": self.outstanding_principal,
                "total_interest": self.total_interest, "usage_rate": self.usage_rate,
                "max_draw": self.max_draw, "max_draw_stage": self.max_draw_stage,
                "first_draw_stage": self.first_draw_stage,
                "final_cash": self.cash, "final_remaining_credit": self.remaining_credit}
