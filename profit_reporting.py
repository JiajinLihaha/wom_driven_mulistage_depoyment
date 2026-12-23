"""Saved experiment profit conventions, without importing live model settings.

Missing markers identify historical outputs that also reported discounted profit.
New experiments report the sum of actual stage profits; gamma remains a VFA input.
"""
from collections.abc import Mapping

PROFIT_REPORTING_VERSION = "undiscounted_stage_sum_v1"


def report_discounted_profit(saved: Mapping) -> bool:
    """Whether a saved legacy experiment includes a discounted result metric."""
    marker = saved.get("PROFIT_REPORTING_VERSION", saved.get("profit_reporting_version"))
    if marker is None and isinstance(saved.get("configuration"), Mapping):
        return report_discounted_profit(saved["configuration"])
    if marker is None:
        return True
    if marker != PROFIT_REPORTING_VERSION:
        raise ValueError(f"Unknown profit reporting version: {marker}")
    return False
