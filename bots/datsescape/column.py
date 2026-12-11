"""D. Колонна «разведчик + ведомые» (флаг FLAGS.column). None = legacy."""

from __future__ import annotations

from typing import Any


def plan_turn(mice: list[dict[str, Any]], memory: Any, turn_no: int) -> Any:
    """Решение на ход для отряда (кто разведчик и т.п.), передаётся в adjust_costs."""
    return None


def adjust_costs(plan: Any, mouse: dict[str, Any], costs: Any, memory: Any) -> None:
    """Меняет PathCosts мыши (ведомым forbid_fog=True и т.п.)."""
    return None
