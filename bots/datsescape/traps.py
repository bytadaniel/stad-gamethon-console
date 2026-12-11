"""C. Ловушки и безопасный слой (флаг FLAGS.trap_layer).

Возврат None означает legacy-поведение планировщика.
"""

from __future__ import annotations

from typing import Any

Vec2 = tuple[int, int]


def on_update(state: dict[str, Any], memory: Any) -> None:
    """Вызывается после memory.update(state) — обновить свою память ловушек/безопасного слоя."""
    return None


def trap_sets(memory: Any, turn_no: int) -> tuple[set[Vec2], set[Vec2], set[Vec2]] | None:
    """(active_pits, active_teleports, inactive_traps) или None (legacy trig+5)."""
    return None


def safe_cells(memory: Any) -> set[Vec2] | None:
    """Множество клеток со скидкой safe в A* или None (legacy memory.verified_safe)."""
    return None


def adjust_costs(costs: Any, mouse: dict[str, Any], memory: Any) -> None:
    """Меняет PathCosts мыши на месте (риск непроверенных клеток)."""
    return None
