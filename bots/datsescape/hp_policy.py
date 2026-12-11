"""A. Политика по здоровью (флаг FLAGS.hp_policy).

Хуки вызываются планировщиком только при включённом флаге.
Возврат None означает «нет мнения» — работает legacy-логика планировщика.
"""

from __future__ import annotations

from typing import Any


def heal_command(mouse: dict[str, Any], enemies_visible: bool) -> dict[str, Any] | bool | None:
    """{"id", "heal": n} — лечиться; False — явно не лечиться; None — legacy-правило."""
    return None


def adjust_costs(costs: Any, mouse: dict[str, Any]) -> None:
    """Меняет PathCosts мыши на месте (риск тумана от HP, запрет тумана)."""
    return None
