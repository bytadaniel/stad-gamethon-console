"""E. Цели и эвакуация (флаг FLAGS.evac_goals). None = legacy."""

from __future__ import annotations

from typing import Any


def squad_recall(mice: list[dict[str, Any]], memory: Any, turn_no: int) -> bool | None:
    """True — отозвать весь отряд; False — не отзывать (legacy-отзыв тоже выключен); None — legacy."""
    return None


def must_evacuate(mouse: dict[str, Any], memory: Any, turn_no: int) -> bool | None:
    """Решение об эвакуации мыши или None (legacy-триггеры)."""
    return None


def max_loot_detour(mouse: dict[str, Any], memory: Any, turn_no: int, must_evac: bool) -> int | None:
    """Максимальный крюк за лутом (в клетках Манхэттена, как max_loot_dist) или None."""
    return None
