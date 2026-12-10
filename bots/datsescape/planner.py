"""Заготовка планировщика ходов для DatsEscape (заполняется по документации)."""

from __future__ import annotations

from typing import Any


def plan_moves(state: dict[str, Any]) -> dict[str, Any]:
    """Возвращает payload команды для POST-запроса DatsEscape."""
    _ = state
    return {}


def predict_next_state(state: dict[str, Any], command: dict[str, Any]) -> dict[str, Any]:
    """Прогнозирует состояние на следующий тик для упреждающего конвейера."""
    _ = command
    return dict(state)
