"""Альтернативная стратегия «зонды и носильщики». Включается: bot.py --strategy scouts."""

from __future__ import annotations

from pathlib import Path

from .config import ScoutsConfig
from .strategy import ScoutsStrategy

__all__ = ["ScoutsConfig", "ScoutsStrategy", "make_strategy"]


def make_strategy(output: str):
    """Возвращает (plan_fn, log_fields_fn) для bot.py. Память карты — рядом с логами."""
    strat = ScoutsStrategy(ScoutsConfig.from_env(), Path(output).parent / "scouts_knowledge.json")
    return strat.plan, strat.log_fields
