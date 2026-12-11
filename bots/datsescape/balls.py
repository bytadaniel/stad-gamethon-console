"""B. Шары: рельсы, трекинг, прогноз с отскоком (флаг FLAGS.ball_rails).

danger() возвращает None для legacy-поведения (_ball_danger_zones в planner).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

Vec2 = tuple[int, int]


@dataclass
class BallDanger:
    hard: set[Vec2] = field(default_factory=set)        # нельзя проходить в этот ход (весь путь)
    soft: set[Vec2] = field(default_factory=set)        # штраф +14 (legacy-смысл)
    penalties: dict[Vec2, float] = field(default_factory=dict)  # доп. штрафы (рельсы и т.п.); заменяют legacy ball_lanes +10
    no_stop: set[Vec2] = field(default_factory=set)     # нельзя заканчивать ход


def danger(state: dict[str, Any], memory: Any, turn_no: int) -> BallDanger | None:
    return None
