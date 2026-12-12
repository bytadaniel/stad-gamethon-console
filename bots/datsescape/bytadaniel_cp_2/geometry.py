from __future__ import annotations

import math
from dataclasses import dataclass

DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
DIR_NAMES = {"right": (1, 0), "left": (-1, 0), "down": (0, 1), "up": (0, -1)}
VEC_TO_NAME = {(0, -1): "up", (1, 0): "right", (0, 1): "down", (-1, 0): "left"}


@dataclass(frozen=True)
class BehaviorProfile:
    """Runtime tactical weights tuned per squad scenario."""

    name: str
    center_pull: float  # тяга в центр (0..2+)
    aggression: float   # агрессивность (0..1)
    cohesion: float     # кучность (0..1)
    heal_threshold: int
    coin_radius: int
    equip_radius: int


def _dist(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _euclid(a: tuple[int, int], b: tuple[int, int]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])
