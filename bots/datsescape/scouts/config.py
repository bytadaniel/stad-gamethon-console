"""Параметры стратегии «зонды и носильщики».

Любой параметр можно переопределить переменной окружения SCOUTS_<ИМЯ>,
например SCOUTS_PROBES_TARGET=3 или SCOUTS_EVAC_COINS=4.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields


@dataclass
class ScoutsConfig:
    probes_target: int = 2        # сколько зондов держать в отряде
    lag: int = 12                 # носильщик не отстаёт от фронта разведки больше чем на LAG клеток
    evac_coins: int = 3           # с таким числом монет носильщик эвакуируется, если маршрут безопасен
    loss_budget: int = 3          # после стольких смертей за поход новых зондов из здоровых не назначаем
    low_hp: int = 50              # HP <= low_hp — мышь считается побитой
    spawn_loot_turns: int = 8     # сколько первых ходов похода собираем лут у спавна
    spawn_leave_turn: int = 9     # с этого хода похода никто не стоит у точки спавна
    spawn_safe_radius: int = 17   # клетки ближе к спавну считаются свободными от ловушек (в правилах ~19)
    exit_radius: int = 2          # площадка выхода (2 => 5x5) считается свободной от ловушек
    round_turns: int = 900        # длина раунда, для эвакуации по времени
    evac_time_margin: int = 40    # запас ходов при эвакуации по времени
    stall_turns: int = 80         # столько ходов без продвижения фронта — поход «застрял»
    loot_detour: int = 30         # максимальная длина крюка за лутом по безопасному слою
    ball_speed: int = 6           # по логам шар проходит 6 клеток за ход (в правилах написано 4)
    ball_ghost_turns: int = 3     # сколько ходов помним шар, ушедший из обзора
    search_expansions: int = 30000
    persist: int = 1              # сохранять память карты между раундами (люки постоянны, карта одна)

    @classmethod
    def from_env(cls) -> "ScoutsConfig":
        cfg = cls()
        for f in fields(cls):
            raw = os.environ.get(f"SCOUTS_{f.name.upper()}", "").strip()
            if raw:
                try:
                    setattr(cfg, f.name, int(raw))
                except ValueError:
                    pass
        return cfg
