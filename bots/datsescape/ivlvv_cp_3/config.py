"""Флаги поведения бота DatsEscape.

Каждое новое поведение включается своим флагом. По умолчанию всё включено;
старое поведение доступно через `--flags all=0` (или DATS_FLAGS=all=0) для сравнения.

Формат спецификации: "all=0,hp_policy=1" — применяется слева направо.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import os


@dataclass
class Flags:
    hp_policy: bool = True   # A: лечение ровно нужным сыром, RETREAT, риск тумана от HP
    ball_rails: bool = True  # B: рельсы шаров, трекинг, прогноз с отскоком
    trap_layer: bool = True  # C: память люков/телепортов N+6, стоимость риска, зона без ловушек
    column: bool = True      # D: разведчик + ведомые по безопасному слою
    evac_goals: bool = True  # E: центр как цель, эвакуация по ходам, магистраль-кольцо, отзыв
    field: bool = True       # F: поле расстояний + параллельные двери (field.py, fieldnav.py); 0 — колонна/поводок/A*
    combat: bool = True      # E: уклонение от врагов (конечная клетка хода) + единственный ответчик
    evac_cheese: bool = True # E: эвакуант запасается сыром рядом с маршрутом, не дожидаясь ранения (нужен evac_goals)
    ball_escape: bool = True  # B2: не стоять (и не лечиться) в прогнозе шара — шаг в сторону
    ball_hits: bool = True    # B2: удар шара выводится из HP/кепки/гибели; рельса удара опасна, люк-фантом не пишем
    lethal_guard: bool = True  # E: удар этого хода убьёт -> рывок-уход с клетки или поворот лицом (нужен combat)


@dataclass
class Params:
    round_turns: int = 900   # длительность раунда в ходах (для "мало ходов осталось")


FLAGS = Flags()
PARAMS = Params()


def configure(spec: str | None) -> Flags:
    """Применяет спецификацию флагов к глобальному FLAGS и возвращает его."""
    names = [f.name for f in fields(Flags)]
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        key, _, raw = part.partition("=")
        key = key.strip()
        val = raw.strip().lower() not in ("0", "false", "off", "no")
        if key == "all":
            for n in names:
                setattr(FLAGS, n, val)
        elif key in names:
            setattr(FLAGS, key, val)
        else:
            raise ValueError(f"unknown flag: {key}")
    return FLAGS


def flags_dict() -> dict[str, bool]:
    return asdict(FLAGS)


configure(os.environ.get("DATS_FLAGS"))
