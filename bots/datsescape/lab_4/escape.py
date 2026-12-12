"""Карман без выхода (D = INF): прорыв через известную ловушку или отзыв.

Активные люки и телепорты в поле D — стена. Если ими закрыт единственный проход, D в кармане равно INF, и
обычная навигация водит мышь по нему до конца раунда (r20261212-150438, lab_2-2 8defbd95: 840 ходов за двумя
люками по диагонали, HP 100). Мышь, которую люк не убьёт, проходит через него: минус 50 HP, а пока ловушка
перезаряжается, поле само ведёт дальше её и всех, кто рядом.
Выхода нет и через ловушки (из спавна вышли в глухой карман, назад сервер не пускает) — отряд из 1-2 пустых
мышей отзываем: целый отряд на новом спавне полезнее.
"""

from __future__ import annotations

from heapq import heappop, heappush
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from . import field, goals, hp_policy
except ImportError:  # pragma: no cover
    import field  # type: ignore[no-redef]
    import goals  # type: ignore[no-redef]
    import hp_policy  # type: ignore[no-redef]

Vec2 = Tuple[int, int]

PIT_COST = 30       # люк = 50 HP = 30 клеток (0.6 клетки за HP, см. field.BALL_TOLL)
CAP = 4000          # клеток поиска
JUMP_COST = 10      # телепорт бесплатен, но куда выбросит, неизвестно


def breakout(
    mouse: Dict[str, Any], pos: Vec2, memory: Any, pits: Set[Vec2], teleports: Set[Vec2], avoid: Set[Vec2],
) -> Optional[List[Vec2]]:
    """Путь до ловушки, за которой есть дорога. None — мышь не в кармане (D есть или ещё считается);
    [] — выхода нет, в том числе через ловушки, которые мышь переживёт. avoid — клетки без самих ловушек."""
    fld = field.get(memory)
    if fld is None or fld.at(pos) < field.INF:
        return None
    lives = (hp_policy._hp(mouse) - 1) // hp_policy.HATCH_DMG + hp_policy._cheese(mouse) + hp_policy._has_cap(mouse)
    # Состояние — (клетка, сколько люков собрали). Первая же ловушка ход обрывает: дальше решаем заново
    start = (pos, 0)
    dist: Dict[Tuple[Vec2, int], int] = {start: 0}
    came: Dict[Tuple[Vec2, int], Tuple[Vec2, int]] = {}
    done: Set[Tuple[Vec2, int]] = set()
    heap = [(0, start)]
    jump = goal = None
    while heap:
        if len(done) > CAP:
            return None  # не карман: поле ещё пересчитывается
        _, s = heappop(heap)
        if s in done:
            continue
        done.add(s)
        c, hits = s
        if c in teleports:
            jump = jump or s  # за ним дороги может и не быть, но выбросит он, возможно, за стену
        elif c != pos and c not in pits and fld.val(c) < field.INF:
            goal = s
            break
        for n in ((c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)):
            if n in memory.walls or n in avoid:
                continue
            t = (n, hits + (n in pits))
            nd = dist[s] + 1 + PIT_COST * (n in pits) + JUMP_COST * (n in teleports)
            if t[1] <= lives and nd < dist.get(t, field.INF):
                dist[t] = nd
                came[t] = s
                heappush(heap, (nd, t))
    s = goal or jump
    if s is None:  # клетку, которой ещё не видели, сперва осмотрит обычная навигация
        return None if any(c not in memory.cells for c, _ in done if c != pos) else []
    way = [s[0]]
    while s in came:
        s = came[s]
        way.append(s[0])
    way.reverse()
    trap = next((k for k, c in enumerate(way) if k and (c in pits or c in teleports)), None)
    return None if trap is None else way[1:trap + 1]  # дорога без ловушек: поле ещё пересчитывается


def hopeless(mice: List[Dict[str, Any]], memory: Any, turn_no: int, pits: Set[Vec2], teleports: Set[Vec2]) -> bool:
    """Отозвать 1-2 пустых мышей, запертых без выхода? С монетами — никогда: при отзыве груз пропадает."""
    if not 1 <= len(mice) < goals.RECALL_MAX_EXCLUSIVE:
        return False
    for m in mice:
        p = m.get("position")
        if not p or goals._coins_cap(m)[0] > 0 or breakout(m, (int(p[0]), int(p[1])), memory, pits, teleports, set()) != []:
            return False
    return goals.time_for_fresh_squad(memory, turn_no)
