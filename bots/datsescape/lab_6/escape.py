"""Карман без выхода (D = INF): прорыв через известную ловушку или отзыв.

Активные люки и телепорты в поле D — стена. Если ими закрыт единственный проход, D в кармане равно INF, и
обычная навигация водит мышь по нему до конца раунда (r20261212-150438, lab_2-2 8defbd95: 840 ходов за двумя
люками по диагонали, HP 100). Мышь, которую люк не убьёт, проходит через него: минус 50 HP, а пока ловушка
перезаряжается, поле само ведёт дальше её и всех, кто рядом.
Выхода нет и через ловушки (из спавна вышли в глухой карман, назад сервер не пускает) — отряд из 1-2 пустых
мышей отзываем: целый отряд на новом спавне полезнее. Мышь с грузом — тоже, если она доказуемо заперта (locked) и
новому отряду хватает ходов (r20261212-205858, lab_5-4 a99ef1a3: HP 50 и 5 монет, 446 ходов одна у рельсы).
"""

from __future__ import annotations

from heapq import heappop, heappush
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from . import balls, field, goals, hp_policy, rails
except ImportError:  # pragma: no cover
    import balls  # type: ignore[no-redef]
    import field  # type: ignore[no-redef]
    import goals  # type: ignore[no-redef]
    import hp_policy  # type: ignore[no-redef]
    import rails  # type: ignore[no-redef]

Vec2 = Tuple[int, int]

PIT_COST = 30       # люк = 50 HP = 30 клеток (0.6 клетки за HP, см. field.BALL_TOLL)
CAP = 4000          # клеток поиска
LOCK_TURNS = 60     # заперта столько ходов подряд: план прохода рельсы за это время не нашёлся трижды (rails.RETRY)
# Доля отрядов, которые вывели мышь не позже: 300 ходов — 1%, 350 — 5%, 400 — 10%, 450 — 19%, 500 — 26% (195 отрядов
# lab_5). Отзыв и гибель нового отряда стоят до 3% очков, выход даёт 16-76: окупается с 5%
FRESH_TURNS = 350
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


def locked(mouse: Dict[str, Any], pos: Vec2, memory: Any, pits: Set[Vec2], teleports: Set[Vec2], toll: Set[Vec2]) -> bool:
    """Мышь доказуемо заперта: всё, куда она дойдёт живой, уже видно, и там нет ни тумана, ни выхода, ни сыра, ни
    телепорта. Закрывают её стены, люки и рельсы, удар на которых смертелен, а окна нет: шар бьёт каждый ход (toll)
    или план прохода не нашёлся (rails.closed_cells). Люк в откате — проход: такая мышь ещё свободна."""
    fld = field.get(memory)
    hp, cheese, cap = hp_policy._hp(mouse), hp_policy._cheese(mouse), hp_policy._has_cap(mouse)
    tough = cap or balls.heal_to_cross(hp, cheese) is not None
    if fld is None or (tough and fld.at(pos) < field.INF):
        return False  # рельса её не держит, дорога по D есть
    ban = set() if tough else toll | rails.closed_cells(memory).get(str(mouse.get("id", "")), set())
    if hp <= hp_policy.HATCH_DMG and not cheese and not cap:
        ban = ban | pits
    walls, cells = memory.walls, memory.cells
    seen, queue = {pos}, [pos]
    for x, y in queue:  # список растёт по ходу обхода
        for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if n in seen or n in walls or n in ban:
                continue
            if n not in cells or n in memory.exit_cells or n in memory.cheese or n in teleports or len(seen) > CAP:
                return False
            seen.add(n)
            queue.append(n)
    return True


def hopeless(
    mice: List[Dict[str, Any]], memory: Any, turn_no: int, pits: Set[Vec2], teleports: Set[Vec2], toll: Set[Vec2] = frozenset(),
) -> bool:
    """Отозвать 1-2 мышей, запертых без выхода? Новый отряд появится, только когда не останется старых.

    Пустых — сразу. С грузом (при отзыве он пропадает) — если все заперты LOCK_TURNS ходов подряд, а новому отряду
    хватает FRESH_TURNS. Отозванная мышь считается потерянной: 0,5% очков, 1-2 очка против 16-76 за новую эвакуацию."""
    since: Dict[str, int] = getattr(memory, "locked_since", {})
    at = {str(m.get("id", "")): (int(m["position"][0]), int(m["position"][1])) for m in mice if m.get("position")}
    memory.locked_since = since = {
        mid: since.get(mid, turn_no) for m in mice for mid in [str(m.get("id", ""))]
        if mid in at and locked(m, at[mid], memory, pits, teleports, toll)
    }
    if not 1 <= len(mice) < goals.RECALL_MAX_EXCLUSIVE or len(at) < len(mice):
        return False
    if all(turn_no - since.get(mid, turn_no) >= LOCK_TURNS for mid in at):
        return goals.turns_left(turn_no) >= FRESH_TURNS
    for m in mice:
        if goals._coins_cap(m)[0] > 0 or breakout(m, at[str(m.get("id", ""))], memory, pits, teleports, set()) != []:
            return False
    return goals.time_for_fresh_squad(memory, turn_no)
