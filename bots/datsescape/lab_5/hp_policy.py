"""A. Политика по здоровью (флаг FLAGS.hp_policy).

Хуки вызываются планировщиком только при включённом флаге.
Возврат None означает «нет мнения» — работает legacy-логика планировщика.

Факты игры: максимум 100 HP; люк снимает 50, шар 75; кусок сыра +50 (с потолком 100),
при лечении тратятся ВСЕ заказанные куски; шапка (cap) полностью поглощает один удар.

Уровни здоровья (по тому, что убивает следующим ударом):
  * hp > BALL_DMG (75)          — OK: переживёт и люк, и шар. Ничего не меняем.
  * HATCH_DMG < hp <= BALL_DMG  — WOUNDED: шар убьёт, люк нет. Лечимся только если это дёшево
    (потеря <= TOPUP_MAX_WASTE HP сыра), если сыра с запасом (после лечения останется кусок
    на «аварию у люка») или рядом враги. Иначе держим кусок: после люка (hp-50) он даст
    полный эффект без потерь. Шары видимы и обходятся пакетом B; люки скрыты, поэтому
    1 кусок «под люк» ценнее, чем 25 HP запаса против шара. Туман умеренно дороже.
  * hp <= HATCH_DMG (50)        — CRITICAL: следующий люк убьёт. С сыром лечимся сразу ровно
    нужным числом кусков (чтобы стать > 75, т.е. пережить любой удар): hp 26..50 -> 1,
    hp <= 25 -> 2. Без сыра (и без шапки) — RETREAT: в туман не ходим вообще
    (forbid_fog), а по известным клеткам — с сильным предпочтением проверенных.
Шапка сдвигает мышь на уровень вверх в стоимостях (переживёт следующий удар), но лечение
при hp <= 50 всё равно делается — при hp 26..50 один кусок тратится без потерь.
"""

from __future__ import annotations

from heapq import heappop, heappush
from typing import Any

try:
    from . import goals as rules
except ImportError:  # pragma: no cover
    import goals as rules  # type: ignore[no-redef]

MAX_HP = 100
CHEESE_HEAL = 50        # HP за кусок
HATCH_DMG = 50          # скрытый люк
BALL_DMG = 75           # катящийся шар
TOPUP_MAX_WASTE = 10    # WOUNDED: лечимся 1 куском, если «сгорит» не больше 10 HP (hp <= 60)

# Множители стоимостей пути (умножаем то, что уже выставил пакет C — не перезаписываем)
WOUNDED_FOG_MULT = 1.35     # 1.22 -> ~1.65
WOUNDED_KNOWN_MULT = 1.15   # 1.0 -> 1.15 (safe 0.72 не трогаем)
CRITICAL_FOG_MIN = 40.0     # туман почти как стена (обход ~40 клеток дешевле шага в туман)
CRITICAL_KNOWN_MULT = 1.5   # непроверенная известная клетка ~2x дороже проверенной
UNVERIFIED_PENALTY = 0.8    # CRITICAL: доп. штраф непройденной клетки (BFS: 1.8 против 1.0)


def _hp(mouse: dict[str, Any]) -> int:
    return int(mouse.get("hp", MAX_HP) or 0)


def _cheese(mouse: dict[str, Any]) -> int:
    pocket = mouse.get("pocket") or {}
    return int(pocket.get("cheese", 0) or 0) if isinstance(pocket, dict) else 0


def _has_cap(mouse: dict[str, Any]) -> bool:
    eq = mouse.get("equipment") or {}
    return isinstance(eq, dict) and int(eq.get("cap", 0) or 0) > 0


def pieces_needed(hp: int, cheese: int) -> int:
    """Минимум кусков, чтобы hp стал > BALL_DMG (пережить любой удар), но не больше, чем есть."""
    if hp >= MAX_HP or cheese <= 0:
        return 0
    n = 0
    while hp + n * CHEESE_HEAL <= BALL_DMG:
        n += 1
    return max(1, min(n, cheese))


def is_retreat(mouse: dict[str, Any]) -> bool:
    """RETREAT: следующий люк смертелен, лечиться нечем, шапки нет — в туман не ходить."""
    return _hp(mouse) <= HATCH_DMG and _cheese(mouse) <= 0 and not _has_cap(mouse)


def heal_command(mouse: dict[str, Any], enemies_visible: bool) -> dict[str, Any] | bool | None:
    """{"id", "heal": n} — лечиться; False — явно не лечиться; None — legacy-правило."""
    hp = _hp(mouse)
    cheese = _cheese(mouse)
    mid = str(mouse.get("id", ""))
    if hp >= MAX_HP or cheese <= 0 or not mid:
        return False
    if hp <= HATCH_DMG:
        return {"id": mid, "heal": pieces_needed(hp, cheese)}
    if hp <= BALL_DMG:
        cheap = hp + CHEESE_HEAL - MAX_HP <= TOPUP_MAX_WASTE
        if cheap or cheese >= 2 or enemies_visible:
            return {"id": mid, "heal": 1}
    return False


RETREAT_STUCK_RELEASE = 3  # ходов без движения, после которых RETREAT снова пускает в туман (дорогой)

# Бюджет непроверенных клеток за ход (клетки вне безопасного слоя: видимые непройденные + туман).
# Замеры test-14..18 (кадр хода -> moves[] следующего): 30 люков на 3268 пройденных непроверенных
# клеток (~0.9%/клетка) + 24 телепорта (~0.7%); на проверенных — 1 люк на ~19k. Место люка в пути
# хода равномерно (индексы 0..4: 9/7/3/9/2) — «разгон» внутри хода риск не меняет, риск — на клетку.
# Глубина (ближе к центру) важна: r < 0.73R — 16/1080 = 1.5%, дальше — 14/2188 = 0.64%.
# Поэтому здоровой мыши (люк не убьёт) бюджет не режем: медленнее = та же опасность на клетку,
# но меньше разведки. Режем только тем, кого люк убьёт (hp <= 50 без шапки и сыра): за ход
# вероятность гибели не выше LETHAL_TURN_RISK, монеты в кармане делят бюджет (гибель теряет и их);
# если разведывает кто-то другой — носильщик монет и не-разведчик ждут слой (0, после простоя — 1).
HATCH_P_OUTER = 0.0065     # вероятность люка на непроверенной клетке, r >= DEEP_FRAC * R
HATCH_P_DEEP = 0.015       # то же глубже (r < DEEP_FRAC * R)
DEEP_FRAC = 0.73           # граница «глубины» в долях радиуса карты (r=300 при R≈411)
LETHAL_TURN_RISK = 0.02    # допустимая вероятность гибели за ход: снаружи 3 клетки, глубже 1


def is_lethal(mouse: dict[str, Any]) -> bool:
    """Следующий люк убьёт: hp <= 50, нет шапки и нечем лечиться (= RETREAT)."""
    return is_retreat(mouse)


def unverified_budget(
    mouse: dict[str, Any], r_frac: float, others_pioneer: bool, stuck: int, out_of_time: bool = False,
    explorer: bool = True,
) -> int | None:
    """Сколько непроверенных клеток мышь может пройти за ход (None — без ограничения).

    r_frac — расстояние до центра в долях радиуса карты; others_pioneer — в отряде есть кому
    проверять клетки (живой разведчик, которого люк не убьёт): тогда носильщик монет с hp <= 50
    ждёт слой (0), а не лезет сам; stuck — ходов на месте (после RETREAT_STUCK_RELEASE даём 1);
    out_of_time — монеты иначе не успеют к выходу: не режем. explorer — назначенный разведчик
    (False — SOLO и т.п.): если разведывает кто-то другой, мышь с hp <= 50 тоже ждёт слой (0),
    чтобы под риском был один «расходный» разведчик, а не весь раненый отряд (test-18, 770-830).
    """
    if not is_lethal(mouse) or out_of_time:
        return None
    pocket = mouse.get("pocket") or {}
    coins = int(pocket.get("coins", 0) or 0) if isinstance(pocket, dict) else 0
    if others_pioneer and (coins > 0 or not explorer):
        return 1 if stuck >= RETREAT_STUCK_RELEASE else 0
    p = HATCH_P_DEEP if r_frac < DEEP_FRAC else HATCH_P_OUTER
    return max(1, int(LETHAL_TURN_RISK / (p * (1 + coins)) + 1e-9))


def trim_unverified(path: list[Any], safe: Any, budget: int | None) -> list[Any]:
    """Обрезает путь перед (budget+1)-й клеткой вне безопасного слоя."""
    if budget is None:
        return path
    n = 0
    for i, c in enumerate(path):
        if c not in safe:
            n += 1
            if n > budget:
                return path[:i]
    return path


def adjust_costs(costs: Any, mouse: dict[str, Any], memory: Any = None) -> None:
    """Меняет PathCosts мыши на месте (риск тумана от HP, запрет тумана).

    RETREAT без известного пути к выходу превращался в вечное ожидание (живой test-13:
    мышь с 5 монетами и HP 50 простояла 30+ ходов после рестарта бота с пустой памятью).
    Поэтому после RETREAT_STUCK_RELEASE ходов на месте туман снова разрешён — но по цене
    CRITICAL_FOG_MIN, т.е. только если по известным клеткам дороги нет.
    """
    hp = _hp(mouse)
    cap = _has_cap(mouse)
    if hp > BALL_DMG or (hp > HATCH_DMG and cap):
        return  # OK: без изменений (legacy-стоимости)
    if hp > HATCH_DMG or cap:  # WOUNDED (или CRITICAL под шапкой)
        costs.fog *= WOUNDED_FOG_MULT
        costs.known *= WOUNDED_KNOWN_MULT
        return
    costs.fog = max(costs.fog * WOUNDED_FOG_MULT, CRITICAL_FOG_MIN)
    costs.known *= CRITICAL_KNOWN_MULT
    if _cheese(mouse) <= 0:
        stuck = 0
        if memory is not None:
            stuck = int(getattr(memory, "stuck_turns", {}).get(str(mouse.get("id", "")), 0) or 0)
        if stuck < RETREAT_STUCK_RELEASE:
            costs.forbid_fog = True


def adjust_penalties(penalties: dict[Any, float], mouse: dict[str, Any], memory: Any) -> None:
    """CRITICAL без шапки: +UNVERIFIED_PENALTY за каждую известную, но не пройденную клетку.

    Нужен, потому что bfs_known_path (пути к луту/сыру) не различает known/safe в PathCosts,
    а скрытый люк может лежать в любой непройденной клетке. Штраф действует и в A*, и в BFS.
    """
    if _hp(mouse) > HATCH_DMG or _has_cap(mouse):
        return
    safe = memory.safe_layer_override if memory.safe_layer_override is not None else memory.verified_safe
    for c in memory.cells:
        if c not in safe:
            penalties[c] = penalties.get(c, 0.0) + UNVERIFIED_PENALTY


# --- поход за сыром ---
# Кусок сыра = один лишний люк. Цена похода — чистый крюк: путь до сыра + D(сыра) - D(мыши), в клетках.
# Сыр по дороге к выходу почти бесплатен, а по мере подхода крюк только падает, поэтому цель не качается.
CHEESE_WORTH_LETHAL = 120   # клеток крюка за сыр мыши, которую убьёт следующий люк
CHEESE_WORTH = 50           # ... остальным без сыра в кармане
CHEESE_SHARE = 0.25         # ... но не больше такой доли оставшейся дороги. Мыши, которую люк убьёт, доля не указ:
#                             у центра D занижено (туман), а там теряют и жизнь, и груз
EXIT_TURNS = 2              # до площадки столько ходов по проверенным клеткам: сыр уже не нужен
CHEESE_CAP = 2500           # клеток поиска на мышь
UNVERIFIED_LETHAL = 2.0     # цена непроверенной клетки: 1.4% люка x 160 клеток за гибель
UNVERIFIED_HIT = 0.8        # ... если люк не убьёт


def _at_the_door(pos: Any, reach: int, safe: Any, exits: Any) -> bool:
    """До площадки не больше reach шагов по проверенным клеткам."""
    seen = ring = {pos}
    for _ in range(reach):
        ring = {n for x, y in ring for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)) if n in safe or n in exits} - seen
        if ring & exits:
            return True
        seen = seen | ring
    return False


def cheese_ways(
    mice: list[dict[str, Any]], memory: Any, field_of: Any, shut: Any, avoid: Any, penalties: dict[Any, float],
    skip: Any, turn_no: int,
) -> dict[str, list[Any]]:
    """{мышь: путь до сыра}. Сперва те, кого люк убьёт; один сыр — одной мыши. shut(id) — закрытые ей клетки,
    field_of(id) — поле, по которому она идёт: на известной дороге (home.py) крюк считаем по ней, а не по туману."""
    if not memory.cheese:
        return {}
    offers: list[tuple[bool, float, str, Any, list[Any]]] = []
    inf = 10 ** 8
    for m in mice:
        mid = str(m.get("id", ""))
        if _cheese(m) > 0 or mid in skip or not m.get("position"):
            continue
        pos = (int(m["position"][0]), int(m["position"][1]))
        fld = field_of(mid)
        if not fld.inb(pos) or fld.at(pos) >= inf:
            continue
        lethal = is_lethal(m)
        here = fld.at(pos) / 10
        safe = memory.safe_layer_override if memory.safe_layer_override is not None else memory.verified_safe
        if lethal:
            speed = max(1, int(m.get("speed", 5) or 5))
            if _at_the_door(pos, EXIT_TURNS * speed, safe, memory.exit_cells):
                continue
            # Крюк, после которого ходов до выхода не останется, жизни не спасёт (запас как в goals._out_of_time)
            worth = min(CHEESE_WORTH_LETHAL, (rules.turns_left(turn_no) - rules.TIME_MARGIN) / rules.TIME_FACTOR * speed - here)
        else:
            worth = min(CHEESE_WORTH, here * CHEESE_SHARE)
        failed = {c for c, exp in memory.failed_targets.get(mid, {}).items() if exp > turn_no}
        # |D(a) - D(b)| <= пути, значит путь до годного сыра не длиннее worth + here
        goals = {
            c: fld.at(c) / 10 for c in memory.cheese
            if c != pos and c not in failed and fld.inb(c) and fld.at(c) < inf
            and abs(c[0] - pos[0]) + abs(c[1] - pos[1]) + fld.at(c) / 10 - here <= worth
        }
        if not goals:
            continue
        extra = UNVERIFIED_LETHAL if lethal else UNVERIFIED_HIT
        ban = shut(mid)
        dist, parent, done = {pos: 0.0}, {}, set()
        heap = [(0.0, pos)]
        left = set(goals)
        far = worth + here - min(goals.values())
        while heap and left and len(done) < CHEESE_CAP:
            d, c = heappop(heap)
            if d > far:
                break
            if c in done:
                continue
            done.add(c)
            if c in left:
                left.discard(c)
                net = d + goals[c] - here
                if net <= worth:
                    way = [c]
                    while parent[way[-1]] != pos:
                        way.append(parent[way[-1]])
                    offers.append((not lethal, net, mid, c, way[::-1]))
            for n in ((c[0] + 1, c[1]), (c[0] - 1, c[1]), (c[0], c[1] + 1), (c[0], c[1] - 1)):
                if n in done or n not in memory.cells or n in memory.walls or n in avoid or n in ban:
                    continue
                nd = d + 1 + (0 if n in safe else extra) + penalties.get(n, 0.0)
                if nd < dist.get(n, inf):
                    dist[n] = nd
                    parent[n] = c
                    heappush(heap, (nd, n))
    out: dict[str, list[Any]] = {}
    taken: set[Any] = set()
    for _, _, mid, c, way in sorted(offers):
        if mid not in out and c not in taken:
            out[mid] = way
            taken.add(c)
    return out
