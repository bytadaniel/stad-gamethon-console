"""E-combat: уклонение от врагов и единственный «ответчик» (флаг combat).

Правила боя (выведены из server_logs.log и раундов test-20..22):
  * Ход = фаза рывков (все dash), затем фаза шагов. Удар засчитывается по клетке, где жертва
    стояла В НАЧАЛЕ хода: 129/131 попаданий по нам — рядом со стартовой клеткой. Уйти шагом от рывка,
    уже летящего в этом ходу, нельзя; защищает только КОНЕЧНАЯ клетка хода (старт следующего).
  * Рывок: путь до 8 + (speed-5) клеток может изгибаться, голова не поворачивается: цель должна стоять
    ровно перед головой в точке остановки. Если цель сама рвётся в этом ходу — промах (12 из 13).
  * Урон от направления относительно facing жертвы: спина 50, бок 30, лоб 20. Броня/иммунитет блокируют.
  * Откат рывка 3 (готов на 4-й ход). Обзор — только передняя полуплоскость: врага за спиной не видно.
  * Частота удара по мыши за ход от расстояния до ближайшего видимого врага (по 1903 парам):
    d<=5 ~9%, 6..8 ~4%, 9..11 ~6%, 12..14 ~2%, >=15 0%.
  * Удар ЭТОГО хода предсказуем точно (test-14..25): если готовый видимый враг геометрически достаёт
    мышь и удар смертелен — гибель в 49 из 174 случаев (28%); нет прямой видимости — 1 из 176 любых.
    Шаг не спасает, но поворот (фаза 3) и свой рывок (фаза 4) идут ДО ударов (фаза 5): при рывке
    со сменой клетки урон был 0 за 184 случая. Отсюда «последний шанс» (флаг lethal_guard).

Модуль чистый (без импорта planner): planner вызывает его в точках-хуках `# E:`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

Vec2 = Tuple[int, int]

DIRS: Dict[str, Vec2] = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
ORTHO: Tuple[Vec2, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))

# --- риск конечной клетки ---
NEAR_D = 5            # d<=5: полный риск
MID_D = 9             # d<=9: досягаемость рывка (8 + клетка цели)
FAR_D = 13            # d<=13: враг может подойти шагом и ударить следующим ходом
RISK_NEAR, RISK_MID, RISK_FAR = 1.0, 0.6, 0.25
NOT_READY_MULT = 0.3  # у врага откат и на следующем ходу
EXPO_FRONT, EXPO_SIDE, EXPO_BACK = 0.45, 0.7, 1.0  # лоб 20 / бок 30 / спина 50 (и враг виден)
RECENT_TTL = 2        # ходов помним ушедшего из вида врага (он часто сзади — там мы слепы)
RECENT_DECAY = (1.0, 0.6, 0.3)

# --- выбор конечной клетки ---
RISK_WEIGHT = 6.0     # шагов прогресса, которые обычная мышь отдаёт за снятие полного риска
CARRIER_MULT = 4.0    # монеты в кармане (потеря мешка дороже любого прогресса)
WEAK_MULT = 2.0       # hp <= WEAK_HP
WEAK_HP = 50
RETALIATOR_MULT = 0.5
OFF_ROUTE_COST = 0.5  # доп. цена клетки вне запланированного пути
ALLY_PATH_PEN = 3.0   # конец хода на клетке, через которую идёт союзник
DEADEND_PEN = 3.0     # конец хода в тупике (1 свободный сосед) рядом с врагом
EVADE_STREAK_SOFT = 3 # после стольких уклонений подряд вес риска вдвое меньше (не замерзать)
MIN_GAIN = 0.75       # уклоняемся, только если выигрыш по оценке больше

# --- ответчик ---
RET_MIN_HP = 70       # назначение
RET_KEEP_HP = 55      # удержание (липкость)
FRONT_BRAWL_HP = 85   # невыгодный по геометрии удар (лоб/бок по готовому врагу) — только с таким HP
RET_SCOUT_BONUS = 15
RET_ARMOR_BONUS = 20

DASH_STEPS = 8        # базовая дальность рывка (сапоги +2 приходят в speed)


@dataclass
class Threat:
    eid: str
    pos: Vec2
    facing: Optional[Vec2]
    ready_next: bool
    hp: int
    weight: float  # затухание для «вспомненных»
    reach: int = 0  # шагов рывка, доступных врагу УЖЕ в этом ходу (0 — не виден или откат)
    dist: Optional[Dict[Vec2, int]] = None  # BFS-расстояние от врага в обход известных стен (<= FAR_D)


@dataclass
class CombatCtx:
    turn: int
    threats: List[Threat]
    retaliator: Optional[str]
    ally_cells: Set[Vec2] = field(default_factory=set)
    evade_streak: Dict[str, int] = field(default_factory=dict)
    evaded: Set[str] = field(default_factory=set)
    walls: Set[Vec2] = field(default_factory=set)


def _threat_dist(t: Threat, walls: Set[Vec2]) -> Dict[Vec2, int]:
    """Шаговое расстояние от врага (туман проходим, известные стены — нет): за углом враг дальше манхэттена."""
    if t.dist is None:
        dist = {t.pos: 0}
        dq: deque[Vec2] = deque([t.pos])
        while dq:
            c = dq.popleft()
            d = dist[c]
            if d >= FAR_D:
                continue
            for dx, dy in ORTHO:
                nb = (c[0] + dx, c[1] + dy)
                if nb not in dist and nb not in walls:
                    dist[nb] = d + 1
                    dq.append(nb)
        t.dist = dist
    return t.dist


def _pt(raw: Any) -> Optional[Vec2]:
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        return int(raw[0]), int(raw[1])
    return None


def _man(a: Vec2, b: Vec2) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _coins(m: Dict[str, Any]) -> int:
    p = m.get("pocket") or {}
    return int(p.get("coins", 0) or 0) if isinstance(p, dict) else 0


def _hp(m: Dict[str, Any]) -> int:
    return int(m.get("hp", 100) or 0)


def _armor(m: Dict[str, Any]) -> int:
    eq = m.get("equipment") or {}
    return int(eq.get("armor", 0) or 0) if isinstance(eq, dict) else 0


def is_precious(m: Dict[str, Any]) -> bool:
    """Монетоносец или слабая мышь: приоритет безопасности, никогда не дерётся."""
    return _coins(m) > 0 or _hp(m) <= WEAK_HP


# ---------------------------------------------------------------- состояние хода
def _state(memory: Any) -> Dict[str, Any]:
    st = getattr(memory, "combat_state", None)
    rid = getattr(memory, "round_id", "")
    if not isinstance(st, dict) or st.get("round") != rid:
        st = {"round": rid, "seen": {}, "retaliator": None, "streak": {}}
        memory.combat_state = st
    return st


def on_update(state: Dict[str, Any], memory: Any, mice: List[Dict[str, Any]], turn: int) -> CombatCtx:
    """Обновляет память врагов, выбирает (липко) ответчика, строит список угроз."""
    st = _state(memory)
    seen: Dict[str, Dict[str, Any]] = st["seen"]
    visible: Set[str] = set()
    for en in state.get("enemy") or ():
        eid = str(en.get("id", ""))
        ep = _pt(en.get("position"))
        if not eid or ep is None:
            continue
        visible.add(eid)
        seen[eid] = {
            "pos": ep,
            "facing": DIRS.get(str(en.get("facing", "")).lower()),
            "dcd": int(en.get("dashCooldown") or 0),
            "hp": int(en.get("hp", 100) or 0),
            "turn": turn,
            "reach": 0 if int(en.get("dashCooldown") or 0) > 0 else DASH_STEPS + int(en.get("speed", 5) or 5) - 5,
        }
    threats: List[Threat] = []
    for eid in list(seen):
        rec = seen[eid]
        age = turn - int(rec["turn"])
        if age > RECENT_TTL or rec["hp"] <= 0:
            del seen[eid]
            continue
        dcd_next = rec["dcd"] - 1 - age  # откат на начало следующего хода
        threats.append(Threat(eid, rec["pos"], rec["facing"], dcd_next <= 0, rec["hp"], RECENT_DECAY[min(age, 2)],
                              reach=rec["reach"] if age == 0 else 0))
    st["retaliator"] = _pick_retaliator(st.get("retaliator"), mice, threats, getattr(memory, "mouse_roles", {}) or {})
    return CombatCtx(turn, threats, st["retaliator"], evade_streak=st["streak"], walls=getattr(memory, "walls", set()))


def _pick_retaliator(cur: Optional[str], mice: List[Dict[str, Any]], threats: List[Threat], roles: Dict[str, str]) -> Optional[str]:
    """Один ответчик на отряд: без монет, здоровый; держится, пока не стал «ценным» (липкость)."""
    by_id = {str(m.get("id", "")): m for m in mice if m.get("id")}
    if cur in by_id:
        m = by_id[cur]
        if _coins(m) == 0 and _hp(m) >= RET_KEEP_HP:
            return cur
    best: Optional[Tuple[float, str]] = None
    for mid, m in by_id.items():
        if _coins(m) > 0 or _hp(m) < RET_MIN_HP:
            continue
        pos = _pt(m.get("position"))
        near = min((_man(pos, t.pos) for t in threats), default=99) if pos else 99
        score = _hp(m) + (RET_SCOUT_BONUS if roles.get(mid) in ("SCOUT", "EXPLORER") else 0) + (RET_ARMOR_BONUS if _armor(m) else 0)
        score -= min(near, 30) * 0.5
        key = (score, mid)
        if best is None or key > best:
            best = key
    return best[1] if best else None


# ---------------------------------------------------------------- риск клетки
def cell_risk(ctx: CombatCtx, cell: Vec2, facing: Optional[Vec2], skip: Iterable[str] = ()) -> float:
    """Ожидаемая «опасность» простоять в начале следующего хода в cell с головой facing."""
    total = 0.0
    skip = set(skip)
    for t in ctx.threats:
        if t.eid in skip:
            continue
        if _man(t.pos, cell) > FAR_D:
            continue
        d = _threat_dist(t, ctx.walls).get(cell, FAR_D + 1)
        if d > FAR_D:
            continue
        base = RISK_NEAR if d <= NEAR_D else RISK_MID if d <= MID_D else RISK_FAR
        if not t.ready_next:
            base *= NOT_READY_MULT
        if facing is None:
            expo = EXPO_BACK
        else:
            dot = (t.pos[0] - cell[0]) * facing[0] + (t.pos[1] - cell[1]) * facing[1]
            expo = EXPO_FRONT if dot > 0 else EXPO_SIDE if dot == 0 else EXPO_BACK
        total += base * expo * t.weight
    return min(total, 2.0)


def brace_dir(ctx: Optional[CombatCtx], pos: Vec2) -> Optional[Vec2]:
    """Стоящей мыши — повернуться лицом к ближайшей угрозе (лоб 20 вместо спины 50, и враг на виду)."""
    if ctx is None:
        return None
    near = [t for t in ctx.threats if _man(t.pos, pos) <= FAR_D]
    if not near:
        return None
    t = min(near, key=lambda t: (_man(t.pos, pos), not t.ready_next))
    dx, dy = t.pos[0] - pos[0], t.pos[1] - pos[1]
    if dx == 0 and dy == 0:
        return None
    if abs(dx) >= abs(dy):
        return (1 if dx > 0 else -1, 0)
    return (0, 1 if dy > 0 else -1)


# ---------------------------------------------------------------- ответный удар
def dash_ok(
    ctx: CombatCtx,
    mouse: Dict[str, Any],
    enemy: Dict[str, Any],
    exp_dmg: int,
    stop_cell: Vec2,
) -> bool:
    """Выгоден ли рывок этой мыши по enemy. Монетоносцы и слабые не дерутся никогда.

    Не-ответчик бьёт только добивающим ударом без второго врага рядом с клеткой остановки.
    Ответчик — добивание или выгодный размен (спина / враг на откате / цель после удара добиваема).
    """
    if exp_dmg <= 0 or is_precious(mouse):
        return False
    hp = _hp(mouse)
    eid = str(enemy.get("id", ""))
    en_hp = int(enemy.get("hp", 100) or 0)
    kill = exp_dmg >= en_hp
    others = sum(1 for t in ctx.threats if t.eid != eid and t.ready_next and t.weight >= 1.0 and _man(t.pos, stop_cell) <= MID_D)
    if str(mouse.get("id", "")) != ctx.retaliator:
        return kill and others == 0
    if kill:
        return others <= 1
    en_cd = int(enemy.get("dashCooldown") or 0)
    good = exp_dmg >= 50 or en_cd >= 1 or en_hp - exp_dmg <= 50
    if not good:  # удар в лоб/бок по готовому полному врагу — только свежим и один на один (бьём первыми)
        return hp >= FRONT_BRAWL_HP and others == 0
    return hp >= RET_MIN_HP and others <= 1 and hp - 30 * others > 50


# ---------------------------------------------------------------- смертельный удар этого хода
def _sees(a: Vec2, b: Vec2, walls: Set[Vec2]) -> bool:
    """Прямая видимость a -> b (выборка по отрезку; стены закрывают)."""
    n = 4 * max(abs(a[0] - b[0]), abs(a[1] - b[1]))
    for k in range(1, n):
        c = (round(a[0] + (b[0] - a[0]) * k / n), round(a[1] + (b[1] - a[1]) * k / n))
        if c in walls and c != b:
            return False
    return True


def _strike_dmg(strike: Vec2, facing: Optional[Vec2]) -> int:
    """Урон удара в направлении strike по мыши с головой facing: в спину 50, в лоб 20, в бок 30."""
    if facing is None:
        return 50
    dot = strike[0] * facing[0] + strike[1] * facing[1]
    return 50 if dot > 0 else 20 if dot < 0 else 30


def lethal_strikes(ctx: CombatCtx, mouse: Dict[str, Any], pos: Vec2) -> List[Vec2]:
    """Направления ударов, которые враги могут нанести по pos В ЭТОМ ходу, если хотя бы один из них
    убивает мышь (иначе пусто). Голова врага при рывке не поворачивается, поэтому клетка остановки одна."""
    if _armor(mouse) or int(mouse.get("immunityTurns") or 0) > 0:
        return []
    strikes: List[Vec2] = []
    for t in ctx.threats:
        f = t.facing
        if t.reach <= 0 or f is None or _man(t.pos, pos) > t.reach + 1:
            continue
        if (pos[0] - t.pos[0]) * f[0] + (pos[1] - t.pos[1]) * f[1] < 0:
            continue  # мы у него за спиной
        stop = (pos[0] - f[0], pos[1] - f[1])
        if stop in ctx.walls or _threat_dist(t, ctx.walls).get(stop, 99) > t.reach or not _sees(t.pos, pos, ctx.walls):
            continue
        strikes.append(f)
    face = DIRS.get(str(mouse.get("facing", "")).lower())
    return strikes if any(_strike_dmg(s, face) >= _hp(mouse) for s in strikes) else []


def dodge_key(ctx: CombatCtx, enemy: Dict[str, Any], exp_dmg: int, stop: Vec2, facing: Vec2) -> Tuple[bool, float, int]:
    """Порядок целей рывка-ухода: добивание, затем безопаснее клетка остановки, затем больше урон."""
    kill = exp_dmg >= int(enemy.get("hp", 100) or 0)
    risk = cell_risk(ctx, stop, facing, skip=(str(enemy.get("id", "")),) if kill else ())
    return (not kill, risk, -exp_dmg)


def guard_turn(mouse: Dict[str, Any], strikes: List[Vec2]) -> Optional[Vec2]:
    """Поворот, после которого ни один из возможных ударов не убивает в одиночку (None — такого нет)."""
    worst, total, face = min((max(_strike_dmg(s, d) for s in strikes), sum(_strike_dmg(s, d) for s in strikes), d)
                             for d in ORTHO)
    return face if worst < _hp(mouse) else None


# ---------------------------------------------------------------- уклонение
def _dir(a: Vec2, b: Vec2) -> Vec2:
    return (b[0] - a[0], b[1] - a[1])


def evade(
    ctx: Optional[CombatCtx],
    mouse: Dict[str, Any],
    pos: Vec2,
    step_path: List[Vec2],
    speed: int,
    memory: Any,
    block_move: Set[Vec2],
    block_stop: Set[Vec2],
    safe: Optional[Set[Vec2]] = None,
) -> List[Vec2]:
    """Выбирает конечную клетку хода с учётом угроз, не ломая строй.

    Кандидаты: префиксы своего пути (стоять/недойти) и клетки в пределах speed шагов по безопасному
    слою (safe ∪ свой путь). Цена = вес*риск + потеря прогресса + конец на пути союзника + тупик.
    Клетки, где закончили ход союзники (block_stop), исключены. Возвращает новый step_path.
    """
    if ctx is None:
        return step_path
    mid = str(mouse.get("id", ""))
    result = _evade(ctx, mouse, mid, pos, step_path, speed, memory, block_move, block_stop, safe)
    if result is not step_path:
        ctx.evaded.add(mid)
        ctx.evade_streak[mid] = ctx.evade_streak.get(mid, 0) + 1
    else:
        ctx.evade_streak[mid] = 0
    if result:
        ctx.ally_cells.update(result)
    return result


def _evade(
    ctx: CombatCtx,
    mouse: Dict[str, Any],
    mid: str,
    pos: Vec2,
    step_path: List[Vec2],
    speed: int,
    memory: Any,
    block_move: Set[Vec2],
    block_stop: Set[Vec2],
    safe: Optional[Set[Vec2]],
) -> List[Vec2]:
    if not ctx.threats or int(mouse.get("immunityTurns") or 0) >= 2:
        return step_path
    exit_cells = getattr(memory, "exit_cells", None) or set()
    if step_path and step_path[-1] in exit_cells:
        return step_path  # эвакуация в этом ходу важнее
    cur_face = DIRS.get(str(mouse.get("facing", "")).lower())
    orig_end = step_path[-1] if step_path else pos
    orig_face = _dir(step_path[-2] if len(step_path) >= 2 else pos, orig_end) if step_path else (brace_dir(ctx, pos) or cur_face)
    if cell_risk(ctx, orig_end, orig_face) <= 0.0:
        return step_path

    w = RISK_WEIGHT
    if _coins(mouse) > 0:
        w *= CARRIER_MULT
    elif _hp(mouse) <= WEAK_HP:
        w *= WEAK_MULT
    if mid == ctx.retaliator:
        w *= RETALIATOR_MULT
    if ctx.evade_streak.get(mid, 0) >= EVADE_STREAK_SOFT:
        w *= 0.5

    walls = memory.walls
    cells = memory.cells

    def free_nb(c: Vec2) -> int:
        return sum(1 for dx, dy in ORTHO if (c[0] + dx, c[1] + dy) in cells and (c[0] + dx, c[1] + dy) not in walls
                   and (c[0] + dx, c[1] + dy) not in block_move)

    def cost(c: Vec2, face: Optional[Vec2], prog: float) -> float:
        r = cell_risk(ctx, c, face)
        s = w * r + prog
        if c != pos and c in ctx.ally_cells:
            s += ALLY_PATH_PEN
        if r > 0 and free_nb(c) <= 1:
            s += DEADEND_PEN
        return s

    n = len(step_path)
    best_cost = cost(orig_end, orig_face, 0.0)
    orig_cost = best_cost
    best: List[Vec2] = step_path
    # 1) префиксы своего пути (включая «стоять» с поворотом к угрозе)
    for k in range(n - 1, -1, -1):
        end = step_path[k - 1] if k > 0 else pos
        if k > 0 and end in block_stop:
            continue
        face = _dir(step_path[k - 2] if k >= 2 else pos, end) if k > 0 else (brace_dir(ctx, pos) or cur_face)
        c = cost(end, face, float(n - k))
        if c < best_cost - 1e-9:
            best_cost, best = c, step_path[:k]
    # 2) шаг в сторону: BFS по безопасному слою (+ свой путь), не дальше speed
    allowed = set(step_path)
    if safe:
        allowed |= safe
    parent: Dict[Vec2, Optional[Vec2]] = {pos: None}
    dq: deque[Tuple[Vec2, int]] = deque([(pos, 0)])
    route = set(step_path)
    while dq:
        c, d = dq.popleft()
        if d >= speed:
            continue
        for dx, dy in ORTHO:
            nb = (c[0] + dx, c[1] + dy)
            if nb in parent or nb in walls or nb in block_move or nb not in cells or nb not in allowed:
                continue
            parent[nb] = c
            dq.append((nb, d + 1))
            if nb in route or nb in block_stop:
                continue
            prog = float(_man(nb, orig_end)) + OFF_ROUTE_COST
            cc = cost(nb, (dx, dy), prog)
            if cc < best_cost - 1e-9:
                best_cost = cc
                path: List[Vec2] = []
                x: Optional[Vec2] = nb
                while x is not None and x != pos:
                    path.append(x)
                    x = parent[x]
                best = path[::-1]
    if best is step_path or orig_cost - best_cost < MIN_GAIN:
        return step_path
    return best
