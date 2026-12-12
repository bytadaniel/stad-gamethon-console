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

Срок. Уклонение не может держать мышь вечно (поле D должно вести её к выходу):
  * враг, который CALM_FROM ходов не бил и не приближался, пугает всё меньше, с CALM_ZERO — не пугает;
  * у каждой мыши запас ходов, испорченных врагами (WAIT_MAX; WAIT_LETHAL, если один удар убьёт). Он общий
    на всех врагов и на стояние с отходом; возвращается только за продвижение вниз по D или долгий покой.
Сквозь чужую мышь можно пройти промежуточной клеткой (сервер сталкивает только конечные клетки).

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
EVADE_SOFT = 3        # после стольких потраченных ходов вес риска вдвое меньше
MIN_GAIN = 0.75       # уклоняемся, только если выигрыш по оценке больше

# --- срок (рывок готов раз в 4 хода: кто хотел ударить, за 1-2 отката ударил) ---
CALM_FROM = 4         # 1 откат без удара и сближения: угроза начинает убывать
CALM_ZERO = 12        # 3 отката: враг просто стоит
WAIT_MAX = 8          # 2 отката: столько ходов мышь отдаёт уклонению
WAIT_LETHAL = 24      # ... если один удар её убьёт
WAIT_PROGRESS = 150   # запас возвращается, когда D стало меньше на 15 клеток (отход-возврат — до 7) ...
WAIT_QUIET = 40       # ... или столько ходов подряд уклоняться было незачем
LINE = 5              # клеток перед головой готового врага, которые раненый и носильщик обходят
BLOCKED_TTL = 2       # столько ходов помним, что враг закрыл проход целиком
INF = 10 ** 9         # = field.INF

# --- ответчик ---
RET_MIN_HP = 70       # назначение
RET_KEEP_HP = 55      # удержание (липкость)
FRONT_BRAWL_HP = 85   # невыгодный по геометрии удар (лоб/бок по готовому врагу) — только с таким HP
RET_SCOUT_BONUS = 15
RET_ARMOR_BONUS = 20


@dataclass
class Threat:
    eid: str
    pos: Vec2
    facing: Optional[Vec2]
    ready_next: bool
    hp: int
    weight: float  # затухание для «вспомненных»
    menace: float = 1.0  # 1 — недавно бил или сближался, 0 — давно просто стоит
    dist: Optional[Dict[Vec2, int]] = None  # BFS-расстояние от врага в обход известных стен (<= FAR_D)


@dataclass
class CombatCtx:
    turn: int
    threats: List[Threat]
    retaliator: Optional[str]
    ally_cells: Set[Vec2] = field(default_factory=set)
    waits: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # мышь -> n (потрачено), level (D в начале), last (ход)
    blocked: Dict[str, int] = field(default_factory=dict)  # мышь -> ход, когда враг закрыл проход целиком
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
        st = {"round": rid, "seen": {}, "retaliator": None, "active": {}, "waits": {}, "blocked": {}}
        memory.combat_state = st
    return st


def _last_active(st: Dict[str, Any], eid: str, pos: Vec2, dcd: int, mice_pos: List[Vec2], turn: int) -> int:
    """Ход, когда враг последний раз бил или сближался с нашей мышью. Помним весь раунд: мигание на краю
    обзора не делает стоящего врага новым."""
    old = st["active"].get(eid)  # (клетка, ход последнего действия, когда видели)
    active = turn
    if old is not None and dcd <= 0:
        came = pos != old[0] and (
            turn - old[2] > RECENT_TTL or any(_man(pos, p) < _man(old[0], p) and _man(pos, p) <= FAR_D for p in mice_pos)
        )
        if not came:
            active = old[1]
    st["active"][eid] = (pos, active, turn)
    return active


def on_update(state: Dict[str, Any], memory: Any, mice: List[Dict[str, Any]], turn: int) -> CombatCtx:
    """Обновляет память врагов, выбирает (липко) ответчика, строит список угроз."""
    st = _state(memory)
    seen: Dict[str, Dict[str, Any]] = st["seen"]
    mice_pos = [p for p in (_pt(m.get("position")) for m in mice) if p is not None]
    for en in state.get("enemy") or ():
        eid = str(en.get("id", ""))
        ep = _pt(en.get("position"))
        if not eid or ep is None:
            continue
        dcd = int(en.get("dashCooldown") or 0)
        seen[eid] = {
            "pos": ep,
            "facing": DIRS.get(str(en.get("facing", "")).lower()),
            "dcd": dcd,
            "hp": int(en.get("hp", 100) or 0),
            "turn": turn,
            "active": _last_active(st, eid, ep, dcd, mice_pos, turn),
        }
    threats: List[Threat] = []
    for eid in list(seen):
        rec = seen[eid]
        age = turn - int(rec["turn"])
        if age > RECENT_TTL or rec["hp"] <= 0:
            del seen[eid]
            continue
        dcd_next = rec["dcd"] - 1 - age  # откат на начало следующего хода
        menace = min(1.0, max(0.0, (CALM_ZERO - (turn - rec["active"])) / (CALM_ZERO - CALM_FROM)))
        threats.append(Threat(eid, rec["pos"], rec["facing"], dcd_next <= 0, rec["hp"], RECENT_DECAY[min(age, 2)], menace))
    st["retaliator"] = _pick_retaliator(st.get("retaliator"), mice, threats, getattr(memory, "mouse_roles", {}) or {})
    return CombatCtx(turn, threats, st["retaliator"], waits=st["waits"], blocked=st["blocked"], walls=getattr(memory, "walls", set()))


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
        if t.eid in skip or t.menace <= 0.0:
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
        total += base * expo * t.weight * t.menace
    return min(total, 2.0)


def _spent(ctx: CombatCtx, mouse: Dict[str, Any]) -> bool:
    """Мышь уже отдала врагам весь запас ходов."""
    limit = WAIT_LETHAL if _hp(mouse) <= WEAK_HP and not _armor(mouse) else WAIT_MAX
    return ctx.waits.get(str(mouse.get("id", "")), {}).get("n", 0) >= limit


def threat_cells(ctx: CombatCtx, mouse: Dict[str, Any]) -> Set[Vec2]:
    """Клетки перед головой видимых готовых врагов, за которые планировщик штрафует путь этой мыши.
    Спокойный враг и мышь с исчерпанным сроком штрафов не дают: иначе штраф качает её бессрочно."""
    if _spent(ctx, mouse):
        return set()
    return {
        (t.pos[0] + t.facing[0] * k, t.pos[1] + t.facing[1] * k)
        for t in ctx.threats if t.weight >= 1.0 and t.menace > 0.0 and t.ready_next and t.facing
        for k in range(1, LINE + 1)
    }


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
    """Выгоден ли рывок этой мыши по enemy. Монетоносцы и слабые не дерутся; исключение — враг
    закрыл проход целиком, он один, а любой ответный удар мышь переживёт.

    Не-ответчик бьёт только добивающим ударом без второго врага рядом с клеткой остановки.
    Ответчик — добивание или выгодный размен (спина / враг на откате / цель после удара добиваема).
    """
    if exp_dmg <= 0:
        return False
    hp = _hp(mouse)
    if ctx.turn - ctx.blocked.get(str(mouse.get("id", "")), -99) <= BLOCKED_TTL and hp > WEAK_HP:
        return all(t.eid == str(enemy.get("id", "")) or _man(t.pos, stop_cell) > MID_D for t in ctx.threats)
    if is_precious(mouse):
        return False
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
    wanted: Optional[List[Vec2]] = None,
) -> List[Vec2]:
    """Выбирает конечную клетку хода с учётом угроз, не ломая строй.

    Кандидаты: префиксы своего пути (стоять/недойти) и клетки в пределах speed шагов по безопасному
    слою (safe ∪ свой путь). Цена = вес*риск + потеря прогресса + конец на пути союзника + тупик.
    Клетки, где закончили ход союзники (block_stop), исключены. Возвращает новый step_path.
    wanted — путь до того, как из него убрали занятые конечные клетки: если он весь упёрся во врага, обходим.
    """
    if ctx is None:
        return step_path
    mid = str(mouse.get("id", ""))
    enemies = {t.pos for t in ctx.threats if t.weight >= 1.0}
    if not step_path and wanted and wanted[-1] in enemies:
        step_path = _bypass(pos, wanted, speed, memory, enemies, block_move, block_stop, safe or set())
        if not step_path:
            ctx.blocked[mid] = ctx.turn
    level = _level(memory, pos)
    wait = ctx.waits.get(mid)
    if wait is not None and (
        ctx.turn - wait["last"] > WAIT_QUIET
        or (level is not None and wait["level"] is not None and level <= wait["level"] - WAIT_PROGRESS)
    ):
        del ctx.waits[mid]
        wait = None
    result = _evade(ctx, mouse, mid, pos, step_path, speed, memory, block_move, block_stop, safe)
    lost = result is not step_path
    if not lost and step_path and level is not None and pos in threat_cells(ctx, mouse):
        lost = (_level(memory, step_path[-1]) or INF) > level  # назад увёл штраф планировщика
    if lost:
        if wait is None:
            wait = ctx.waits[mid] = {"n": 0, "level": level, "last": ctx.turn}
        wait["last"] = ctx.turn
        if _spent(ctx, mouse):
            result = step_path  # срок вышел: вниз по D, несмотря на врага
        else:
            wait["n"] += 1
            if result is not step_path:
                ctx.evaded.add(mid)
    if result:
        ctx.ally_cells.update(result)
    return result


def _level(memory: Any, pos: Vec2) -> Optional[int]:
    """D клетки; без поля — манхэттен до выхода в тех же единицах. None — пути к выходу сейчас нет."""
    fld = getattr(memory, "f_field", None)
    if fld is not None:
        d = fld.at(pos)
        return d if d < INF else None
    exit_pos = getattr(memory, "exit_pos", None)
    return _man(pos, exit_pos) * 10 if exit_pos else None


def _bypass(
    pos: Vec2, wanted: List[Vec2], speed: int, memory: Any, enemies: Set[Vec2],
    block_move: Set[Vec2], block_stop: Set[Vec2], safe: Set[Vec2],
) -> List[Vec2]:
    """Враг стоит на нужной клетке: свободная клетка с меньшим D сбоку от него или за ним (сквозь него).

    Непроверенных клеток — не больше, чем было в wanted; клетка под врагом проверена им самим."""
    here = _level(memory, pos)
    if here is None:
        return []
    budget = sum(1 for c in wanted if c not in safe)
    best: List[Vec2] = []
    best_level = here
    seen = {(pos, 0)}
    dq: deque[Tuple[Vec2, int, List[Vec2]]] = deque([(pos, 0, [])])
    while dq:
        c, used, path = dq.popleft()
        if len(path) >= speed:
            continue
        for dx, dy in ORTHO:
            nb = (c[0] + dx, c[1] + dy)
            n = used + (nb not in safe and nb not in enemies)
            if n > budget or (nb, n) in seen or nb in memory.walls or (nb in block_move and nb not in enemies):
                continue
            seen.add((nb, n))
            way = [*path, nb]
            dq.append((nb, n, way))
            level = _level(memory, nb)
            if nb not in block_stop and nb not in enemies and level is not None and level < best_level:
                best, best_level = way, level
    return best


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
    if ctx.waits.get(mid, {}).get("n", 0) >= EVADE_SOFT:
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
