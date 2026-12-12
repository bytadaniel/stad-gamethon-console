"""D. Колонна «разведчики + ведомые» (флаг FLAGS.column). None = legacy.

Идея: новые клетки открывают только разведчики (2 при отряде из 2+ мышей, если могут
разведывать). Остальные мыши (ведомые) ходят только по безопасному слою (клетки, пройденные без срабатывания ловушки), тянутся за ведущим разведчиком (plan.scouts[0]),
подбирают лут на слое (или в 1 шаге от него) и при эвакуации идут к выходу тоже по слою.

Разведка — работа «расходных» мышей: без монет, с меньшим HP. Ценные (монеты, полный HP)
идут ведомыми. Разведчик стабилен между ходами (memory.column_state) и меняется, только если
погиб/пропал, набрал SCOUT_DROP_COINS монет или больше не может ходить в туман
(hp_policy.is_retreat: hp <= 50 без сыра и кепки). Урон сам по себе роль не снимает.

Два разведчика расходятся: второй платит штраф за клетки рядом с путём/следом ведущего
(diverge_penalties) и обходит кольцо в другую сторону; цель-фронтир ведущего занята через
claimed_targets. Поводок: ведущий — LEASH от ближайшего ведомого, второй — LEASH_FAR.

Эвакуирующиеся (решение планировщика) не разведывают и не держат поводок. Эвакуант на краю
слоя идёт мостиком по известным клеткам к выходу (слабый — по BRIDGE_STEP_CAP непроверенных
за ход), а если их нет — за разведчиком (живой test-17).

Самостоятельные (SOLO): колонна не держит мышь, которой не за кем идти. Ведомый становится SOLO,
если до ведущего по известным клеткам дальше FAR_FOLLOWER_DIST (и по манхэттену дальше
2*LEASH), или он простоял FOLLOWER_IDLE_TURNS ходов дальше 2*LEASH от ведущего (слой не ведёт),
или это эвакуант, простоявший EVAC_IDLE_TURNS ходов (слой и мостик к выходу не ведут, живой
test-19), или разведчика нет вовсе (все эвакуируются). SOLO ходит обычной логикой планировщика
(лут/выход/разведка с бюджетом риска hp_policy.unverified_budget, туман не запрещён) и не держит
поводок; возвращается в колонну, когда до ведущего снова <= LEASH (эвакуант — не возвращается). Живой test-18 (ходы 760-830): 31c1 и 112f стояли
ведомыми в 60+ клетках от разведчика десятки ходов, разведчик ждал их на поводке.
Отряд из 2 мышей — оба разведчики (если могут), без ведомых: расходятся, поводка нет.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from .hp_policy import HATCH_DMG, is_retreat
    from .traps import REACTIVATE_AFTER
except ImportError:  # запуск модулем без пакета (тесты)
    from hp_policy import HATCH_DMG, is_retreat  # type: ignore[no-redef]
    from traps import REACTIVATE_AFTER  # type: ignore[no-redef]

Vec2 = Tuple[int, int]

FULL_HP = 100
SCOUTS_TWO_MIN = 2            # с этого размера отряда (живых мышей) — 2 разведчика (было 3: при 2 мышах
                              # «ведомый» отставал далеко и стоял, живой test-18)
SCOUT_DROP_COINS = 2          # разведчик с таким числом монет становится ведомым (и не назначается)
DIVERGE_PEN = 2.0             # штраф второму разведчику за клетку рядом с путём/следом ведущего
DIVERGE_RADIUS = 3            # радиус (манхэттен) этой зоны
SECOND_SCOUT_EXPANSIONS = 2000  # предел A* к выходу для второго разведчика (время хода)
FOLLOWER_KNOWN_COST = 4.0     # цена видимой, но непроверенной клетки для ведомого (A*)
FOLLOWER_LOOT_RADIUS = 10     # дальность (шаги по слою) за лутом для ведомого
FOLLOWER_EVAC_LOOT_RADIUS = 4 # то же при эвакуации
ANCHOR_EXIT_WEIGHT = 0.3      # притяжение цели ведомого к выходу (в доле от притяжения к разведчику)
MAX_EXPANSIONS = 5000         # предел Дейкстры по слою на одну мышь
DANGER_PEN = 5.0              # штраф клетки (рельса шара и т.п.), с которого ведомый сходит со слоя на 1 шаг
LEASH = 10                    # разведчик заканчивает ход не дальше LEASH шагов (BFS по известным клеткам) от ближайшего ведомого
LEASH_SEARCH = 2 * LEASH      # глубина BFS от ведомых; дальше — «за поводком»
LEASH_FAR = 2 * LEASH        # поводок второго (не ведущего) разведчика
LEASH_STALL_TURNS = 4         # разведчик удержан столько ходов, а разрыв не сокращается -> поводок снимается
FOLLOWER_CATCHUP_LOOT_RADIUS = 4  # радиус лута ведомого, пока разведчик дальше LEASH/2 (догоняем; было 2 —
                                  # test-21: 16 кадров «мешок в 4 клетках, ведомый догоняет»)
BRIDGE_MAX_UNVERIFIED = 6     # застрявший ведомый проходит до стольких непроверенных известных клеток к слою ближе к разведчику
BRIDGE_STEP_CAP = 2           # за ход ведомый проходит по мостику не больше стольких непроверенных клеток (1..3)
BRIDGE_UNVERIFIED_COST = 4.0  # доп. цена непроверенной клетки в мостике (слой предпочтительнее)
FAR_FOLLOWER_DIST = 40        # ведомый дальше стольких шагов (BFS по известным клеткам) от ведущего — SOLO
FOLLOWER_IDLE_TURNS = 4       # ведомый простоял столько ходов дальше 2*LEASH от ведущего — SOLO
EVAC_IDLE_TURNS = 2           # эвакуант простоял столько ходов (на любом расстоянии) — SOLO до конца эвакуации
# Мешки: сервер отдаёт содержимое нулями (скрыто). По логам test-14..22 (обе стратегии): 27 заходов
# на мешок — 21 монета (9 мешков с монетами, 1-4 шт.) и 18 предметов. Мешок без видимого содержимого
# стоит ~1 монету (+ шанс предмета). Монет на земле в test-20..22 почти нет (0-4 за раунд против 38 в
# test-19), мешков 7-19: игнор «пустых» мешков = почти ноль монет.
HIDDEN_BAG_COIN_VALUE = 30.0  # ожидание монет скрытого мешка (= 1 монета в шкале _loot_value)
HIDDEN_BAG_GEAR_VALUE = 8.0   # ожидание предмета, если у мыши не полный комплект
BAG_TRIED_TTL = 200           # ходов не берём мешок, на котором уже стояла мышь с местом в кармане
FOLLOWER_LOOT_OFF_LAYER = 3   # ведомый сходит за лутом до стольких известных непроверенных клеток от слоя
FOLLOWER_LOOT_OFF_LAYER_WEAK = 1  # то же, если следующий люк его убьёт

SCOUT = "SCOUT"
FOLLOWER = "FOLLOWER"
SOLO = "SOLO"


@dataclass
class ColumnPlan:
    scouts: List[str] = field(default_factory=list)
    followers: Set[str] = field(default_factory=set)
    positions: Dict[str, Vec2] = field(default_factory=dict)
    evacuating: Set[str] = field(default_factory=set)  # несут монеты к выходу: не разведчики, не якоря поводка
    solo: Set[str] = field(default_factory=set)  # самостоятельные: не ведомые, не якоря поводка
    turn_no: int = 0  # ход планирования (активность телепортов для ведомых)

    def anchor(self) -> Optional[Vec2]:
        for sid in self.scouts:
            if sid in self.positions:
                return self.positions[sid]
        return None


def _pt(raw: Any) -> Optional[Vec2]:
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        return (int(raw[0]), int(raw[1]))
    return None


def _manhattan(a: Vec2, b: Vec2) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _eq(m: Dict[str, Any]) -> Dict[str, Any]:
    eq = m.get("equipment")
    return eq if isinstance(eq, dict) else {}


def _pocket(m: Dict[str, Any]) -> Tuple[int, int]:
    p = m.get("pocket") or {}
    if isinstance(p, dict):
        return int(p.get("coins", 0) or 0), int(p.get("cheese", 0) or 0)
    return 0, 0


def _hp(m: Dict[str, Any]) -> int:
    return int(m.get("hp", FULL_HP) or 0)


def safe_layer(memory: Any) -> Set[Vec2]:
    """Безопасный слой: override от C (traps.safe_cells), иначе verified_safe."""
    override = getattr(memory, "safe_layer_override", None)
    return override if override is not None else memory.verified_safe


def can_scout(m: Dict[str, Any]) -> bool:
    return _can_scout(m)


def _can_scout(m: Dict[str, Any]) -> bool:
    """Может разведывать: живой, без полного кармана монет, hp_policy не запрещает туман."""
    return _hp(m) > 0 and _pocket(m)[0] < SCOUT_DROP_COINS and not is_retreat(m)


def _scout_key(m: Dict[str, Any], exit_pos: Vec2) -> Tuple[Any, ...]:
    """«Расходные» первыми: без монет, меньше HP; затем кепка, сыр, ботинки, ближе к выходу."""
    coins, cheese = _pocket(m)
    eq = _eq(m)
    pos = _pt(m.get("position")) or exit_pos
    return (
        coins,
        _hp(m),
        0 if int(eq.get("cap", 0) or 0) > 0 else 1,
        0 if cheese > 0 else 1,
        0 if int(eq.get("boots", 0) or 0) > 0 else 1,
        _manhattan(pos, exit_pos),
        str(m.get("id", "")),
    )


def plan_turn(
    mice: List[Dict[str, Any]], memory: Any, turn_no: int, evacuating: Optional[Set[str]] = None
) -> ColumnPlan:
    """Выбирает разведчиков на ход; остальные — ведомые. plan.scouts[0] — ведущий (якорь колонны).
    evacuating — id мышей с решением об эвакуации (планировщик): разведчиками не назначаются."""
    plan = ColumnPlan(turn_no=turn_no, evacuating=set(evacuating or ()))
    by_id: Dict[str, Dict[str, Any]] = {}
    for m in mice:
        mid = str(m.get("id", ""))
        pos = _pt(m.get("position"))
        if mid and pos is not None and _hp(m) > 0:
            by_id[mid] = m
            plan.positions[mid] = pos
    st = getattr(memory, "column_state", None)
    rid = getattr(memory, "round_id", "")
    gen = getattr(memory, "generation", 1)
    if not isinstance(st, dict) or st.get("round") != rid or st.get("gen") != gen:
        st = {"round": rid, "gen": gen, "scouts": {}}
    memory.column_state = st
    if not by_id:
        st["scouts"] = {}
        return plan

    n_scouts = 2 if len(by_id) >= SCOUTS_TWO_MIN else 1
    # Липкие: урон роль не снимает (иначе расходные мыши с низким HP менялись бы каждый ход)
    kept: Dict[str, int] = {}
    for sid in st["scouts"]:
        m = by_id.get(sid)
        if m is not None and _can_scout(m) and sid not in plan.evacuating and len(kept) < n_scouts:
            kept[sid] = _hp(m)
    exit_pos = getattr(memory, "exit_pos", (0, 0))
    pool = sorted(
        (m for mid, m in by_id.items() if mid not in kept and mid not in plan.evacuating and _can_scout(m)),
        key=lambda m: _scout_key(m, exit_pos),
    )
    if not kept and not pool:
        # Разведывать некому (монеты / RETREAT / эвакуация): без разведчика отряд стоит (живой test-12).
        # Берём одного: способного ходить в туман, затем наименее нагруженного и здорового (при RETREAT
        # hp_policy отпустит его в туман после RETREAT_STUCK_RELEASE ходов на месте). Липко: прошлый
        # запасной остаётся (живой test-18, 770-830: все hp 50 — роль скакала 112f/6b6a каждые ~8 ходов,
        # потому что в ключе сортировки — расстояние до выхода, и никто не разведывал связно).
        # Эвакуант (в т.ч. с полным карманом) запасным не бывает (живой test-19: 21f6 с 5/5 монет
        # 200 ходов «разведывал» закрытую комнату у выхода); все эвакуируются — разведчика нет.
        prev = [sid for sid in st["scouts"] if sid in by_id and sid not in plan.evacuating]
        pool = [by_id[prev[0]]] if prev else sorted(
            (m for mid, m in by_id.items() if mid not in plan.evacuating),
            key=lambda m: (is_retreat(m), _pocket(m)[0], -_hp(m), _scout_key(m, exit_pos)),
        )[:1]
    for m in pool:
        if len(kept) >= n_scouts:
            break
        kept[str(m["id"])] = _hp(m)
    st["scouts"] = kept
    plan.scouts = list(kept)
    plan.followers = {mid for mid in by_id if mid not in kept}
    _split_solo(plan, st, memory)
    return plan


def _known_dist(memory: Any, start: Vec2, goal: Vec2, limit: int) -> int:
    """Шагов от start до goal по известным проходимым клеткам (BFS, глубина <= limit); limit+1 — дальше."""
    if start == goal:
        return 0
    if _manhattan(start, goal) > limit:
        return limit + 1
    walls, traps, cells = memory.walls, memory.known_traps, memory.cells
    if not cells:  # карта неизвестна (тесты/старт) — судим по манхэттену
        return _manhattan(start, goal)
    seen = {start}
    frontier = [start]
    for d in range(1, limit + 1):
        nxt: List[Vec2] = []
        for cur in frontier:
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (cur[0] + dx, cur[1] + dy)
                if nb == goal:
                    return d
                if nb in seen or nb in walls or nb in traps or nb not in cells:
                    continue
                seen.add(nb)
                nxt.append(nb)
        if not nxt:
            break
        frontier = nxt
    return limit + 1


def _split_solo(plan: ColumnPlan, st: Dict[str, Any], memory: Any) -> None:
    """Ведомые, которым не за кем идти, — SOLO (см. docstring модуля). Липко до сближения <= LEASH."""
    solo_prev: Dict[str, bool] = st.get("solo") or {}
    idle: Dict[str, int] = st.setdefault("idle", {})
    last: Dict[str, Vec2] = st.setdefault("last_pos", {})
    anchor = plan.anchor()
    solo: Dict[str, bool] = {}
    for fid in sorted(plan.followers):
        pos = plan.positions[fid]
        idle[fid] = idle.get(fid, 0) + 1 if last.get(fid) == pos else 0
        last[fid] = pos
        if anchor is None:
            if fid in plan.evacuating:  # разведчика нет: слой к выходу растить некому — идёт сам
                solo[fid] = True
            continue
        if fid in solo_prev:
            # эвакуант назад в колонну не возвращается: ему к выходу, а не за разведчиком
            if fid in plan.evacuating or _known_dist(memory, pos, anchor, LEASH) > LEASH:
                solo[fid] = True
            continue
        # Эвакуант идёт к выходу, а не за разведчиком: «далеко» для него не довод, простой — довод
        # Рядом (<= 2*LEASH по манхэттену) за разрывом в знании работают мостик/телепорт follower_path
        far = (
            fid not in plan.evacuating
            and _manhattan(pos, anchor) > 2 * LEASH
            and _known_dist(memory, pos, anchor, FAR_FOLLOWER_DIST) > FAR_FOLLOWER_DIST
        )
        # Ближе 2*LEASH стоять — нормально (разведчик сам ждёт/лечится, мостик ищет follower_path)
        stalled = idle[fid] >= FOLLOWER_IDLE_TURNS and _manhattan(pos, anchor) > 2 * LEASH
        # Эвакуант стоит — слой/мостик к выходу не ведут (живой test-19: 21f6/5ef9 с 4 монетами и hp 100
        # стояли у тумана в 40-60 клетках от выхода): идёт сам, в туман — с бюджетом риска hp_policy
        stalled = stalled or (fid in plan.evacuating and idle[fid] >= EVAC_IDLE_TURNS)
        if far or stalled:
            solo[fid] = True
            idle[fid] = 0
    st["solo"] = solo
    plan.solo = set(solo)
    plan.followers -= plan.solo


def is_second_scout(plan: Optional[ColumnPlan], mid: str) -> bool:
    return plan is not None and mid in plan.scouts[1:]


def diverge_penalties(
    plan: Optional[ColumnPlan],
    mid: str,
    penalties: Dict[Vec2, float],
    scout_paths: Dict[str, List[Vec2]],
    memory: Any,
) -> None:
    """Второй разведчик не идёт тем же путём, что ведущий: штраф DIVERGE_PEN клеткам в радиусе
    DIVERGE_RADIUS от позиции, следа (recent_trail) и запланированного пути ведущего; обход кольца —
    в другую сторону. Ведущий (scouts[0]) планирует первым и штрафов не получает."""
    if not is_second_scout(plan, mid):
        return None
    lead = plan.scouts[0]
    src: Set[Vec2] = set(scout_paths.get(lead) or ())
    src.update(getattr(memory, "recent_trail", {}).get(lead) or ())
    if lead in plan.positions:
        src.add(plan.positions[lead])
    own = plan.positions.get(mid)
    zone: Set[Vec2] = set()
    r = DIVERGE_RADIUS
    for cx, cy in src:
        for dx in range(-r, r + 1):
            rest = r - abs(dx)
            for dy in range(-rest, rest + 1):
                zone.add((cx + dx, cy + dy))
    zone.discard(own)
    for c in zone:
        penalties[c] = penalties.get(c, 0.0) + DIVERGE_PEN
    signs = getattr(memory, "mouse_orbit_sign", None)
    if isinstance(signs, dict):
        signs[mid] = -signs.get(lead, 1)
    return None


def order(plan: Optional[ColumnPlan], ordered: List[Dict[str, Any]], memory: Any) -> List[Dict[str, Any]]:
    """Стабильный порядок планирования: разведчики, затем ведомые от головы колонны к хвосту."""
    if plan is None:
        return ordered
    anchor = plan.anchor() or getattr(memory, "exit_pos", (0, 0))
    rank = {sid: i for i, sid in enumerate(plan.scouts)}

    def key(m: Dict[str, Any]) -> Tuple[Any, ...]:
        mid = str(m.get("id", ""))
        if mid in rank:
            return (0, rank[mid], 0, mid)
        if mid in plan.solo:
            return (0, len(rank), 0, mid)
        pos = _pt(m.get("position")) or anchor
        return (1, 0, _manhattan(pos, anchor), mid)

    return sorted(ordered, key=key)


def role_of(plan: Optional[ColumnPlan], mid: str) -> Optional[str]:
    if plan is None:
        return None
    if mid in plan.scouts:
        return SCOUT
    if mid in plan.followers:
        return FOLLOWER
    if mid in plan.solo:
        return SOLO
    return None


def adjust_costs(plan: Any, mouse: Dict[str, Any], costs: Any, memory: Any) -> None:
    """Ведомым: туман запрещён, непроверенные клетки дорогие. Разведчику и SOLO туман не запрещаем
    даже в RETREAT (запасной разведчик отряда, где все hp <= 50): риск режет бюджет непроверенных
    клеток hp_policy.unverified_budget, а запрет тумана гасил фронтир — A* к выходу тянул в угол
    комнаты и мышь качалась между двумя клетками (живой test-18, 6b6a, ходы 819-835)."""
    role = role_of(plan, str(mouse.get("id", "")))
    if role in (SCOUT, SOLO):
        costs.forbid_fog = False
        return None
    if role != FOLLOWER:
        return None
    costs.forbid_fog = True
    costs.known = max(costs.known, FOLLOWER_KNOWN_COST)
    return None


def _leash_anchors(plan: ColumnPlan) -> Set[str]:
    """Ведомые, к которым привязан поводок: эвакуирующиеся не в счёт (живой test-17: разведчик часами
    кружил вокруг застрявшего на краю слоя эвакуанта вместо того, чтобы растить слой к выходу)."""
    return plan.followers - plan.evacuating


def _leash_dist(plan: ColumnPlan, mid: str, extra: List[Vec2], memory: Any, depth: int = LEASH_SEARCH) -> Dict[Vec2, int]:
    """Многоисточниковая BFS от ведомых по известным проходимым клеткам (+ клетки пути разведчика,
    т.к. он может шагнуть в туман), глубина <= depth. Manhattan не годится: в лабиринте
    за стеной «рядом» может быть 40 шагов обхода; BFS ограничена ~2*20^2 клетками — дёшево."""
    walls, traps, cells = memory.walls, memory.known_traps, memory.cells
    extra_set = set(extra)
    dist: Dict[Vec2, int] = {}
    q: List[Vec2] = []
    for fid in _leash_anchors(plan):
        p = plan.positions.get(fid)
        if p is not None and p not in dist:
            dist[p] = 0
            q.append(p)
    i = 0
    while i < len(q):
        cur = q[i]
        i += 1
        d = dist[cur]
        if d >= depth:
            continue
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (cur[0] + dx, cur[1] + dy)
            if nb in dist or nb in walls or nb in traps or (nb not in cells and nb not in extra_set):
                continue
            dist[nb] = d + 1
            q.append(nb)
    return dist


def leash_trim(plan: Optional[ColumnPlan], mid: str, step_path: List[Vec2], memory: Any) -> List[Vec2]:
    """Поводок разведчика: ход заканчивается не дальше LEASH (второй разведчик — LEASH_FAR)
    от ближайшего ведомого (не эвакуирующегося).

    Путь обрезается до последней клетки в пределах поводка; если разведчик уже за поводком —
    ждёт ([]). Нет ведомых / не разведчик -> путь без изменений. Если разведчика держат
    LEASH_STALL_TURNS ходов, а разрыв не сокращается (ведомые не могут подойти), поводок снимается
    до тех пор, пока разрыв снова не станет <= LEASH.
    """
    if plan is not None and not _leash_anchors(plan):
        st0 = getattr(memory, "column_state", None)
        if isinstance(st0, dict):
            st0.get("leash", {}).pop(mid, None)  # ведомых нет — счётчик удержания не висит (детектор тупиков)
    if plan is None or mid not in plan.scouts or not _leash_anchors(plan) or not step_path:
        return step_path
    pos = plan.positions.get(mid)
    if pos is None:
        return step_path
    limit = LEASH if mid == plan.scouts[0] else LEASH_FAR
    dist = _leash_dist(plan, mid, step_path, memory, 2 * limit)
    far = 2 * limit + 1
    cur_gap = dist.get(pos, far)
    st = getattr(memory, "column_state", None)
    leash = st.setdefault("leash", {}) if isinstance(st, dict) else {}
    rec = leash.get(mid) or {"held": 0, "gap": far}
    keep = 0
    for i, cell in enumerate(step_path):
        if dist.get(cell, far) <= limit:
            keep = i + 1
    # best — наименьший разрыв за текущее удержание. Сравниваем с ним, а не с прошлым ходом: ведомый,
    # мечущийся туда-обратно (живой test-21, 519+: качели у рельса шара), иначе обнулял счётчик каждые
    # 2-3 хода, и разведчик стоял вечно.
    best = rec.get("best", rec["gap"])
    if keep == len(step_path):
        rec = {"held": 0, "gap": cur_gap, "best": cur_gap}
    elif rec["held"] >= LEASH_STALL_TURNS and cur_gap >= best:
        # Ведомые не подтягиваются — не держим отряд на месте. Считаем по факту обрезки, а не по
        # cur_gap <= LEASH: иначе разведчик ровно на границе поводка (живой test-16, gap=10) ждёт вечно.
        leash[mid] = rec
        return step_path
    else:
        approached = cur_gap < best  # реальное сближение — новый минимум разрыва
        rec = {"held": 0 if approached else rec["held"] + 1, "gap": cur_gap, "best": min(best, cur_gap)}
        # Ожидание на поводке — не застревание: не даём детектору пометить цель проваленной
        getattr(memory, "stuck_turns", {}).pop(mid, None)
        trail = getattr(memory, "recent_trail", {}).get(mid)
        if trail is not None:
            trail.clear()
    leash[mid] = rec
    return step_path[:keep]


_BAG_KEYS = ("coins", "cheese", "boots", "belt", "armor", "cap")


def is_hidden_bag(raw: Any) -> bool:
    """Мешок без видимого содержимого (сервер шлёт нули) — содержимое скрыто, а не пусто."""
    raw = raw if isinstance(raw, dict) else {}
    return not any(int(raw.get(k, 0) or 0) > 0 for k in _BAG_KEYS)


def _bag_tried(memory: Any) -> Dict[str, Any]:
    rid = getattr(memory, "round_id", "")
    st = getattr(memory, "bag_tried_state", None)
    if not isinstance(st, dict) or st.get("round") != rid:
        st = {"round": rid, "turn": 0, "cells": {}}
        memory.bag_tried_state = st
    return st


def note_bag_visits(memory: Any, mice: List[Dict[str, Any]], turn_no: int) -> None:
    """Мышь с местом в кармане стоит на мешке, а мешок всё ещё виден — взять из него нечего
    (подбор в конце пути уже сработал): мешок «проверен», BAG_TRIED_TTL ходов не цель (без качелей)."""
    st = _bag_tried(memory)
    st["turn"] = turn_no
    equipment = getattr(memory, "equipment", {}) or {}
    for m in mice:
        p = _pt(m.get("position"))
        item = equipment.get(p) if p is not None else None
        if item is None or item[0] != "bags":
            continue
        coins, _ = _pocket(m)
        cap = 7 if int(_eq(m).get("belt", 0) or 0) > 0 else 5
        if coins < cap:
            st["cells"][p] = turn_no


def hidden_bag_value(cell: Vec2, mouse: Dict[str, Any], memory: Any) -> float:
    """Ожидаемая ценность скрытого мешка для мыши (0 — не мешок / содержимое видно / проверен / карман полон)."""
    item = (getattr(memory, "equipment", {}) or {}).get(cell)
    if item is None or item[0] != "bags" or not is_hidden_bag(item[1]):
        return 0.0
    st = _bag_tried(memory)
    tried = st["cells"].get(cell)
    if tried is not None and st["turn"] - tried < BAG_TRIED_TTL:
        return 0.0
    coins, _ = _pocket(mouse)
    eq = _eq(mouse)
    if coins >= (7 if int(eq.get("belt", 0) or 0) > 0 else 5):
        return 0.0
    val = HIDDEN_BAG_COIN_VALUE
    if any(int(eq.get(k, 0) or 0) <= 0 for k in ("boots", "cap", "armor", "belt")):
        val += HIDDEN_BAG_GEAR_VALUE
    return val


def _loot_value(cell: Vec2, mouse: Dict[str, Any], memory: Any) -> float:
    coins, cheese = _pocket(mouse)
    eq = _eq(mouse)
    belt = 2 if int(eq.get("belt", 0) or 0) > 0 else 0
    coin_cap, cheese_cap = 5 + belt, 2 + belt
    val = hidden_bag_value(cell, mouse, memory)
    if coins < coin_cap and cell in memory.coins:
        val += 30.0 * max(1, int(memory.coins[cell] or 1))
    if cheese < cheese_cap and cell in memory.cheese:
        val += 42.0 if (_hp(mouse) <= 75 and cheese == 0) else (18.0 if cheese == 0 else 5.0)
    item = memory.equipment.get(cell)
    if item is not None:
        kind, raw = item
        if kind == "bags":
            if coins < coin_cap and int(raw.get("coins", 0) or 0) > 0:
                val += 30.0 * int(raw.get("coins", 0) or 0)
            if cheese < cheese_cap and int(raw.get("cheese", 0) or 0) > 0:
                val += 10.0
            for k in ("boots", "cap", "armor", "belt"):
                if int(raw.get(k, 0) or 0) > 0 and int(eq.get(k, 0) or 0) <= 0:
                    val += 15.0
        else:
            sing = {"boots": "boots", "belts": "belt", "armors": "armor", "caps": "cap"}.get(kind)
            if sing and int(eq.get(sing, 0) or 0) <= 0:
                val += 24.0 if sing in ("boots", "cap") else 14.0
    return val


def _off_layer_tail(
    cell: Vec2, reached: Set[Vec2], steps: Dict[Vec2, int], off: int, memory: Any, hard_avoid: Set[Vec2], penalties: Dict[Vec2, float]
) -> Optional[List[Vec2]]:
    """Кратчайший хвост [клетка слоя из reached, ..., cell] по известным клеткам (без тумана, стен,
    ловушек, опасных клеток), не больше off клеток вне слоя; None — нет. steps — шаги до клеток слоя."""
    walls, traps, cells = memory.walls, memory.known_traps, memory.cells

    def ok(c: Vec2) -> bool:
        return c in cells and c not in walls and c not in traps and c not in hard_avoid and penalties.get(c, 0.0) < DANGER_PEN

    if not ok(cell):
        return None
    parent: Dict[Vec2, Optional[Vec2]] = {cell: None}
    frontier = [cell]
    for _ in range(off):
        nxt: List[Vec2] = []
        hits: List[Tuple[Vec2, Vec2]] = []
        for cur in frontier:
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (cur[0] + dx, cur[1] + dy)
                if nb in reached:
                    hits.append((nb, cur))
                elif nb not in parent and ok(nb):
                    parent[nb] = cur
                    nxt.append(nb)
        if hits:
            start, first = min(hits, key=lambda h: (steps[h[0]], h))
            out = [start]
            c: Optional[Vec2] = first
            while c is not None:
                out.append(c)
                c = parent[c]
            return out
        frontier = nxt
    return None


@dataclass
class LayerReach:
    """Дейкстра от мыши по безопасному слою."""
    pos: Vec2
    dist: Dict[Vec2, float]
    steps: Dict[Vec2, int]
    parent: Dict[Vec2, Optional[Vec2]]
    loot_edges: Dict[Vec2, Vec2]  # непроверенная известная клетка -> соседняя клетка слоя
    done: Set[Vec2]

    def path_to(self, target: Vec2) -> List[Vec2]:
        out: List[Vec2] = []
        cur: Optional[Vec2] = target
        while cur is not None and cur != self.pos:
            out.append(cur)
            cur = self.parent.get(cur)
        out.reverse()
        return out


def layer_search(
    pos: Vec2, layer: Set[Vec2], own: Set[Vec2], memory: Any, hard_avoid: Set[Vec2], penalties: Dict[Vec2, float]
) -> LayerReach:
    walls = memory.walls
    traps = memory.known_traps
    dist: Dict[Vec2, float] = {pos: 0.0}
    steps: Dict[Vec2, int] = {pos: 0}
    parent: Dict[Vec2, Optional[Vec2]] = {pos: None}
    heap: List[Tuple[float, Vec2]] = [(0.0, pos)]
    loot_edges: Dict[Vec2, Vec2] = {}
    done: Set[Vec2] = set()
    while heap and len(done) < MAX_EXPANSIONS:
        d, cur = heapq.heappop(heap)
        if cur in done:
            continue
        done.add(cur)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (cur[0] + dx, cur[1] + dy)
            if nb in walls or nb in hard_avoid or nb in traps:
                continue
            if nb not in layer and nb not in own:
                if nb in memory.cells and nb not in loot_edges and nb not in dist:
                    loot_edges[nb] = cur
                continue
            nd = d + 1.0 + penalties.get(nb, 0.0)
            if nd < dist.get(nb, float("inf")):
                dist[nb] = nd
                steps[nb] = steps[cur] + 1
                parent[nb] = cur
                heapq.heappush(heap, (nd, nb))
    return LayerReach(pos, dist, steps, parent, loot_edges, done)


def layer_loot(
    mouse: Dict[str, Any], pos: Vec2, lay: LayerReach, memory: Any, hard_avoid: Set[Vec2],
    penalties: Dict[Vec2, float], claimed_targets: Set[Vec2], must_evacuate: bool, catch_up: bool,
) -> Optional[List[Vec2]]:
    """Путь за лутом на слое (или в нескольких клетках от него); None — брать нечего."""
    if not (memory.coins or memory.cheese or memory.equipment):
        return None
    radius = FOLLOWER_EVAC_LOOT_RADIUS if must_evacuate else FOLLOWER_LOOT_RADIUS
    weak = _hp(mouse) <= HATCH_DMG and int(_eq(mouse).get("cap", 0) or 0) <= 0  # следующий люк убьёт
    if must_evacuate and weak and _pocket(mouse)[1] == 0:
        radius = FOLLOWER_LOOT_RADIUS  # раненому эвакуанту сыр важнее спешки
    if catch_up:
        radius = min(radius, FOLLOWER_CATCHUP_LOOT_RADIUS)
    # Лут вне слоя — до off известных непроверенных клеток от него (было: только 1 шаг; мешки и монеты
    # чаще лежат в стороне от пройденной тропы — test-19..22: 41+28+32+8 кадров «ведомый рядом, мешок не взят»)
    off = FOLLOWER_LOOT_OFF_LAYER_WEAK if weak else FOLLOWER_LOOT_OFF_LAYER
    best: Optional[Tuple[float, Vec2, List[Vec2]]] = None
    for cell in set(memory.coins) | set(memory.cheese) | set(memory.equipment):
        if cell == pos or cell in claimed_targets or _manhattan(pos, cell) > radius:
            continue
        val = _loot_value(cell, mouse, memory)
        if val <= 0:
            continue
        if cell in lay.done:
            n = lay.steps[cell]
            tail: Optional[List[Vec2]] = None
        else:
            tail = _off_layer_tail(cell, lay.done, lay.steps, off, memory, hard_avoid, penalties)
            if tail is None:
                continue
            n = lay.steps[tail[0]] + len(tail) - 1
        if n > radius:
            continue
        score = val / (n + 1.0)
        if best is None or score > best[0]:
            best = (score, cell, tail or [])
    if best is None:
        return None
    _, cell, tail = best
    claimed_targets.add(cell)
    if not tail:
        return lay.path_to(cell)
    return [*lay.path_to(tail[0]), *tail[1:]]


def follower_path(
    plan: Optional[ColumnPlan],
    mouse: Dict[str, Any],
    memory: Any,
    hard_avoid: Set[Vec2],
    penalties: Dict[Vec2, float],
    claimed_targets: Set[Vec2],
    must_evacuate: bool,
) -> Optional[List[Vec2]]:
    """Путь ведомого по безопасному слою (None — не ведомый, legacy-логика).

    Приоритет: лут на слое (или в 1 шаге от него) -> выход (при эвакуации) -> к разведчику.
    [] — стоять на месте (цель достигнута / слой не ведёт дальше).
    """
    mid = str(mouse.get("id", ""))
    if role_of(plan, mid) != FOLLOWER:
        return None
    pos = _pt(mouse.get("position"))
    if pos is None:
        return None
    layer = safe_layer(memory)
    own = set(plan.positions.values()) if plan else set()
    lay = layer_search(pos, layer, own, memory, hard_avoid, penalties)
    dist, loot_edges, done, _path_to = lay.dist, lay.loot_edges, lay.done, lay.path_to

    # Разведчик дальше LEASH/2 — догоняем: лут только по пути, без притяжения к выходу
    anchor0 = plan.anchor() if plan else None
    catch_up = not must_evacuate and anchor0 is not None and _manhattan(pos, anchor0) > LEASH // 2

    # 1) Лут
    loot = layer_loot(mouse, pos, lay, memory, hard_avoid, penalties, claimed_targets, must_evacuate, catch_up)
    if loot is not None:
        return loot

    weak = _hp(mouse) <= HATCH_DMG and int(_eq(mouse).get("cap", 0) or 0) <= 0  # следующий люк убьёт
    # 2) Эвакуация — к выходу по слою; 3) иначе — к разведчику (или к выходу, если его нет)
    exit_pos: Vec2 = getattr(memory, "exit_pos", (0, 0))
    exit_cells = getattr(memory, "exit_cells", set()) or set()
    anchor = None if must_evacuate else anchor0
    exit_w = 0.0 if catch_up else ANCHOR_EXIT_WEIGHT

    def score(cell: Vec2) -> Tuple[float, float]:
        end_pen = penalties.get(cell, 0.0)
        if anchor is None:
            in_exit = 0 if cell in exit_cells else 1
            return (in_exit * 1e6 + _manhattan(cell, exit_pos) + end_pen, dist[cell])
        return (
            _manhattan(cell, anchor) + exit_w * _manhattan(cell, exit_pos) + end_pen,
            dist[cell],
        )

    target = min(done, key=score)
    if anchor is None and target not in exit_cells:
        # Эвакуант, слой не доходит до выхода (живой test-17: стоял на краю слоя ~100 ходов, пока не убили).
        # Мостик к выходу по известным клеткам (цель — и непроверенная клетка ближе к выходу); слабый
        # (следующий люк убьёт) — по BRIDGE_STEP_CAP непроверенных за ход, крепкий — в обычном темпе.
        # Решение не зависит от места на слое — нет качелей «к краю слоя / за разведчиком».
        bridge = _unstuck_path(
            plan, pos, exit_pos, _manhattan(target, exit_pos), done, layer, own, memory, hard_avoid, penalties,
            known_goals=True, capped=weak,
        )
        if bridge:
            return bridge
        if anchor0 is not None:
            # Известных клеток к выходу нет — идём за разведчиком, он растит слой (поводок нас не ждёт)
            anchor, exit_w = anchor0, ANCHOR_EXIT_WEIGHT
            target = min(done, key=score)
    if penalties.get(target, 0.0) >= DANGER_PEN:
        # На слое негде встать вне опасности (рельса шара) — шаг на соседнюю известную клетку
        escapes = [c for c, e in loot_edges.items() if e == pos and penalties.get(c, 0.0) < DANGER_PEN]
        if escapes:
            return [min(escapes, key=lambda c: (penalties.get(c, 0.0), _manhattan(c, exit_pos)))]
    # Слой не ведёт к разведчику (живой test-16: разведчик ушёл телепортом, ведомые стояли ~170 ходов)
    if anchor is not None and _manhattan(target, anchor) > LEASH // 2 and (
        target == pos or _manhattan(target, anchor) > LEASH
    ):
        unstuck = _unstuck_path(
            plan, pos, anchor, _manhattan(target, anchor), done, layer, own, memory, hard_avoid, penalties
        )
        if unstuck:
            return unstuck
    if target == pos:
        return []
    return _path_to(target)


def _unstuck_path(
    plan: Any,
    pos: Vec2,
    anchor: Vec2,
    best_d: int,
    reached: Set[Vec2],
    layer: Set[Vec2],
    own: Set[Vec2],
    memory: Any,
    hard_avoid: Set[Vec2],
    penalties: Dict[Vec2, float],
    known_goals: bool = False,
    capped: bool = True,
) -> List[Vec2]:
    """Застрявший ведомый: 1) мостик — по известным клеткам (не больше BRIDGE_MAX_UNVERIFIED
    непроверенных, без тумана/стен/ловушек) к клетке слоя ближе к разведчику, чем best_d;
    reached — клетки, уже достижимые по слою (их не берём: иначе качели между целями).
    known_goals — целью может быть и непроверенная известная клетка (эвакуация к выходу);
    capped — не больше BRIDGE_STEP_CAP непроверенных клеток за ход (False — режет только скорость).
    2) иначе — на активный телепорт, если его известные исходы (или он сам) ближе к разведчику.
    [] — ничего не нашлось."""
    walls, traps, cells = memory.walls, memory.known_traps, memory.cells
    turn_no = getattr(plan, "turn_no", 0)
    active_tp = {
        c for c, trig in getattr(memory, "known_teleports", {}).items() if turn_no >= trig + REACTIVATE_AFTER
    }
    dist: Dict[Vec2, float] = {pos: 0.0}
    unv: Dict[Vec2, int] = {pos: 0}
    parent: Dict[Vec2, Optional[Vec2]] = {pos: None}
    heap: List[Tuple[float, Vec2]] = [(0.0, pos)]
    tp_edges: Dict[Vec2, Vec2] = {}  # активный телепорт -> клетка, с которой на него шагаем
    done: Set[Vec2] = set()
    while heap and len(done) < MAX_EXPANSIONS:
        d, cur = heapq.heappop(heap)
        if cur in done:
            continue
        done.add(cur)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = (cur[0] + dx, cur[1] + dy)
            if nb in active_tp:
                tp_edges.setdefault(nb, cur)
                continue
            if nb in walls or nb in hard_avoid or nb in traps:
                continue
            safe = nb in layer or nb in own
            if not safe and nb not in cells:
                continue  # туман
            u = unv[cur] + (0 if safe else 1)
            if u > BRIDGE_MAX_UNVERIFIED:
                continue
            nd = d + 1.0 + (0.0 if safe else BRIDGE_UNVERIFIED_COST) + penalties.get(nb, 0.0)
            if nd < dist.get(nb, float("inf")):
                dist[nb] = nd
                unv[nb] = u
                parent[nb] = cur
                heapq.heappush(heap, (nd, nb))

    def _path_to(target: Vec2) -> List[Vec2]:
        out: List[Vec2] = []
        cur: Optional[Vec2] = target
        while cur is not None and cur != pos:
            out.append(cur)
            cur = parent.get(cur)
        out.reverse()
        return out

    # 1) Мостик: конец пути — клетка слоя (при known_goals и непроверенная), не на своей мыши
    goals = [
        c for c in done
        if (known_goals or c in layer) and c not in own and c not in reached and _manhattan(c, anchor) < best_d
    ]
    if goals:
        path = _path_to(min(goals, key=lambda c: (_manhattan(c, anchor), dist[c])))
        # Осторожно: не больше BRIDGE_STEP_CAP непроверенных клеток за ход (пройденные станут слоем)
        n_unv = 0
        for i, c in enumerate(path):
            if c not in layer and c not in own:
                n_unv += 1
                if capped and n_unv >= BRIDGE_STEP_CAP:
                    return path[: i + 1]
        return path

    # 2) Телепорт: исход случайный — берём средний по известным исходам
    here = _manhattan(pos, anchor)
    best_tp: Optional[Tuple[float, float, Vec2]] = None
    for tp, edge in tp_edges.items():
        outs = getattr(memory, "teleport_outcomes", {}).get(tp) or [tp]
        exp = sum(_manhattan(o, anchor) for o in outs) / len(outs)
        if exp < here and (best_tp is None or (exp, dist[edge]) < best_tp[:2]):
            best_tp = (exp, dist[edge], tp)
    if best_tp is not None:
        tp = best_tp[2]
        return [*_path_to(tp_edges[tp]), tp]
    return []
