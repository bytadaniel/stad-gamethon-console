"""B. Шары: рельсы, трекинг, прогноз с отскоком (флаг FLAGS.ball_rails).

danger() возвращает None для legacy-поведения (_ball_danger_zones в planner).

Модель движения (измерена по реплеям test-2..6, 268 пар соседних ходов):
  * скорость 6 клеток/ход (а не 4 из правил), по прямой вдоль оси `facing`;
  * у стены шар "складывается": остаток хода идёт обратно (displacement 0/2/4
    в гистограмме — это отскоки), `facing` в ответе = направление следующего шага;
  * движение детерминированное и периодическое на отрезке стена-стена
    (период 2*(L-1) шагов): по одному наблюдению фаза предсказывается и через
    60+ ходов, если оба конца отрезка известны;
  * `active` на движение не влияет (неактивные шары тоже катятся);
  * шар отскакивает от мыши (своей/чужой), с которой столкнулся;
  * шар есть в traps[] тогда и только тогда, когда его клетка видна (cells).
Столкновение = любое пересечение пути мыши и отрезка, который шар проходит за ход.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

try:
    from . import config as cfg
    from . import traps
except ImportError:  # pragma: no cover
    import config as cfg  # type: ignore[no-redef]
    import traps  # type: ignore[no-redef]

Vec2 = Tuple[int, int]

SPEED = 6                # клеток за ход (по данным)
LANE_CAP = 64            # максимум клеток, проходимых от шара в каждую сторону
OPEN_EXT = 6             # сколько неизвестных клеток включаем в "открытый" конец рельсы
RAIL_MIN_LEN = 8         # K: длина 1-широкого прямого коридора, считающегося рельсой
HARD_MARGIN_DT = 2       # прогноз по старому наблюдению (dt >= 2) — запас ±1 клетка в hard
P_LOST_NOW = 6.0         # клетки рельсы, куда может докатиться невидимый шар в этот ход (+ no_stop)
P_LOST_NEXT = 2.0        # ... в следующий ход
P_TRACK_LANE = 0.5       # остальные клетки рельсы с отслеживаемым шаром
HIT_DMG = 75             # урон шара
HOT_TURNS = 4            # столько ходов после удара рельса рядом с местом удара — hard, а не штраф
GUESS_TTL = 30           # предполагаемая по удару рельса забывается, если шар на ней так и не увидели
P_INFERRED = 1.0         # геометрически выведенная рельса (шар не видели)


def _pt(raw: Any) -> Optional[Vec2]:
    if isinstance(raw, dict):
        raw = raw.get("position") or raw.get("pos")
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        try:
            return int(raw[0]), int(raw[1])
        except (TypeError, ValueError):
            return None
    return None


_FACING: Dict[str, Vec2] = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


@dataclass
class BallDanger:
    hard: set[Vec2] = field(default_factory=set)        # нельзя проходить в этот ход (весь путь)
    soft: set[Vec2] = field(default_factory=set)        # штраф +14 (legacy-смысл)
    penalties: dict[Vec2, float] = field(default_factory=dict)  # доп. штрафы (рельсы и т.п.); заменяют legacy ball_lanes +10
    no_stop: set[Vec2] = field(default_factory=set)     # нельзя заканчивать ход


# ---------------------------------------------------------------- геометрия рельсы

def _cell(axis: int, fixed: int, s: int) -> Vec2:
    return (s, fixed) if axis == 0 else (fixed, s)


@dataclass
class Lane:
    lo: int
    hi: int
    closed: bool  # оба конца упираются в известную стену через известные клетки


def lane_bounds(axis: int, fixed: int, s: int, walls: Set[Vec2], cells: Set[Vec2]) -> Lane:
    """Отрезок прямой через s до стен. Неизвестные клетки включаются (до OPEN_EXT подряд)."""
    ends: List[int] = []
    closed = True
    for side in (-1, 1):
        k = s
        unknown = 0
        side_closed = False
        for _ in range(LANE_CAP):
            c = _cell(axis, fixed, k + side)
            if c in walls:
                side_closed = unknown == 0
                break
            if c not in cells:
                unknown += 1
                if unknown > OPEN_EXT:
                    break
            k += side
        ends.append(k)
        closed = closed and side_closed
    return Lane(ends[0], ends[1], closed)


def _unfold(idx: int, d: int, length: int) -> int:
    period = 2 * (length - 1)
    return idx if d > 0 else (period - idx) % period


def _fold(u: int, length: int) -> Tuple[int, int]:
    """Развёрнутая координата -> (индекс на отрезке, направление следующего шага)."""
    period = 2 * (length - 1)
    u %= period
    if u < length - 1:
        return u, 1
    return period - u, -1


def sweep_indices(idx: int, d: int, length: int, start: int, steps: int) -> List[int]:
    """Индексы клеток, которые шар проходит на шагах [start, start+steps] от (idx, d)."""
    if length <= 1:
        return [0]
    u0 = _unfold(idx, d, length)
    return [_fold(u0 + k, length)[0] for k in range(start, start + steps + 1)]


def simulate(pos: Vec2, d: Vec2, steps: int, walls: Set[Vec2]) -> Tuple[List[Vec2], Vec2]:
    """Пошаговая симуляция (отскок от известных стен; неизвестное = проходимо)."""
    x, y = pos
    dx, dy = d
    out = [(x, y)]
    for _ in range(steps):
        if (x + dx, y + dy) in walls:
            dx, dy = -dx, -dy
            if (x + dx, y + dy) in walls:
                break
        x, y = x + dx, y + dy
        out.append((x, y))
    if (x + dx, y + dy) in walls:
        dx, dy = -dx, -dy
    return out, (dx, dy)


# ---------------------------------------------------------------- трекинг

@dataclass
class Track:
    axis: int
    fixed: int
    s: Optional[int]      # координата вдоль оси при последнем наблюдении (None — позиция неизвестна)
    d: int                # +1/-1 вдоль оси
    t: int                # ход наблюдения
    lane: Lane
    lost: bool = False    # шар есть на рельсе, но где — неизвестно
    hit_t: int = -10 ** 6  # ход, на котором стало известно об ударе шара с этой рельсы
    hit_s: Tuple[int, int] = (0, 0)  # отрезок рельсы, где мышь могла столкнуться с шаром
    guess: bool = False   # рельса предположена по удару, шар на ней не видели

    def refresh_lane(self, walls: Set[Vec2], cells: Set[Vec2]) -> None:
        if self.lane.closed:
            return
        anchor = self.s if self.s is not None else (self.lane.lo + self.lane.hi) // 2
        if _cell(self.axis, self.fixed, anchor) in walls:
            return
        self.lane = lane_bounds(self.axis, self.fixed, anchor, walls, cells)

    def contains(self, axis: int, fixed: int, s: int) -> bool:
        return axis == self.axis and fixed == self.fixed and self.lane.lo - 1 <= s <= self.lane.hi + 1

    def predict(self, turn: int, walls: Set[Vec2]) -> Optional[Tuple[int, int]]:
        """(s, d) шара на ходу turn или None, если позиция неизвестна."""
        if self.lost or self.s is None:
            return None
        dt = turn - self.t
        if dt < 0:
            return None
        if dt == 0:
            return self.s, self.d
        lane = self.lane
        if lane.closed:
            length = lane.hi - lane.lo + 1
            if length <= 1:
                return self.s, self.d
            idx, nd = _fold(_unfold(self.s - lane.lo, self.d, length) + SPEED * dt, length)
            return lane.lo + idx, nd
        if dt == 1:
            vec = (self.d, 0) if self.axis == 0 else (0, self.d)
            cells, nv = simulate(_cell(self.axis, self.fixed, self.s), vec, SPEED, walls)
            end = cells[-1]
            return (end[0] if self.axis == 0 else end[1]), (nv[0] if self.axis == 0 else nv[1])
        return None


class BallTracker:
    """Состояние модуля в пределах раунда (хранится на MapMemory)."""

    def __init__(self, round_id: str) -> None:
        self.round_id = round_id
        self.tracks: List[Track] = []
        # детектор рельс (1-широкие прямые коридоры)
        self.processed: Set[Vec2] = set()
        self.prev_mice: Dict[str, Tuple[Vec2, int, bool]] = {}  # id -> (позиция, hp, есть кепка) прошлого кадра
        self.prev_turn: Optional[int] = None
        self.rails_axis: Tuple[Set[Vec2], Set[Vec2]] = (set(), set())

    # ---- детектор рельс (инкрементальный)
    def _narrow(self, c: Vec2, axis: int, walls: Set[Vec2], cells: Set[Vec2]) -> bool:
        if c not in cells or c in walls:
            return False
        x, y = c
        if axis == 0:
            return (x, y - 1) in walls and (x, y + 1) in walls
        return (x - 1, y) in walls and (x + 1, y) in walls

    @property
    def rails(self) -> Set[Vec2]:
        return self.rails_axis[0] | self.rails_axis[1]

    def update_rails(self, new_items: Set[Vec2], walls: Set[Vec2], cells: Set[Vec2]) -> None:
        dirty: Set[Vec2] = set()
        for x, y in new_items:
            dirty.update(((x, y), (x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)))
        for axis in (0, 1):
            rails = self.rails_axis[axis]
            done: Set[Vec2] = set()
            for c in dirty:
                if c in done:
                    continue
                if not self._narrow(c, axis, walls, cells):
                    rails.discard(c)
                    continue
                run = [c]
                for side in (-1, 1):
                    k = 0
                    while k < 400:
                        k += 1
                        n = (c[0] + side * k, c[1]) if axis == 0 else (c[0], c[1] + side * k)
                        if not self._narrow(n, axis, walls, cells):
                            break
                        run.append(n)
                done.update(run)
                if len(run) >= RAIL_MIN_LEN:
                    rails.update(run)
                else:
                    rails.difference_update(run)

    # ---- наблюдения
    def _break_tracks_at(self, p: Vec2) -> None:
        for tr in self.tracks:
            s = p[0] if tr.axis == 0 else p[1]
            fixed = p[1] if tr.axis == 0 else p[0]
            if tr.contains(tr.axis, fixed, s):
                tr.lost = True

    def infer_hits(self, state: Dict[str, Any], memory: Any, turn: int) -> List[List[Vec2]]:
        """Удары шаров по нашим мышам за прошлый ход: клетки, где могло быть столкновение.

        trapEvents в живых ответах нет, поэтому признаки: -75 HP; кепка исчезла без reason "trap"
        (люк под кепкой даёт reason "trap"); гибель с reason "trap", которую люк не объясняет.
        """
        hits: List[List[Vec2]] = []
        now: Dict[str, Tuple[Vec2, int, bool]] = {}
        for m in state.get("mice") or ():
            p = _pt(m)
            if p is not None:
                eq = m.get("equipment")
                cap = isinstance(eq, dict) and int(eq.get("cap", 0) or 0) > 0
                now[str(m.get("id", ""))] = (p, int(m.get("hp", 100) or 0), cap)
        if self.prev_turn is not None and turn == self.prev_turn + 1:
            layer = getattr(memory, "_trap_layer", None)
            walked = layer.walked if layer is not None else getattr(memory, "verified_safe", ())
            sent = getattr(memory, "last_sent_paths", {}) or {}
            for mv in state.get("moves") or ():
                mid = str(mv.get("mouseId", "")) if isinstance(mv, dict) else ""
                old = self.prev_mice.get(mid)
                if old is None:
                    continue
                pos, hp, cap = old
                reason = mv.get("reason")
                if mid not in now:
                    end = _pt(mv)
                    if end is not None and traps.is_ball_kill(mv, hp, walked):
                        hits.append([end])
                    continue
                if reason == "trap" or not (hp - now[mid][1] == HIT_DMG or (cap and not now[mid][2])):
                    continue
                steps = int(mv.get("steps") or 0)
                path = [tuple(c) for c in (sent.get(mid) or [])[:steps]] if mv.get("action") == "move" else []
                if path and traps._md(path[0], pos) != 1:
                    path = []  # путь не этого хода
                hits.append([pos, *path])
        self.prev_mice, self.prev_turn = now, turn
        return hits

    def apply_hits(self, hits: List[List[Vec2]], balls_now: Iterable[Vec2], turn: int,
                   walls: Set[Vec2], cells: Set[Vec2], visible: Set[Vec2]) -> None:
        """Помечает рельсы ударов «горячими»; если рельса неизвестна — заводит предполагаемые."""
        self.tracks = [t for t in self.tracks if not (t.guess and turn - t.hit_t > GUESS_TTL)]
        for hit in hits:
            spans: Dict[Tuple[int, int], Tuple[int, int]] = {}  # прямая -> отрезок пути мыши на ней
            for c in hit:
                for axis in (0, 1):
                    s, key = c[axis], (axis, c[1 - axis])
                    lo, hi = spans.get(key, (s, s))
                    spans[key] = (min(lo, s), max(hi, s))
            known = False
            for tr in self.tracks:
                span = spans.get((tr.axis, tr.fixed))
                if span is not None and span[0] <= tr.lane.hi and span[1] >= tr.lane.lo:
                    tr.lost, tr.hit_t, tr.hit_s = True, turn, span
                    known = True
            if known:
                continue
            guesses: List[Track] = []
            for (axis, fixed), span in spans.items():
                lane = lane_bounds(axis, fixed, span[0], walls, cells)
                if lane.hi - lane.lo + 1 < RAIL_MIN_LEN:
                    continue
                # после удара шар не дальше SPEED клеток от места удара
                near = {_cell(axis, fixed, i) for i in range(max(lane.lo, span[0] - SPEED), min(lane.hi, span[1] + SPEED) + 1)}
                if any(b in near for b in balls_now):
                    guesses = []  # шар виден — дальше его ведёт observe
                    break
                if near <= visible:
                    continue  # отрезок виден и пуст
                guesses.append(Track(axis, fixed, span[0], 1, turn, lane, lost=True, hit_t=turn, hit_s=span, guess=True))
            self.tracks.extend(guesses)

    def observe(self, state: Dict[str, Any], turn: int, walls: Set[Vec2], cells: Set[Vec2],
                visible: Set[Vec2]) -> List[Tuple[Track, int, int]]:
        """Обновляет треки. Возвращает [(track, s, d)] с известной позицией на этот ход."""
        for tr in self.tracks:
            tr.refresh_lane(walls, cells)
        # удары шаров по нашим мышам: шар отскочил, фаза потеряна
        for ev in state.get("trapEvents") or ():
            if not isinstance(ev, dict) or str(ev.get("type", "")).lower() != "ball":
                continue
            p = _pt(ev.get("position"))
            if p is None:
                continue
            known = any(tr.contains(tr.axis, p[1] if tr.axis == 0 else p[0], p[0] if tr.axis == 0 else p[1])
                        for tr in self.tracks)
            self._break_tracks_at(p)
            if not known:
                for axis in (0, 1):
                    fixed, s = (p[1], p[0]) if axis == 0 else (p[0], p[1])
                    lane = lane_bounds(axis, fixed, s, walls, cells)
                    if lane.hi - lane.lo + 1 >= 3:
                        self.tracks.append(Track(axis, fixed, None, 1, turn, lane, lost=True))

        obs: List[Tuple[int, int, int, int]] = []  # (axis, fixed, s, d)
        for t in state.get("traps") or ():
            if not isinstance(t, dict) or str(t.get("type", "ball")).lower() != "ball":
                continue
            p = _pt(t.get("position"))
            vec = _FACING.get(str(t.get("facing", "")).lower())
            if p is None or vec is None:
                continue
            axis = 0 if vec[0] != 0 else 1
            d = vec[0] if axis == 0 else vec[1]
            fixed, s = (p[1], p[0]) if axis == 0 else (p[0], p[1])
            obs.append((axis, fixed, s, d))

        preds: Dict[int, Optional[Tuple[int, int]]] = {id(tr): tr.predict(turn, walls) for tr in self.tracks}
        matched: Set[int] = set()
        current: List[Tuple[Track, int, int]] = []
        for axis, fixed, s, d in obs:
            best: Optional[Track] = None
            best_key = (9, 0)
            for tr in self.tracks:
                if id(tr) in matched or not tr.contains(axis, fixed, s):
                    continue
                pr = preds[id(tr)]
                if pr is not None:
                    dist = abs(pr[0] - s)
                    key = (0 if dist <= 1 else 1, dist)
                else:
                    key = (2, 0)
                if key < best_key:
                    best, best_key = tr, key
            lane = lane_bounds(axis, fixed, s, walls, cells)
            if best is None:
                best = Track(axis, fixed, s, d, turn, lane)
                self.tracks.append(best)
            best.s, best.d, best.t, best.lane, best.lost, best.guess = s, d, turn, lane, False, False
            matched.add(id(best))
            current.append((best, s, d))

        for tr in self.tracks:
            if id(tr) in matched:
                continue
            pr = preds[id(tr)]
            if pr is None:
                tr.lost = True
                continue
            if _cell(tr.axis, tr.fixed, pr[0]) in visible:
                tr.lost = True  # должен быть виден, но его нет — фаза неверна
                continue
            current.append((tr, pr[0], pr[1]))
        return current


def _tracker(memory: Any) -> BallTracker:
    rid = str(getattr(memory, "round_id", ""))
    tr = getattr(memory, "ball_tracker", None)
    if not isinstance(tr, BallTracker) or tr.round_id != rid:
        tr = BallTracker(rid)
        setattr(memory, "ball_tracker", tr)
    return tr


def _lane_cells(tr: Track, indices: List[int]) -> List[Vec2]:
    return [_cell(tr.axis, tr.fixed, tr.lane.lo + i) for i in indices]


def danger(state: dict[str, Any], memory: Any, turn_no: int) -> BallDanger | None:
    walls: Set[Vec2] = memory.walls
    cells: Set[Vec2] = memory.cells
    bt = _tracker(memory)
    visible: Set[Vec2] = set()
    for raw in state.get("cells") or ():
        p = _pt(raw)
        if p is not None:
            visible.add(p)
    new_items = {c for c in visible if c not in bt.processed}
    for raw in state.get("walls") or ():
        p = _pt(raw)
        if p is not None and p not in bt.processed:
            new_items.add(p)
    if new_items:
        bt.processed.update(new_items)
        bt.update_rails(new_items, walls, cells)

    if cfg.FLAGS.ball_hits:
        hits = bt.infer_hits(state, memory, turn_no)
        balls_now = [p for p in map(_pt, state.get("traps") or ()) if p is not None]
        bt.apply_hits(hits, balls_now, turn_no, walls, cells, visible)

    current = bt.observe(state, turn_no, walls, cells, visible)
    out = BallDanger()

    bodies: Set[Vec2] = set()
    for key in ("mice", "enemy"):
        for m in state.get(key) or ():
            p = _pt(m)
            if p is not None:
                bodies.add(p)

    tracked_ids: Set[int] = set()
    for tr, s, d in current:
        tracked_ids.add(id(tr))
        lane = tr.lane
        stale = turn_no - tr.t >= HARD_MARGIN_DT
        if lane.closed and lane.lo <= s <= lane.hi:
            length = lane.hi - lane.lo + 1
            idx = s - lane.lo
            if stale:
                hard_idx = sweep_indices(idx, d, length, -1, SPEED + 2)
            else:
                hard_idx = sweep_indices(idx, d, length, 0, SPEED)
            hard = _lane_cells(tr, hard_idx)
            soft = _lane_cells(tr, sweep_indices(idx, d, length, SPEED, SPEED))
        else:
            vec = (d, 0) if tr.axis == 0 else (0, d)
            pos = _cell(tr.axis, tr.fixed, s)
            hard, nv = simulate(pos, vec, SPEED, walls)
            soft, _ = simulate(hard[-1], nv, SPEED, walls)
            soft = soft[1:]
        # отскок от мыши/врага на пути: шар может вернуться назад
        if any(c in bodies for c in hard[1:]):
            for k in range(1, SPEED + 1):
                hard.append(_cell(tr.axis, tr.fixed, s - d * k))
        out.hard.update(hard)
        out.soft.update(soft)
        for i in range(lane.lo, lane.hi + 1):
            c = _cell(tr.axis, tr.fixed, i)
            out.penalties[c] = max(out.penalties.get(c, 0.0), P_TRACK_LANE)

    # невидимый шар на известной рельсе
    for tr in bt.tracks:
        if id(tr) in tracked_ids or not tr.lost:
            continue
        lane = tr.lane
        idxs = range(lane.lo, lane.hi + 1)
        possible = [i for i in idxs if _cell(tr.axis, tr.fixed, i) not in visible
                    and _cell(tr.axis, tr.fixed, i) not in walls]
        if not possible:
            continue  # вся рельса видна и пуста
        # расстояние вдоль рельсы до ближайшей возможной позиции (свёртка не увеличивает расстояние)
        n = lane.hi - lane.lo + 1
        far = 10 ** 6
        dist = [far] * n
        for j in possible:
            dist[j - lane.lo] = 0
        for k in range(1, n):
            dist[k] = min(dist[k], dist[k - 1] + 1)
        for k in range(n - 2, -1, -1):
            dist[k] = min(dist[k], dist[k + 1] + 1)
        for i in idxs:
            c = _cell(tr.axis, tr.fixed, i)
            if c in walls:
                continue
            reach = SPEED * (turn_no - tr.hit_t + 2)  # докатится от места удара за этот ход
            if (turn_no - tr.hit_t < HOT_TURNS and dist[i - lane.lo] <= SPEED
                    and tr.hit_s[0] - reach <= i <= tr.hit_s[1] + reach):
                out.hard.add(c)  # только что ударил здесь: второй удар смертелен
            elif dist[i - lane.lo] <= SPEED:
                out.no_stop.add(c)
                out.penalties[c] = max(out.penalties.get(c, 0.0), P_LOST_NOW)
            elif dist[i - lane.lo] <= 2 * SPEED:
                out.penalties[c] = max(out.penalties.get(c, 0.0), P_LOST_NEXT)

    for c in bt.rails_axis[0] | bt.rails_axis[1]:
        if c not in out.penalties:
            out.penalties[c] = P_INFERRED
    out.no_stop -= out.hard
    return out


def escape_path(pos: Vec2, speed: int, memory: Any, avoid: Set[Vec2], blocked: Set[Vec2], safe: Any) -> List[Vec2]:
    """Кратчайший уход с линии шара по известным клеткам: конец вне blocked, путь вне avoid.

    Реплеи test-14..25: стоявшие в прогнозе шара получали удар, ушедшие первым же шагом — нет.
    Сначала пути без непроверенных клеток, затем короткие. [] — уйти некуда.
    """
    best: List[Vec2] = []
    best_key = (10 ** 6, 0)
    queue: List[Tuple[int, List[Vec2]]] = [(0, [])]
    seen: Set[Tuple[Vec2, int]] = {(pos, 0)}
    for risk, path in queue:  # список растёт по ходу обхода (BFS)
        if path and path[-1] not in blocked and (risk, len(path)) < best_key:
            best, best_key = path, (risk, len(path))
        if len(path) >= speed:
            continue
        x, y = path[-1] if path else pos
        for c in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if c in memory.walls or c not in memory.cells or c in avoid:
                continue
            state = (c, risk + (c not in safe))
            if state not in seen:
                seen.add(state)
                queue.append((state[1], path + [c]))
    return best
