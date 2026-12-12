"""C. Ловушки и безопасный слой (флаг FLAGS.trap_layer).

Возврат None из хуков означает legacy-поведение планировщика.

Что делает модуль
-----------------
* Память люков (hatch, reason "trap") и телепортов (reason "teleport") на раунд
  с таймером реактивации, выверенным по реплеям test-2..6:
  ловушка, сработавшая на ходе N (бот видит это в moves[] кадра turnNo = N+1),
  снова активна для хода, спланированного в кадре turnNo >= N + REACTIVATE_AFTER (=5).
  Повторные срабатывания в данных: через 5 ходов 8/8, проходы без срабатывания
  только на зазорах 1..4. (Legacy считал trig=N+1 и активность с trig+5 = N+6 —
  на ход позже, мышь планировала путь через уже активную ловушку.)
* Локализация клетки ловушки по moves[] (path = отправленный путь без старта):
  - люк: moves[].position (мышь стоит на люке), шар-убийство (мышь в trapEvents
    type=ball) люком НЕ считается;
  - телепорт: path[steps-1], при steps=0 — клетка, где мышь стояла (position уже
    после прыжка — это НЕ ловушка; legacy-фолбэк на position был ошибкой);
  - путь используется только если он свежий (отправлен на прошлом ходу, а не
    остался с давнего хода), ходы идут подряд и path[0] соседствует со стартом.
* Безопасный слой = клетки, по которым наши мыши реально прошли без срабатывания
  (только префикс до точки усечения пути) ∪ зона без ловушек вокруг спавна
  (BFS по известным клеткам <= SPAWN_SAFE_RADIUS от позиций спавна/респавна и
  клеток чужих спавн-зон из reason "spawn"), минус известные ловушки.
* Стоимость риска: известным непроверенным клеткам и туману +RISK_STEP к шагу.

Публичный read-only интерфейс (для других пакетов, напр. D — колонна)
---------------------------------------------------------------------
    is_safe(memory, cell) -> bool          клетка в безопасном слое
    safe_cells(memory) -> set | None       весь слой (не мутировать!); None если слой не построен
    is_known_trap(memory, cell) -> bool    известный люк/телепорт
    trap_active(memory, cell, turn_no) -> bool  активна ли известная ловушка на ходе turn_no
    known_traps(memory) -> dict[cell, (kind, N)]  kind in {"pit", "teleport"}, N — ход срабатывания
Без флага trap_layer слой не строится: is_safe падает обратно на memory.verified_safe.

Хуки планировщика: on_update, trap_sets, safe_cells, adjust_costs.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

try:
    from . import config as cfg
except ImportError:  # pragma: no cover
    import config as cfg  # type: ignore[no-redef]

Vec2 = Tuple[int, int]

REACTIVATE_AFTER = 5      # активна для хода T, если T >= N + 5 (N — ход срабатывания)
SPAWN_SAFE_RADIUS = 17    # по данным ближайшая ловушка в BFS 27 от спавна / 21 от клетки спавн-зоны
RESPAWN_JUMP = 12         # скачок позиции без телепорта = респавн
RISK_STEP = 0.30          # ≈ P(ловушка на новой клетке) 1/~100 * цена срабатывания ~30 шагов
RISK_LETHAL_MULT = 2.0    # при hp <= LETHAL_HP люк убивает
LETHAL_HP = 50

_ORTHO = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _pt(raw: Any) -> Optional[Vec2]:
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        return (int(raw[0]), int(raw[1]))
    return None


def _md(a: Vec2, b: Vec2) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def is_ball_kill(mv: Dict[str, Any], prev_hp: Optional[int], walked: Any) -> bool:
    """Гибель с reason "trap" — от шара, а не от люка? (trapEvents сервер не присылает: test-14..25 — 0 раз.)

    Люк снимает 50, значит мышь с hp > 50 убил шар. При hp <= 50 решает клетка: на уже пройденных
    клетках люков почти нет (2 на ~65 тыс. проходов), а шары по ним катаются.
    """
    if mv.get("reason") != "trap" or mv.get("alive", True):
        return False
    return (prev_hp is not None and prev_hp > LETHAL_HP) or _pt(mv.get("position")) in walked


class TrapLayer:
    """Состояние слоя на один раунд. Хранится в memory._trap_layer."""

    def __init__(self, round_id: str) -> None:
        self.round_id = round_id
        self.traps: Dict[Vec2, Tuple[str, int]] = {}   # cell -> ("pit"|"teleport", N)
        self.walked: Set[Vec2] = set()                 # пройдено без срабатывания
        self.zone: Dict[Vec2, int] = {}                # BFS-дистанция от спавна (<= R)
        self.safe: Set[Vec2] = set()                   # walked ∪ zone − traps
        self.spawn_sources: Set[Vec2] = set()
        self.pos: Dict[str, Vec2] = {}                 # позиции мышей прошлого кадра
        self.hp: Dict[str, int] = {}                   # HP мышей прошлого кадра
        self.seen_ids: Set[str] = set()
        self.sent_snap: Dict[str, Any] = {}            # ссылки last_sent_paths на прошлом кадре
        self.last_turn: Optional[int] = None

    # --- память ловушек ---
    def record_trap(self, cell: Vec2, kind: str, n: int) -> None:
        old = self.traps.get(cell)
        if old is None or n >= old[1]:
            # люк надёжнее телепорта, если вдруг клетка определилась по-разному
            k = "pit" if (old is not None and old[0] == "pit") else kind
            self.traps[cell] = (k, n)
        self.walked.discard(cell)
        self.safe.discard(cell)

    def mark_walked(self, cells: Iterable[Vec2]) -> None:
        for c in cells:
            if c not in self.traps:
                self.walked.add(c)
                self.safe.add(c)

    # --- зона без ловушек ---
    def relax_zone(self, seeds: List[Tuple[Vec2, int]], cells: Set[Vec2], walls: Set[Vec2]) -> None:
        q: deque = deque()
        zone = self.zone
        for c, d in seeds:
            if d <= SPAWN_SAFE_RADIUS and d < zone.get(c, 1 << 30):
                zone[c] = d
                q.append(c)
        while q:
            c = q.popleft()
            d = zone[c]
            if c not in self.traps:
                self.safe.add(c)
            if d >= SPAWN_SAFE_RADIUS:
                continue
            for dx, dy in _ORTHO:
                n = (c[0] + dx, c[1] + dy)
                if n in walls or n not in cells:
                    continue
                if d + 1 < zone.get(n, 1 << 30):
                    zone[n] = d + 1
                    q.append(n)

    def active(self, cell: Vec2, turn_no: int) -> bool:
        t = self.traps.get(cell)
        return t is not None and turn_no >= t[1] + REACTIVATE_AFTER


def _layer(memory: Any) -> Optional[TrapLayer]:
    return getattr(memory, "_trap_layer", None)


def _ensure_layer(memory: Any, round_id: str) -> TrapLayer:
    layer = _layer(memory)
    if layer is None or layer.round_id != round_id:
        layer = TrapLayer(round_id)
        # Принимаем то, что уже лежит в памяти (тесты/предзаполнение); legacy хранит N+1.
        for c, trig in getattr(memory, "known_pits", {}).items():
            layer.traps[c] = ("pit", int(trig) - 1)
        for c, trig in getattr(memory, "known_teleports", {}).items():
            if c not in layer.traps:
                layer.traps[c] = ("teleport", int(trig) - 1)
        for c, trig in getattr(memory, "known_traps", {}).items():
            if c not in layer.traps:
                layer.traps[c] = ("pit", int(trig) - 1)
        layer.mark_walked(getattr(memory, "verified_safe", ()))
        memory._trap_layer = layer
    return layer


def _process_moves(state: Dict[str, Any], memory: Any, layer: TrapLayer, turn_no: int) -> Tuple[Set[str], List[Vec2]]:
    """Разбирает moves[] (итоги хода turn_no-1). Возвращает (телепортированные id, клетки спавн-зон)."""
    n = turn_no - 1
    consecutive = layer.last_turn is not None and turn_no == layer.last_turn + 1
    ball_ids: Set[str] = set()
    ball_cells: Set[Vec2] = set()
    for ev in state.get("trapEvents") or ():
        if isinstance(ev, dict):
            ttype = str(ev.get("type", "")).lower()
            p = _pt(ev.get("position"))
            if ttype == "ball":
                if ev.get("mouseId"):
                    ball_ids.add(str(ev.get("mouseId")))
                if p is not None:
                    ball_cells.add(p)
            elif p is not None and ttype in ("teleport", "trap", "hatch", "pit"):
                layer.record_trap(p, "teleport" if ttype == "teleport" else "pit", n)
    teleported: Set[str] = set()
    spawn_cells: List[Vec2] = []
    sent = getattr(memory, "last_sent_paths", {}) or {}
    for mv in state.get("moves") or ():
        if not isinstance(mv, dict):
            continue
        mid = str(mv.get("mouseId", ""))
        reason = str(mv.get("reason") or "")
        steps = int(mv.get("steps") or 0)
        pos = _pt(mv.get("position"))
        prev_pos = layer.pos.get(mid)
        path = sent.get(mid)
        fresh = (
            consecutive
            and path is not None
            and len(path) > 0
            and path is not layer.sent_snap.get(mid)
            and prev_pos is not None
            and _md(prev_pos, tuple(path[0])) == 1
            and 0 <= steps <= len(path)
        )
        cells = [tuple(c) for c in path] if fresh else []
        if reason == "trap":
            if mid in ball_ids or (pos is not None and pos in ball_cells):
                continue  # смертельный шар тоже даёт reason "trap"
            if cfg.FLAGS.ball_hits and is_ball_kill(mv, layer.hp.get(mid), layer.walked):
                continue
            if pos is None:
                continue
            layer.record_trap(pos, "pit", n)
            if fresh and steps >= 1 and cells[steps - 1] == pos:
                layer.mark_walked(cells[: steps - 1])
        elif reason == "teleport":
            teleported.add(mid)
            if not fresh:
                continue  # position — точка ПОСЛЕ прыжка, ловушку не знаем
            cell = prev_pos if steps == 0 else cells[steps - 1]
            layer.record_trap(cell, "teleport", n)
            layer.mark_walked(cells[: max(0, steps - 1)])
        else:
            if not fresh:
                continue
            end = cells[steps - 1] if steps >= 1 else prev_pos
            if end != pos:
                continue  # путь не совпал с фактом — не доверяем
            layer.mark_walked(cells[:steps])
            if reason == "spawn" and steps < len(cells):
                spawn_cells.append(cells[steps])
    return teleported, spawn_cells


def on_update(state: Dict[str, Any], memory: Any) -> None:
    """Вызывается после memory.update(state): обновляет память ловушек и безопасный слой."""
    rid = str(state.get("roundId", "") or getattr(memory, "round_id", ""))
    turn_no = int(state.get("turnNo") or 0)
    layer = _ensure_layer(memory, rid)
    walls: Set[Vec2] = memory.walls
    cells: Set[Vec2] = memory.cells

    teleported, spawn_cells = _process_moves(state, memory, layer, turn_no)

    cur: Dict[str, Vec2] = {}
    for m in state.get("mice") or ():
        mid = str(m.get("id", ""))
        p = _pt(m.get("position"))
        if mid and p is not None:
            cur[mid] = p

    # Источники зоны без ловушек: старт раунда, респавн, клетки спавн-зон.
    sources: List[Vec2] = list(spawn_cells)
    first_frame = not layer.pos and not layer.seen_ids
    move_ids = {str(mv.get("mouseId", "")) for mv in state.get("moves") or () if isinstance(mv, dict)}
    for mid, p in cur.items():
        if first_frame:
            if turn_no <= 10:
                sources.append(p)
        elif mid not in layer.seen_ids:
            sources.append(p)
        else:
            prev = layer.pos.get(mid)
            if prev is not None and mid not in teleported:
                jump = _md(prev, p)
                if jump > RESPAWN_JUMP and (mid in move_ids or jump > 30):
                    sources.append(p)
    new_src = [s for s in sources if s not in layer.spawn_sources]
    layer.spawn_sources.update(new_src)
    seeds: List[Tuple[Vec2, int]] = [(s, 0) for s in new_src]
    # Новые видимые клетки могут продлить зону.
    zone = layer.zone
    for raw in state.get("cells") or ():
        c = _pt(raw)
        if c is None or c in zone or c in walls:
            continue
        best = min((zone.get((c[0] + dx, c[1] + dy), 1 << 30) for dx, dy in _ORTHO), default=1 << 30)
        if best < SPAWN_SAFE_RADIUS:
            seeds.append((c, best + 1))
    if seeds:
        layer.relax_zone(seeds, cells, walls)

    # Стоящие мыши (пришедшие не телепортом и не на ловушке) — клетка проверена.
    layer.mark_walked(p for mid, p in cur.items() if mid not in teleported)

    layer.pos = cur
    layer.hp = {str(m.get("id", "")): int(m.get("hp", 100) or 0) for m in state.get("mice") or ()}
    layer.seen_ids.update(cur)
    layer.sent_snap = dict(getattr(memory, "last_sent_paths", {}) or {})
    layer.last_turn = turn_no

    # Синхронизируем legacy-поля памяти (их читают highway/другие пакеты).
    # Значения = N (ход срабатывания), так что legacy-формула turn >= trig+5 совпадает с trap_sets.
    memory.known_traps.clear()
    memory.known_pits.clear()
    memory.known_teleports.clear()
    for c, (kind, nn) in layer.traps.items():
        memory.known_traps[c] = nn
        (memory.known_teleports if kind == "teleport" else memory.known_pits)[c] = nn
        memory.highway_cells.discard(c)
    memory.verified_safe.clear()
    memory.verified_safe.update(layer.walked)


def trap_sets(memory: Any, turn_no: int) -> Optional[Tuple[Set[Vec2], Set[Vec2], Set[Vec2]]]:
    """(active_pits, active_teleports, inactive_traps) для хода turn_no или None (legacy)."""
    layer = _layer(memory)
    if layer is None:
        return None
    pits: Set[Vec2] = set()
    tps: Set[Vec2] = set()
    inactive: Set[Vec2] = set()
    for c, (kind, n) in layer.traps.items():
        if turn_no >= n + REACTIVATE_AFTER:
            (tps if kind == "teleport" else pits).add(c)
        else:
            inactive.add(c)
    return pits, tps, inactive


def safe_cells(memory: Any) -> Optional[Set[Vec2]]:
    """Безопасный слой (walked ∪ зона спавна − ловушки). Не мутировать. None — слоя нет."""
    layer = _layer(memory)
    return layer.safe if layer is not None else None


def is_safe(memory: Any, cell: Vec2) -> bool:
    layer = _layer(memory)
    if layer is None:
        return cell in getattr(memory, "verified_safe", ())
    return cell in layer.safe


def is_known_trap(memory: Any, cell: Vec2) -> bool:
    layer = _layer(memory)
    if layer is None:
        return cell in getattr(memory, "known_traps", {})
    return cell in layer.traps


def trap_active(memory: Any, cell: Vec2, turn_no: int) -> bool:
    layer = _layer(memory)
    if layer is None:
        trig = getattr(memory, "known_traps", {}).get(cell)
        return trig is not None and turn_no >= trig + 5
    return layer.active(cell, turn_no)


def known_traps(memory: Any) -> Dict[Vec2, Tuple[str, int]]:
    layer = _layer(memory)
    return dict(layer.traps) if layer is not None else {}


def adjust_costs(costs: Any, mouse: Dict[str, Any], memory: Any) -> None:
    """Риск непроверенных клеток: known и fog дороже на RISK_STEP (x2 при hp <= 50).

    safe/highway не трогаем (>= 0.58, эвристика A* manhattan*0.85 остаётся согласованной).
    """
    risk = RISK_STEP
    if int(mouse.get("hp", 100) or 0) <= LETHAL_HP:
        risk *= RISK_LETHAL_MULT
    costs.known += risk
    costs.fog += risk
