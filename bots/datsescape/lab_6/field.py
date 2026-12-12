"""F. Поле расстояний до выхода (Micromouse flood fill) — флаг FLAGS.field.

D(c) — оптимистичная цена пути от клетки c до площадки выхода (целые, 10 = одна проверенная клетка).
Цена шага = цена клетки, В КОТОРУЮ входим (w):
    проверенная (безопасный слой)        VER = 10
    известная непроверенная               UNV = 13 (шаг плюс риск люка)
    туман                                 FOG = 26 («свободен, пока не видели стену», см. «Цена тумана»)
    туман, скорее всего стена             WALLISH = 413 (см. «Блоки 2x2»)
    известная ловушка в откате            TRAP_INACTIVE = 53 (+4 клетки); активная — INF
    рельса, где шар бьёт каждый ход       + BALL_TOLL = 450 (balls.danger().toll; шара нет — цена снята)
    стена / залитый тупик / вне карты     INF
D(выход) = 0. D(c) = min по соседям n (w(n) + D(n)).

Цена тумана. До выхода по лабиринту в 1.7-2.4 раза дальше, чем по прямой, и ещё тупики: клетка тумана стоит
2.6 клетки пути. Пока туман стоил как пол (13), D звало в каждую дыру поближе к центру и прыгало вверх на
каждом тупике. В симуляторе 20, 26 и 32 равноценны, 40 хуже; взята середина. Риск люка на виденной клетке от
этого не растёт, поэтому UNV прежняя (UNV = 26 хуже). Остальные пороги заданы в клетках пути и не меняются.

Блоки 2x2. Лабиринт собран из блоков 2x2 (коридоры и стены толщиной 2), выровненных по центру выхода.
По логам test-16..23: невидимая клетка, у которой в её блоке уже видна стена (и не видно пола),
оказывается стеной в 85-94% случаев, с видимым полом — в 4-17%, без данных — в 40-60%. Без этого поле
вело бы мышей в каждую неувиденную щель толстой стены. Прогноз проверяется на ходу (hits/total):
если попаданий мало (другая карта) — отключается.

Домен. Поле считается только в плитках 8x8 с известными клетками/стенами и в кольце соседних плиток
(запас 8..15 клеток). Вне домена D = FOG * манхэттен до площадки (точно для чистого тумана) и не
меняется: волны пересчёта не уходят в бесконечный туман.

Инкрементальность (LPA*/DynamicSWSF без эвристики): изменения (стены, слой, ловушки, тупики, плитки)
помечают клетки, где D != rhs, затем из кучи обрабатывается не больше budget клеток за ход, остаток
переносится. Клетки много дальше от выхода, чем мыши, ждут в куче (RELEVANT): волна «тени» за мышами —
основная работа, а навигации она не нужна. Пока куча не пуста, D там устаревшее — навигация это терпит.

Заливка тупиков (из scouts knowledge.refresh_dead): известная клетка с <= 1 проходимым соседом (туман
проходим) — тупик, заливка итеративная и постоянная. Не заливаются: выход, лут, клетки мышей, фронтир.
Коридоры карты шириной 2, поэтому клеточная заливка срабатывает редко — широкие тупики «гасит» само D
(спуск в них не заходит). Закрытый карман (нет ни тумана, ни выхода) — это D >= INF (closed_pocket).
"""

from __future__ import annotations

from heapq import heappop, heappush
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

Vec2 = Tuple[int, int]
TrapSets = Tuple[Set[Vec2], Set[Vec2], Set[Vec2]]

INF = 10 ** 9
VER = 10
UNV = 13
FOG = 26                 # середина плато 20-32
WALLISH = 413            # проверка щели в толстой стене удаётся в ~12% случаев: две клетки = 80 клеток крюка
TRAP_INACTIVE = UNV + 40
# 75 HP в клетках пути. Поле уже продаёт HP: непроверенная клетка дороже проверенной на 0.3 клетки при ~1%
# люка на 50 HP (traps.RISK_STEP: срабатывание ~30 клеток), т.е. 0.6 клетки за 1 HP; 75 HP = 45 клеток.
# Поперёк рельсы путь платит один раз, вдоль — за каждую клетку (завышено: вдоль можно получить и второй удар).
BALL_TOLL = 450
TRAP_REACTIVATE = 5      # = traps.REACTIVATE_AFTER (запасная формула, если слой ловушек выключен)
TILE = 8
BUDGET = 4000            # клеток из кучи за ход (2x, если волна накрыла мышь)
RELEVANT = 600           # считаем клетки с D не больше D самой дальней мыши + 60 клеток
WARM_BUDGET = 10 ** 6    # тёплый старт: досчитываем разом
HALF_SPAN = 460          # размер карты неизвестен: сетка exit +- HALF_SPAN
PRIOR_MIN_N = 60         # после стольких проверок прогноза «блок 2x2» ...
PRIOR_MIN_RATE = 0.6     # ... при меньшей доле попаданий он отключается


class DistField:
    def __init__(self, round_id: str, exit_cells: Iterable[Vec2], size: Optional[Vec2], centre: Optional[Vec2] = None) -> None:
        self.round_id = round_id
        self.exit_cells = frozenset(exit_cells)
        xs = [c[0] for c in self.exit_cells]
        ys = [c[1] for c in self.exit_cells]
        self.ex0, self.ex1, self.ey0, self.ey1 = min(xs), max(xs), min(ys), max(ys)
        self.centre = centre if centre is not None else ((self.ex0 + self.ex1) // 2, (self.ey0 + self.ey1) // 2)
        self.size = size
        if size is not None:
            self.x0, self.y0, w, h = -1, -1, size[0] + 2, size[1] + 2
        else:
            self.x0, self.y0 = self.centre[0] - HALF_SPAN, self.centre[1] - HALF_SPAN
            w = h = 2 * HALF_SPAN + 1
        self.W, self.H = w, h
        hx = [FOG * max(0, self.ex0 - x, x - self.ex1) for x in range(self.x0, self.x0 + w)]
        g: List[int] = []
        for y in range(self.y0, self.y0 + h):
            hy = FOG * max(0, self.ey0 - y, y - self.ey1)
            g += [v + hy for v in hx] if hy else hx
        self.g = g                       # D по индексу (y - y0) * W + (x - x0)
        self.w = [FOG] * (w * h)         # цена входа; рамка сетки — INF (границы не проверяем)
        self.dom = bytearray(w * h)      # 1 — клетка домена, значение которой можно менять
        for x in range(w):
            self.w[x] = self.w[(h - 1) * w + x] = INF
        for y in range(h):
            self.w[y * w] = self.w[y * w + w - 1] = INF
        self.known = bytearray(w * h)    # 1 — известный пол
        self.exit_idx = {self.idx(c) for c in self.exit_cells if self.inb(c)}
        self.heap: List[Tuple[int, int]] = []
        self.tiles: Set[Vec2] = set()
        self.dom_tiles: Set[Vec2] = set()
        self.cells: Set[Vec2] = set()    # зеркала памяти (для разности множеств)
        self.walls: Set[Vec2] = set()
        self.safe: Set[Vec2] = set()
        self.trap_cost: Dict[Vec2, int] = {}
        self.toll: Set[Vec2] = set()     # клетки под шаром каждый ход
        self.dead: Set[Vec2] = set()
        self.frontier: Set[Vec2] = set()
        self.wallish: Set[Vec2] = set()
        self.prior_on = True
        self.prior_hits = 0
        self.prior_total = 0
        self.keep_prev: Set[Vec2] = set()
        self.pops_last = 0
        self.turn = 0
        self.lagging = False             # home.py: D построено по прежним ценам, спускаемся только по нему

    # ---------------------------------------------------------------- доступ
    def idx(self, c: Vec2) -> int:
        return (c[1] - self.y0) * self.W + c[0] - self.x0

    def inb(self, c: Vec2) -> bool:
        return 0 < c[0] - self.x0 < self.W - 1 and 0 < c[1] - self.y0 < self.H - 1

    def val(self, c: Vec2) -> int:
        """D(c); >= INF — непроходима или пути к выходу нет."""
        if not self.inb(c):
            return INF
        i = self.idx(c)
        return INF if self.w[i] >= INF else self.g[i]

    def cost(self, c: Vec2) -> int:
        return self.w[self.idx(c)] if self.inb(c) else INF

    def cell(self, i: int) -> Vec2:
        return (i % self.W + self.x0, i // self.W + self.y0)

    def at(self, c: Vec2) -> int:
        """D для мыши, стоящей на клетке: сама клетка может быть непроходимой (сработавший люк)."""
        if not self.inb(c):
            return INF
        i, g, w, W = self.idx(c), self.g, self.w, self.W
        if w[i] < INF or i in self.exit_idx:
            return g[i]
        return min(INF, min(g[n] + w[n] for n in (i + 1, i - 1, i + W, i - W)))

    def next(self, i: int) -> int:
        """Сосед, через которого D клетки i ведёт к выходу."""
        g, w, W = self.g, self.w, self.W
        near = (i + 1, i - 1, i + W, i - W)
        if self.lagging:
            # На каждом углу клетка дороги и туман рядом с ней равны по D: без known спуск шёл бы туманом вдоль дороги
            return min(near, key=lambda k: (w[k] >= INF, g[k], not self.known[k]))
        return min(near, key=lambda k: g[k] + w[k])

    def closed_pocket(self, c: Vec2) -> bool:
        """Известная клетка, от которой нет пути ни к выходу, ни к туману (при досчитанном поле)."""
        return c in self.cells and self.val(c) >= INF

    # ---------------------------------------------------------------- пересчёт
    def _check(self, i: int) -> None:
        """Поставить клетку в кучу, если D != rhs."""
        if not self.dom[i] or i in self.exit_idx:
            return
        g, w, W = self.g, self.w, self.W
        if w[i] >= INF:
            g[i] = INF
            return
        r = min(g[i + 1] + w[i + 1], g[i - 1] + w[i - 1], g[i + W] + w[i + W], g[i - W] + w[i - W])
        if r > INF:
            r = INF
        if g[i] != r:
            heappush(self.heap, (min(g[i], r), i))

    def process(self, budget: int, limit: int = INF) -> int:
        """Обрабатывает до budget несогласованных клеток в порядке ключа min(D, rhs), пока ключ <= limit."""
        heap, g, w, dom, W, exits = self.heap, self.g, self.w, self.dom, self.W, self.exit_idx
        pops = 0
        while heap and pops < budget and heap[0][0] <= limit:
            k, i = heappop(heap)
            wi = w[i]
            if wi >= INF or i in exits:
                continue
            r = INF  # min(INF, D соседей + цена входа) без вызова min(): самый горячий цикл хода
            v = g[i + 1] + w[i + 1]
            if v < r:
                r = v
            v = g[i - 1] + w[i - 1]
            if v < r:
                r = v
            v = g[i + W] + w[i + W]
            if v < r:
                r = v
            v = g[i - W] + w[i - W]
            if v < r:
                r = v
            gi = g[i]
            if gi == r:
                continue
            if gi > r:
                if r > k:  # ключ устарел
                    heappush(heap, (r, i))
                    continue
                pops += 1
                g[i] = r
                cand = r + wi
                for n in (i + 1, i - 1, i + W, i - W):
                    if g[n] > cand and dom[n] and w[n] < INF:
                        heappush(heap, (cand, n))
            else:
                if gi > k:
                    heappush(heap, (gi, i))
                    continue
                pops += 1
                g[i] = INF
                if r < INF:
                    heappush(heap, (r, i))
                dep = gi + wi  # соседи, чьё D держалось на этой клетке
                for n in (i + 1, i - 1, i + W, i - W):
                    if g[n] == dep and dom[n] and w[n] < INF:
                        heappush(heap, (dep, n))
        self.pops_last = pops
        return pops

    # ---------------------------------------------------------------- синхронизация с памятью
    def _touch(self, c: Vec2, new_tiles: List[Vec2]) -> None:
        t = (c[0] // TILE, c[1] // TILE)
        if t in self.tiles:
            return
        self.tiles.add(t)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                tt = (t[0] + dx, t[1] + dy)
                if tt not in self.dom_tiles:
                    self.dom_tiles.add(tt)
                    new_tiles.append(tt)

    def _tile_rows(self, t: Vec2) -> List[Tuple[int, int]]:
        """Полуинтервалы индексов клеток плитки внутри рамки сетки."""
        xa = max(t[0] * TILE, self.x0 + 1)
        xb = min(t[0] * TILE + TILE, self.x0 + self.W - 1)
        if xa >= xb:
            return []
        ya = max(t[1] * TILE, self.y0 + 1)
        yb = min(t[1] * TILE + TILE, self.y0 + self.H - 1)
        return [(self.idx((xa, y)), self.idx((xb - 1, y)) + 1) for y in range(ya, yb)]

    def _recost(self, c: Vec2) -> bool:
        if not self.inb(c):
            return False
        if c in self.walls or c in self.dead:
            nw = INF
        elif c in self.trap_cost:
            nw = self.trap_cost[c]
        elif c in self.safe:
            nw = VER
        elif c in self.wallish:
            nw = WALLISH
        else:
            nw = UNV if c in self.cells else FOG
        if nw < INF and c in self.toll:
            nw += BALL_TOLL
        i = self.idx(c)
        old = self.w[i]
        if nw == old:
            return False
        self.w[i] = nw
        if (nw >= INF or old >= INF) and i not in self.exit_idx:
            self.g[i] = INF
        return True

    def _block_mates(self, c: Vec2) -> Tuple[Vec2, ...]:
        bx = c[0] - ((c[0] - self.centre[0]) & 1)
        by = c[1] - ((c[1] - self.centre[1]) & 1)
        return ((bx, by), (bx + 1, by), (bx, by + 1), (bx + 1, by + 1))

    def _refresh_wallish(self, seen: Set[Vec2], new_walls: Set[Vec2], changed: Set[Vec2]) -> None:
        hit = self.wallish & seen
        if hit:
            self.prior_total += len(hit)
            self.prior_hits += len(hit & new_walls)
            self.wallish -= hit
            changed |= hit
        if not self.prior_on:
            return
        if self.prior_total >= PRIOR_MIN_N and self.prior_hits < PRIOR_MIN_RATE * self.prior_total:
            self.prior_on = False
            changed |= self.wallish
            self.wallish = set()
            return
        cells, walls = self.cells, self.walls
        for c in seen:
            mates = self._block_mates(c)
            unknown = [m for m in mates if m not in cells and m not in walls]
            if not unknown:
                continue
            likely = any(m in walls for m in mates) and not any(m in cells for m in mates)
            for m in unknown:
                if likely and m not in self.exit_cells:
                    if m not in self.wallish:
                        self.wallish.add(m)
                        changed.add(m)
                elif m in self.wallish:
                    self.wallish.discard(m)
                    changed.add(m)

    def _is_frontier(self, c: Vec2) -> bool:
        if c not in self.cells:
            return False
        cells, walls = self.cells, self.walls
        x, y = c
        for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if n not in cells and n not in walls and self.inb(n):
                return True
        return False

    def sync(
        self, memory: Any, turn_no: int, trap_sets: Optional[TrapSets] = None,
        mice_pos: Iterable[Vec2] = (), budget: int = BUDGET, toll: Iterable[Vec2] = (),
    ) -> None:
        """Подтянуть изменения памяти и обработать до budget клеток кучи."""
        self.turn = turn_no
        new_walls = memory.walls - self.walls
        new_cells = memory.cells - self.cells - new_walls
        new_tiles: List[Vec2] = []
        changed: Set[Vec2] = new_walls | new_cells
        seen = new_walls | new_cells
        near: Set[Vec2] = set(seen)
        for c in seen:
            self._touch(c, new_tiles)
            x, y = c
            near.update(((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)))
        self.walls |= new_walls
        self.cells |= new_cells
        self.cells -= new_walls
        known = self.known
        for c in new_cells:
            if self.inb(c):
                known[self.idx(c)] = 1
        for c in new_walls:
            if self.inb(c):
                known[self.idx(c)] = 0
        self._refresh_wallish(seen, new_walls, changed)

        safe = getattr(memory, "safe_layer_override", None)
        if safe is None:
            safe = memory.verified_safe
        delta = safe ^ self.safe
        if delta:
            self.safe = set(safe)
            changed |= delta

        if trap_sets is not None:
            pits, tps, inactive = trap_sets
            tc = {c: INF for c in pits}
            tc.update((c, INF) for c in tps)
            tc.update((c, TRAP_INACTIVE) for c in inactive)
        else:
            tc = {c: INF if turn_no >= t + TRAP_REACTIVATE else TRAP_INACTIVE for c, t in memory.known_traps.items()}
        if tc != self.trap_cost:
            changed.update(c for c, _ in set(tc.items()) ^ set(self.trap_cost.items()))
            self.trap_cost = tc

        toll = set(toll)
        changed |= toll ^ self.toll
        self.toll = toll

        for c in near:
            (self.frontier.add if self._is_frontier(c) else self.frontier.discard)(c)

        keep = set(self.exit_cells)
        keep.update(memory.coins, memory.cheese, memory.equipment, mice_pos)
        near |= self.keep_prev - keep
        self.keep_prev = keep
        for c in keep & self.dead:
            self._undead(c, near, changed)
        self._peel(near, keep, changed)

        for c in changed:
            self._touch(c, new_tiles)
        idx, inb, W = self.idx, self.inb, self.W
        moved = [idx(c) for c in changed if self._recost(c)]
        for t in new_tiles:
            for a, b in self._tile_rows(t):
                self.dom[a:b] = b"\x01" * (b - a)
        check = self._check
        for t in new_tiles:
            for a, b in self._tile_rows(t):
                for i in range(a, b):
                    check(i)
        for i in moved:
            for n in (i, i + 1, i - 1, i + W, i - W):
                check(n)
        # Клетки дальше от выхода, чем самая дальняя мышь + RELEVANT, сейчас не нужны: ждут в куче.
        # Мышь с D = INF накрыта волной повышения — предела нет и бюджет вдвое больше.
        at = [p for p in mice_pos if inb(p)]
        spent = 0
        while self.heap:
            far = max((self.at(p) for p in at), default=INF)
            cap = (budget if far < INF else 2 * budget) - spent
            n = self.process(cap, far + RELEVANT if far < INF else INF) if cap > 0 else 0
            spent += n
            if n == 0:
                break
        self.pops_last = spent

    # ---------------------------------------------------------------- тупики
    def _peel(self, cand: Iterable[Vec2], keep: Set[Vec2], changed: Set[Vec2]) -> None:
        cells, walls, dead, frontier = self.cells, self.walls, self.dead, self.frontier
        stack = list(cand)
        while stack:
            c = stack.pop()
            if c not in cells or c in dead or c in frontier or c in keep:
                continue  # у фронтира сосед — туман: он может вести дальше
            x, y = c
            nbrs = ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1))
            # не фронтир: все соседи известны (или за краем карты)
            if sum(1 for n in nbrs if n in cells and n not in dead) <= 1:
                dead.add(c)
                changed.add(c)
                stack.extend(nbrs)

    def _undead(self, start: Vec2, near: Set[Vec2], changed: Set[Vec2]) -> None:
        """Мышь/лут в залитом тупике: снять заливку со связной области (лишнее зальётся снова)."""
        stack = [start]
        while stack:
            c = stack.pop()
            if c not in self.dead:
                continue
            self.dead.discard(c)
            changed.add(c)
            near.add(c)
            x, y = c
            stack.extend(((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)))


def get(memory: Any) -> Optional[DistField]:
    return getattr(memory, "f_field", None)


def on_update(
    state: Dict[str, Any], memory: Any, turn_no: int, trap_sets: Optional[TrapSets] = None, budget: int = BUDGET,
    toll: Iterable[Vec2] = (),
) -> DistField:
    """Хук планировщика (после memory.update и traps.on_update)."""
    raw = state.get("size")
    size = (int(raw[0]), int(raw[1])) if isinstance(raw, (list, tuple)) and len(raw) >= 2 else None
    if size is None:
        size = getattr(memory, "e_map_size", None)
    if size is not None and (size[0] <= 10 or size[1] <= 10 or any(c[0] < 0 or c[1] < 0 for c in memory.exit_cells)):
        size = None
    exits = frozenset(memory.exit_cells or {memory.exit_pos})
    centre = memory.exit_pos
    if size is not None:
        # evacuationCells сервера — только ВИДИМАЯ часть площадки (test-19: 10, 12, 17 клеток подряд): memory.exit_*
        # от неё скачет. Площадка 5x5 в центре карты известна заранее — поле не пересоздаём.
        cx, cy = size[0] // 2, size[1] // 2
        pad = frozenset((cx + dx, cy + dy) for dx in range(-2, 3) for dy in range(-2, 3))
        if exits <= pad:
            exits, centre = pad, (cx, cy)
    fld = get(memory)
    if fld is None or fld.round_id != memory.round_id or fld.exit_cells != exits or (size is not None and fld.size != size):
        fld = DistField(memory.round_id, exits, size, centre)
        memory.f_field = fld
    mice_pos = [tuple(m["position"][:2]) for m in state.get("mice") or () if m.get("position")]
    fld.sync(memory, turn_no, trap_sets, mice_pos, budget, toll)
    return fld
