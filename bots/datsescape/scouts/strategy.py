"""Стратегия «зонды и носильщики»: сначала маршрут к выходу, потом лут.

Роли (roles.py) пересчитываются каждый ход:
- SPAWN_LOOT: первые ходы похода — лут в безопасной зоне у спавна;
- PROBE: идёт к центру через неизвестное, никогда не заканчивает ход на монетах;
- CARRIER: ходит только по безопасному слою, собирает лут, держится у фронта,
  эвакуируется, когда маршрут до центра безопасен;
- RETREAT: побитая мышь с монетами — лечится или идёт/ждёт по безопасному слою.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

from planner import MapMemory

from .config import ScoutsConfig
from .knowledge import (
    Knowledge,
    mouse_cheese,
    mouse_coins,
    mouse_eq,
    pocket_caps,
    pt,
)
from .paths import STEPS, Vec2, manhattan, search
from .roles import CARRIER, PROBE, RETREAT, SPAWN_LOOT, MouseInfo, assign_roles

EQ_KEYS = {"boots": "boots", "belts": "belt", "armors": "armor", "caps": "cap"}
EQ_VALUE = {"boots": 25.0, "cap": 30.0, "belt": 15.0, "armor": 8.0}
COIN_VALUE = 15.0
INF = float("inf")


def _dir_name(dx: int, dy: int) -> str:
    if abs(dx) >= abs(dy):
        return "right" if dx >= 0 else "left"
    return "down" if dy >= 0 else "up"


class ScoutsStrategy:
    def __init__(self, cfg: ScoutsConfig | None = None, persist_path: Path | None = None) -> None:
        self.cfg = cfg or ScoutsConfig.from_env()
        self.k = Knowledge(self.cfg, persist_path)
        self.roles: dict[str, str] = {}
        self.goals: dict[str, list[int]] = {}
        self.probe_cache: dict[str, tuple[list[Vec2], int]] = {}  # mid -> (путь, ход расчёта)

    # ================================================================= entry
    def plan(self, state: dict[str, Any], memory: MapMemory) -> tuple[dict[str, Any], dict[str, list[list[int]]]]:
        memory.update(state)  # общая память: лут, мешки с погибших
        k = self.k
        k.update(state)
        turn = k.turn
        mice = [m for m in (state.get("mice") or ()) if m.get("id") and pt(m.get("position"))]

        infos = [
            MouseInfo(
                id=str(m["id"]),
                hp=int(m.get("hp") or 0),
                coins=mouse_coins(m),
                cheese=mouse_cheese(m),
                has_cap=mouse_eq(m, "cap") > 0,
            )
            for m in mice
        ]
        self.roles = assign_roles(infos, self.cfg, k.expedition_turn, k.exp_losses, self.roles, k.stalled)
        memory.mouse_roles = dict(self.roles)
        self.goals = {}

        # Опасности этого хода
        self.sweep_hard: set[Vec2] = set()
        self.sweep_soft: set[Vec2] = set()
        for sweep, active in k.ball_sweeps():
            (self.sweep_hard if active else self.sweep_soft).update(sweep)
        self.enemy_threat = self._enemy_threat(state)
        self.memory = memory
        self.positions = {str(m["id"]): pt(m["position"]) for m in mice}
        self.reserved_ends: set[Vec2] = set()
        self.claimed: set[Vec2] = set()
        self.probe_cells: set[Vec2] = set()
        self.frontier_d = min(
            (k.dist_to_center(self.positions[i.id]) for i in infos if self.roles.get(i.id) == PROBE),
            default=None,
        )
        self.turns_left = self.cfg.round_turns - turn
        n_probes = sum(1 for r in self.roles.values() if r == PROBE)
        self.probe_budget = max(3000, self.cfg.search_expansions // max(1, n_probes))

        commands: list[dict[str, Any]] = []
        bot_paths: dict[str, list[list[int]]] = {}

        if self._should_recall(infos):
            for i in infos:
                commands.append({"id": i.id, "recall": True})
                self.roles[i.id] = "RECALL"
            memory.mouse_roles = dict(self.roles)
            return self._payload(state, commands), bot_paths

        order = {RETREAT: 0, CARRIER: 1, SPAWN_LOOT: 2, PROBE: 3}
        mice.sort(key=lambda m: (order.get(self.roles.get(str(m["id"]), CARRIER), 9), -mouse_coins(m)))
        for m in mice:
            mid = str(m["id"])
            role = self.roles.get(mid, CARRIER)
            cmd = self._plan_mouse(m, role)
            pos = self.positions[mid]
            if cmd is None:
                cmd = self._idle(m)
            if "path" in cmd:
                path = [tuple(c) for c in cmd["path"]]
                self.reserved_ends.add(path[-1])
                k.sent_paths[mid] = path
                memory.last_sent_paths[mid] = path
                bot_paths[mid] = [list(pos), *[list(c) for c in path]]
            else:
                self.reserved_ends.add(pos)
                k.sent_paths.pop(mid, None)
                memory.last_sent_paths.pop(mid, None)
            commands.append(cmd)
        return self._payload(state, commands), bot_paths

    def log_fields(self) -> dict[str, Any]:
        """Опциональные поля для JSONL (префикс scouts_), визуализатор может их игнорировать."""
        k = self.k
        return {
            "scouts_roles": dict(self.roles),
            "scouts_goals": dict(self.goals),
            "scouts_expedition": {
                "n": k.expedition,
                "turn": k.expedition_turn,
                "losses": k.exp_losses,
                "evacuated": k.exp_evacuated,
                "best_d": k.exp_best_d,
                "stalled": k.stalled,
            },
            "scouts_safe_count": len(k.safe),
            "scouts_hatches": [list(c) for c in sorted(k.hatches)],
            "scouts_teleports": [list(c) for c in sorted(k.teleports)],
            "scouts_events": list(k.events),
        }

    @staticmethod
    def _payload(state: dict[str, Any], commands: list[dict[str, Any]]) -> dict[str, Any]:
        return {"roundId": state.get("roundId", ""), "turnNo": state.get("turnNo"), "mice": commands}

    # ================================================================= roles
    def _plan_mouse(self, m: dict[str, Any], role: str) -> dict[str, Any] | None:
        hp = int(m.get("hp") or 0)
        cheese = mouse_cheese(m)
        pos = self.positions[str(m["id"])]
        in_danger = pos in self.sweep_hard
        # Лечение: побитая мышь с сыром лечится, если не стоит на пути шара.
        if hp <= self.cfg.low_hp and cheese > 0 and not in_danger and role != SPAWN_LOOT:
            n = 2 if (hp <= 25 and cheese >= 2) else 1
            return {"id": str(m["id"]), "heal": n}
        if role == SPAWN_LOOT:
            return self._spawn_loot(m)
        if role == PROBE:
            return self._probe(m)
        if role == RETREAT:
            return self._retreat(m)
        return self._carrier(m)

    def _spawn_loot(self, m: dict[str, Any]) -> dict[str, Any] | None:
        res = self._safe_search(m, max_dist=14)
        cmd = self._go_loot(m, res, max_dist=14, coins_ok=True)
        if cmd is not None:
            return cmd
        return self._advance(m, self._safe_search(m))

    def _probe(self, m: dict[str, Any]) -> dict[str, Any] | None:
        k = self.k
        mid = str(m["id"])
        pos = self.positions[mid]
        # Мелкий крюк за сыром/кепкой (монеты зонду брать нельзя).
        near = search(pos, self._probe_cost(mid), max_dist=6, max_expansions=400)
        best: tuple[float, Vec2] | None = None
        for c, d in near.dist.items():
            if c == pos or c in self.claimed or self._has_coins(c):
                continue
            v = self._item_value(m, c, coins_ok=False)
            if v > 0 and (best is None or v / (d + 2) > best[0]):
                best = (v / (d + 2), c)
        if best is not None:
            self.claimed.add(best[1])
            self.goals[mid] = list(best[1])
            cmd = self._follow(m, near.path_to(best[1]), forbid_end=self._probe_forbid)
            if cmd is not None:
                return cmd

        cost = self._probe_cost(mid)
        path = self._cached_probe_path(mid, pos, cost)
        if path is None:
            res = search(pos, cost, target=k.center, max_expansions=self.probe_budget, weight=1.5)
            goal = k.center if k.center in res.dist else res.best
            path = res.path_to(goal)
            self.probe_cache[mid] = (path, k.turn)
        if path:
            self.goals[mid] = list(path[-1])
        self.probe_cells.update(path)
        return self._follow(m, path, forbid_end=self._probe_forbid)

    def _cached_probe_path(self, mid: str, pos: Vec2, cost) -> list[Vec2] | None:
        """Остаток прошлого пути зонда, если он свежий и всё ещё проходим."""
        cached = self.probe_cache.get(mid)
        if cached is None:
            return None
        path, made = cached
        if self.k.turn - made > 4 or pos not in path:
            return None
        rest = path[path.index(pos) + 1 :]
        if len(rest) < 8:
            return None
        if any(cost(c) is None or c in self.sweep_hard for c in rest):
            return None
        return rest

    def _carrier(self, m: dict[str, Any]) -> dict[str, Any] | None:
        k = self.k
        mid = str(m["id"])
        pos = self.positions[mid]
        coins = mouse_coins(m)
        coin_cap, _ = pocket_caps(m)
        res = self._safe_search(m)
        exit_cell = self._reachable_exit(res)
        exit_d = res.dist.get(exit_cell, INF) if exit_cell else INF

        late = self.turns_left <= exit_d + self.cfg.evac_time_margin
        if exit_cell and (coins >= self.cfg.evac_coins or coins >= coin_cap or late):
            self.goals[mid] = list(exit_cell)
            return self._follow(m, res.path_to(exit_cell))

        behind = self.frontier_d is not None and k.dist_to_center(pos) - self.frontier_d > self.cfg.lag
        detour = 8 if behind else self.cfg.loot_detour
        cmd = self._go_loot(m, res, max_dist=detour, coins_ok=coins < coin_cap)
        if cmd is not None:
            return cmd
        if exit_cell:  # лута больше нет, маршрут есть — уходим с тем, что есть
            self.goals[mid] = list(exit_cell)
            return self._follow(m, res.path_to(exit_cell))
        return self._advance(m, res)

    RETREAT_STUCK_RELEASE = 3  # ходов на месте, после которых RETREAT идёт как зонд (через туман)

    def _retreat(self, m: dict[str, Any]) -> dict[str, Any] | None:
        mid = str(m["id"])
        pos = self.positions[mid]
        # Счётчик ходов на месте. Живой dats-escape-test-13: после рестарта бота безопасный слой
        # из 1 клетки, мышь с 5 монетами крутилась на месте 35+ ходов — монеты сгорели бы.
        still = getattr(self, "_retreat_still", {})
        last = getattr(self, "_retreat_last", {})
        still[mid] = still.get(mid, 0) + 1 if last.get(mid) == pos else 0
        last[mid] = pos
        self._retreat_still, self._retreat_last = still, last

        res = self._safe_search(m)
        exit_cell = self._reachable_exit(res)
        if exit_cell:
            self.goals[mid] = list(exit_cell)
            return self._follow(m, res.path_to(exit_cell))
        cmd = self._advance(m, res)
        if still[mid] >= self.RETREAT_STUCK_RELEASE and (cmd is None or not cmd.get("path")):
            return self._probe(m)  # по безопасному слою идти некуда — пробиваемся к центру как зонд
        return cmd

    # ================================================================= movement helpers
    def _safe_search(self, m: dict[str, Any], max_dist: float = 400):
        return search(
            self.positions[str(m["id"])],
            self._carrier_cost,
            max_dist=max_dist,
            max_expansions=self.cfg.search_expansions,
        )

    def _carrier_cost(self, c: Vec2) -> Optional[float]:
        k = self.k
        if c == k.center and c not in k.walls:
            return 1.0
        if not k.is_safe(c):
            return None
        cost = 1.0
        if c in self.sweep_hard:
            cost += 60.0
        elif c in self.sweep_soft:
            cost += 6.0
        if c in k.rails:
            cost += 3.0
        return cost

    def _probe_cost(self, mid: str) -> Callable[[Vec2], Optional[float]]:
        k = self.k
        trail = set(self.k.trails.get(mid, ())) if k.stalled else set()
        walls, spawn_blocks, hatches, teleports = k.walls, k.spawn_blocks, k.hatches, k.teleports
        safe, floor, rails, in_disc = k.safe, k.floor, k.rails, k.in_disc
        hard, soft, probe_cells = self.sweep_hard, self.sweep_soft, self.probe_cells
        coin_cells = set(self.memory.coins) | {
            c for c, (key, raw) in self.memory.equipment.items() if key == "bags" and int(raw.get("coins", 1) or 0) > 0
        }

        def cost(c: Vec2) -> Optional[float]:
            if c in walls or c in spawn_blocks or c in hatches or c in teleports:
                return None
            if c in hard:
                return 60.0
            if c in safe:
                base = 1.0
            elif c in floor:
                # Монеты по пути проверяем проходом насквозь — потом их заберёт носильщик.
                base = 0.9 if c in coin_cells else 1.3
            else:
                if not in_disc(c):
                    return None
                base = 1.6  # туман
            if c in soft:
                base += 6.0
            if c in rails:
                base += 2.0
            if c in probe_cells:
                base += 1.5  # разводим зонды по разным коридорам
            if c in trail:
                base += 2.0
            return base

        return cost

    def _reachable_exit(self, res) -> Vec2 | None:
        c = self.k.center
        return c if c in res.dist else None

    def _advance(self, m: dict[str, Any], res) -> dict[str, Any] | None:
        """Идём к безопасной клетке, ближайшей к центру (передний край безопасного слоя)."""
        k = self.k
        mid = str(m["id"])
        pos = self.positions[mid]
        others = [p for i, p in self.positions.items() if i != mid]
        best: tuple[tuple[float, float], Vec2] | None = None
        for c, d in res.dist.items():
            if c in self.sweep_hard or c in self.reserved_ends:
                continue
            if any(manhattan(c, o) <= 1 for o in others) and c != pos:
                continue
            key = (k.dist_to_center(c), d)
            if best is None or key < best[0]:
                best = (key, c)
        if best is None or best[1] == pos:
            return None
        self.goals[mid] = list(best[1])
        return self._follow(m, res.path_to(best[1]))

    def _go_loot(self, m: dict[str, Any], res, max_dist: float, coins_ok: bool) -> dict[str, Any] | None:
        mid = str(m["id"])
        pos = self.positions[mid]
        best: tuple[float, Vec2] | None = None
        for c, d in res.dist.items():
            if d > max_dist or c == pos or c in self.claimed:
                continue
            v = self._item_value(m, c, coins_ok)
            if v <= 0:
                continue
            score = v / (d + 3)
            if best is None or score > best[0]:
                best = (score, c)
        if best is None:
            return None
        self.claimed.add(best[1])
        self.goals[mid] = list(best[1])
        return self._follow(m, res.path_to(best[1]))

    def _item_value(self, m: dict[str, Any], c: Vec2, coins_ok: bool) -> float:
        mem = self.memory
        coins = mouse_coins(m)
        coin_cap, cheese_cap = pocket_caps(m)
        v = 0.0
        if coins_ok and c in mem.coins:
            v += COIN_VALUE * min(int(mem.coins[c] or 1), max(0, coin_cap - coins))
        if c in mem.cheese and mouse_cheese(m) < cheese_cap:
            v += 6.0
        eq = mem.equipment.get(c)
        if eq is not None:
            key, raw = eq
            if key == "bags":
                if coins_ok:
                    v += COIN_VALUE * min(int(raw.get("coins", 0) or 0), max(0, coin_cap - coins))
                for name, val in EQ_VALUE.items():
                    if int(raw.get(name, 0) or 0) > 0 and mouse_eq(m, name) <= 0:
                        v += val
                if int(raw.get("cheese", 0) or 0) > 0 and mouse_cheese(m) < cheese_cap:
                    v += 6.0
            else:
                name = EQ_KEYS.get(key)
                if name and mouse_eq(m, name) <= 0:
                    v += EQ_VALUE.get(name, 0.0)
        return v

    def _has_coins(self, c: Vec2) -> bool:
        mem = self.memory
        if c in mem.coins:
            return True
        eq = mem.equipment.get(c)
        # Содержимое мешка может быть скрыто — считаем, что монеты там есть.
        return eq is not None and eq[0] == "bags" and int(eq[1].get("coins", 1) or 0) > 0

    def _probe_forbid(self, c: Vec2) -> bool:
        return self._has_coins(c)

    def _follow(
        self,
        m: dict[str, Any],
        path: list[Vec2],
        forbid_end: Callable[[Vec2], bool] | None = None,
    ) -> dict[str, Any] | None:
        """Обрезает путь до speed и выбирает допустимую конечную клетку."""
        if not path:
            return None
        mid = str(m["id"])
        speed = max(1, int(m.get("speed") or 5))
        coins = mouse_coins(m)
        prefix = path[:speed]
        for n in range(len(prefix), 0, -1):
            end = prefix[n - 1]
            if end in self.reserved_ends:
                continue
            if end in self.sweep_hard:
                continue
            if forbid_end is not None and forbid_end(end):
                continue
            if coins > 0 and end in self.enemy_threat and n > 1:
                continue
            return {"id": mid, "path": [list(c) for c in prefix[:n]]}
        return None

    def _idle(self, m: dict[str, Any]) -> dict[str, Any]:
        """Нет хода: уходим с линии шара, иначе поворачиваемся к центру/туману (обзор)."""
        k = self.k
        mid = str(m["id"])
        pos = self.positions[mid]
        if pos in self.sweep_hard:
            # Уходим с линии шара. Сначала на проверенную клетку; непроверенная
            # (возможный люк, 50 HP) лучше верного попадания шара (75 HP).
            options = [
                n
                for n in ((pos[0] + dx, pos[1] + dy) for dx, dy in STEPS)
                if n not in self.sweep_hard
                and not k.is_blocked(n)
                and not k.is_trap(n)
                and n in k.floor
                and n not in self.reserved_ends
            ]
            options.sort(key=lambda n: not k.is_safe(n))
            if options:
                return {"id": mid, "path": [list(options[0])]}
        face = str(m.get("facing", ""))
        want = None
        for dx, dy in STEPS:
            n = (pos[0] + dx, pos[1] + dy)
            if n not in k.floor and n not in k.walls:
                want = _dir_name(dx, dy)
                break
        if want is None:
            cx, cy = k.center
            want = _dir_name(cx - pos[0], cy - pos[1])
        if want == face:
            # Уже смотрим туда — оглядываемся по кругу, чтобы увидеть шары сзади.
            cycle = ["up", "right", "down", "left"]
            want = cycle[(cycle.index(face) + 1) % 4] if face in cycle else "up"
        return {"id": mid, "facing": want}

    def _enemy_threat(self, state: dict[str, Any]) -> set[Vec2]:
        """Клетки, куда враг с готовым рывком может ударить (по линии взгляда, до 9 клеток)."""
        out: set[Vec2] = set()
        for en in state.get("enemy") or ():
            if not isinstance(en, dict) or int(en.get("dashCooldown") or 0) > 1:
                continue
            ep = pt(en.get("position"))
            d = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}.get(str(en.get("facing", "")))
            if ep is None or d is None:
                continue
            for s in range(1, 10):
                c = (ep[0] + d[0] * s, ep[1] + d[1] * s)
                if c in self.k.walls:
                    break
                out.add(c)
        return out

    def _should_recall(self, infos: list[MouseInfo]) -> bool:
        k = self.k
        if not infos or len(infos) > 3:
            return False
        if any(i.coins > 0 for i in infos):
            return False
        return k.stalled and k.expedition_turn > 2 * self.cfg.stall_turns
