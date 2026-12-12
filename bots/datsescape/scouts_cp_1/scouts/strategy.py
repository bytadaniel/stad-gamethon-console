"""Стратегия «зонды и носильщики»: сначала маршрут к выходу, потом лут.

Роли (roles.py) пересчитываются каждый ход:
- SPAWN_LOOT: первые ходы похода — лут в безопасной зоне у спавна;
- PROBE: идёт к центру через неизвестное, никогда не заканчивает ход на монетах;
- CARRIER: ходит только по безопасному слою, собирает лут, держится у фронта,
  эвакуируется, когда маршрут до центра безопасен;
- RETREAT: побитая мышь с монетами — лечится или идёт/ждёт по безопасному слою.

Фазы (решаются каждый ход, _decide_phase):
- RUSH: пока маршрут до выхода неизвестен — без лута и разведки ради разведки, все бегут к
  центру группами 2-2-1: ведущий (жадный A* сквозь туман) + ведомый, идущий за ним по уже
  пройденным клеткам; одиночка идёт сам. Пары расходятся по флангам.
- ROLES: маршрут по известному полу найден (или мышь стояла на выходе) — роли выше.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Optional

try:
    from ..planner import MapMemory
except ImportError:  # запуск bot.py напрямую из папки чекпоинта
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
from .paths import STEPS, Vec2, manhattan, reachable, search
from .roles import (
    CARRIER,
    PHASE_ROLES,
    PHASE_RUSH,
    PROBE,
    RETREAT,
    RUSH_FOLLOWER,
    RUSH_LEADER,
    RUSH_SOLO,
    SPAWN_LOOT,
    MouseInfo,
    assign_roles,
)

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
        # Цель разведки зонда: mid -> [клетка границы, лучшая дистанция до неё, ход последнего приближения]
        self.explore: dict[str, list[Any]] = {}
        # Рои: mid -> номер роя (липкий); в рое первый — «бегун» (A* к выходу), остальные — «исследователи».
        self.swarm: dict[str, int] = {}
        self.axis: tuple[Vec2, int] | None = None  # (точка начала похода, номер похода)
        self.enemy_mem: dict[str, tuple[dict[str, Any], int]] = {}  # id -> (последний снимок, ход)
        # --- фаза рывка ---
        self.phase = PHASE_RUSH if self.cfg.rush else PHASE_ROLES
        self.groups: dict[int, list[str]] = {}  # группа -> мыши (первая — ведущий); липкие в пределах похода
        self.group_of: dict[str, int] = {}
        self.group_flank: dict[int, int] = {}  # группа -> фланг (0 слева, 1 справа); нет ключа — без фланга
        self.groups_key: tuple[str, int] | None = None  # (раунд, поход), для которого собраны группы
        self.route_key: tuple[str, int] | None = None  # (раунд, поход), в котором маршрут к выходу известен
        self.route_check_key: tuple[str, int] | None = None
        self.route_check_turn = -(10**9)
        self.rush_cache: dict[str, tuple[list[Vec2], int]] = {}  # путь ведущего: mid -> (путь, ход)
        self.rush_fail: dict[str, int] = {}  # mid -> ход, когда A* не дотянулся до центра
        self._zone_map: dict[Vec2, float] = {}

    # ================================================================= entry
    def plan(self, state: dict[str, Any], memory: MapMemory) -> tuple[dict[str, Any], dict[str, list[list[int]]]]:
        self.t0 = time.perf_counter()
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
        self.positions_raw = {str(m["id"]): pt(m["position"]) for m in mice}
        # Сколько ходов подряд мышь не сдвинулась (сторож от взаимных блокировок).
        last = getattr(self, "last_pos", {})
        prev_still = getattr(self, "still", {})
        self.moved = {mid: manhattan(p, last[mid]) if mid in last else 5 for mid, p in self.positions_raw.items()}
        self.still = {
            mid: (prev_still.get(mid, 0) + 1 if last.get(mid) == p else 0) for mid, p in self.positions_raw.items()
        }
        self.last_pos = dict(self.positions_raw)
        alive = {i.id for i in infos}
        self.explore = {mid: t for mid, t in self.explore.items() if mid in alive}
        self.goals = {}

        # Опасности этого хода
        self.sweep_hard: set[Vec2] = set()
        self.sweep_soft: set[Vec2] = set()
        for sweep, active in k.ball_sweeps():
            (self.sweep_hard if active else self.sweep_soft).update(sweep)
        self.memory = memory
        self.enemies = self._update_enemies(state)
        self.enemy_threat = self._enemy_threat()
        self.positions = {str(m["id"]): pt(m["position"]) for m in mice}
        self.mice_by_id = {str(m["id"]): m for m in mice}
        self.reserved_ends: set[Vec2] = set()
        self.emitted: set[str] = set()
        self.intended: dict[str, list[Vec2]] = {}
        self.claimed: set[Vec2] = set()
        self.probe_cells: set[Vec2] = set()
        self.turns_left = self.cfg.round_turns - turn
        self._update_axis(infos)

        self.phase = self._decide_phase()
        self._zone_map = self._spawn_zone_cost()
        if self.phase == PHASE_RUSH:
            return self._plan_rush(state, memory, mice, infos)
        self.groups, self.group_of = {}, {}

        self.roles = assign_roles(infos, self.cfg, k.expedition_turn, k.exp_losses, self.roles, k.stalled)
        # Роли «после фазы лута»: мышь, которой у спавна нечего взять, сразу работает по ним, а не стоит.
        self.post_roles = (
            assign_roles(infos, self.cfg, self.cfg.spawn_loot_turns, k.exp_losses, self.roles, k.stalled)
            if k.expedition_turn < self.cfg.spawn_loot_turns
            else self.roles
        )
        self._assign_swarms(infos)
        memory.mouse_roles = dict(self.roles)
        self.frontier_d = min(
            (k.dist_to_center(self.positions[i.id]) for i in infos if self.roles.get(i.id) == PROBE),
            default=None,
        )
        n_probes = sum(1 for r in self.roles.values() if r == PROBE)
        # Один A* сквозь туман на 6000 раскрытий — 100-150 мс; держим не больше половины общего бюджета.
        self.probe_budget = max(3000, self.cfg.search_expansions // max(1, n_probes))

        commands: list[dict[str, Any]] = []
        bot_paths: dict[str, list[list[int]]] = {}

        if self._should_recall(infos):
            # recall — поле верхнего уровня; у мыши сервер его отвергает (живой test-12 основного бота).
            for m in mice:
                commands.append({"id": str(m["id"]), "facing": str(m.get("facing") or "up")})
                self.roles[str(m["id"])] = "RECALL"
            memory.mouse_roles = dict(self.roles)
            payload = self._payload(state, commands)
            payload["recall"] = True
            return payload, bot_paths

        order = {RETREAT: 0, CARRIER: 1, SPAWN_LOOT: 2, PROBE: 3}
        mice.sort(key=lambda m: (order.get(self.roles.get(str(m["id"]), CARRIER), 9), -mouse_coins(m)))
        for m in mice:
            role = self.roles.get(str(m["id"]), CARRIER)
            self._emit(m, self._plan_mouse(m, role), commands, bot_paths)
        return self._payload(state, commands), bot_paths

    def _budget(self, n: int) -> int:
        """Бюджет поиска с оглядкой на время хода: после plan_soft_ms крупные поиски урезаются
        (оставшиеся мыши идут по более коротким планам, ход не опаздывает)."""
        elapsed = (time.perf_counter() - getattr(self, "t0", 0.0)) * 1000.0
        if elapsed >= self.cfg.plan_soft_ms:
            return max(400, n // 8)
        # Один поиск не должен съесть остаток хода: ~0.06 мс на раскрытие (с функцией стоимости).
        return max(400, min(n, int((self.cfg.plan_soft_ms * 2 - elapsed) / 0.06)))

    def _emit(
        self,
        m: dict[str, Any],
        cmd: dict[str, Any] | None,
        commands: list[dict[str, Any]],
        bot_paths: dict[str, list[list[int]]],
    ) -> None:
        """Записывает команду мыши: резерв конечной клетки, отправленный путь (для разбора moves)."""
        mid = str(m["id"])
        pos = self.positions[mid]
        self.emitted.add(mid)
        if cmd is None:
            cmd = self._idle(m)
        if "path" in cmd:
            path = [tuple(c) for c in cmd["path"]]
            self.reserved_ends.add(path[-1])
            self.k.sent_paths[mid] = path
            self.memory.last_sent_paths[mid] = path
            bot_paths[mid] = [list(pos), *[list(c) for c in path]]
        else:
            self.reserved_ends.add(pos)
            self.k.sent_paths.pop(mid, None)
            self.memory.last_sent_paths.pop(mid, None)
        commands.append(cmd)

    # ================================================================= rush phase
    def _decide_phase(self) -> str:
        """RUSH, пока маршрут до выхода по известному полу не найден в этом походе; потом ROLES."""
        k, cfg = self.k, self.cfg
        if not cfg.rush:
            return PHASE_ROLES
        key = (k.round_id, k.expedition)
        if self.route_key == key:
            return PHASE_ROLES
        pts = list(self.positions.values())
        if not pts:
            return PHASE_RUSH
        if k.exp_evacuated > 0 or any(k.is_exit_pad(p) for p in pts):
            self.route_key = key
            return PHASE_ROLES
        first = self.route_check_key != key
        # Не в ход пересчёта тупиков (он сам тяжёлый): пики времени не складываем.
        periodic = first or (k.turn - self.route_check_turn >= cfg.route_check_every and k._dead_turn != k.turn)
        near = min(k.dist_to_center(p) for p in pts) <= cfg.route_near
        if periodic or near:
            budget = cfg.route_check_expansions if periodic else min(4000, cfg.route_check_expansions)
            if periodic:
                self.route_check_key, self.route_check_turn = key, k.turn
            if self._route_known(pts, budget):
                self.route_key = key
                return PHASE_ROLES
        return PHASE_RUSH

    def _route_known(self, starts: list[Vec2], budget: int) -> bool:
        """Путь по известному проходимому полу без ловушек (без тумана) хоть от одной мыши до площадки."""
        k = self.k
        cx, cy = k.center
        r = self.cfg.exit_radius

        def h(c: Vec2) -> int:
            return max(0, abs(c[0] - cx) - r) + max(0, abs(c[1] - cy) - r)

        return reachable(starts, k.is_open, k.is_exit_pad, h, budget)

    def _route_found(self) -> None:
        self.route_key = (self.k.round_id, self.k.expedition)

    def _assign_groups(self, infos: list[MouseInfo]) -> None:
        """Группы 2-2-1 (пары заполняются первыми). Липкие: выжившие остаются в своей группе,
        первая живая мышь группы — ведущий. Новые мыши (новый поход/возрождение) — перегруппировка."""
        k, cfg = self.k, self.cfg
        ids = sorted(i.id for i in infos)
        key = (k.round_id, k.expedition)
        groups = {g: [mid for mid in ms if mid in ids] for g, ms in self.groups.items()}
        groups = {g: ms for g, ms in groups.items() if ms}
        known = {mid for ms in groups.values() for mid in ms}
        if self.groups_key != key or any(mid not in known for mid in ids):
            pairs = min(max(0, cfg.rush_pairs), len(ids) // 2)
            groups = {g: ids[2 * g : 2 * g + 2] for g in range(pairs)}
            for j, mid in enumerate(ids[2 * pairs :]):
                groups[pairs + j] = [mid]
            # Фланги — только у пар 0 и 1 и только если групп хотя бы две (одиночка — без фланга).
            self.group_flank = {g: g for g in range(min(pairs, 2))} if len(groups) >= 2 else {}
            self.groups_key = key
            self.rush_cache.clear()
            self.rush_fail.clear()
        # Ведущий первым наступает на скрытый люк (50): хрупкий ведущий там погибает (живой test-21).
        # Проверяем каждый ход, но с гистерезисом (без перебросов туда-сюда): ведущий меняется, только
        # если он хрупкий (HP <= fragile_hp), а самый здоровый в группе крепче его на rush_swap_hp.
        hp = {i.id: i.hp for i in infos}
        for ms in groups.values():
            if len(ms) >= 2:
                cur = ms[0]
                best = max(ms[1:], key=lambda i: (hp[i], i))
                if hp[cur] <= cfg.fragile_hp and hp[best] >= hp[cur] + cfg.rush_swap_hp:
                    ms.remove(best)
                    ms.insert(0, best)
                    self.leader_swaps = getattr(self, "leader_swaps", 0) + 1
        self.groups = groups
        self.group_of = {mid: g for g, ms in groups.items() for mid in ms}

    def _plan_rush(
        self, state: dict[str, Any], memory: MapMemory, mice: list[dict[str, Any]], infos: list[MouseInfo]
    ) -> tuple[dict[str, Any], dict[str, list[list[int]]]]:
        cfg = self.cfg
        self.swarm, self.runners, self.active_swarms = {}, set(), 0
        self._assign_groups(infos)
        self.roles = {}
        for ms in self.groups.values():
            if len(ms) == 1:
                self.roles[ms[0]] = RUSH_SOLO
            else:
                self.roles[ms[0]] = RUSH_LEADER
                for mid in ms[1:]:
                    self.roles[mid] = RUSH_FOLLOWER
        self.post_roles = self.roles
        memory.mouse_roles = dict(self.roles)
        self.frontier_d = None
        self.probe_budget = max(2000, cfg.search_expansions // max(1, len(self.groups)))

        commands: list[dict[str, Any]] = []
        bot_paths: dict[str, list[list[int]]] = {}
        # Сначала ведущие и одиночки: ведомому нужны их зарезервированные концы.
        # Внутри очереди — сначала передние (ближе к центру): ходы выполняются по порядку команд,
        # и задний не упирается в ещё не ушедшего переднего.
        mice.sort(key=lambda m: (
            self.roles.get(str(m["id"])) == RUSH_FOLLOWER,
            self.k.dist_to_center(self.positions[str(m["id"])]),
            str(m["id"]),
        ))
        by_id = {str(m["id"]): m for m in mice}
        done: set[str] = set()
        for m in mice:
            mid = str(m["id"])
            if mid in done:
                continue
            cmd = self._rush_mouse(m)
            mate = self._mate_in_way(mid, cmd)
            if mate is not None:
                # Ведущий разворачивается (откат из тупика), а ведомый уже стоит на его пути:
                # меняем их ролями — ведомый и так впереди, без встречного разъезда в коридоре.
                ms = self.groups[self.group_of[mid]]
                ms.remove(mate)
                ms.insert(0, mate)
                self.roles[mate], self.roles[mid] = RUSH_LEADER, RUSH_FOLLOWER
                self.rush_cache.pop(mid, None)
                self.explore.pop(mid, None)
                self.goals.pop(mid, None)
                self.swaps = getattr(self, "swaps", 0) + 1
                self._emit(by_id[mate], self._rush_mouse(by_id[mate]), commands, bot_paths)
                done.add(mate)
                cmd = self._rush_mouse(m)
            self._emit(m, cmd, commands, bot_paths)
            done.add(mid)
        memory.mouse_roles = dict(self.roles)
        return self._payload(state, commands), bot_paths

    def _mate_in_way(self, mid: str, cmd: dict[str, Any] | None) -> str | None:
        """Ведомый своей группы на отправленном пути ведущего (кроме случая «ведущий хрупкий,
        ведомый здоровый» — там ведущим уже назначен здоровый, он обходит)."""
        if self.roles.get(mid) != RUSH_LEADER or (cmd and "target" in cmd):
            return None
        # Намеченный путь (до обрезки у занятой клетки): ведомый мог его и перекрыть.
        cells = set(self.intended.get(mid) or ())
        hp = lambda i: int((self.mice_by_id.get(i) or {}).get("hp") or 0)
        for other in self.groups.get(self.group_of.get(mid, -1), ())[1:]:
            if self.positions.get(other) in cells:
                if hp(other) <= self.cfg.fragile_hp < hp(mid):
                    return None
                return other
        return None

    def _rush_mouse(self, m: dict[str, Any]) -> dict[str, Any] | None:
        cfg = self.cfg
        mid = str(m["id"])
        pos = self.positions[mid]
        if int(m.get("hp") or 0) <= cfg.rush_heal_hp and mouse_cheese(m) > 0 and pos not in self.sweep_hard:
            if not self._leaving_spawn(pos) and pos not in self.enemy_threat:
                return {"id": mid, "heal": 2 if mouse_cheese(m) >= 2 else 1}
        if cfg.dash_attack:
            cmd = self._dash(m)
            if cmd is not None:
                return cmd
        here_t = self.enemy_threat.get(pos, 0)
        if here_t and int(m.get("hp") or 0) <= cfg.flee_hp:
            # Побитая мышь в зоне рывка врага: уходит из зоны (подальше от врага, к центру), а не стоит.
            cmd = self._flee(m)
            if cmd is not None:
                return cmd
        cmd = self._rush_plan(m)
        if here_t and not (cmd is not None and ("target" in cmd or "heal" in cmd)):
            # Обычный ход оставляет в зоне не мельче, чем сейчас (стоим/топчемся) — отходим из неё.
            end_t = self.enemy_threat.get(tuple(cmd["path"][-1]), 0) if cmd and cmd.get("path") else here_t
            if end_t >= here_t:
                alt = self._flee(m)
                if alt is not None and self.enemy_threat.get(tuple(alt["path"][-1]), 0) < end_t:
                    return alt
        return cmd

    def _rush_plan(self, m: dict[str, Any]) -> dict[str, Any] | None:
        cfg = self.cfg
        mid = str(m["id"])
        pos = self.positions[mid]
        if self._leaving_spawn(pos) and self._slow(mid):
            cmd = self._escape_spawn(m)
            if cmd is not None:
                return cmd
        if self.roles.get(mid) == RUSH_FOLLOWER:
            # У спавна (в бою — сток HP) и после застревания ведомый не ждёт ведущего, а идёт сам.
            # Хрупкий ведомый (следующий люк убьёт) сам сквозь туман не идёт, пока есть за кем идти.
            g = self.groups.get(self.group_of.get(mid, -1)) or [mid]
            lpos = self.positions.get(g[0])
            hp_l = int((self.mice_by_id.get(g[0]) or {}).get("hp") or 0)
            fragile = int(m.get("hp") or 0) <= cfg.fragile_hp < hp_l  # хрупкий за здоровым ведущим
            # Ведущий сам ещё в зоне спавна — не идём за ним обратно в зону (качели «вышел-вернулся»).
            in_zone = self._leaving_spawn(pos) or (lpos is not None and self._leaving_spawn(lpos))
            if not in_zone and (self.still.get(mid, 0) < cfg.rush_stall_turns or fragile):
                cmd = self._rush_follow(m)
                if cmd is not None and (cmd.get("path") or "heal" in cmd or "target" in cmd):
                    return cmd
                if cmd is not None and not self._leader_away(mid):
                    return cmd  # стоит прямо за ведущим — оглядывается, это нормально
            cmd = self._rush_lead(m)
            return cmd if cmd is not None else self._rush_follow(m)
        if self.still.get(mid, 0) >= cfg.rush_stall_turns + 1:
            # Ведущий/одиночка стоит: кэш пути, видимо, упирается в мышь/границу — разведка вместо A*.
            self.rush_cache.pop(mid, None)
            cmd = self._explore(m)
            if cmd is not None:
                return cmd
        return self._rush_lead(m)

    def _leaving_spawn(self, pos: Vec2) -> bool:
        """Мышь ещё в зоне спавна, а поход уже идёт: в бою там с ~12-го хода сток 10 HP/ход."""
        k, cfg = self.k, self.cfg
        sp = k.exp_spawn
        if sp is None or k.expedition_turn < cfg.spawn_exit_turn:
            return False
        return max(abs(pos[0] - sp[0]), abs(pos[1] - sp[1])) <= cfg.spawn_exit_radius

    def _slow(self, mid: str) -> bool:
        """Прошлый ход мышь почти не сдвинулась (стоит, бьётся в стены/мышей). На полной скорости
        сквозь зону спавна не дёргаем: «выход» поперёк пути давал качели туда-обратно."""
        return self.moved.get(mid, 5) < 3

    def _escape_spawn(self, m: dict[str, Any]) -> dict[str, Any] | None:
        """Кратчайший выход из зоны спавна по известному полу (без шагов в туман и стены),
        из равных — ближе к центру. Иначе мышь, разведывающая у спавна, тонет в стоке HP."""
        k, cfg = self.k, self.cfg
        mid = str(m["id"])
        sp = k.exp_spawn
        if sp is None:
            return None
        r = cfg.spawn_exit_radius
        res = search(self.positions[mid], self._probe_cost(mid, known_only=True), max_dist=4 * r,
                     max_expansions=self._budget(2000))
        best: tuple[tuple[float, int], Vec2] | None = None
        for c, d in res.dist.items():
            if max(abs(c[0] - sp[0]), abs(c[1] - sp[1])) <= r or c in self.sweep_hard or c in self.reserved_ends:
                continue
            key = (d + k.dist_to_center(c), d)  # выходим в сторону центра, куда мышь и так идёт
            if best is None or key < best[0]:
                best = (key, c)
        if best is None:
            return None
        self.goals[mid] = list(best[1])
        return self._follow(m, res.path_to(best[1]))

    def _flee(self, m: dict[str, Any]) -> dict[str, Any] | None:
        """Отход из зоны рывка врага на полной скорости по известному полу: конец хода — мельче всего
        в зоне (лучше вне её), не в своей зоне спавна, по пройденным клеткам, ближе к центру.
        Без шагов в туман, через линию шара и в занятые клетки."""
        k = self.k
        mid = str(m["id"])
        pos = self.positions[mid]
        speed = max(1, int(m.get("speed") or 5))
        occ = self._occupied(mid)
        hard = self.sweep_hard if pos not in self.sweep_hard else set()
        threat, safe = self.enemy_threat, k.safe

        def cost(c: Vec2) -> Optional[float]:
            if c in occ or c in hard or not k.is_open(c):
                return None
            return 1.0 if c in safe else 1.5

        res = search(pos, cost, max_dist=2.0 * speed, max_expansions=self._budget(600))
        best: tuple[tuple, list[Vec2]] | None = None
        for c in res.dist:
            if c == pos or c in self.reserved_ends:
                continue
            path = res.path_to(c)
            if len(path) > speed:
                continue
            key = (threat.get(c, 0), self._own_spawn_zone(c), sum(1 for q in path if q not in safe),
                   k.dist_to_center(c), -len(path))
            if best is None or key < best[0]:
                best = (key, path)
        if best is None:
            return None
        path = best[1]
        self.goals[mid] = list(path[-1])
        self.intended[mid] = path
        self.flees = getattr(self, "flees", 0) + 1
        return {"id": mid, "path": [list(c) for c in path]}

    def _own_spawn_zone(self, c: Vec2) -> bool:
        """Клетка в своей зоне спавна этого похода (Чебышёв <= spawn_exit_radius)."""
        sp = self.k.exp_spawn
        return sp is not None and max(abs(c[0] - sp[0]), abs(c[1] - sp[1])) <= self.cfg.spawn_exit_radius

    def _spawn_zone_cost(self) -> dict[Vec2, float]:
        """Доплата за клетку своей зоны спавна: spawn_zone_cost + 0.5 за каждый шаг ближе к её центру.
        Применяется к мыши, уже вышедшей из зоны: обратно в зону она не планирует без крайней нужды
        (в бою там сток HP и чужие мыши, живой test-21). Действует в рывке и после фазы лута у спавна.
        Словарь клетка -> доплата (~225 клеток): в функциях стоимости это один dict.get."""
        k, cfg = self.k, self.cfg
        sp = k.exp_spawn
        if sp is None or not cfg.spawn_zone_cost or (
            self.phase != PHASE_RUSH and k.expedition_turn < cfg.spawn_loot_turns
        ):
            return {}
        r = cfg.spawn_exit_radius
        base = float(cfg.spawn_zone_cost)
        sx, sy = sp
        return {
            (sx + dx, sy + dy): base + 0.5 * (r - max(abs(dx), abs(dy)))
            for dx in range(-r, r + 1)
            for dy in range(-r, r + 1)
        }

    def _leader_away(self, mid: str) -> bool:
        g = self.groups.get(self.group_of.get(mid, -1)) or []
        lpos = self.positions.get(g[0]) if g else None
        pos = self.positions[mid]
        return lpos is None or manhattan(lpos, pos) > max(1, self.cfg.rush_follow_gap) + 2

    def _rush_follow(self, m: dict[str, Any]) -> dict[str, Any] | None:
        """Ведомый идёт за ведущим только по пройденным (безопасным) клеткам, на rush_follow_gap позади.
        Ведущий наступит на люк — ведомый продолжит рядом, уже зная люк. None — дороги нет, идёт сам.
        Клетки, где стоят другие наши мыши, непроходимы: ходы выполняются по очереди команд."""
        mid = str(m["id"])
        pos = self.positions[mid]
        leader = self.groups[self.group_of[mid]][0]
        lpos = self.positions.get(leader)
        if lpos is None or leader == mid:
            return None
        occ = self._occupied(mid) - {lpos}
        safe_cost = self._carrier_cost

        def cost(c: Vec2) -> Optional[float]:
            return None if c in occ else safe_cost(c)

        res = search(pos, cost, target=lpos, max_expansions=self.cfg.rush_follow_expansions)
        if lpos not in res.dist:
            return None
        path = res.path_to(lpos)
        gap = max(1, self.cfg.rush_follow_gap)
        if len(path) <= gap:
            return self._idle(m)  # и так рядом за спиной ведущего — смотрим по сторонам
        path = path[: len(path) - gap]
        self.goals[mid] = list(path[-1])
        cmd = self._follow(m, path, forbid_end=lambda c: c == lpos)
        return cmd if cmd is not None else self._idle(m)

    def _rush_lead(self, m: dict[str, Any]) -> dict[str, Any] | None:
        """Ведущий/одиночка: взвешенный A* к центру сквозь туман. Не дотянулся — исследуем границу."""
        k, cfg = self.k, self.cfg
        mid = str(m["id"])
        pos = self.positions[mid]
        cost = self._rush_cost(mid)
        path = self._cached_probe_path(mid, pos, cost, self.rush_cache, cfg.rush_replan_turns)
        if path is None:
            res = None
            if k.turn - self.rush_fail.get(mid, -(10**9)) >= cfg.rush_fail_turns:
                res = search(pos, cost, target=k.center, max_expansions=self._budget(self.probe_budget),
                             weight=cfg.rush_weight_pct / 100.0)
                if k.center in res.dist:
                    path = res.path_to(k.center)
                    self.rush_cache[mid] = (path, k.turn)
                    if all(k.is_open(c) for c in path):
                        self._route_found()  # весь путь по известному полу — со следующего хода роли
                else:
                    self.rush_fail[mid] = k.turn
            if path is None:
                # Не «клетка, ближайшая к центру» (карман-ловушка), а лучшая ветка границы.
                self.rush_cache.pop(mid, None)
                cmd = self._explore(m)
                if cmd is not None:
                    # Путь к границе тоже кэшируем, но коротко (2 хода): потом снова пробуем A*.
                    ep = getattr(self, "last_explore_path", None)
                    if ep:
                        self.rush_cache[mid] = (ep, k.turn - max(0, cfg.rush_replan_turns - 2))
                    return cmd
                if res is None:
                    res = search(pos, cost, target=k.center, max_expansions=self._budget(self.probe_budget),
                                 weight=cfg.rush_weight_pct / 100.0)
                path = res.path_to(res.best)
        if path:
            self.goals[mid] = list(path[-1])
        self.probe_cells.update(path[:30])
        cmd = self._follow(m, path)
        if cmd is None and path:
            cmd = self._explore(m)
        return cmd

    def _rush_cost(self, mid: str) -> Callable[[Vec2], Optional[float]]:
        """Стоимость для ведущего: туман почти как пол, ловушки/стены непроходимы, опасности дороже."""
        k, cfg = self.k, self.cfg
        walls, spawn_blocks, hatches, teleports = k.walls, k.spawn_blocks, k.hatches, k.teleports
        floor, in_disc, dead, visits, rails = k.floor, k.in_disc, k.dead, k.visits, k.rails
        hard, soft, threat, taken = self.sweep_hard, self.sweep_soft, self.enemy_threat, self.probe_cells
        fog = cfg.rush_fog_cost_pct / 100.0
        enemy_k = float(cfg.rush_enemy_cost)
        dead_k = float(cfg.rush_dead_cost)
        wrong = self._wrong_side(mid)
        side_k = cfg.rush_flank_pct / 100.0
        occ = self._occupied(mid)
        occ_k = float(cfg.occupied_cost)
        safe = k.safe
        halo, halo_k = k.spawn_halo, float(cfg.spawn_halo_cost)
        near_walls, wall_k = self._near_walls, cfg.fog_wall_pct / 100.0
        unwalked = 1.0 + cfg.rush_unwalked_pct / 100.0
        fog += unwalked - 1.0
        hp = int((self.mice_by_id.get(mid) or {}).get("hp") or 100)
        if hp <= cfg.fragile_hp:
            # Хрупкая мышь (люк 50 её убьёт; живой test-21: 25/50 HP гибли на люках в тумане).
            # Есть в группе мышь здоровее — в неизвестное идёт она, а хрупкая держится пройденного
            # (сюда хрупкая попадает, только если идёт сама: ведомый без дороги, ведущий до смены).
            # Одна или все в группе хрупкие — туман лишь умеренно дороже: идти к центру всё равно надо,
            # а штраф исхоженных клеток (visits) не даёт кружить по пройденному.
            g = self.groups.get(self.group_of.get(mid, -1)) or [mid]
            hp_of = lambda i: int((self.mice_by_id.get(i) or {}).get("hp") or 0)
            healthier = any(hp_of(o) > cfg.fragile_hp for o in g if o != mid)
            extra = float(cfg.rush_fragile_cost) if healthier else float(cfg.rush_fragile_solo_cost)
            unwalked += extra
            fog += extra
        # Зона спавна дорога только для мыши, которая уже вышла из неё: назад не планируем. Изнутри
        # выходим обычным путём (доплата изнутри уводила A* в обход по извилистому выходу, сим 102/103/105).
        zone = (lambda c, d=0.0: d) if self._own_spawn_zone(self.positions.get(mid, (0, 0))) else self._zone_map.get

        def cost(c: Vec2) -> Optional[float]:
            if c in walls or c in spawn_blocks or c in hatches or c in teleports:
                return None
            if c in occ:
                return occ_k + zone(c, 0.0)  # другая мышь стоит: в коридоре шириной 2 обходим сбоку
            if c in safe:
                base = 1.0
            elif c in floor:
                # Непройденный пол — возможный люк: из двух полос коридора берём пройденную.
                base = unwalked
            elif in_disc(c):
                base = fog + wall_k * near_walls(c)
            else:
                return None
            if c in hard:
                return 60.0
            z = zone(c)
            if z:
                base += z
            t = threat.get(c)
            if t:
                base += enemy_k * (0.5 + t / 10.0)
            if c in soft:
                base += 4.0
            if c in rails:
                base += 1.0
            if halo and c in halo:
                base += halo_k
            if c in dead:
                base += dead_k
            v = visits.get(c)
            if v:
                base += 0.3 * min(v, 5)
            if c in taken:
                base += 1.0  # путь другой группы — разводим
            if side_k:
                w_ = wrong(c)
                if w_:
                    base += side_k * min(w_, 20.0)
            return base

        return cost

    # ================================================================= swarms
    def _update_axis(self, infos: list[MouseInfo]) -> None:
        """Ось похода «начало -> центр»: от неё считаются фланги (рои и группы рывка)."""
        k = self.k
        if self.axis is None or self.axis[1] != k.expedition:
            pts = [self.positions_raw[i.id] for i in infos if i.id in self.positions_raw]
            origin = k.exp_spawn
            if origin is None and pts:
                origin = (sum(p[0] for p in pts) // len(pts), sum(p[1] for p in pts) // len(pts))
            self.axis = (origin or k.center, k.expedition)

    def _assign_swarms(self, infos: list[MouseInfo]) -> None:
        cfg = self.cfg
        probes = [i.id for i in infos if self.roles.get(i.id) == PROBE]
        n = max(1, cfg.swarms)
        self.swarm = {mid: s for mid, s in self.swarm.items() if mid in probes}
        for mid in sorted(probes):
            if mid not in self.swarm:
                sizes = [sum(1 for v in self.swarm.values() if v == s) for s in range(n)]
                self.swarm[mid] = sizes.index(min(sizes))
        # Бегун роя — первый по id (стабильно), остальные — исследователи.
        self.runners: set[str] = set()
        for s in range(n):
            members = sorted(mid for mid, v in self.swarm.items() if v == s)
            if members:
                self.runners.add(members[0])
        self.active_swarms = len(set(self.swarm.values()))

    def _wrong_side(self, mid: str) -> Callable[[Vec2], float]:
        """Насколько клетка заходит на чужой фланг (клеток за пределами swarm_margin).
        Фланги — стороны от линии «начало похода -> центр»: рой 0 слева, рой 1 справа.
        В фазе рывка вместо роёв — группы (пара 0 слева, пара 1 справа, одиночка без фланга)."""
        if self.phase == PHASE_RUSH:
            return self._flank(self.group_flank.get(self.group_of.get(mid, -1)))
        s = self.swarm.get(mid)
        if s is None or self.active_swarms < 2 or s > 1:
            return self._flank(None)
        return self._flank(s)

    def _flank(self, s: int | None) -> Callable[[Vec2], float]:
        if s is None or self.axis is None:
            return lambda c: 0.0
        (ox, oy), _ = self.axis
        cx, cy = self.k.center
        vx, vy = cx - ox, cy - oy
        norm = max(1.0, (vx * vx + vy * vy) ** 0.5)
        sign = 1.0 if s == 0 else -1.0
        margin = self.cfg.swarm_margin

        ax, ay = -sign * vx / norm, -sign * vy / norm

        def wrong(c: Vec2) -> float:
            v = ax * (c[1] - oy) - ay * (c[0] - ox) - margin
            return v if v > 0.0 else 0.0

        return wrong

    def log_fields(self) -> dict[str, Any]:
        """Опциональные поля для JSONL (префикс scouts_), визуализатор может их игнорировать."""
        k = self.k
        kinds = {}
        for g, ms in self.groups.items():
            for i, mid in enumerate(ms):
                kinds[mid] = [g, "solo" if len(ms) == 1 else ("leader" if i == 0 else "follower")]
        return {
            "scouts_phase": self.phase,
            "scouts_groups": kinds,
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
            "scouts_frontier_count": len(k.frontier),
            "scouts_threat_count": len(getattr(self, "enemy_threat", ())),
            # Враги в state не пишутся в JSONL — компактно: [id[:8], x, y, facing, hp, dashCooldown, возраст].
            "scouts_enemies": [
                [str(en.get("id"))[:8], *(pt(en.get("position")) or (0, 0)), str(en.get("facing", ""))[:1],
                 int(en.get("hp") or 0), int(en.get("dashCooldown") or 0), age]
                for en, age in getattr(self, "enemies", ())
            ],
            "scouts_flees": getattr(self, "flees", 0),
            "scouts_dashes": getattr(self, "events_dash", 0),
            "scouts_dead_count": len(k.dead),
            "scouts_explore": {mid: list(t[0]) for mid, t in self.explore.items()},
            "scouts_swarms": {mid: (s, "runner" if mid in getattr(self, "runners", ()) else "explorer") for mid, s in self.swarm.items()},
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
        if self.cfg.dash_attack:
            cmd = self._dash(m)
            if cmd is not None:
                return cmd
        if hp <= self.cfg.flee_hp and pos in self.enemy_threat:
            cmd = self._flee(m)
            if cmd is not None:
                return cmd
        if self._leaving_spawn(pos) and role != SPAWN_LOOT and self._slow(str(m["id"])):
            cmd = self._escape_spawn(m)
            if cmd is not None:
                return cmd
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
        # Взять нечего — не стоим до конца фазы, сразу работаем по будущей роли.
        mid = str(m["id"])
        if self.post_roles.get(mid) == PROBE:
            return self._probe(m)
        return self._carrier(m)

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

        mode = self.cfg.explore_mode
        explorer = mid in self.swarm and mid not in self.runners
        if mode >= 2 or explorer:
            cmd = self._explore(m)
            if cmd is not None:
                return cmd

        # Оптимистичный A* к выходу сквозь туман: тупики и исхоженные клетки в нём дорогие,
        # поэтому после отката из тупика зонд не лезет в него снова.
        cost = self._probe_cost(mid)
        path = self._cached_probe_path(mid, pos, cost)
        if path is None:
            res = search(pos, cost, target=k.center, max_expansions=self._budget(self.probe_budget), weight=1.5)
            if k.center not in res.dist and mode >= 1:
                # До выхода поиск не дотянулся: вместо «клетки, ближайшей к центру по прямой»
                # (это и есть ловушка-карман, где зонд топчется) — исследуем лучшую ветку.
                cmd = self._explore(m)
                if cmd is not None:
                    self.probe_cache.pop(mid, None)
                    return cmd
            goal = k.center if k.center in res.dist else res.best
            path = res.path_to(goal)
            self.probe_cache[mid] = (path, k.turn)
        if path:
            self.goals[mid] = list(path[-1])
        self.probe_cells.update(path)
        return self._follow(m, path, forbid_end=self._probe_forbid)

    # ================================================================= maze exploration
    def _explore(self, m: dict[str, Any]) -> dict[str, Any] | None:
        """Разведка как исследование лабиринта, а не прямой A* сквозь туман.

        - Цель — клетка границы (известный пол рядом с неизвестным). Пройденное известно целиком
          (мышь видит 4 соседей), поэтому в уже исхоженные места зонд не возвращается.
        - Оценка цели = путь до неё по известному полу + вес * манхэттен до выхода − «сколько
          неизвестного рядом». При весе 1 это оптимистичная длина всего маршрута до выхода:
          зонд идёт в ветку, которая скорее всего ведёт к выходу, а упёршись в тупик,
          откатывается к следующей лучшей развилке (её стоимость уже учитывает дорогу назад).
        - Тупики (заливка в Knowledge.dead) целями не бывают и дороги через них дорогие.
        - Цель удерживается, пока новая не лучше на switch_margin: без метаний туда-сюда.
        - Цели других зондов штрафуются: зонды расходятся по разным ветвям.
        - Не приблизились к цели за target_patience ходов — цель в бан.
        """
        k, cfg = self.k, self.cfg
        mid = str(m["id"])
        pos = self.positions[mid]
        self.last_explore_path = None
        res = search(
            pos,
            self._probe_cost(mid, known_only=True),
            max_expansions=self._budget(min(self.probe_budget, cfg.explore_expansions)),
        )

        cur = self.explore.get(mid)
        if cur is not None:
            tgt, best_d, improved = cur
            d_now = res.dist.get(tgt)
            if tgt not in k.frontier or tgt in k.dead or d_now is None:
                cur = None
            elif d_now < best_d:
                cur[1], cur[2] = d_now, k.turn
            elif k.turn - improved >= cfg.target_patience:
                k.bad_targets[tgt] = k.turn + cfg.bad_target_ttl
                cur = None
        if cur is None:
            self.explore.pop(mid, None)

        w = (cfg.stalled_goal_weight_pct if k.stalled else cfg.goal_weight_pct) / 100.0
        speed = max(1, int(m.get("speed") or 5))
        others = [t[0] for i, t in self.explore.items() if i != mid]
        bad = k.bad_targets
        wrong = self._wrong_side(mid)
        side_k = cfg.swarm_score_pct / 100.0
        best: tuple[float, Vec2] | None = None
        cur_score: float | None = None
        for c, d in res.dist.items():
            if c not in k.frontier or c in k.dead or c in self.sweep_hard:
                continue
            if bad.get(c, -1) > k.turn:
                continue
            if self._leaving_spawn(c):
                continue  # граница в своей зоне спавна: разведка там — это стоянка под стоком HP
            # Путь считаем в ходах: 1 шаг и 5 шагов стоят одинаково один ход, поэтому
            # предпочтительна граница, до которой дойдём на полной скорости (не ползём по клетке).
            turns_d = -(-max(d, 1.0) // speed) * speed
            score = turns_d + 0.1 * d + w * k.dist_to_center(c) - 1.5 * k.unknown_neighbors(c)
            score += side_k * wrong(c)
            t = self.enemy_threat.get(c)
            if t:
                score += 2.0 * t  # граница у врага — плохая цель (стоять там и разведывать)
            if any(manhattan(c, o) <= cfg.crowd_radius for o in others):
                score += cfg.crowd_penalty
            if cur is not None and c == cur[0]:
                cur_score = score
            if best is None or score < best[0]:
                best = (score, c)
        if best is None:
            return None
        if cur is not None and cur_score is not None and cur_score <= best[0] + cfg.switch_margin:
            target = cur[0]
        else:
            target = best[1]
            self.explore[mid] = [target, res.dist[target], k.turn]

        path = res.path_to(target)
        if len(path) < speed:
            path = path + self._into_fog(path[-1] if path else pos, speed - len(path), {pos, *path})
        if not path:
            return None
        self.last_explore_path = path
        self.goals[mid] = list(target)
        self.probe_cells.update(path)
        # «Не заканчивать ход на монетах» — правило зонда фазы ролей (монеты несёт носильщик).
        # В рывке лут не важен, а у спавна монеты повсюду: с запретом мышь стояла (живой test-18).
        forbid = None if self.phase == PHASE_RUSH else self._probe_forbid
        return self._follow(m, path, forbid_end=forbid)

    def _into_fog(self, start: Vec2, steps: int, used: set[Vec2]) -> list[Vec2]:
        """Продолжение пути за границу: шагаем в неизвестное, ближе к центру.
        Стена прервёт ход (reason=wall) — Knowledge её запомнит, это тоже разведка."""
        k = self.k
        out: list[Vec2] = []
        cur = start
        for _ in range(steps):
            opts = []
            for dx, dy in STEPS:
                n = (cur[0] + dx, cur[1] + dy)
                if n in used or n in self.sweep_hard or not k.in_disc(n):
                    continue
                if k.is_known(n):
                    if not k.is_open(n) or n in k.dead:
                        continue
                    rank = 1 if n in k.frontier else 2
                else:
                    rank = 0
                opts.append((rank, k.dist_to_center(n), n))
            if not opts:
                break
            opts.sort()
            if opts[0][0] == 2:
                break  # дальше только исследованное — не уходим с границы
            cur = opts[0][2]
            out.append(cur)
            used.add(cur)
        return out

    def _near_walls(self, c: Vec2) -> int:
        """Сколько соседей клетки тумана — известные стены. Стены лабиринта толстые (2 клетки),
        туман вплотную к стене — скорее всего тоже стена: путь «вбок в туман» вдоль стены
        давал удар о стену каждый ход (шаг 1 из 5)."""
        walls = self.k.walls
        x, y = c
        return ((x + 1, y) in walls) + ((x - 1, y) in walls) + ((x, y + 1) in walls) + ((x, y - 1) in walls)

    def _occupied(self, mid: str) -> set[Vec2]:
        """Клетки, где в момент нашего хода будет стоять другая мышь: концы уже спланированных
        и текущие позиции ещё не спланированных (ход выполняется в порядке команд)."""
        out = set(self.reserved_ends)
        for other, p in self.positions.items():
            if other != mid and other not in self.emitted:
                out.add(p)
        return out

    def _cached_probe_path(self, mid: str, pos: Vec2, cost, cache=None, max_age: int = 4) -> list[Vec2] | None:
        """Остаток прошлого пути зонда, если он свежий и всё ещё проходим."""
        cached = (self.probe_cache if cache is None else cache).get(mid)
        if cached is None:
            return None
        path, made = cached
        if self.k.turn - made > max_age or pos not in path:
            return None
        rest = path[path.index(pos) + 1 :]
        if len(rest) < 8:
            return None
        if any(cost(c) is None or c in self.sweep_hard for c in rest):
            return None
        occ = self._occupied(mid)
        if any(c in occ for c in rest[:6]):
            return None  # впереди встала другая мышь — перестроим путь в обход
        return rest

    def _carrier(self, m: dict[str, Any]) -> dict[str, Any] | None:
        k = self.k
        mid = str(m["id"])
        pos = self.positions[mid]
        coins = mouse_coins(m)
        coin_cap, _ = pocket_caps(m)
        # Лут — в пределах крюка (локальная Дейкстра), выход — A* по безопасному слою: полная заливка
        # слоя на каждого носильщика стоила ~100 мс на мышь, когда слой разрастается.
        res = self._safe_search(m, max_dist=self.cfg.loot_detour)
        ex = self._safe_exit_search(m)
        exit_cell = self._reachable_exit(ex)
        exit_d = ex.dist.get(exit_cell, INF) if exit_cell else INF

        late = self.turns_left <= exit_d + self.cfg.evac_time_margin
        if exit_cell and (coins >= self.cfg.evac_coins or coins >= coin_cap or late):
            self.goals[mid] = list(exit_cell)
            return self._follow(m, ex.path_to(exit_cell))

        behind = self.frontier_d is not None and k.dist_to_center(pos) - self.frontier_d > self.cfg.lag
        detour = 8 if behind else self.cfg.loot_detour
        cmd = self._go_loot(m, res, max_dist=detour, coins_ok=coins < coin_cap)
        if cmd is not None:
            return cmd
        if exit_cell:  # лута больше нет, маршрут есть — уходим с тем, что есть
            self.goals[mid] = list(exit_cell)
            return self._follow(m, ex.path_to(exit_cell))
        cmd = self._advance(m, self._safe_search(m))
        if cmd is None and coins == 0:
            # Безопасный слой кончился, а терять нечего — не ждём зондов, разведываем сами.
            cmd = self._explore(m)
        return cmd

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

        ex = self._safe_exit_search(m)
        exit_cell = self._reachable_exit(ex)
        if exit_cell:
            self.goals[mid] = list(exit_cell)
            return self._follow(m, ex.path_to(exit_cell))
        cmd = self._advance(m, self._safe_search(m))
        if still[mid] >= self.RETREAT_STUCK_RELEASE and (cmd is None or not cmd.get("path")):
            return self._probe(m)  # по безопасному слою идти некуда — пробиваемся к центру как зонд
        return cmd

    # ================================================================= movement helpers
    def _safe_search(self, m: dict[str, Any], max_dist: float = 400):
        return search(
            self.positions[str(m["id"])],
            self._carrier_cost,
            max_dist=max_dist,
            max_expansions=self._budget(self.cfg.search_expansions),
        )

    def _safe_exit_search(self, m: dict[str, Any]):
        """A* до выхода только по безопасному слою (для эвакуации)."""
        return search(
            self.positions[str(m["id"])],
            self._carrier_cost,
            target=self.k.center,
            max_expansions=self._budget(self.cfg.search_expansions),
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
        t = self.enemy_threat.get(c)
        if t:
            cost += 2.0 * self.cfg.enemy_cost * (0.5 + t / 10.0)
        return cost

    def _probe_cost(self, mid: str, known_only: bool = False) -> Callable[[Vec2], Optional[float]]:
        k = self.k
        trail = set(self.k.trails.get(mid, ())) if k.stalled else set()
        dead, visits = k.dead, k.visits
        threat, enemy_k = self.enemy_threat, float(self.cfg.enemy_cost)
        hp = int((self.mice_by_id.get(mid) or {}).get("hp") or 100)
        fragile = float(self.cfg.fragile_cost) if hp <= self.cfg.fragile_hp else 0.0
        wrong = self._wrong_side(mid)
        side_k = self.cfg.swarm_cost_pct / 100.0
        walls, spawn_blocks, hatches, teleports = k.walls, k.spawn_blocks, k.hatches, k.teleports
        safe, floor, rails, in_disc = k.safe, k.floor, k.rails, k.in_disc
        hard, soft, probe_cells = self.sweep_hard, self.sweep_soft, self.probe_cells
        coin_cells = set(self.memory.coins) | {
            c for c, (key, raw) in self.memory.equipment.items() if key == "bags" and int(raw.get("coins", 1) or 0) > 0
        }

        occ = self._occupied(mid)
        occ_k = float(self.cfg.occupied_cost)
        halo, halo_k = k.spawn_halo, float(self.cfg.spawn_halo_cost)
        near_walls, wall_k = self._near_walls, self.cfg.fog_wall_pct / 100.0
        # Зона спавна дорога только для мыши, которая уже вышла из неё: назад не планируем. Изнутри
        # выходим обычным путём (доплата изнутри уводила A* в обход по извилистому выходу, сим 102/103/105).
        zone = (lambda c, d=0.0: d) if self._own_spawn_zone(self.positions.get(mid, (0, 0))) else self._zone_map.get

        def cost(c: Vec2) -> Optional[float]:
            if c in walls or c in spawn_blocks or c in hatches or c in teleports:
                return None
            if c in hard:
                return 60.0
            if c in occ:
                return occ_k + zone(c, 0.0)
            if c in safe:
                base = 1.0
            elif c in floor:
                # Монеты по пути проверяем проходом насквозь — потом их заберёт носильщик.
                base = (0.9 if c in coin_cells else 1.3) + fragile
            else:
                if known_only or not in_disc(c):
                    return None
                base = 1.6 + fragile + wall_k * near_walls(c)  # туман
            t = threat.get(c)
            if t:
                base += enemy_k * (0.5 + t / 10.0)  # глубже в зоне рывка — дороже: тянет наружу
            if c in soft:
                base += 6.0
            if c in rails:
                base += 2.0
            if halo and c in halo:
                base += halo_k
            z = zone(c)
            if z:
                base += z
            if c in probe_cells:
                base += 1.5  # разводим зонды по разным коридорам
            if c in trail:
                base += 2.0
            if c in dead:
                base += 4.0 if known_only else 20.0  # из тупика выйти можно, заходить — нет
            v = visits.get(c)
            if v:
                base += 0.3 * min(v, 5)  # исхоженное чуть дороже: свежие проходы в приоритете
            if side_k:
                w_ = wrong(c)
                if w_:
                    base += side_k * min(w_, 20.0)  # чужой фланг — дорого: рои расходятся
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
        self.intended[mid] = prefix
        pos = self.positions.get(mid)
        # Ходы выполняются в порядке команд: клетка другой нашей мыши — столкновение, режем до неё.
        # Линия шара (его клетка и ход по направлению, sweep_hard) — режем перед ней: поиск лишь
        # штрафует такие клетки, и путь, где обхода нет, шёл прямо сквозь шар (живой test-21, t653).
        # Если мышь уже стоит на линии — уходить можно и вдоль неё.
        occ = self._occupied(mid)
        hard = self.sweep_hard if pos not in self.sweep_hard else ()
        for i, c in enumerate(prefix):
            if c in occ or c in hard:
                prefix = prefix[:i]
                break
        here_threat = pos in self.enemy_threat
        # Первый проход: не заканчиваем ход в зоне рывка врага. Второй — можно (с монетами — нет),
        # если и так стоим под ударом: лучше сдвинуться, чем стоять.
        threat = self.enemy_threat
        fallback: tuple[tuple[int, int], int] | None = None
        for n in range(len(prefix), 0, -1):
            end = prefix[n - 1]
            if end in self.reserved_ends or end in self.sweep_hard:
                continue
            if forbid_end is not None and forbid_end(end):
                continue
            t = threat.get(end, 0)
            if not t:
                return {"id": mid, "path": [list(c) for c in prefix[:n]]}
            if coins > 0 and not here_threat:
                continue  # с монетами в зону рывка добровольно не входим
            key = (t, -n)  # из зоны не выйти — встаём там, где враг дотянется с наименьшим запасом
            if fallback is None or key < fallback[0]:
                fallback = (key, n)
        if fallback is None:
            return None
        if here_threat and fallback[0][0] > threat.get(pos, 0) and not self._leaving_spawn(pos):
            # Все концы глубже в зоне, чем текущая клетка — _idle отступит на соседнюю.
            # Но не в своей зоне спавна: там верный сток HP хуже возможного рывка врага (живой test-18:
            # ведомый в кармане у спавна «прятался» от призрака врага и сгорел).
            return None
        return {"id": mid, "path": [list(c) for c in prefix[: fallback[1]]]}

    def _idle(self, m: dict[str, Any]) -> dict[str, Any]:
        """Нет хода: уходим с линии шара, иначе поворачиваемся к центру/туману (обзор)."""
        k = self.k
        mid = str(m["id"])
        pos = self.positions[mid]
        if pos in self.sweep_hard or pos in self.enemy_threat:
            # Уходим с линии шара / из зоны рывка врага. Сначала на проверенную клетку; непроверенная
            # (возможный люк, 50 HP) лучше верного попадания шара (75 HP).
            options = [
                n
                for n in ((pos[0] + dx, pos[1] + dy) for dx, dy in STEPS)
                if n not in self.sweep_hard
                and self.enemy_threat.get(n, 0) <= self.enemy_threat.get(pos, 0)
                and not k.is_blocked(n)
                and not k.is_trap(n)
                and n in k.floor
                and n not in self.reserved_ends
            ]
            options.sort(key=lambda n: (self.enemy_threat.get(n, 0), not k.is_safe(n)))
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

    # ================================================================= enemies
    def _update_enemies(self, state: dict[str, Any]) -> list[tuple[dict[str, Any], int]]:
        """Видимые враги + «призраки» ушедших из вида (до enemy_ghost_turns ходов). -> [(враг, возраст)]"""
        turn = self.k.turn
        for en in state.get("enemy") or ():
            if isinstance(en, dict) and en.get("id") and pt(en.get("position")) is not None:
                self.enemy_mem[str(en["id"])] = (en, turn)
        # Новый раунд/откат номера хода — старые снимки не годятся.
        self.enemy_mem = {i: v for i, v in self.enemy_mem.items() if 0 <= turn - v[1]}
        out = []
        for eid, (en, seen) in list(self.enemy_mem.items()):
            age = turn - seen
            if age > self.cfg.enemy_ghost_turns or int(en.get("hp") or 0) <= 0:
                del self.enemy_mem[eid]
                continue
            out.append((en, age))
        return out

    def _enemy_threat(self) -> dict[Vec2, int]:
        """Клетки, куда враг может ударить рывком на этом ходу: путь (не прямая!) длиной
        до 8 + (speed-5) + 1 от врага с готовым рывком. Призраку (не виден 1 ход) — плюс один его ход,
        не больше: раньше зона призрака росла на speed за каждый ход возраста (2 хода — радиус 19,
        ~760 клеток на врага), и с парой врагов «опасно» было всё вокруг (живой test-21: 1000-2800 клеток)."""
        k = self.k
        out: dict[Vec2, int] = {}  # клетка -> «глубина» в зоне (сколько клеток рывка остаётся в запасе)
        for en, age in self.enemies:
            if int(en.get("dashCooldown") or 0) - age > 1:
                continue
            ep = pt(en.get("position"))
            speed = max(1, int(en.get("speed") or 5))
            reach = 8 + (speed - 5) + 1 + (speed if age > 0 else 0)
            frontier = [ep]
            seen = {ep}
            out[ep] = max(out.get(ep, 0), reach + 1)
            for step in range(1, reach + 1):
                nxt = []
                for c in frontier:
                    for dx, dy in STEPS:
                        n = (c[0] + dx, c[1] + dy)
                        if n in seen or k.is_blocked(n):
                            continue
                        seen.add(n)
                        nxt.append(n)
                        depth = reach + 1 - step
                        if out.get(n, 0) < depth:
                            out[n] = depth
                frontier = nxt
        return out

    def _dash(self, m: dict[str, Any]) -> dict[str, Any] | None:
        """Бьём первыми, если враг подставился: удар убивает, или в спину (50) пока мы целы и пусты.
        Рывок идёт по пути, последний шаг — по нашему взгляду (голова при рывке не поворачивается)."""
        if int(m.get("dashCooldown") or 0) > 0:
            return None
        face = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}.get(str(m.get("facing", "")))
        if face is None:
            return None
        k = self.k
        mid = str(m["id"])
        pos = self.positions[mid]
        hp = int(m.get("hp") or 0)
        coins = mouse_coins(m)
        dash_range = 8 + (int(m.get("speed") or 5) - 5)
        others = {p for i, p in self.positions.items() if i != mid}
        cfg_ret = bool(self.cfg.dash_retaliate)
        best = None
        for en, age in self.enemies:
            if age > 0 or int(en.get("immunityTurns") or 0) > 0 or not en.get("id"):
                continue
            seen_by = en.get("seenBy")
            if isinstance(seen_by, list) and mid not in {str(x) for x in seen_by}:
                continue  # сервер: «target is not an enemy visible to this mouse» (живой test-21)
            ep = pt(en.get("position"))
            if ep is None or manhattan(pos, ep) > dash_range + 1:
                continue
            stop = (ep[0] - face[0], ep[1] - face[1])
            if not k.is_open(stop) and stop != pos or stop in self.reserved_ends or stop in others:
                continue
            if stop in self.sweep_hard or k.is_trap(stop):
                continue
            dmg = self._dash_damage(en, stop)
            en_hp = int(en.get("hp") or 100)
            kill = dmg >= en_hp and hp > 20
            # В спину (50) — только почти целыми и когда враг не успеет ответить рывком.
            backstab = dmg >= 50 and hp >= 85 and coins == 0 and int(en.get("dashCooldown") or 0) > 1
            # Ответный удар: враг только что бил (перезарядка >= 2 — ответить не успеет), мы целы и пусты.
            # Несколько наших мышей добивают его за ход-два, вместо того чтобы весь поход убегать
            # от погони на равной скорости.
            retaliate = (cfg_ret and dmg >= 20 and hp > self.cfg.flee_hp + 10 and coins == 0
                         and int(en.get("dashCooldown") or 0) >= 2)
            if not (kill or backstab or retaliate):
                continue
            if stop == pos:
                path = [ep]
            else:
                hard = self.sweep_hard
                res = search(pos, lambda c: 1.0 if (k.is_open(c) and c not in others and c not in hard) else None,
                             target=stop, max_dist=dash_range, max_expansions=600)
                if stop not in res.dist:
                    continue
                path = res.path_to(stop) + [ep]
            if len(path) > dash_range + 1:
                continue
            key = (not kill, -int((en.get("pocket") or {}).get("coins", 0) or 0), len(path))
            if best is None or key < best[0]:
                best = (key, str(en["id"]), path)
        if best is None:
            return None
        _, eid, path = best
        self.goals[mid] = list(path[-1])
        self.events_dash = getattr(self, "events_dash", 0) + 1
        return {"id": mid, "target": eid, "path": [list(c) for c in path]}

    @staticmethod
    def _dash_damage(en: dict[str, Any], stop: Vec2) -> int:
        eq = en.get("equipment") or {}
        if isinstance(eq, dict) and int(eq.get("armor", 0) or 0) > 0:
            return 0
        ep = pt(en.get("position")) or stop
        ef = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}.get(str(en.get("facing", "")))
        if ef is None:
            return 20
        dot = (ep[0] - stop[0]) * ef[0] + (ep[1] - stop[1]) * ef[1]
        return 50 if dot > 0 else (20 if dot < 0 else 30)

    def _should_recall(self, infos: list[MouseInfo]) -> bool:
        k = self.k
        if not infos or len(infos) > 3:
            return False
        if any(i.coins > 0 for i in infos):
            return False
        return k.stalled and k.expedition_turn > 2 * self.cfg.stall_turns
