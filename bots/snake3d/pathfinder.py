"""3D-поиск пути (Weighted A* + оценка секторов + 3-шаговый lookahead цепочек мандаринов)."""

from __future__ import annotations

import heapq
import math
import time
from collections import defaultdict, deque
from typing import Any

Vec3 = tuple[int, int, int]

DIRS: tuple[Vec3, ...] = (
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
)


def manhattan(a: Vec3, b: Vec3) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])


def in_bounds(p: Vec3, map_size: Vec3) -> bool:
    return 0 <= p[0] < map_size[0] and 0 <= p[1] < map_size[1] and 0 <= p[2] < map_size[2]


def _to_vec3(raw: Any) -> Vec3:
    return (int(raw[0]), int(raw[1]), int(raw[2]))


def _current_dir(snake: dict[str, Any]) -> Vec3:
    d = _to_vec3(snake.get("direction") or (0, 0, 0))
    if d != (0, 0, 0):
        return d
    return _to_vec3(snake.get("oldDirection") or (0, 0, 0))


def allowed_directions(snake: dict[str, Any]) -> list[Vec3]:
    cur = _current_dir(snake)
    if cur == (0, 0, 0):
        return list(DIRS)
    forbidden = (-cur[0], -cur[1], -cur[2])
    return [d for d in DIRS if d != forbidden]


def _flood_score(
    start: Vec3,
    map_size: Vec3,
    blocked: set[Vec3],
    limit: int = 30,
) -> int:
    """Оценивает объём свободного пространства вокруг точки (защита от тупиков)."""
    if not in_bounds(start, map_size) or start in blocked:
        return 0
    visited = {start}
    q = deque([start])
    while q and len(visited) < limit:
        cur = q.popleft()
        for dx, dy, dz in DIRS:
            nxt = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
            if nxt not in visited and in_bounds(nxt, map_size) and nxt not in blocked:
                visited.add(nxt)
                q.append(nxt)
    return len(visited)


def _reconstruct_path(came_from: dict[Vec3, Vec3], start: Vec3, goal: Vec3) -> list[Vec3]:
    path: list[Vec3] = []
    cur = goal
    while cur != start:
        path.append(cur)
        cur = came_from[cur]
    path.reverse()
    return path


def _astar_path(
    start: Vec3,
    goal: Vec3,
    safe_first_dirs: list[Vec3],
    map_size: Vec3,
    blocked: set[Vec3],
    soft_avoid: set[Vec3],
    max_expansions: int = 1800,
) -> tuple[list[Vec3] | None, bool]:
    """Ищет путь в 3D через Weighted A* (w=1.5); возвращает (путь, reached_goal)."""
    if start == goal or not safe_first_dirs:
        return None, False

    heap: list[tuple[float, int, Vec3]] = []
    best_g: dict[Vec3, int] = {start: 0}
    came_from: dict[Vec3, Vec3] = {}
    best_node = start
    best_h = manhattan(start, goal)

    for d in safe_first_dirs:
        nxt = (start[0] + d[0], start[1] + d[1], start[2] + d[2])
        if nxt == goal:
            return [goal], True
        step_cost = 8 if nxt in soft_avoid else 1
        # Лёгкий штраф за полёт в упор к стене (если за nxt сразу стена, лучше свернуть заранее)
        beyond = (nxt[0] + d[0], nxt[1] + d[1], nxt[2] + d[2])
        if nxt != goal and (not in_bounds(beyond, map_size) or beyond in blocked):
            step_cost += 2
        best_g[nxt] = step_cost
        came_from[nxt] = start
        h = manhattan(nxt, goal)
        if h < best_h:
            best_h = h
            best_node = nxt
        heapq.heappush(heap, (step_cost + 1.5 * h, step_cost, nxt))

    expansions = 0
    while heap and expansions < max_expansions:
        _, g, cur = heapq.heappop(heap)
        if g > best_g.get(cur, 10**9):
            continue
        expansions += 1

        if cur == goal:
            return _reconstruct_path(came_from, start, goal), True

        h_cur = manhattan(cur, goal)
        if h_cur < best_h:
            best_h = h_cur
            best_node = cur

        for dx, dy, dz in DIRS:
            nxt = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
            if not in_bounds(nxt, map_size) or nxt in blocked:
                continue
            step_cost = 8 if nxt in soft_avoid and nxt != goal else 1
            ng = g + step_cost
            if ng < best_g.get(nxt, 10**9):
                best_g[nxt] = ng
                came_from[nxt] = cur
                f = ng + 1.5 * manhattan(nxt, goal)
                heapq.heappush(heap, (f, ng, nxt))

    if best_node != start:
        return _reconstruct_path(came_from, start, best_node), False
    return None, False


def _pick_safe_fallback(
    head: Vec3,
    valid_dirs: list[Vec3],
    map_size: Vec3,
    blocked: set[Vec3],
    soft_avoid: set[Vec3],
    goal_hint: Vec3 | None,
) -> Vec3 | None:
    """Выбирает самый безопасный шаг с запасом пространства и движением к цели/центру."""
    target = goal_hint or (map_size[0] // 2, map_size[1] // 2, map_size[2] // 2)
    best_score: tuple[int, int, int] | None = None
    best_dir: Vec3 | None = None

    for d in valid_dirs:
        nxt = (head[0] + d[0], head[1] + d[1], head[2] + d[2])
        if not in_bounds(nxt, map_size) or nxt in blocked:
            continue
        space = _flood_score(nxt, map_size, blocked, limit=30)
        safe_bonus = 0 if nxt in soft_avoid else 1
        dist_bias = -manhattan(nxt, target)
        score = (space, safe_bonus, dist_bias)
        if best_score is None or score > best_score:
            best_score = score
            best_dir = d

    return best_dir


def _sector_key(p: Vec3) -> Vec3:
    return (p[0] // 30, p[1] // 30, p[2] // 30)


def _enemy_motion(geom: list[Any], lookback: int = 5) -> tuple[Vec3, Vec3, tuple[float, float, float]]:
    """Возвращает `(head, cur_dir, norm_trend_vec)` врага по его последним сегментам."""
    head = _to_vec3(geom[0])
    cur_dir: Vec3 = (0, 0, 0)
    if len(geom) >= 2:
        nxt = _to_vec3(geom[1])
        cur_dir = (head[0] - nxt[0], head[1] - nxt[1], head[2] - nxt[2])

    tail_idx = min(len(geom) - 1, lookback)
    if tail_idx >= 1:
        anchor = _to_vec3(geom[tail_idx])
        tx, ty, tz = head[0] - anchor[0], head[1] - anchor[1], head[2] - anchor[2]
        norm = math.sqrt(tx * tx + ty * ty + tz * tz)
        trend = (tx / norm, ty / norm, tz / norm) if norm > 1e-6 else (0.0, 0.0, 0.0)
    else:
        trend = (0.0, 0.0, 0.0)
    return head, cur_dir, trend


def _enemy_effective_dist(
    eh: Vec3,
    cur_dir: Vec3,
    trend: tuple[float, float, float],
    goal: Vec3,
) -> int:
    """Оценивает дистанцию врага до цели с учётом его направления и глобального тренда."""
    d = manhattan(eh, goal)
    gx, gy, gz = goal[0] - eh[0], goal[1] - eh[1], goal[2] - eh[2]
    g_norm = math.sqrt(gx * gx + gy * gy + gz * gz)
    if g_norm < 1e-6:
        return 0

    # Косинус между глобальным трендом врага и направлением к цели
    cos_trend = (trend[0] * gx + trend[1] * gy + trend[2] * gz) / g_norm
    dot_cur = cur_dir[0] * gx + cur_dir[1] * gy + cur_dir[2] * gz

    if cur_dir != (0, 0, 0) and dot_cur <= 0 and cos_trend < -0.2:
        # Враг летит в обратную сторону и не может развернуться на 180° за 1 тик
        return d + 3
    if cos_trend > 0.55 and d > 1:
        # Враг уже направлен прямо на этот мандарин
        return d - 1
    return d


def _compute_sector_attractiveness(
    foods: list[tuple[Vec3, float, int]],
    enemy_profiles: list[tuple[Vec3, Vec3, tuple[float, float, float]]],
) -> tuple[dict[Vec3, float], dict[Vec3, Vec3]]:
    """Считает привлекательность 3D-секторов (30x30x30) и центр масс лучших мандаринов в каждом."""
    sec_pts: dict[Vec3, float] = defaultdict(float)
    sec_cnt: dict[Vec3, int] = defaultdict(int)
    sec_sum_pos: dict[Vec3, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])

    for pos, weight, _ in foods:
        sk = _sector_key(pos)
        sec_pts[sk] += weight
        sec_cnt[sk] += 1
        sec_sum_pos[sk][0] += pos[0] * weight
        sec_sum_pos[sk][1] += pos[1] * weight
        sec_sum_pos[sk][2] += pos[2] * weight

    sec_enemies: dict[Vec3, float] = defaultdict(float)
    for eh, _, trend in enemy_profiles:
        ek = _sector_key(eh)
        sec_enemies[ek] += 1.0
        # Проецируем глобальный тренд врага на 18 клеток вперёд для учёта будущей конкуренции в секторе
        if trend != (0.0, 0.0, 0.0):
            proj = (
                int(eh[0] + trend[0] * 18.0),
                int(eh[1] + trend[1] * 18.0),
                int(eh[2] + trend[2] * 18.0),
            )
            pk = _sector_key(proj)
            if pk != ek:
                sec_enemies[pk] += 0.6

    attract: dict[Vec3, float] = {}
    centroids: dict[Vec3, Vec3] = {}
    for sk, total_w in sec_pts.items():
        cnt = sec_cnt[sk]
        competition = 1.0 + 0.75 * sec_enemies.get(sk, 0.0)
        density_bonus = 1.0 + 0.06 * cnt
        attract[sk] = (total_w * density_bonus) / competition
        if total_w > 0:
            centroids[sk] = (
                int(sec_sum_pos[sk][0] / total_w),
                int(sec_sum_pos[sk][1] / total_w),
                int(sec_sum_pos[sk][2] / total_w),
            )
    return attract, centroids


def _rank_chain_targets(
    head: Vec3,
    available_foods: list[tuple[Vec3, float, int]],
    sector_attract: dict[Vec3, float],
    prev_goal: Vec3 | None,
) -> tuple[list[tuple[float, Vec3, int]], list[tuple[float, Vec3, int]]]:
    """Строит 1..3-шаговые цепочки мандаринов подряд и ранжирует их по средним очкам на шаг.

    Возвращает `(winnable_candidates, fallback_candidates)` для первого мандарина `M1`.
    """
    # Предварительно отбираем топ-16 потенциальных стартовых целей для скорости
    scored_m1: list[tuple[float, Vec3, float, int, int]] = []
    fallback: list[tuple[float, Vec3, int]] = []

    for pos, weight, enemy_dist in available_foods:
        d1 = manhattan(head, pos)
        sec_val = sector_attract.get(_sector_key(pos), 0.0)
        base_score = (weight + 0.04 * sec_val) / (d1 + 1.0)
        if d1 < enemy_dist:
            scored_m1.append((base_score, pos, weight, enemy_dist, d1))
        elif d1 == enemy_dist:
            scored_m1.append((base_score * 0.45, pos, weight, enemy_dist, d1))
        else:
            fallback.append((base_score * 0.1, pos, enemy_dist))

    scored_m1.sort(key=lambda x: x[0], reverse=True)
    top_m1 = scored_m1[:14]

    # Для 2-го и 3-го шага берём пул из топ-36 ближайших/лучших мандаринов
    pool = scored_m1[:36]
    best_by_m1: dict[Vec3, tuple[float, Vec3, int]] = {}

    for base_s, m1, w1, ed1, d1 in top_m1:
        tie_factor = 0.45 if d1 == ed1 else 1.0
        # Цепочка длиной 1
        best_val = (w1 / max(1, d1)) * tie_factor
        best_end = m1

        # Цепочки длиной 2 и 3
        m2_cands: list[tuple[float, Vec3, float, int]] = []
        for _, m2, w2, ed2, _ in pool:
            if m2 == m1:
                continue
            d12 = manhattan(m1, m2)
            cum2 = d1 + d12
            if cum2 < ed2:
                m2_cands.append((w2 / (d12 + 1.0), m2, w2, cum2))
        m2_cands.sort(key=lambda x: x[0], reverse=True)

        for _, m2, w2, cum2 in m2_cands[:3]:
            val2 = ((w1 + 0.85 * w2) / max(1, cum2)) * tie_factor
            if val2 > best_val:
                best_val = val2
                best_end = m2

            # Шаг 3
            best_m3_score = -1.0
            best_m3_pos = m2
            for _, m3, w3, ed3, _ in pool:
                if m3 == m1 or m3 == m2:
                    continue
                d23 = manhattan(m2, m3)
                cum3 = cum2 + d23
                if cum3 < ed3:
                    val3 = ((w1 + 0.85 * w2 + 0.70 * w3) / max(1, cum3)) * tie_factor
                    if val3 > best_m3_score:
                        best_m3_score = val3
                        best_m3_pos = m3
            if best_m3_score > best_val:
                best_val = best_m3_score
                best_end = best_m3_pos

        # Бонус за привлекательность конечного сектора (плотность/очки/конкуренция)
        end_sec_bonus = 0.02 * sector_attract.get(_sector_key(best_end), 0.0) / (d1 + 10.0)
        final_score = max(best_val + end_sec_bonus, base_s * 0.5)
        if prev_goal == m1:
            final_score *= 1.15
        best_by_m1[m1] = (final_score, m1, ed1)

    winnable = sorted(best_by_m1.values(), key=lambda x: x[0], reverse=True)
    fallback.sort(key=lambda x: x[0], reverse=True)
    return winnable, fallback


def plan_moves(
    state: dict[str, Any],
    prev_targets: dict[str, Vec3] | None = None,
    collect_suspicious_radius: int = 0,
) -> list[dict[str, Any]]:
    """Планирует команды движения для всех живых змеек игрока."""
    commands, _ = plan_moves_with_paths(
        state, prev_targets, collect_suspicious_radius=collect_suspicious_radius
    )
    return commands


def plan_moves_with_paths(
    state: dict[str, Any],
    prev_targets: dict[str, Vec3] | None = None,
    collect_suspicious_radius: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, list[list[int]]]]:
    """Планирует команды движения и возвращает также найденные 3D-пути для визуализации."""
    raw_map = state.get("mapSize") or [180, 180, 60]
    map_size = _to_vec3(raw_map)

    # 1. Жёсткие препятствия: блоки-преграды, тела врагов и тела всех наших змеек
    blocked: set[Vec3] = set()
    for f in state.get("fences") or ():
        blocked.add(_to_vec3(f))

    enemy_danger: set[Vec3] = set()
    enemy_profiles: list[tuple[Vec3, Vec3, tuple[float, float, float]]] = []
    for enemy in state.get("enemies") or ():
        if enemy.get("status") == "dead":
            continue
        geom = enemy.get("geometry") or ()
        for seg in geom:
            blocked.add(_to_vec3(seg))
        if geom:
            eh, cur_dir, trend = _enemy_motion(geom)
            enemy_profiles.append((eh, cur_dir, trend))
            for dx, dy, dz in DIRS:
                np = (eh[0] + dx, eh[1] + dy, eh[2] + dz)
                if in_bounds(np, map_size):
                    enemy_danger.add(np)
            # Предсказываем продолжение курса головы врага на 2 шага вперёд
            if cur_dir != (0, 0, 0):
                for step in (1, 2):
                    fp = (
                        eh[0] + cur_dir[0] * step,
                        eh[1] + cur_dir[1] * step,
                        eh[2] + cur_dir[2] * step,
                    )
                    if in_bounds(fp, map_size):
                        enemy_danger.add(fp)

    snakes = state.get("snakes") or ()
    for s in snakes:
        if s.get("status") == "dead":
            continue
        for seg in s.get("geometry") or ():
            blocked.add(_to_vec3(seg))

    special = state.get("specialFood") or {}
    golden_set = {_to_vec3(c) for c in (special.get("golden") or ())}
    suspicious_set = {_to_vec3(c) for c in (special.get("suspicious") or ())}

    soft_avoid = enemy_danger | suspicious_set

    # 2. Все безопасные мандарины + оценка гонки с врагами и карта привлекательности секторов
    foods: list[tuple[Vec3, float, int]] = []
    suspicious_foods: list[tuple[Vec3, float, int]] = []
    normal_pts_sum = 0.0
    normal_pts_cnt = 0
    for item in state.get("food") or ():
        c = _to_vec3(item["c"])
        if c in blocked:
            continue
        enemy_min_dist = min(
            (_enemy_effective_dist(eh, cur_dir, trend, c) for eh, cur_dir, trend in enemy_profiles),
            default=10**9,
        )
        if c in suspicious_set:
            if collect_suspicious_radius > 0:
                suspicious_foods.append((c, 0.0, enemy_min_dist))
            continue
        pts = int(item.get("points", 0))
        if pts <= 0 and c not in golden_set:
            continue
        weight = float(pts if pts > 0 else 50)
        normal_pts_sum += weight
        normal_pts_cnt += 1
        if c in golden_set:
            weight *= 1.5
        foods.append((c, weight, enemy_min_dist))

    avg_normal_pts = (normal_pts_sum / normal_pts_cnt) if normal_pts_cnt > 0 else 30.0

    sector_attract, sector_centroids = _compute_sector_attractiveness(foods, enemy_profiles)

    commands: list[dict[str, Any]] = []
    paths_by_id: dict[str, list[list[int]]] = {}
    claimed_food: set[Vec3] = set()
    reserved_next: set[Vec3] = set()

    # 3. Очередь приоритетов: более длинные змейки считаются первыми (при равной длине стабильно по id)
    ordered_snakes = sorted(
        (s for s in snakes if s.get("status") == "alive" and s.get("geometry")),
        key=lambda s: (-len(s["geometry"]), s["id"]),
    )
    all_own_heads = {s["id"]: _to_vec3(s["geometry"][0]) for s in ordered_snakes}
    assigned_snakes: set[str] = set()
    own_path_avoid: set[Vec3] = set()

    for snake in ordered_snakes:
        geom = snake["geometry"]
        snake_id = snake["id"]
        head = _to_vec3(geom[0])
        valid_dirs = allowed_directions(snake)
        local_blocked = (blocked | reserved_next) - {head}

        min_space = min(20, len(geom) + 4)
        non_blocking_dirs = [
            d
            for d in valid_dirs
            if in_bounds((head[0] + d[0], head[1] + d[1], head[2] + d[2]), map_size)
            and (head[0] + d[0], head[1] + d[1], head[2] + d[2]) not in local_blocked
        ]
        safe_dirs = [
            d
            for d in non_blocking_dirs
            if _flood_score(
                (head[0] + d[0], head[1] + d[1], head[2] + d[2]),
                map_size,
                local_blocked,
                limit=min_space,
            )
            >= min_space
        ]
        if not safe_dirs:
            safe_dirs = non_blocking_dirs

        # Фильтруем цели: не отбираем мандарин, к которому другая наша свободная змейка заметно ближе
        available_foods: list[tuple[Vec3, float, int]] = []
        for f in foods:
            fpos = f[0]
            if fpos in claimed_food:
                continue
            my_d = manhattan(head, fpos)
            other_closer = any(
                oid != snake_id
                and oid not in assigned_snakes
                and manhattan(ohead, fpos) + 2 < my_d
                for oid, ohead in all_own_heads.items()
            )
            if other_closer:
                available_foods.append((fpos, f[1] * 0.2, f[2]))
            else:
                available_foods.append(f)

        snake_soft_avoid = set(soft_avoid)
        if collect_suspicious_radius > 0:
            for spos, _, sed in suspicious_foods:
                if spos in claimed_food:
                    continue
                if manhattan(head, spos) <= collect_suspicious_radius:
                    snake_soft_avoid.discard(spos)
                    # Ставим высокий локальный вес (x1.4 от среднего), чтобы рядом змейка его брала
                    available_foods.append((spos, max(25.0, avg_normal_pts * 1.4), sed))

        prev_goal = prev_targets.get(snake_id) if prev_targets is not None else None
        winnable_candidates, fallback_candidates = _rank_chain_targets(
            head, available_foods, sector_attract, prev_goal
        )

        local_soft_avoid = snake_soft_avoid | own_path_avoid
        chosen_dir: Vec3 | None = None
        chosen_goal: Vec3 | None = None
        chosen_path: list[Vec3] | None = None
        tie_backup: tuple[Vec3, Vec3, list[Vec3]] | None = None
        partial_backup: tuple[Vec3, Vec3, list[Vec3]] | None = None
        snake_deadline = time.monotonic() + 0.045

        for _, goal, enemy_min_dist in winnable_candidates[:4]:
            if time.monotonic() > snake_deadline:
                break
            path, reached = _astar_path(
                head,
                goal,
                safe_dirs,
                map_size,
                local_blocked,
                local_soft_avoid,
            )
            if not path:
                continue
            nxt = path[0]
            step_dir = (nxt[0] - head[0], nxt[1] - head[1], nxt[2] - head[2])
            if not reached:
                if partial_backup is None:
                    partial_backup = (step_dir, goal, path)
                continue
            our_steps = len(path)
            if our_steps < enemy_min_dist:
                chosen_dir = step_dir
                chosen_goal = goal
                chosen_path = path
                break
            if our_steps == enemy_min_dist and tie_backup is None:
                tie_backup = (step_dir, goal, path)

        if chosen_dir is None and tie_backup is not None:
            chosen_dir, chosen_goal, chosen_path = tie_backup
        elif chosen_dir is None and partial_backup is not None:
            chosen_dir, chosen_goal, chosen_path = partial_backup

        if chosen_dir is None:
            # Если локальных целей нет — стремимся в самый привлекательный сектор
            best_sec_hint = None
            if sector_attract:
                best_sk = max(
                    sector_attract,
                    key=lambda sk: sector_attract[sk]
                    / (manhattan(head, sector_centroids[sk]) + 20.0),
                )
                best_sec_hint = sector_centroids.get(best_sk)
            best_hint = (
                winnable_candidates[0][1]
                if winnable_candidates
                else (fallback_candidates[0][1] if fallback_candidates else best_sec_hint)
            )
            chosen_dir = _pick_safe_fallback(
                head,
                valid_dirs,
                map_size,
                local_blocked,
                local_soft_avoid,
                best_hint,
            )
            chosen_goal = best_hint

        if chosen_dir is not None:
            nxt = (head[0] + chosen_dir[0], head[1] + chosen_dir[1], head[2] + chosen_dir[2])
            reserved_next.add(nxt)
            assigned_snakes.add(snake_id)
            if chosen_path:
                for step_pos in chosen_path[1:4]:
                    own_path_avoid.add(step_pos)
            if chosen_goal is not None:
                claimed_food.add(chosen_goal)
                if prev_targets is not None:
                    prev_targets[snake_id] = chosen_goal
            paths_by_id[snake_id] = (
                [list(p) for p in chosen_path] if chosen_path else [list(nxt)]
            )
            commands.append({"id": snake_id, "direction": list(chosen_dir)})

    return commands, paths_by_id


def predict_next_state(state: dict[str, Any], commands: list[dict[str, Any]]) -> dict[str, Any]:
    """Прогнозирует положение своих змеек на следующем тике после выполнения `commands`."""
    cmd_by_id = {c["id"]: _to_vec3(c["direction"]) for c in commands}
    food_coords = {_to_vec3(item["c"]) for item in (state.get("food") or ())}

    next_snakes: list[dict[str, Any]] = []
    for snake in state.get("snakes") or ():
        s_copy = dict(snake)
        if s_copy.get("status") != "alive" or not s_copy.get("geometry"):
            next_snakes.append(s_copy)
            continue

        sid = s_copy["id"]
        geom = [list(seg) for seg in s_copy["geometry"]]
        cur_dir = cmd_by_id.get(sid) or _current_dir(s_copy)
        if cur_dir != (0, 0, 0):
            head = _to_vec3(geom[0])
            new_head = [head[0] + cur_dir[0], head[1] + cur_dir[1], head[2] + cur_dir[2]]
            if tuple(new_head) in food_coords:
                new_geom = [new_head] + geom
            else:
                new_geom = [new_head] + geom[:-1]
            s_copy["geometry"] = new_geom
            s_copy["oldDirection"] = list(cur_dir)
            s_copy["direction"] = list(cur_dir)
        next_snakes.append(s_copy)

    next_state = dict(state)
    next_state["snakes"] = next_snakes
    return next_state
