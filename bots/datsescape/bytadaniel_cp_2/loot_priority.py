from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

if __package__:
    from .geometry import DIRS, BehaviorProfile, _dist, _euclid
    from .memory import MapMemory
else:
    from geometry import DIRS, BehaviorProfile, _dist, _euclid
    from memory import MapMemory


@dataclass(frozen=True)
class LootItem:
    """Normalized loot or dropped bag entry visible on the map."""

    pos: tuple[int, int]
    kind: str  # "cheese", "coin", "cap", "armor", "boots", "belt", "bag"
    cheese: int = 0
    coins: int = 0
    cap: int = 0
    armor: int = 0
    boots: int = 0
    belt: int = 0


@dataclass
class LootAssignment:
    """Squad-wide assignment reserving each loot cell for its best-fit mouse."""

    goals: dict[str, tuple[int, int]]
    claimed_cells: dict[tuple[int, int], str]
    items: list[LootItem]


def collect_loot_items(state: dict[str, Any]) -> list[LootItem]:
    """Extract all visible loot items, typed gear pieces, and non-empty bags."""
    items: list[LootItem] = []

    def _xy(entry: Any) -> tuple[int, int] | None:
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            return int(entry[0]), int(entry[1])
        if isinstance(entry, dict):
            pos = entry.get("position") or entry.get("pos") or (
                [entry["x"], entry["y"]] if "x" in entry and "y" in entry else None
            )
            if pos and len(pos) >= 2:
                return int(pos[0]), int(pos[1])
        return None

    for c in state.get("cheese") or ():
        p = _xy(c)
        if p:
            items.append(LootItem(pos=p, kind="cheese", cheese=1))

    for c in state.get("coins") or ():
        p = _xy(c)
        if p:
            items.append(LootItem(pos=p, kind="coin", coins=1))

    gear_fields = (
        ("caps", "cap"),
        ("armors", "armor"),
        ("boots", "boots"),
        ("belts", "belt"),
        ("equipment", "cap"),
        ("equip", "cap"),
        ("items", "cap"),
        ("loot", "cap"),
    )
    for field, default_kind in gear_fields:
        for c in state.get(field) or ():
            p = _xy(c)
            if not p:
                continue
            kind = str(c.get("type") or default_kind).lower() if isinstance(c, dict) else default_kind
            if kind not in ("cap", "armor", "boots", "belt"):
                kind = default_kind
            items.append(
                LootItem(
                    pos=p,
                    kind=kind,
                    cap=1 if kind == "cap" else 0,
                    armor=1 if kind == "armor" else 0,
                    boots=1 if kind == "boots" else 0,
                    belt=1 if kind == "belt" else 0,
                )
            )

    for b in state.get("bags") or ():
        if not isinstance(b, dict):
            continue
        p = _xy(b)
        if not p:
            continue
        ch = int(b.get("cheese", 0) or 0)
        cn = int(b.get("coins", 0) or 0)
        cap = int(b.get("cap", 0) or 0)
        arm = int(b.get("armor", 0) or 0)
        bts = int(b.get("boots", 0) or 0)
        blt = int(b.get("belt", 0) or 0)
        if ch or cn or cap or arm or bts or blt:
            items.append(
                LootItem(pos=p, kind="bag", cheese=ch, coins=cn, cap=cap, armor=arm, boots=bts, belt=blt)
            )

    return items


def _reachable_distances(
    origin: tuple[int, int],
    max_dist: int,
    memory: MapMemory,
    danger: set[tuple[int, int]],
) -> dict[tuple[int, int], int]:
    """Bounded BFS from a loot item over known walkable cells to find reachable mice."""
    if origin in memory.walls or origin in memory.pits or origin in memory.teleports or origin in danger:
        return {}
    dists: dict[tuple[int, int], int] = {origin: 0}
    q: deque[tuple[int, int]] = deque([origin])
    while q:
        cur = q.popleft()
        d_cur = dists[cur]
        if d_cur >= max_dist:
            continue
        for dx, dy in DIRS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in dists or nxt not in memory.known:
                continue
            if nxt in memory.walls or nxt in memory.pits or nxt in memory.teleports or nxt in danger:
                continue
            dists[nxt] = d_cur + 1
            q.append(nxt)
    return dists


def score_loot_need(
    mouse: dict[str, Any],
    item: LootItem,
    path_dist: int,
    profile: BehaviorProfile,
    memory: MapMemory,
) -> tuple[int, int, int, int, str] | None:
    """Compute priority tuple (lower = higher priority) for mouse -> item, or None if unwanted.

    Rules by item/gear type:
    - Cheese: critically needed by one-shot mice (hp <= 50, cheese == 0, no cap), then wounded/empty pocket, then stockpiling up to 2 + 2*belt.
    - Cap (absorbs 1 trap): prioritized for vulnerable mice (cap == 0 and hp <= 50 / no cheese) and vanguard scouts.
    - Armor (absorbs 1 enemy hit): prioritized for unarmored frontline fighters (armor == 0) or coin carriers.
    - Boots (+2 speed/dash): prioritized for bootless vanguard scouts pushing toward center.
    - Belt (+2 cheese/coin capacity): prioritized for beltless mice whose pocket is already filling up (coins >= 3 or cheese >= 2).
    - Coins: prioritized for armored/safe carriers with spare pocket capacity (up to 5 + 2*belt).
    - Bag: evaluates highest need among all non-empty items inside, always prioritized (up to 16 steps).
    """
    mid = str(mouse.get("id", ""))
    pos = mouse.get("position") or mouse.get("pos") or [mouse.get("x", 0), mouse.get("y", 0)]
    mp = (int(pos[0]), int(pos[1]))
    hp = int(mouse.get("hp", 100))
    pocket = mouse.get("pocket") or {}
    cheese = int(pocket.get("cheese", mouse.get("cheese", 0)))
    coins = int(pocket.get("coins", mouse.get("coins", 0)))
    eq = mouse.get("equipment") or {}
    has_cap = int(eq.get("cap", 0)) > 0
    has_armor = int(eq.get("armor", 0)) > 0
    has_boots = int(eq.get("boots", 0)) > 0
    belt_lvl = int(eq.get("belt", 0))
    max_cheese = 2 + 2 * belt_lvl
    max_coins = 5 + 2 * belt_lvl
    r_mp = int(_euclid(mp, memory.exit_center))
    evac_priority = (coins >= 2) or (coins >= 1 and (hp <= 60 or memory.turn >= 550)) or (memory.turn >= 680)
    evac_urgent = bool(evac_priority and memory.exit_cells)
    equip_r = 4 if evac_urgent else (6 if evac_priority else max(10, profile.equip_radius))

    best_score: tuple[int, int, int, int, str] | None = None

    def _consider(max_r: int, tier: int, secondary: int) -> None:
        nonlocal best_score
        if path_dist > max_r:
            return
        cand = (tier, secondary, path_dist, r_mp, mid)
        if best_score is None or cand < best_score:
            best_score = cand

    is_bag = item.kind == "bag"

    # 1. Cheese need (both loose cheese and cheese inside a dropped bag)
    if item.cheese > 0 and cheese < max_cheese:
        max_r = 16 if (is_bag or hp <= 50 or not has_cap or cheese == 0) else (4 if evac_urgent else max(10, profile.equip_radius))
        if hp <= 50 and cheese == 0 and not has_cap:
            _consider(max_r, 0, hp)
        elif hp <= 75 and cheese == 0:
            _consider(max_r, 1, hp)
        elif cheese == 0:
            _consider(max_r, 3, hp)
        else:
            _consider(max_r, 5 if (belt_lvl > 0 and not evac_urgent) else 6, cheese * 100 + hp)

    # 2. Cap (trap shield) — vital for <=50 HP mice or unshielded vanguard
    if item.cap > 0:
        max_r = 16 if is_bag else equip_r
        if not has_cap:
            tier = 1 if (hp <= 50 or cheese == 0) else 2
            _consider(max_r, tier, r_mp)
        elif is_bag:
            _consider(max_r, 8, r_mp)

    # 3. Armor (combat shield) — best on frontline / high-aggression / coin-carrying unarmored mice
    if item.armor > 0:
        max_r = 16 if is_bag else equip_r
        if not has_armor:
            tier = 2 if (coins > 0 or profile.aggression >= 0.8 or r_mp <= memory.best_r + 25) else 4
            _consider(max_r, tier, -coins * 20 + r_mp)
        elif is_bag:
            _consider(max_r, 8, r_mp)

    # 4. Boots (+2 speed/dash) — best on bootless innermost scouts
    if item.boots > 0:
        max_r = 16 if is_bag else equip_r
        if not has_boots:
            _consider(max_r, 2, r_mp)
        elif is_bag:
            _consider(max_r, 8, r_mp)

    # 5. Belt (+2 cheese/coin slots) — best on beltless mice with fuller pockets
    if item.belt > 0:
        max_r = 16 if is_bag else (max(6, equip_r) if not evac_urgent else 4)
        if belt_lvl == 0:
            fill = coins + cheese * 2
            tier = 2 if (coins >= 3 or cheese >= 2) else 4
            _consider(max_r, tier, -fill * 10 + r_mp)
        elif is_bag:
            _consider(max_r, 8, r_mp)

    # 6. Coins (scoring loot) — mandatory in bags, cautious during breakout/late game when loose
    if item.coins > 0 and coins < max_coins:
        if is_bag:
            max_r = 8 if evac_urgent else 16
            tier = 1 if (has_armor or has_cap) else 3
            _consider(max_r, tier, -coins * 10 + r_mp)
        elif not (memory.turn >= 880 and memory.exit_cells):
            has_margin = (hp > 50) or has_cap
            if memory.exit_cells:
                max_r = min(4, profile.coin_radius) if (has_margin and memory.turn < 850) else 2
            elif has_margin:
                max_r = profile.coin_radius if not evac_priority else min(profile.coin_radius, 6)
            else:
                max_r = 4 if not evac_priority else 3
            tier = 5 if (has_armor or has_cap or hp >= 80) else 7
            _consider(max_r, tier, -coins * 5 + r_mp)

    return best_score


def assign_loot_priorities(
    mice: list[dict[str, Any]],
    state: dict[str, Any],
    memory: MapMemory,
    danger: set[tuple[int, int]],
    profiles_by_id: dict[str, BehaviorProfile],
) -> LootAssignment:
    """Assign each visible useful loot/gear/bag to the reachable mouse that needs it most."""
    items = collect_loot_items(state)
    if not mice or not items:
        return LootAssignment(goals={}, claimed_cells={}, items=items)

    mouse_pos: dict[str, tuple[int, int]] = {}
    mouse_in_exit: set[str] = set()
    for m in mice:
        mid = str(m.get("id", ""))
        pos = m.get("position") or m.get("pos") or [m.get("x", 0), m.get("y", 0)]
        mp = (int(pos[0]), int(pos[1]))
        mouse_pos[mid] = mp
        if mp in memory.exit_cells:
            mouse_in_exit.add(mid)

    ranked_pairs: list[tuple[tuple[int, int, int, int, str], str, tuple[int, int]]] = []
    # Deduplicate reachability BFS per item position
    reach_cache: dict[tuple[int, int], dict[tuple[int, int], int]] = {}
    for item in items:
        if memory.bad_goals.get(item.pos, 0) > memory.turn:
            continue
        if item.pos not in reach_cache:
            reach_cache[item.pos] = _reachable_distances(item.pos, 16, memory, danger)
        dists_from_item = reach_cache[item.pos]
        if not dists_from_item:
            continue
        for m in mice:
            mid = str(m.get("id", ""))
            if mid in mouse_in_exit:
                continue
            mp = mouse_pos[mid]
            d_reach = dists_from_item.get(mp)
            if d_reach is None or d_reach < 1:
                continue
            score = score_loot_need(m, item, d_reach, profiles_by_id[mid], memory)
            if score is not None:
                ranked_pairs.append((score, mid, item.pos))

    ranked_pairs.sort(key=lambda entry: entry[0])
    goals: dict[str, tuple[int, int]] = {}
    claimed_cells: dict[tuple[int, int], str] = {}
    for _, mid, pos in ranked_pairs:
        if mid in goals or pos in claimed_cells:
            continue
        goals[mid] = pos
        claimed_cells[pos] = mid

    return LootAssignment(goals=goals, claimed_cells=claimed_cells, items=items)


def useful_cells_for(
    mouse: dict[str, Any],
    assignment: LootAssignment,
    profile: BehaviorProfile,
    memory: MapMemory,
) -> set[tuple[int, int]]:
    """Cells where stepping and ending the turn will pick up useful unclaimed or owned loot."""
    mid = str(mouse.get("id", ""))
    useful: set[tuple[int, int]] = set()
    for item in assignment.items:
        owner = assignment.claimed_cells.get(item.pos)
        if owner is not None and owner != mid:
            continue
        if score_loot_need(mouse, item, 1, profile, memory) is not None:
            useful.add(item.pos)
    return useful
