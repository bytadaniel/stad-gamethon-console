"""Назначение ролей отряда. Чистая функция, пересчитывается каждый ход."""

from __future__ import annotations

from dataclasses import dataclass

from .config import ScoutsConfig

SPAWN_LOOT = "SPAWN_LOOT"
PROBE = "PROBE"
CARRIER = "CARRIER"
RETREAT = "RETREAT"
# Фаза «рывок к центру» (strategy._plan_rush): группы ведущий + ведомый и одиночки.
RUSH_LEADER = "RUSH_LEADER"
RUSH_FOLLOWER = "RUSH_FOLLOWER"
RUSH_SOLO = "RUSH_SOLO"
PHASE_RUSH = "RUSH"
PHASE_ROLES = "ROLES"


@dataclass
class MouseInfo:
    id: str
    hp: int
    coins: int
    cheese: int
    has_cap: bool


def assign_roles(
    mice: list[MouseInfo],
    cfg: ScoutsConfig,
    expedition_turn: int,
    losses: int,
    prev_roles: dict[str, str] | None = None,
    stalled: bool = False,
) -> dict[str, str]:
    prev = prev_roles or {}
    if expedition_turn < cfg.spawn_loot_turns:
        return {m.id: SPAWN_LOOT for m in mice}

    roles: dict[str, str] = {}
    healthy: list[MouseInfo] = []
    for m in mice:
        if m.hp <= cfg.low_hp:
            roles[m.id] = RETREAT if m.coins > 0 else PROBE
        else:
            healthy.append(m)

    probes = sum(1 for r in roles.values() if r == PROBE)
    # Бюджет потерь: после LOSS_BUDGET смертей разведку ведут только побитые.
    # Исключение (не из ТЗ): если зондов нет совсем и поход застрял — один здоровый.
    allow_new = losses < cfg.loss_budget or (stalled and probes == 0)
    need = max(0, cfg.probes_target - probes) if allow_new else 0
    if losses >= cfg.loss_budget and need:
        need = 1
    if need:
        # Порядок из ТЗ: в кепке, без монет, с минимумом монет. Плюс липкость:
        # действующий зонд остаётся зондом, чтобы роли не прыгали каждый ход.
        ranked = sorted(
            healthy,
            key=lambda m: (prev.get(m.id) != PROBE, not m.has_cap, m.coins > 0, m.coins, m.id),
        )
        for m in ranked[:need]:
            roles[m.id] = PROBE
    for m in healthy:
        roles.setdefault(m.id, CARRIER)
    return roles
