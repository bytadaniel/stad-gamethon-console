#!/usr/bin/env python3
"""Offline replay metrics for the DatsEscape bot (stdlib only, Python 3.9+).

Usage:
    python3 tools/datsescape_metrics.py <file.jsonl>... [--md out.md] [--json] [--center X,Y]

Each replay line is a raw GET /api/arena response at a turn the bot acted, plus
`bot_paths` (and in newer bot versions `bot_roles`, `bot_generation`, `size`).
`moves[]` in a frame describes the result of the PREVIOUS turn.

Importable API:
    analyze(path, center=None) -> {"file":..., "rounds": [round_metrics...], "total": {...}}
    analyze_frames(frames, center=None, name="") -> same, from already-parsed dicts

All inference is heuristic -- see CAUSE_RULES below and docs/metrics_baseline.md.
"""
import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict

MAX_HP = 100            # observed max hp in all replays; damage % rules assume it
EVAC_RADIUS = 4         # Chebyshev distance from centre that counts as "at the exit"
COMBAT_RADIUS = 8       # Manhattan distance to a visible enemy for combat attribution
BALL_NEAR_RADIUS = 3    # visible ball this close to a lethal 'trap' cell => ball
MAX_GAP = 20           # longer log gap inside a round => new segment
REPEAT_BALL_TURNS = 10
REPEAT_BALL_CELLS = 10
CAUSES = ("hatch", "ball", "combat", "spawn", "unknown")
REASONS = ("wall", "collision", "spawn", "invalid", "trap", "teleport", "dead")

CAUSE_RULES = """\
Non-lethal hit (hp drop between two consecutive logged frames, d = hp lost, max hp 100):
  trapEvent ball for the mouse or d == 75        -> ball
  moves.reason == 'trap' and d == 50             -> hatch
  d == 10 and mouse near its sortie spawn point  -> spawn
  d in {20,30,50} or other d with enemy nearby   -> combat
  anything else                                  -> unknown
Death (moves.alive == false, or mouse vanished away from the exit):
  trapEvent ball for the mouse                   -> ball
  reason 'trap': prev hp > 50 or visible ball within 3 cells -> ball, else hatch
  reason 'dead'/other: enemy within 8 cells (prev/cur frame) -> combat;
                 prev hp <= 10 near spawn point  -> spawn; else unknown
  vanished with no moves[] record: same enemy rule (combat) else unknown
"""


# ---------------------------------------------------------------- helpers
def _pos(p):
    return (int(p[0]), int(p[1]))


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def cheb(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def load_frames(path):
    frames = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                frames.append(json.loads(line))
    return frames


def _center_for(frames, center):
    if center is not None:
        return tuple(center)
    for f in frames:
        if f.get("size"):
            w, h = f["size"][0], f["size"][1]
            return (w // 2, h // 2)
    return (911 // 2, 911 // 2)


def _enemy_near(frames_list, pos, radius=COMBAT_RADIUS):
    for f in frames_list:
        if not f:
            continue
        for e in f.get("enemy") or []:
            if manhattan(_pos(e["position"]), pos) <= radius:
                return True
    return False


def _ball_near(frames_list, pos, radius=BALL_NEAR_RADIUS):
    for f in frames_list:
        if not f:
            continue
        for t in f.get("traps") or []:
            if t.get("type") == "ball" and manhattan(_pos(t["position"]), pos) <= radius:
                return True
    return False


def classify_hit(d, reason, te_ball, enemy_near, near_spawn):
    """Cause for a non-lethal hp drop of d points."""
    if te_ball or d == round(0.75 * MAX_HP):
        return "ball"
    if reason == "trap" and d == round(0.5 * MAX_HP):
        return "hatch"
    if d == round(0.1 * MAX_HP) and near_spawn:
        return "spawn"
    if d in (20, 30, 50) or enemy_near:
        return "combat"
    return "unknown"


def classify_death(move, prev_hp, te_ball, enemy_near, ball_near, near_spawn):
    """Cause for a lethal event. move may be None (mouse vanished, no record)."""
    if te_ball:
        return "ball"
    reason = move.get("reason") if move else None
    if reason == "trap":
        if (prev_hp is not None and prev_hp > 0.5 * MAX_HP) or ball_near:
            return "ball"
        return "hatch"
    if enemy_near:
        return "combat"
    if near_spawn and prev_hp is not None and prev_hp <= 0.1 * MAX_HP:
        return "spawn"
    return "unknown"


def _median(xs):
    return statistics.median(xs) if xs else None


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


# ---------------------------------------------------------------- core
def analyze_round(frames, center, round_id=""):
    frames = sorted(frames, key=lambda f: f.get("turnNo", 0))
    m = {
        "roundId": round_id,
        "bot_version": "new" if any("bot_roles" in f for f in frames) else "old",
        "frames": len(frames),
        "turn_first": frames[0].get("turnNo") if frames else None,
        "turn_last": frames[-1].get("turnNo") if frames else None,
        "skipped_turns": 0,
        "center": list(center),
    }
    deaths = []           # dicts
    hits = []             # non-lethal hits
    evacs = []
    lives = {}            # mouse id -> current life dict
    finished_lives = []
    sorties = []          # dicts {start, min_dist}
    reason_ctr = Counter()
    n_moves = 0
    n_incomplete = 0
    visited = set()
    mouse_turns = 0
    steps_sum = 0
    idle = 0
    coins_picked = 0
    teleports = 0
    no_cmd_frames = 0

    prev = None
    for idx, f in enumerate(frames):
        turn = f.get("turnNo", 0)
        consecutive = prev is not None and turn - prev.get("turnNo", 0) == 1
        if prev is not None and not consecutive:
            m["skipped_turns"] += max(0, turn - prev.get("turnNo", 0) - 1)
        mice = {mm["id"]: mm for mm in (f.get("mice") or [])}
        moves = {mv["mouseId"]: mv for mv in (f.get("moves") or [])}
        te_ball = {t["mouseId"] for t in (f.get("trapEvents") or []) if t.get("type") == "ball"}
        prev_mice = {mm["id"]: mm for mm in (prev.get("mice") or [])} if prev else {}
        if mice and not f.get("bot_paths"):
            no_cmd_frames += 1

        # -- command outcome stats
        for mv in moves.values():
            n_moves += 1
            r = mv.get("reason")
            if r:
                reason_ctr[r] += 1
            if not mv.get("completed", True):
                n_incomplete += 1
            if r == "teleport":
                teleports += 1
            if mv.get("position"):
                visited.add(_pos(mv["position"]))

        # -- steps per turn / idle (mice alive in prev frame, outcome reported now)
        if consecutive:
            for mid in prev_mice:
                mouse_turns += 1
                mv = moves.get(mid)
                st = int(mv.get("steps") or 0) if mv else 0
                steps_sum += st
                if mv is None or (mv.get("action") in ("move", "dash") and st == 0):
                    idle += 1
                if mv is not None:
                    path = (prev.get("bot_paths") or {}).get(mid) or []
                    for p in path[: st + 1]:
                        visited.add(_pos(p))

        # -- sortie start: mice appear after an empty frame (or first frame)
        if mice and (prev is None or not prev_mice):
            sorties.append({"start": turn, "min_dist": None, "mice": 0})

        # -- vanished / dead mice
        gone = [mid for mid in lives if mid not in mice]
        for mid in gone:
            life = lives.pop(mid)
            mv = moves.get(mid)
            last_pos = _pos(mv["position"]) if mv and mv.get("position") else life["last_pos"]
            dist = cheb(last_pos, center)
            alive_flag = mv.get("alive") if mv else None
            near_spawn = cheb(last_pos, life["spawn_pos"]) <= 5
            if alive_flag is not False and dist <= EVAC_RADIUS:
                evacs.append({"mouseId": mid, "turn": turn, "coins": life["coins"], "pos": list(last_pos)})
                life["end"] = "evac"
            else:
                ctx = [prev, f]
                cause = classify_death(
                    mv, life["hp"], mid in te_ball,
                    _enemy_near(ctx, last_pos), _ball_near(ctx, last_pos), near_spawn)
                deaths.append({
                    "mouseId": mid, "turn": turn, "cause": cause, "hp_before": life["hp"],
                    "pos": list(last_pos), "reason": mv.get("reason") if mv else None,
                    "recorded": mv is not None, "coins_lost": life["coins"],
                })
                life["end"] = "death"
            life["end_turn"] = turn
            finished_lives.append(life)

        # -- living mice
        for mid, mm in mice.items():
            pos = _pos(mm["position"])
            visited.add(pos)
            hp = mm.get("hp", MAX_HP)
            coins = (mm.get("pocket") or {}).get("coins", 0) or 0
            if sorties:
                s = sorties[-1]
                d = cheb(pos, center)
                s["min_dist"] = d if s["min_dist"] is None else min(s["min_dist"], d)
            life = lives.get(mid)
            if life is None:
                lives[mid] = {"mouseId": mid, "start": turn, "spawn_pos": pos, "hp": hp,
                              "coins": coins, "last_pos": pos, "min_dist": cheb(pos, center)}
                if sorties:
                    sorties[-1]["mice"] += 1
                continue
            if coins > life["coins"]:
                coins_picked += coins - life["coins"]
            dmg = life["hp"] - hp
            if dmg > 0:
                mv = moves.get(mid)
                hits.append({
                    "mouseId": mid, "turn": turn, "damage": dmg, "pos": list(pos),
                    "consecutive": consecutive,
                    "cause": classify_hit(
                        dmg, mv.get("reason") if mv else None, mid in te_ball,
                        _enemy_near([prev, f], pos), cheb(pos, life["spawn_pos"]) <= 5),
                })
            life.update(hp=hp, coins=coins, last_pos=pos, min_dist=min(life["min_dist"], cheb(pos, center)))
        prev = f

    # lives still running at end of log (censored)
    censored = list(lives.values())

    # repeated ball hits (lethal + non-lethal)
    ball_events = sorted(
        [(h["turn"], h["mouseId"], tuple(h["pos"])) for h in hits if h["cause"] == "ball"]
        + [(d["turn"], d["mouseId"], tuple(d["pos"])) for d in deaths if d["cause"] == "ball"])
    last_ball = {}
    repeat_ball = 0
    for t, mid, p in ball_events:
        lb = last_ball.get(mid)
        if lb and t - lb[0] <= REPEAT_BALL_TURNS and manhattan(p, lb[1]) <= REPEAT_BALL_CELLS:
            repeat_ball += 1
        last_ball[mid] = (t, p)

    hatch_triggers = sum(1 for h in hits if h["cause"] == "hatch") + \
        sum(1 for d in deaths if d["cause"] == "hatch")
    lifetimes = [lf["end_turn"] - lf["start"] for lf in finished_lives]
    sortie_d = [s["min_dist"] for s in sorties if s["min_dist"] is not None]

    m.update({
        "sorties": len(sorties),
        "lives": len(finished_lives) + len(censored),
        "lives_censored": len(censored),
        "deaths": len(deaths),
        "deaths_by_cause": {c: sum(1 for d in deaths if d["cause"] == c) for c in CAUSES},
        "deaths_unrecorded": sum(1 for d in deaths if not d["recorded"]),
        "hp_before_lethal": dict(sorted(Counter(d["hp_before"] for d in deaths).items())),
        "hits_by_cause": {c: sum(1 for h in hits if h["cause"] == c) for c in CAUSES},
        "hits_nonconsecutive": sum(1 for h in hits if not h["consecutive"]),
        "repeat_ball_hits": repeat_ball,
        "evacuations": len(evacs),
        "mean_lifetime": _mean(lifetimes),
        "sortie_min_dist_median": _median(sortie_d),
        "sortie_min_dist_min": min(sortie_d) if sortie_d else None,
        "sortie_min_dists": sortie_d,
        "coins_picked": coins_picked,
        "coins_delivered": sum(e["coins"] for e in evacs),
        "coins_lost": sum(d["coins_lost"] for d in deaths),
        "coins_unresolved": sum(lf["coins"] for lf in censored),
        "moves_total": n_moves,
        "reason_counts": {r: reason_ctr.get(r, 0) for r in REASONS},
        "reason_share": {r: (reason_ctr.get(r, 0) / n_moves if n_moves else None) for r in REASONS},
        "other_reasons": {k: v for k, v in reason_ctr.items() if k not in REASONS},
        "incomplete_share": n_incomplete / n_moves if n_moves else None,
        "teleports": teleports,
        "no_command_frames": no_cmd_frames,
        "hatch_triggers": hatch_triggers,
        "distinct_cells": len(visited),
        "cells_per_hatch": (len(visited) / hatch_triggers) if hatch_triggers else None,
        "mouse_turns": mouse_turns,
        "steps_per_turn": steps_sum / mouse_turns if mouse_turns else None,
        "idle_share": idle / mouse_turns if mouse_turns else None,
        "death_list": deaths,
        "evac_list": evacs,
    })
    return m


def _sum_rounds(rounds):
    """Aggregate per-round metrics into totals (counts summed, ratios recomputed)."""
    t = {"roundId": "TOTAL", "bot_version": "/".join(sorted({r["bot_version"] for r in rounds}))}
    for k in ("frames", "skipped_turns", "sorties", "lives", "lives_censored", "deaths",
              "deaths_unrecorded", "hits_nonconsecutive", "repeat_ball_hits", "evacuations",
              "coins_picked", "coins_delivered", "coins_lost", "coins_unresolved", "moves_total", "teleports", "no_command_frames",
              "hatch_triggers", "distinct_cells", "mouse_turns"):
        t[k] = sum(r[k] for r in rounds)
    for k in ("deaths_by_cause", "hits_by_cause", "reason_counts", "hp_before_lethal", "other_reasons"):
        c = Counter()
        for r in rounds:
            c.update(r[k])
        t[k] = dict(sorted(c.items(), key=lambda kv: str(kv[0])))
    for c in CAUSES:
        t["deaths_by_cause"].setdefault(c, 0)
        t["hits_by_cause"].setdefault(c, 0)
    n = t["moves_total"]
    t["reason_share"] = {r: (t["reason_counts"].get(r, 0) / n if n else None) for r in REASONS}
    inc = sum((r["incomplete_share"] or 0) * r["moves_total"] for r in rounds)
    t["incomplete_share"] = inc / n if n else None
    lt = [(r["mean_lifetime"], r["lives"] - r["lives_censored"]) for r in rounds if r["mean_lifetime"] is not None]
    w = sum(x[1] for x in lt)
    t["mean_lifetime"] = sum(a * b for a, b in lt) / w if w else None
    sd = [d for r in rounds for d in r["sortie_min_dists"]]
    t["sortie_min_dists"] = sd
    t["sortie_min_dist_median"] = _median(sd)
    t["sortie_min_dist_min"] = min(sd) if sd else None
    t["cells_per_hatch"] = t["distinct_cells"] / t["hatch_triggers"] if t["hatch_triggers"] else None
    mt = t["mouse_turns"]
    t["steps_per_turn"] = sum((r["steps_per_turn"] or 0) * r["mouse_turns"] for r in rounds) / mt if mt else None
    t["idle_share"] = sum((r["idle_share"] or 0) * r["mouse_turns"] for r in rounds) / mt if mt else None
    t["death_list"] = [d for r in rounds for d in r["death_list"]]
    t["evac_list"] = [e for r in rounds for e in r["evac_list"]]
    return t


def analyze_frames(frames, center=None, name=""):
    c = _center_for(frames, center)
    # Group by roundId, then split a round into segments when the log has a
    # long gap (> MAX_GAP turns, e.g. bot restarted) or the bot version flips
    # (bot_roles appears/disappears) -- lives cannot be tracked across those.
    by_round = defaultdict(list)
    order = []
    rounds_raw = defaultdict(list)
    for f in frames:
        rounds_raw[f.get("roundId", "")].append(f)
    for rid, fs in rounds_raw.items():
        fs = sorted(fs, key=lambda x: x.get("turnNo", 0))
        key, last = None, None
        for f in fs:
            new_seg = (last is None or f.get("turnNo", 0) - last.get("turnNo", 0) > MAX_GAP
                       or ("bot_roles" in f) != ("bot_roles" in last))
            if new_seg:
                key = rid if last is None else f"{rid}@{f.get('turnNo', 0)}"
                order.append(key)
            by_round[key].append(f)
            last = f
    rounds = [analyze_round(by_round[rid], c, rid) for rid in order]
    return {"file": name, "center": list(c), "rounds": rounds, "total": _sum_rounds(rounds)}


def analyze(path, center=None):
    return analyze_frames(load_frames(path), center=center, name=path)


# ---------------------------------------------------------------- output
def _f(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def _cause_str(d):
    return "/".join(str(d.get(c, 0)) for c in CAUSES)


COLUMNS = [
    ("file", lambda r: r["_file"]),
    ("round", lambda r: r["roundId"]),
    ("bot", lambda r: r["bot_version"]),
    ("frames", lambda r: r["frames"]),
    ("sorties", lambda r: r["sorties"]),
    ("lives", lambda r: r["lives"]),
    ("deaths", lambda r: r["deaths"]),
    ("death h/b/c/s/u", lambda r: _cause_str(r["deaths_by_cause"])),
    ("hits h/b/c/s/u", lambda r: _cause_str(r["hits_by_cause"])),
    ("rep.ball", lambda r: r["repeat_ball_hits"]),
    ("evac", lambda r: r["evacuations"]),
    ("life", lambda r: _f(r["mean_lifetime"], 1)),
    ("minD med/min", lambda r: f"{_f(r['sortie_min_dist_median'], 0)}/{_f(r['sortie_min_dist_min'])}"),
    ("coins p/d/l", lambda r: f"{r['coins_picked']}/{r['coins_delivered']}/{r['coins_lost']}"),
    ("wall", lambda r: _pct(r["reason_share"]["wall"])),
    ("coll", lambda r: _pct(r["reason_share"]["collision"])),
    ("spawn", lambda r: _pct(r["reason_share"]["spawn"])),
    ("trap", lambda r: _pct(r["reason_share"]["trap"])),
    ("tele", lambda r: _pct(r["reason_share"]["teleport"])),
    ("incompl", lambda r: _pct(r["incomplete_share"])),
    ("cells/hatch", lambda r: _f(r["cells_per_hatch"], 0)),
    ("steps/t", lambda r: _f(r["steps_per_turn"])),
    ("idle", lambda r: _pct(r["idle_share"])),
]


def table_rows(results):
    rows = []
    for res in results:
        name = res["file"].rsplit("/", 1)[-1]
        rs = res["rounds"] if len(res["rounds"]) > 1 else []
        for r in rs + [res["total"] if len(res["rounds"]) > 1 else res["rounds"][0]]:
            r = dict(r)
            r["_file"] = name
            rows.append(r)
    return rows


def render_text(results):
    rows = table_rows(results)
    hdr = [c[0] for c in COLUMNS]
    data = [[str(fn(r)) for _, fn in COLUMNS] for r in rows]
    widths = [max(len(h), *(len(d[i]) for d in data)) if data else len(h) for i, h in enumerate(hdr)]
    out = ["  ".join(h.ljust(w) for h, w in zip(hdr, widths))]
    out += ["  ".join(c.ljust(w) for c, w in zip(d, widths)) for d in data]
    out.append("causes: h=hatch b=ball c=combat s=spawn u=unknown; minD = Chebyshev cells to centre")
    return "\n".join(out)


def render_md(results):
    rows = table_rows(results)
    hdr = [c[0] for c in COLUMNS]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        lines.append("| " + " | ".join(str(fn(r)) for _, fn in COLUMNS) + " |")
    lines.append("")
    lines.append("### Per-round detail")
    for res in results:
        for r in res["rounds"]:
            lines.append("")
            lines.append(f"**{res['file'].rsplit('/', 1)[-1]} / {r['roundId']}** ({r['bot_version']} bot, "
                         f"turns {r['turn_first']}-{r['turn_last']}, {r['skipped_turns']} skipped)")
            lines.append(f"- hp before lethal hit: {r['hp_before_lethal'] or '-'}")
            lines.append(f"- deaths without a moves[] record: {r['deaths_unrecorded']}; "
                         f"frames with live mice but empty bot_paths (no command sent): {r['no_command_frames']}")
            lines.append(f"- moves[]: {r['moves_total']}, reason counts {r['reason_counts']}"
                         + (f", other {r['other_reasons']}" if r['other_reasons'] else ""))
            lines.append(f"- lives still alive at log end: {r['lives_censored']} (carrying {r['coins_unresolved']} coins); "
                         f"hits on non-consecutive frames: {r['hits_nonconsecutive']}")
            lines.append(f"- hatch triggers {r['hatch_triggers']}, teleports {r['teleports']}, "
                         f"distinct cells {r['distinct_cells']}; sortie min-dists {r['sortie_min_dists']}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--md", help="write markdown table to this path")
    ap.add_argument("--json", action="store_true", help="print full JSON instead of the table")
    ap.add_argument("--center", help="exit centre override, e.g. 455,455")
    a = ap.parse_args(argv)
    center = tuple(int(v) for v in a.center.split(",")) if a.center else None
    results = [analyze(p, center) for p in a.files]
    if a.json:
        json.dump(results, sys.stdout, indent=1, default=str)
        print()
    else:
        print(render_text(results))
    if a.md:
        with open(a.md, "w") as fh:
            fh.write(render_md(results) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
