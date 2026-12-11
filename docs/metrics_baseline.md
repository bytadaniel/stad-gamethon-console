# DatsEscape bot -- baseline replay metrics

Generated offline by `tools/datsescape_metrics.py` from
`logs/datsescape/datsescape-bot/dats-escape-test-{1..6}.jsonl` (no bot run, no server contact).

Regenerate:

    python3 tools/datsescape_metrics.py logs/datsescape/datsescape-bot/dats-escape-test-{1..6}.jsonl --md /tmp/out.md

## Bot versions

| file | bot version | notes |
|---|---|---|
| test-1 .. test-4 | OLD | no `bot_roles` / `bot_generation` / `size` |
| test-5 | OLD, then NEW | round `18514-3dbb93` and turns 0-14 of `18514-4d0d4b` are OLD; from turn 559 (`18514-4d0d4b@559`) the NEW bot attached (bot_roles present). Turns 15-558 are not logged. |
| test-6 | NEW | has `bot_roles`, `bot_generation`, `size` |

The `bot` column below is derived per segment from the presence of `bot_roles`.
test-1 is a 50-frame fragment (turns 576-625) where the single mouse sat in spawn (87% `spawn` rejections) -- ignore it for comparisons.

## Headline (old vs new, all segments pooled)

| metric | OLD (test-1..4, test-5 old part) | NEW (test-5@559, test-6) |
|---|---|---|
| frames / sorties / mouse lives | 2776 / 19 / 91 | 813 / 4 / 19 |
| deaths (hatch/ball/combat/spawn/unknown) | 75 (28/33/7/0/7) | 10 (6/2/0/0/2) |
| non-lethal hits (hatch/ball/combat/spawn/unknown) | 157 (75/35/47/0/0) | 36 (22/10/4/0/0) |
| hp right before lethal hit | 50:35, 25:20, 20:8, 75:5, 40:3, 30:2, 70:2 | 50:5, 25:2, 70:2, 60:1 |
| evacuations | 0 | 0 |
| sortie min distance to centre (median / best) | 307 / 148 | 237 / 152 |
| mean finished-life length, turns | 73.8 | 132.3 |
| coins picked / delivered / lost | 52 / 0 / 47 | 35 / 0 / 18 (17 still in pocket at log end) |
| moves: wall / collision / trap / teleport; incomplete | 10.7% / 3.0% / 2.1% / 0.9%; 18.5% | 7.7% / 2.2% / 1.3% / 0.7%; 12.3% |
| distinct cells per hatch trigger | 108 | 108 |
| steps per mouse-turn / idle share | 3.86 / 6.6% | 4.31 / 0.3% |
| frames with live mice but no command sent | 417 | 10 |

## Per file / segment

Columns: `death`/`hits` = hatch/ball/combat/spawn/unknown; `rep.ball` = ball hit on the same mouse within 10 turns and 10 cells of its previous ball hit;
`life` = mean turns from first appearance to death/evacuation (lives alive at log end excluded); `minD` = per-sortie minimum Chebyshev distance to the exit centre (455,455), median/min;
`coins p/d/l` = picked/delivered/lost; reason columns are shares of `moves[]` entries; `idle` = mouse-turns with no move record or a move/dash with 0 steps.

| file | round | bot | frames | sorties | lives | deaths | death h/b/c/s/u | hits h/b/c/s/u | rep.ball | evac | life | minD med/min | coins p/d/l | wall | coll | spawn | trap | tele | incompl | cells/hatch | steps/t | idle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dats-escape-test-1.jsonl | 18510-1e793d | old | 50 | 1 | 1 | 0 | 0/0/0/0/0 | 0/0/0/0/0 | 0 | 0 | - | 349/349 | 0/0/0 | 0.0% | 0.0% | 87.0% | 0.0% | 0.0% | 87.0% | - | 0.80 | 81.6% |
| dats-escape-test-2.jsonl | 18511-3736ab | old | 865 | 3 | 15 | 13 | 2/9/1/0/1 | 24/7/4/0/0 | 0 | 0 | 131.9 | 324/248 | 9/0/9 | 12.6% | 0.2% | 0.8% | 1.8% | 1.0% | 16.6% | 94 | 3.29 | 7.2% |
| dats-escape-test-3.jsonl | 18512-a857d0 | old | 896 | 6 | 30 | 28 | 10/11/3/0/4 | 20/13/13/0/0 | 0 | 0 | 57.5 | 302/284 | 5/0/5 | 9.6% | 1.9% | 2.7% | 2.1% | 0.7% | 17.1% | 126 | 4.17 | 10.8% |
| dats-escape-test-4.jsonl | 18513-cb8b3a | old | 898 | 7 | 35 | 33 | 16/12/3/0/2 | 27/15/23/0/0 | 3 | 0 | 66.0 | 304/148 | 34/0/33 | 10.6% | 5.5% | 0.2% | 2.3% | 1.0% | 19.7% | 100 | 4.06 | 1.5% |
| dats-escape-test-5.jsonl | 18514-3dbb93 | old | 52 | 1 | 5 | 1 | 0/1/0/0/0 | 4/0/4/0/0 | 0 | 0 | 30.0 | 278/278 | 2/0/0 | 10.3% | 8.1% | 1.3% | 2.1% | 0.9% | 22.6% | 108 | 4.13 | 0.9% |
| dats-escape-test-5.jsonl | 18514-4d0d4b | old | 15 | 1 | 5 | 0 | 0/0/0/0/0 | 0/0/3/0/0 | 0 | 0 | - | 408/408 | 2/0/0 | 3.1% | 7.7% | 0.0% | 0.0% | 0.0% | 10.8% | - | 4.32 | 7.7% |
| dats-escape-test-5.jsonl | 18514-4d0d4b@559 | new | 278 | 1 | 4 | 0 | 0/0/0/0/0 | 7/5/0/0/0 | 0 | 0 | - | 286/286 | 17/0/0 | 4.4% | 4.3% | 0.0% | 0.7% | 0.2% | 9.7% | 135 | 4.05 | 0.0% |
| dats-escape-test-5.jsonl | TOTAL | new/old | 345 | 3 | 14 | 1 | 0/1/0/0/0 | 11/5/7/0/0 | 0 | 0 | 30.0 | 286/278 | 21/0/0 | 5.3% | 5.1% | 0.2% | 0.9% | 0.3% | 11.9% | 136 | 4.08 | 0.5% |
| dats-escape-test-6.jsonl | 18515-c97240 | new | 535 | 3 | 15 | 10 | 6/2/0/0/2 | 15/5/4/0/0 | 0 | 0 | 132.3 | 188/152 | 18/0/18 | 10.4% | 0.5% | 0.4% | 1.8% | 1.2% | 14.4% | 99 | 4.51 | 0.6% |

### Per-round detail

**dats-escape-test-1.jsonl / 18510-1e793d** (old bot, turns 576-625, 0 skipped)
- hp before lethal hit: -
- deaths without a moves[] record: 0; frames with live mice but empty bot_paths (no command sent): 0
- moves[]: 46, reason counts {'wall': 0, 'collision': 0, 'spawn': 40, 'invalid': 0, 'trap': 0, 'teleport': 0, 'dead': 0}
- lives still alive at log end: 1 (carrying 0 coins); hits on non-consecutive frames: 0
- hatch triggers 0, teleports 0, distinct cells 25; sortie min-dists [349]

**dats-escape-test-2.jsonl / 18511-3736ab** (old bot, turns 31-899, 4 skipped)
- hp before lethal hit: {20: 1, 25: 3, 50: 5, 75: 4}
- deaths without a moves[] record: 0; frames with live mice but empty bot_paths (no command sent): 230
- moves[]: 1918, reason counts {'wall': 242, 'collision': 4, 'spawn': 15, 'invalid': 0, 'trap': 35, 'teleport': 20, 'dead': 2}
- lives still alive at log end: 2 (carrying 0 coins); hits on non-consecutive frames: 0
- hatch triggers 26, teleports 20, distinct cells 2435; sortie min-dists [346, 248, 324]

**dats-escape-test-3.jsonl / 18512-a857d0** (old bot, turns 1-898, 2 skipped)
- hp before lethal hit: {20: 2, 25: 12, 30: 1, 40: 1, 50: 11, 70: 1}
- deaths without a moves[] record: 3; frames with live mice but empty bot_paths (no command sent): 166
- moves[]: 1997, reason counts {'wall': 191, 'collision': 38, 'spawn': 53, 'invalid': 0, 'trap': 42, 'teleport': 13, 'dead': 4}
- lives still alive at log end: 2 (carrying 0 coins); hits on non-consecutive frames: 0
- hatch triggers 30, teleports 13, distinct cells 3769; sortie min-dists [296, 307, 389, 292, 323, 284]

**dats-escape-test-4.jsonl / 18513-cb8b3a** (old bot, turns 1-899, 1 skipped)
- hp before lethal hit: {20: 5, 25: 5, 30: 1, 40: 2, 50: 18, 70: 1, 75: 1}
- deaths without a moves[] record: 0; frames with live mice but empty bot_paths (no command sent): 21
- moves[]: 2411, reason counts {'wall': 255, 'collision': 132, 'spawn': 4, 'invalid': 0, 'trap': 55, 'teleport': 23, 'dead': 5}
- lives still alive at log end: 2 (carrying 1 coins); hits on non-consecutive frames: 0
- hatch triggers 43, teleports 23, distinct cells 4314; sortie min-dists [216, 327, 312, 304, 323, 163, 148]

**dats-escape-test-5.jsonl / 18514-3dbb93** (old bot, turns 2-53, 0 skipped)
- hp before lethal hit: {50: 1}
- deaths without a moves[] record: 0; frames with live mice but empty bot_paths (no command sent): 0
- moves[]: 234, reason counts {'wall': 24, 'collision': 19, 'spawn': 3, 'invalid': 0, 'trap': 5, 'teleport': 2, 'dead': 0}
- lives still alive at log end: 4 (carrying 2 coins); hits on non-consecutive frames: 0
- hatch triggers 4, teleports 2, distinct cells 431; sortie min-dists [278]

**dats-escape-test-5.jsonl / 18514-4d0d4b** (old bot, turns 0-15, 1 skipped)
- hp before lethal hit: -
- deaths without a moves[] record: 0; frames with live mice but empty bot_paths (no command sent): 0
- moves[]: 65, reason counts {'wall': 2, 'collision': 5, 'spawn': 0, 'invalid': 0, 'trap': 0, 'teleport': 0, 'dead': 0}
- lives still alive at log end: 5 (carrying 2 coins); hits on non-consecutive frames: 0
- hatch triggers 0, teleports 0, distinct cells 125; sortie min-dists [408]

**dats-escape-test-5.jsonl / 18514-4d0d4b@559** (new bot, turns 559-838, 2 skipped)
- hp before lethal hit: -
- deaths without a moves[] record: 0; frames with live mice but empty bot_paths (no command sent): 0
- moves[]: 1104, reason counts {'wall': 49, 'collision': 48, 'spawn': 0, 'invalid': 0, 'trap': 8, 'teleport': 2, 'dead': 0}
- lives still alive at log end: 4 (carrying 19 coins); hits on non-consecutive frames: 0
- hatch triggers 7, teleports 2, distinct cells 943; sortie min-dists [286]

**dats-escape-test-6.jsonl / 18515-c97240** (new bot, turns 3-537, 0 skipped)
- hp before lethal hit: {25: 2, 50: 5, 60: 1, 70: 2}
- deaths without a moves[] record: 0; frames with live mice but empty bot_paths (no command sent): 10
- moves[]: 1361, reason counts {'wall': 142, 'collision': 7, 'spawn': 5, 'invalid': 0, 'trap': 24, 'teleport': 16, 'dead': 2}
- lives still alive at log end: 5 (carrying 0 coins); hits on non-consecutive frames: 0
- hatch triggers 21, teleports 16, distinct cells 2074; sortie min-dists [188, 152, 430]

## How computed

- Frames are grouped by `roundId`, sorted by `turnNo`, and split into segments when the log has a gap > 20 turns or `bot_roles` appears/disappears (mice cannot be tracked across such gaps).
- **Lives / sorties.** Mouse ids are reused after respawn, so a *life* is a continuous run of frames in which an id is in `mice[]`. A *sortie* starts on a frame with mice after a frame with none (squad respawn) or at a segment start.
- **Exit / evacuation.** Centre = `size // 2` (911 -> 455,455; `--center X,Y` overrides). A mouse that leaves `mice[]` with its last position (from `moves[].position`, else last seen) within Chebyshev 4 of centre and not `alive:false` = evacuation; anything else = death.
- **Death cause** (rules in `CAUSE_RULES` in the script): trapEvent `ball` for that mouse -> ball; `reason:"trap"` -> ball if hp before > 50 (a 50% hatch cannot kill it) or a visible ball within 3 cells, else hatch; `reason:"dead"` (killed before moving) or no record -> combat if an enemy was visible within 8 cells in the previous/current frame, spawn if hp <= 10 near the spawn point, else unknown.
- **Non-lethal hits**: hp drop between consecutive frames, by damage amount: 75 or trapEvent -> ball, 50 with `reason:"trap"` -> hatch, 10 near spawn -> spawn, 20/30/50 or enemy nearby -> combat.
- **Coins**: picked = sum of pocket increases within a life; delivered = pocket at evacuation; lost = pocket at last frame before death.
- **Cells per hatch**: distinct cells from `mice[].position`, `moves[].position` and `bot_paths[id][:steps+1]` (steps taken from the next frame's `moves[]`) divided by hatch triggers (hatch hits + hatch deaths). `teleport` reasons are not counted as hatches.
- **Steps per turn / idle**: over mouse-turns where frame t and t+1 are both logged.

## Caveats (inference error)

- **No evacuation ever happened**: no mouse got closer than 148 cells (Chebyshev) to the centre, so the evacuation/delivery logic is only covered by unit tests, not by real data.
- **Ball vs hatch on lethal `trap`** is ambiguous. In old-server logs lethal ball hits come with a trapEvent; test-5@559 and test-6 contain **no trapEvents at all**, so there a lethal `trap` with hp <= 50 is labelled hatch unless a ball was visible nearby -- some of test-6's 6 "hatch" deaths may be balls.
- Non-lethal ball hits never carry `reason:"trap"` (they arrive with `reason:null`), so they are recognised only by the 75-hp drop; a 50-hp drop without `reason:"trap"` is labelled combat (dash 50), which may hide a hatch on a turn whose move was not recorded.
- `reason:"dead"` deaths (killed before moving) are combat only if an enemy was visible; enemies outside our vision make these "unknown" (e.g. test-6 turn 25: hp 70 -> dead, no visible enemy).
- Damage percentages assume max hp 100 (no hp > 100 seen in any replay; armor effects unknown).
- When the bot sends no command the server returns no `moves[]`; a mouse that dies then has no record (`deaths without a moves[] record`) and is classified from enemy proximity only. OLD bot had 417 such no-command frames (e.g. test-3 turns 306-353: one mouse standing at (890,400) for ~50 turns before dying).
- "Sortie" counts include segment starts after a log gap (test-5@559 is a resume, not a respawn). Lives alive at log end are excluded from mean lifetime.
- Combat radius (8), ball radius (3), evacuation radius (4), gap (20) are tunable constants at the top of the script.

## Spot checks (verified by hand in raw JSON)

- test-2 turn 799, mouse b395...: spawned at (903,437) turn 788, three enemies adjacent turns 791-795, hp 100 -> 20 at turn 796 (combat, 80 dmg), then `reason:"dead", steps:0` at (891,454) with no enemy visible -> **unknown** (most likely combat from an unseen enemy).
- test-2 turn 105, mouse 6189...: hp 75 -> `reason:"trap", alive:false` with trapEvent ball at (484,67) -> **ball**. Turn 97, mouse 1604...: hp 50, `trap`, no trapEvent -> **hatch**.
- test-2 deaths by hand: 13 `alive:false` records = 9 ball (trapEvent) + 2 hatch + 2 `dead`; script gives 2/9/1/0/1.
- test-6: 10 `alive:false` = 8 `trap` (hp before 70, 60 -> ball; 50, 50, 50, 50, 50, 25 -> hatch) + 2 `dead` -> 6/2/0/0/2, matches.
