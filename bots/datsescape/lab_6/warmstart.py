"""Тёплый старт: восстановить память бота из уже записанных кадров текущего раунда.

Живой dats-escape-test-13: бота перезапустили посреди раунда, он стартовал с пустой картой
(19 известных клеток, безопасный слой из 1 клетки) и последняя мышь простояла до конца.

Все наши боты пишут кадры в logs/datsescape/<бот>/<имя раунда>.jsonl, поэтому при старте
читаем все такие файлы с тем же roundId (от любого бота), сортируем по ходу и прогоняем
через MapMemory.update и on_update пакетов C/E. Планировщик не вызываем — это быстро.
Подтверждённые пути берём из bot_command прошлого кадра. В старых логах
bot_paths используются только при совпадении исполненного префикса с moves[]
следующего хода; отклонённые планы не попадают в безопасный слой.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

try:
    from . import config as cfg
    from . import field, goals, traps
except ImportError:  # pragma: no cover
    import config as cfg  # type: ignore[no-redef]
    import field  # type: ignore[no-redef]
    import goals  # type: ignore[no-redef]
    import traps  # type: ignore[no-redef]

MAX_FILE_AGE_SEC = 3 * 3600  # старые файлы не читаем


def collect_frames(logs_root: Path, round_id: str, before_turn: int | None = None) -> list[dict[str, Any]]:
    """Все кадры раунда round_id из *.jsonl под logs_root, по одному на ход, по возрастанию хода."""
    needle = f'"roundId": "{round_id}"'
    needle_compact = f'"roundId":"{round_id}"'
    by_turn: dict[int, dict[str, Any]] = {}
    now = time.time()
    for path in logs_root.rglob("*.jsonl"):
        try:
            if now - path.stat().st_mtime > MAX_FILE_AGE_SEC:
                continue
            with open(path, encoding="utf-8") as fh:
                first = fh.readline()
                # файлы пишутся по раундам: чужой раунд в первой строке — пропускаем файл целиком
                # (кроме round_N.jsonl по умолчанию, куда могли попасть кадры нескольких раундов)
                if (
                    first
                    and needle not in first
                    and needle_compact not in first
                    and not path.name.startswith("round_")
                    and '"roundId"' in first
                ):
                    continue
                fh.seek(0)
                for line in fh:
                    if needle not in line and needle_compact not in line:
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if str(rec.get("roundId", "")) != round_id:
                        continue
                    t = rec.get("turnNo")
                    if not isinstance(t, int) or (before_turn is not None and t >= before_turn):
                        continue
                    prev = by_turn.get(t)
                    # Предпочитаем кадр с bot_paths (наш бот действительно ходил)
                    if prev is None or (not prev.get("bot_paths") and rec.get("bot_paths")):
                        by_turn[t] = rec
        except OSError:
            continue
    return [by_turn[t] for t in sorted(by_turn)]


def warm_start(memory: Any, logs_root: Path, round_id: str, before_turn: int | None = None) -> int:
    """Прогоняет записанные кадры через память. Возвращает число применённых кадров."""
    frames = collect_frames(logs_root, round_id, before_turn)
    flags = cfg.FLAGS
    applied = 0
    memory.warm_replay = True  # MapMemory.update не пересчитывает хребет-магистраль на каждом кадре
    try:
        _replay(memory, frames, flags)
    finally:
        memory.warm_replay = False
    if frames:
        memory.best_progress_cell = None  # следующий обычный update пересчитает хребет один раз
        if flags.field:  # F: поле строим один раз по итоговой памяти, а не на каждом кадре
            t = int(frames[-1].get("turnNo") or 0)
            memory.safe_layer_override = traps.safe_cells(memory) if flags.trap_layer else None
            field.on_update(frames[-1], memory, t, traps.trap_sets(memory, t) if flags.trap_layer else None, field.WARM_BUDGET)
    return len(frames)


def _replay(memory: Any, frames: list[dict[str, Any]], flags: Any) -> None:
    for frame_index,state in enumerate(frames):
        memory.update(state)
        if flags.trap_layer:
            traps.on_update(state, memory)
        if flags.evac_goals:
            goals.on_update(state, memory)
        # Feed back only a confirmed command or a legacy prefix whose endpoint
        # agrees with the next server move result.
        sent: dict[str, list[tuple[int, int]]] = {}
        if state.get('bot_command_accepted') is True:
            sent={str(a['id']):[tuple(p) for p in a.get('path',[])]
                  for a in (state.get('bot_command') or {}).get('mice',[]) if a.get('id')}
        elif 'bot_command_accepted' not in state and frame_index+1<len(frames):
            following=frames[frame_index+1]
            if following.get('turnNo')==state.get('turnNo',0)+1:
                for move in following.get('moves') or []:
                    mid=str(move.get('mouseId',''));steps=int(move.get('steps') or 0)
                    path=(state.get('bot_paths') or {}).get(mid,[])[1:]
                    if move.get('reason')!='teleport' and 0<steps<=len(path) and path[steps-1]==move.get('position'):
                        sent[mid]=[tuple(p) for p in path[:steps]]
        memory.last_sent_paths = sent
