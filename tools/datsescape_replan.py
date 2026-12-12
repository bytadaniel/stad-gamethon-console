"""Офлайн-перепланирование по реплею DatsEscape.

Кормит планировщик записанными состояниями арены (по порядку, с общей памятью)
и собирает команды, время расчёта и простые счётчики. Сервер не трогает.

    python3 tools/datsescape_replan.py logs/.../dats-escape-test-6.jsonl [--flags all=0] [--limit 300]
    python3 tools/datsescape_replan.py FILE --compare "all=0" "all=1"   # сравнить два набора флагов

Важно: это контрфактический прогон. Мир в реплее не реагирует на новые команды,
поэтому метрики здесь — свойства решений (куда бы пошли), а не исход раунда.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bots" / "datsescape" / "ivlvv_cp_1"))

import config as bot_config  # noqa: E402
import planner  # noqa: E402


def iter_frames(path: str | Path, limit: int | None = None) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if limit is not None and i >= limit:
                return
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("type") == "meta":
                continue
            if rec.get("type") == "tick":
                rec = (rec.get("snapshot") or {}).get("world_state") or rec
            yield rec


FrameHook = Callable[[dict[str, Any], dict[str, Any], dict[str, Any], "planner.MapMemory"], None]


def replan(
    path: str | Path,
    flags: str | None = None,
    limit: int | None = None,
    on_frame: FrameHook | None = None,
) -> dict[str, Any]:
    """Прогоняет планировщик по реплею. on_frame(state, payload, bot_paths, memory) — для своих метрик."""
    saved = bot_config.flags_dict()
    bot_config.configure("all=1")
    bot_config.configure(flags)
    try:
        memory = planner.MapMemory()
        calc: list[float] = []
        actions: dict[str, int] = {}
        frames = 0
        payloads: list[dict[str, Any]] = []
        for state in iter_frames(path, limit):
            t0 = time.perf_counter()
            payload, bot_paths = planner.plan_moves_with_paths(state, memory)
            calc.append((time.perf_counter() - t0) * 1000.0)
            frames += 1
            for cmd in payload.get("mice") or []:
                kind = (
                    "heal" if "heal" in cmd else
                    "recall" if cmd.get("recall") else
                    "dash" if "target" in cmd else
                    "move" if "path" in cmd else
                    "turn" if "facing" in cmd else "other"
                )
                actions[kind] = actions.get(kind, 0) + 1
            payloads.append({"turnNo": state.get("turnNo"), "roundId": state.get("roundId"), "mice": payload.get("mice")})
            if on_frame is not None:
                on_frame(state, payload, bot_paths, memory)
        calc_sorted = sorted(calc) or [0.0]
        return {
            "file": str(path),
            "flags": bot_config.flags_dict(),
            "frames": frames,
            "calc_ms_mean": round(statistics.fmean(calc_sorted), 1),
            "calc_ms_p95": round(calc_sorted[int(0.95 * (len(calc_sorted) - 1))], 1),
            "calc_ms_max": round(calc_sorted[-1], 1),
            "actions": actions,
            "payloads": payloads,
        }
    finally:
        for k, v in saved.items():
            setattr(bot_config.FLAGS, k, v)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--flags", default="")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--compare", nargs=2, metavar=("FLAGS_A", "FLAGS_B"))
    args = ap.parse_args(argv)
    for f in args.files:
        if args.compare:
            a = replan(f, args.compare[0], args.limit)
            b = replan(f, args.compare[1], args.limit)
            diff = sum(1 for x, y in zip(a["payloads"], b["payloads"]) if x["mice"] != y["mice"])
            for r in (a, b):
                print(f"{Path(f).name} flags={r['flags']} calc mean/p95/max={r['calc_ms_mean']}/{r['calc_ms_p95']}/{r['calc_ms_max']}ms actions={r['actions']}")
            print(f"  frames with different commands: {diff}/{a['frames']}")
        else:
            r = replan(f, args.flags, args.limit)
            print(f"{Path(f).name} frames={r['frames']} calc mean/p95/max={r['calc_ms_mean']}/{r['calc_ms_p95']}/{r['calc_ms_max']}ms actions={r['actions']}")


if __name__ == "__main__":
    main()
