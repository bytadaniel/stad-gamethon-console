#!/usr/bin/env python3
"""Executable entry point; change CHECKPOINT to switch the active strategy."""

from importlib import import_module

CHECKPOINT = "bytadaniel_cp_2"


def main() -> None:
    import_module(f"{CHECKPOINT}.bot").main()


if __name__ == "__main__":
    main()
