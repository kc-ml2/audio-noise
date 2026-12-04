#!/usr/bin/env python3
"""Lightweight, no-GPU, no-dataset sanity check for the release bundle."""
from __future__ import annotations

import compileall
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

LIGHT_MODULES = [
    "nchi_scores",
    "nchi_fullds_report",
    "nchi_seed_report",
    "nchi_remaining_reports",
]


def main() -> int:
    ok = compileall.compile_dir(ROOT, quiet=1)
    for name in LIGHT_MODULES:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"FAIL import {name}: {exc}")
            ok = False
    if ok:
        print("smoke ok: all files compile; lightweight modules import")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
