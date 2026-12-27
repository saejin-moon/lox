#!/usr/bin/env python3
"""Thin CLI launcher for OX."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from ox.cli import main

if __name__ == "__main__":
    sys.exit(main())
