"""CLI runner for MOX Causal World-Model & Planner Synthesis."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mox.cli import main

if __name__ == "__main__":
    sys.exit(main())
