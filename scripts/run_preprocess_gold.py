"""Stage 2 gold-only preprocessing — thin wrapper around run_preprocess.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_preprocess.py"),
        "--preset",
        "gold",
        "--short-oversample",
        "3",
        "--short-word-max",
        "12",
    ]
    print("Running:", " ".join(cmd))
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
