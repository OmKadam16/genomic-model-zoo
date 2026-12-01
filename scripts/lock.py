"""Check or refresh the hashes of LOCKED files.

  python scripts/lock.py --check    # CI runs this; fails if a locked file changed
  python scripts/lock.py --update   # project manager only, after reviewing the change
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK_FILE = ROOT / "LOCKED_FILES.sha256"
LOCKED = [
    "zoo/core/__init__.py",
    "zoo/core/splits.py",
    "zoo/core/evaluate.py",
    "scripts/lock.py",
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def current() -> dict[str, str]:
    return {p: digest(ROOT / p) for p in LOCKED}


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "--check"
    now = current()
    if mode == "--update":
        LOCK_FILE.write_text("".join(f"{h}  {p}\n" for p, h in now.items()))
        print(f"Updated {LOCK_FILE.name}")
        return 0
    saved = {}
    for line in LOCK_FILE.read_text().splitlines():
        h, p = line.split("  ", 1)
        saved[p] = h
    changed = [p for p in LOCKED if saved.get(p) != now[p]]
    if changed:
        print("LOCKED files changed without project-manager approval:")
        for p in changed:
            print(f"  {p}")
        return 1
    print("Locked files OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
