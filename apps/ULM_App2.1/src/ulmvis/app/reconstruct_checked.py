"""Run the supplied reconstruction, checking for depth between reading and voting.

usage: reconstruct_checked.py <reconstruct.py> [its own arguments]
"""
from __future__ import annotations

from pathlib import Path
import sys


def main():
    script = Path(sys.argv[1]).resolve()
    # Import exactly what running reconstruct.py directly would. This folder must not shadow it.
    sys.path[0] = str(script.parent)
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    import reconstruct
    from ulmvis.app.depth_check import require_depth

    read = reconstruct.prepare
    reconstruct.prepare = lambda *args, **options: require_depth(read(*args, **options))
    sys.argv = sys.argv[1:]
    reconstruct.main()


if __name__ == "__main__":
    main()
