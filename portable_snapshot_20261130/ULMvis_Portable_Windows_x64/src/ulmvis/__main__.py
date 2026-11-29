"""Module alternative to the five installed console scripts."""
from __future__ import annotations
import argparse
import sys
from .app.cli import run


def main()->int:
    parser=argparse.ArgumentParser(prog="python -m ulmvis")
    parser.add_argument("tool",choices=("preprocess","analyse","flow","viewer","export"))
    args=parser.parse_args(sys.argv[1:2])
    return run(args.tool,sys.argv[2:])


if __name__=="__main__":
    raise SystemExit(main())
