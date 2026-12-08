"""Module alternative to the installed console scripts."""
from __future__ import annotations
import argparse
import sys
from .app.cli import run


def main()->int:
    parser=argparse.ArgumentParser(prog="python -m ulmvis")
    parser.add_argument("tool",choices=("preprocess","analyse","flow","viewer","export","fittedflow","app"))
    args=parser.parse_args(sys.argv[1:2])
    if args.tool=="app":
        from .app.launcher import main as launcher
        return launcher(sys.argv[2:])
    if args.tool=="fittedflow":
        from .app.fittedflow import main as fittedflow
        return fittedflow(sys.argv[2:])
    return run(args.tool,sys.argv[2:])


if __name__=="__main__":
    raise SystemExit(main())
