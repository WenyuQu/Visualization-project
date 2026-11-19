"""``ulm-fittedflow``: fitted-flow (section-speed R1) microbubble animation.

Replaces the teammates' OPEN_VIEWER / GENERATE_CACHE / EXPORT_720P60 .cmd launchers and
the code-edited ``BUBBLE_COUNT`` with one command and a ``--count`` option:

    ulm-fittedflow install-inputs <extracted FittedFlow package>   # once
    ulm-fittedflow prepare                                          # once, ~2.5 GB cache
    ulm-fittedflow view [--count 100000] [--view global]
    ulm-fittedflow export [--count 100000]
    ulm-fittedflow preview                                          # one PNG, no window
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="ulm-fittedflow", description=(
        "Synthetic microbubbles driven by trajectory-fitted per-segment flow, coloured by "
        "cross-section centre speed. Not measured 4D flow; no junction flow conservation."))
    result.add_argument("--root", type=Path, help="Data workspace; inferred only for an editable checkout")
    commands = result.add_subparsers(dest="command", required=True)
    install = commands.add_parser("install-inputs", help="Copy geometry.npz + fit_input.npz into the workspace")
    install.add_argument("source", type=Path, help="Extracted FittedFlow package (or its app/data folder)")
    prepare = commands.add_parser("prepare", help="Generate (or verify and reuse) the 120-frame playback cache")
    prepare.add_argument("--force", action="store_true", help="Build a new cache even if a valid one exists")
    for name, text in (("view", "Interactive window"), ("export", "1280x720 MP4"), ("preview", "Single PNG, no window")):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("--count", type=int, default=500_000,
                         help="Expected displayed bubbles, 1-500000 (stable per-ID subset; motion unchanged)")
        sub.add_argument("--view", choices=("close", "global"), default="close")
        sub.add_argument("--look", choices=("houdini", "original"), default="houdini")
        sub.add_argument("--no-dof", action="store_false", dest="dof", help="Disable depth of field")
        sub.add_argument("--live-model", action="store_true",
                         help="Simulate on the fly instead of replaying the cache (slow; no prepare needed)")
        sub.add_argument("--start-time", type=float, default=.04)
        if name == "export":
            sub.add_argument("--fps", type=int, default=60)
            sub.add_argument("--frames", type=int, default=120)
    return result


def _sampler(args, cache_dir: Path, inputs_dir: Path):
    from ulmvis.fittedflow.selection import CountSampler
    if args.live_model:
        from ulmvis.fittedflow.dense import DenseSampler
        from ulmvis.fittedflow.inputs import FittedInputs
        source = DenseSampler(FittedInputs.load(inputs_dir))
    else:
        from ulmvis.fittedflow.cache import CachedSampler, ensure_cache
        ensure_cache(cache_dir, inputs_dir)
        source = CachedSampler(cache_dir, inputs_dir)
    return CountSampler(source, args.count)


def run(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    from .config import workspace
    from ulmvis.fittedflow.inputs import inputs_directory
    root = workspace(args.root)
    inputs_dir = inputs_directory(root)
    cache_dir = root/"cache"/"fittedflow"
    if args.command == "install-inputs":
        from ulmvis.fittedflow.inputs import install_inputs
        copied = install_inputs(args.source, inputs_dir)
        print(f"Fitted-flow inputs ready in {inputs_dir} ({len(copied)} copied)")
        return 0
    if args.command == "prepare":
        from ulmvis.fittedflow.cache import ensure_cache
        print("Cache:", ensure_cache(cache_dir, inputs_dir, force=args.force))
        return 0
    from ulmvis.fittedflow.selection import validate_count
    validate_count(args.count)
    if args.start_time < 0 or (args.command == "export" and (args.fps <= 0 or args.frames <= 0)):
        raise SystemExit("Invalid time, fps or frame count")
    sampler = _sampler(args, cache_dir, inputs_dir)
    from ulmvis.rendering.plotter import configure_runtime
    configure_runtime(root)
    import pyvista as pv
    from ulmvis.rendering.fittedflow_view import FittedFlowView
    output = root/"outputs"/"fittedflow"/(args.command+"_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    plotter = pv.Plotter(off_screen=args.command != "view", window_size=(1280, 720),
                         title=f"ULMvis fitted flow | {args.count:,} moving microbubbles | Cross-section speed")
    view = FittedFlowView(plotter, sampler, start_time=args.start_time, look=args.look, dof=args.dof,
                          view=args.view, cached=not args.live_model)
    try:
        if args.command == "view":
            print(f"READY: fitted flow, target {args.count:,} bubbles", flush=True)
            summary = view.run()
            output.mkdir(parents=True, exist_ok=False)
            (output/"interactive_session.json").write_text(json.dumps(dict(summary, density=sampler.meta), indent=2), encoding="utf-8")
        elif args.command == "preview":
            output.mkdir(parents=True, exist_ok=False)
            plotter.render()
            plotter.screenshot(str(output/"preview.png"))
            print("Saved", output/"preview.png")
        else:
            from ulmvis.export.fittedflow_video import export_video
            export_video(view, sampler, output, start_time=args.start_time, fps=args.fps, count=args.frames)
    finally:
        if not plotter._closed:
            plotter.close()
        close = getattr(sampler.source, "close", None)
        if close is not None:
            close()
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        return run(argv)
    except (ValueError, FileNotFoundError, FileExistsError, OSError, TimeoutError) as exc:
        print(f"ulm-fittedflow: error: {exc}")
        return 2
