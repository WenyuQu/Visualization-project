"""Independent console tools with lazy imports and one shared configuration contract."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
from uuid import uuid4


def parser(tool:str)->argparse.ArgumentParser:
    result=argparse.ArgumentParser(prog="ulm-"+tool,description={
        "preprocess":"Preserve and flag explicit Level-5 MATLAB tracks; never silently repair.",
        "analyse":"Build original guide paths and compute support/velocity statistics offline.",
        "flow":"Generate immutable representative-flow snapshots offline.",
        "viewer":"Interactive D8-R3 stable viewer of existing scientific snapshots.",
        "export":"Export PNG/MP4 from verified existing snapshots."}[tool])
    result.add_argument("--root",type=Path,help="Data workspace; inferred only for an editable checkout")
    result.add_argument("--config",type=Path,help="JSON path relative to workspace (or absolute inside it)")
    result.add_argument("--preset",choices=("stable","scientific","presentation","flow","depth","export"),default="stable")
    result.add_argument("--output",type=Path,help="New output directory inside the workspace; never overwritten")
    result.add_argument("--save-config",type=Path,help="Save effective configuration and exit")
    if tool in ("analyse","flow"):
        result.add_argument("--input",type=Path,help="Normalized data / analysis directory inside workspace")
    if tool in ("viewer","export"):
        group=result.add_mutually_exclusive_group()
        group.add_argument("--scene",type=Path,help="Prepared ulmvis scene bundle")
        group.add_argument("--legacy-run",type=Path,help="Verified retained D8-R3 run; read-only compatibility adapter")
        result.add_argument("--view",choices=("global","closeup"))
        result.add_argument("--mode",choices=("A","B","C","D"))
        result.add_argument("--frame",type=int,help="Initial or exported cache frame index")
    if tool=="export":
        result.add_argument("--kind",choices=("png","mp4"))
        result.add_argument("--frames",type=int,help="Number of cached frames to encode")
    return result


def run(tool:str,argv:list[str]|None=None)->int:
    p=parser(tool)
    args=p.parse_args(argv)
    try:
        from .config import load_config,validate
        from ulmvis.common.io import contained_path,write_json
        config=load_config(args.config,root=args.root,name=args.preset)
        if args.save_config:
            path=contained_path(config.root,args.save_config)
            path.parent.mkdir(parents=True,exist_ok=True)
            config.save(path)
            print(f"Saved {path}")
            return 0
        if tool in ("viewer","export"):
            for key,option in (("view",args.view),("depth_mode",args.mode)):
                if option is not None:config.values["viewer"][key]=option
            if args.frame is not None:
                config.values["viewer"]["initial_frame"]=args.frame
                config.values["export"]["start_frame"]=args.frame
        if tool=="export":
            if args.kind:config.values["export"]["kind"]=args.kind
            if args.frames is not None:config.values["export"]["frame_count"]=args.frames
        validate(config.values)
        output=contained_path(config.root,args.output) if args.output else None
        if output is not None and output.exists():raise FileExistsError(f"Output already exists: {output}; choose a new directory")
        if tool=="preprocess":
            from ulmvis.data.preprocess import preprocess
            destination=output or config.path("dataset")
            if destination.exists():raise FileExistsError(f"Output already exists: {destination}")
            summary=preprocess(config.root,config.values["data"],destination,actual_config=config.values)
        elif tool in ("analyse","flow"):
            from .workflows import analyse,simulate
            source=contained_path(config.root,args.input) if args.input else config.path("dataset" if tool=="analyse" else "analysis")
            destination=output or config.path("analysis" if tool=="analyse" else "scene")
            if destination.exists():raise FileExistsError(f"Output already exists: {destination}")
            summary=(analyse if tool=="analyse" else simulate)(config,source,destination)
        else:
            from ulmvis.data.scene_assets import SceneAssets
            assets=SceneAssets.from_legacy(contained_path(config.root,args.legacy_run),root=config.root) if args.legacy_run else SceneAssets(
                contained_path(config.root,args.scene) if args.scene else config.path("scene"),root=config.root)
            # An explicit display preset is honored. Cached support must never be
            # recomputed, relabelled or changed inside the viewer/export tool.
            from copy import deepcopy
            if args.config is not None or args.preset!="stable":
                if args.legacy_run:
                    assets.close()
                    raise ValueError("Legacy adapter freezes rendering parameters; use mode/view controls or prepare a new scene")
                if config.values["rendering"]["support"]!=assets.config["support"]:
                    assets.close()
                    raise ValueError("Support parameters changed; rerun analysis and flow before viewing")
                assets.config=deepcopy(config.values["rendering"])
                assets.r3_config=deepcopy(config.values["spatial"])
                assets.actual_config=deepcopy(config.values)
            token=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8]
            destination=output or config.path("exports")/(tool+"_"+token)
            try:
                if tool=="export":
                    from ulmvis.export.media import export_media
                    summary=export_media(assets,destination,root=config.root,settings=config.values["export"],
                                         view=config.values["viewer"]["view"],mode=config.values["viewer"]["depth_mode"])
                else:
                    from ulmvis.rendering.plotter import configure_runtime
                    configure_runtime(config.root)
                    from PySide6.QtWidgets import QApplication
                    from .viewer import DepthViewer
                    app=QApplication.instance() or QApplication([])
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    if config.values["viewer"]["initial_frame"]>=len(assets.cache.records):raise ValueError("Initial frame is outside cached coverage")
                    window=DepthViewer(assets,session=destination,initial_frame=config.values["viewer"]["initial_frame"])
                    write_json(destination/"config.json",config.values)
                    window.showMaximized()
                    window.view_box.setCurrentIndex(window.view_box.findData(config.values["viewer"]["view"]))
                    window.mode_box.setCurrentIndex(window.mode_box.findData(config.values["viewer"]["depth_mode"]))
                    window.raise_();window.activateWindow()
                    print(f"VIEWER_SESSION={destination}",flush=True)
                    app.exec()
                    summary={"closed":window.closed,"render_events":window.render_events,"error":window.last_error}
            finally:
                assets.close()
        print(json.dumps({"output":destination.relative_to(config.root).as_posix(),**summary},indent=2,ensure_ascii=False))
        return 0
    except (ValueError,FileNotFoundError,FileExistsError,NotImplementedError,ImportError,KeyError) as error:
        p.exit(2,f"{p.prog}: {type(error).__name__}: {error}\n")


def preprocess_main()->int:return run("preprocess")
def analyse_main()->int:return run("analyse")
def flow_main()->int:return run("flow")
def viewer_main()->int:return run("viewer")
def export_main()->int:return run("export")
