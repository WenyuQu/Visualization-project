"""Stream screenshots/video from immutable cached frames and record actual output."""
from __future__ import annotations
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
import platform
from time import perf_counter
import numpy as np
from ulmvis.common.io import write_json, sha256, frame_hash


def environment() -> dict:
    packages={}
    for name in ("numpy","scipy","pyvista","vtk","PySide6-Essentials","pyvistaqt","pillow","imageio","imageio-ffmpeg"):
        try:packages[name]=version(name)
        except Exception:packages[name]=None
    return {"python":platform.python_version(),"os":platform.platform(),"packages":packages}


def export_media(assets, directory:Path, *, root:Path, settings:dict, view:str, mode:str) -> dict:
    from PIL import Image
    from ulmvis.rendering.plotter import create_plotter
    from ulmvis.rendering.scene import DepthScene
    from .overlay import annotate
    count=1 if settings["kind"]=="png" else settings["frame_count"]
    start=settings["start_frame"]
    if start<0 or start+count>len(assets.cache.records):
        raise ValueError("Requested export is outside cached frame coverage; no extrapolation")
    directory.mkdir(parents=True,exist_ok=False)
    write_json(directory/"config.json",{"scene":assets.actual_config,"export":settings,"view":view,"depth_mode":mode})
    plotter=create_plotter(root,size=tuple(settings["resolution"]))
    writer=None
    path=directory/("image.png" if settings["kind"]=="png" else "animation.mp4")
    frame_records=[]
    begun=perf_counter()
    try:
        scene=DepthScene(plotter,assets,view=view)
        scene.set_depth_mode(mode)
        plotter.show(interactive=False,auto_close=False)
        if settings["kind"]=="mp4":
            import imageio.v2 as imageio
            writer=imageio.get_writer(str(path),fps=assets.cache.config["fps"],codec="libx264",quality=8,macro_block_size=1)
        for index in range(start,start+count):
            snapshot=assets.cache.get_frame(index)
            before=frame_hash(snapshot.frame)
            update=scene.display(snapshot)
            render=scene.draw()
            rgb=plotter.screenshot(return_img=True)
            if settings["overlay"]:
                rgb=annotate(rgb,scene.colors,f"ULMvis | depth {mode} | {view}",
                             note=f"t_display={index/assets.cache.config['fps']:.3f}s | t_sim={snapshot.frame.t_sim_s:.6f}s | source synchronization unverified")
            if writer is None:Image.fromarray(rgb).save(path)
            else:writer.append_data(rgb)
            if frame_hash(snapshot.frame)!=before:raise RuntimeError("Rendering mutated a scientific snapshot")
            frame_records.append({"index":index,"science":before,"update":update,"render_wait_ms":render})
        camera=scene.metadata()
    finally:
        if writer is not None:writer.close()
        plotter.close()
    decoded=1
    if settings["kind"]=="mp4":
        import imageio.v2 as imageio
        reader=imageio.get_reader(str(path))
        decoded=0
        try:
            for rgb in reader:
                if tuple(rgb.shape[:2][::-1])!=tuple(settings["resolution"]):raise ValueError("Encoded video dimensions changed")
                decoded+=1
        finally:reader.close()
        if decoded!=count:raise ValueError("Encoded video frame count changed")
    else:
        with Image.open(path) as img:
            if img.size!=tuple(settings["resolution"]):raise ValueError("PNG dimensions changed")
    result={"schema":"ulmvis-export-1.0","file":path.name,"sha256":sha256(path),"decoded_frames":decoded,
            "fps":assets.cache.config["fps"] if writer is not None else None,"duration_s":decoded/assets.cache.config["fps"] if writer is not None else None,
            "elapsed_s":perf_counter()-begun,"environment":environment(),"camera_and_layers":camera,"frames":frame_records,
            "timing_note":"CPU wall plus render wait, not exact GPU timing; encoding FPS is not interactive FPS"}
    write_json(directory/"run_manifest.json",result)
    write_json(directory/"camera.json",camera["camera"])
    return {k:v for k,v in result.items() if k not in ("camera_and_layers","frames")}
