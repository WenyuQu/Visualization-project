"""Offline 1280x720 fitted-flow MP4 export with full decode verification (ported from viewer_export.py)."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import time

import numpy as np


def export_video(view, sampler, folder: Path, *, start_time: float, fps: int, count: int) -> dict:
    import imageio.v2 as imageio
    import imageio_ffmpeg
    plotter = view.plotter
    folder.mkdir(parents=True, exist_ok=False)
    movie = folder/f"FittedFlow_R1_{sampler.target_count}bubbles_SectionSpeed_720p{fps}.mp4"
    writer = imageio.get_writer(movie, fps=fps, codec="libx264", quality=None, macro_block_size=2,
                                ffmpeg_params=["-crf", "16", "-movflags", "+faststart"])
    rows = []
    previous = None
    started = time.perf_counter()
    try:
        for i in range(count):
            t = start_time+i*.02/fps
            state = sampler.sample(t)
            view.refresh(state)
            plotter.render()
            image = plotter.screenshot(return_img=True)
            if image.shape[1] == 2560:
                image = np.ascontiguousarray(image[:, :1280])
            if image.shape != (720, 1280, 3):
                raise RuntimeError(f"Unexpected frame size {image.shape}")
            writer.append_data(image)
            if i in (0, count//2, count-1):
                imageio.imwrite(folder/f"frame_{i+1:04d}.png", image)
            xyz = state.frame()[0]
            row = dict(frame=i+1, time_s=t, points=len(state.ids),
                       pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest())
            if previous is not None:
                common, a, b = np.intersect1d(previous["id"], state.ids, assume_unique=True, return_indices=True)
                np.testing.assert_array_equal(previous["edge"][a], state.edge[b])
                delta = np.linalg.norm(xyz[b]-previous["xyz"][a], axis=1)
                row.update(shared_ids=len(common), moving_ids=int(np.count_nonzero(delta)),
                           max_displacement_mm=float(delta.max()) if len(delta) else 0.)
            rows.append(row)
            previous = dict(id=np.array(state.ids), edge=np.array(state.edge), xyz=np.array(xyz))
            if (i+1) % 20 == 0:
                print("EXPORT", i+1, "/", count, flush=True)
    finally:
        writer.close()
    reader = imageio_ffmpeg.read_frames(str(movie), pix_fmt="rgb24")
    meta = next(reader)
    decoded = [hashlib.sha256(x).hexdigest() for x in reader]
    if len(decoded) != count or meta["size"] != (1280, 720) or meta["fps"] != fps:
        raise RuntimeError("Decoded video does not match the requested frames/size/fps")
    result = dict(status="PASS", path=str(movie), fps=fps, frames=count, unique_decoded_frames=len(set(decoded)),
                  resolution=list(meta["size"]), duration_s=meta["duration"], bytes=movie.stat().st_size,
                  sha256=hashlib.sha256(movie.read_bytes()).hexdigest(), seconds=time.perf_counter()-started,
                  look=view.look.metadata(), density=sampler.meta, data_seconds_per_video_second=.02,
                  model_changed=False, rendered_frames=rows)
    (folder/"verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("VERIFIED VIDEO", movie, flush=True)
    return result


def export_film(view, sampler, folder: Path, *, frames: int = 240, fps: int = 30, start_time: float = .04) -> dict:
    """Rongxi's Reference V1 shot: overview → push in → close-up, model time advancing continuously.

    Needs a live sampler (the 2 s playback cache would loop); model time runs at 0.02x.
    """
    import imageio.v2 as imageio
    import imageio_ffmpeg
    from ulmvis.fittedflow import reference_style
    plotter = view.plotter
    folder.mkdir(parents=True, exist_ok=False)
    movie = folder/f"FittedFlow_Reference_V1_720p{fps}.mp4"
    writer = imageio.get_writer(movie, fps=fps, codec="libx264", quality=None, macro_block_size=2,
                                ffmpeg_params=["-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    if not view.look.dof:
        view.look.toggle_dof()
    rows, started = [], time.perf_counter()
    try:
        for i in range(frames):
            t = start_time+i/fps*reference_style.SETTINGS["model_seconds_per_video_second"]
            state = sampler.sample(t)
            view.refresh(state)
            # Rongxi's camera_path sets the camera and its explicit focus itself.
            pose = reference_style.camera_path(plotter.camera, i/max(1, frames-1), state.source_xyz)
            view.look.focal_disk = pose["focal_disk"]
            view.clock.SetInput(f"{pose['stage'].upper()}  ·  model t = {t:.4f} s  ·  {len(state.ids):,} synthetic tracers  ·  0.02x")
            plotter.render()
            image = plotter.screenshot(return_img=True)
            if image.shape[1] == 2560:
                image = np.ascontiguousarray(image[:, :1280])
            writer.append_data(image)
            if i in (0, frames//2, frames-1):
                imageio.imwrite(folder/f"film_{i:04d}.png", image)
            rows.append(dict(frame=i, model_time_s=t, particles=len(state.ids), stage=pose["stage"],
                             focal_disk=pose["focal_disk"], pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest()))
            if (i+1) % 20 == 0:
                print("FILM", i+1, "/", frames, flush=True)
    finally:
        writer.close()
    reader = imageio_ffmpeg.read_frames(str(movie), pix_fmt="rgb24")
    meta = next(reader)
    decoded = sum(1 for _ in reader)
    if decoded != frames:
        raise RuntimeError(f"Decoded {decoded} frames, expected {frames}")
    result = dict(status="PASS", path=str(movie), fps=fps, frames=frames, duration_s=frames/fps,
                  resolution=list(meta["size"]), seconds=time.perf_counter()-started,
                  model_time_scale=.02, synthetic_particles=True, measured_track_replay=False,
                  source="Rongxi's Reference V1 (feature/reference-v1-upload, 3877c12)",
                  settings=reference_style.SETTINGS, look=view.look.metadata(), rendered_frames=rows)
    (folder/"verification.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    print("VERIFIED FILM", movie, flush=True)
    return result


VARIANTS = (("A_release", "release", "release focus"), ("B_colour_only", "reference", "release focus"),
            ("C_focus_only", "release", "explicit focus"), ("D_reference_v1", "reference", "explicit focus"))


def export_comparison(view, folder: Path) -> dict:
    """Matched A/B/C/D stills (close-up and overview): same particles, camera, radius and lights."""
    from PIL import Image, ImageDraw
    from ulmvis.fittedflow import reference_style
    from ulmvis.fittedflow.coloring import CONFIG
    folder.mkdir(parents=True, exist_ok=False)
    plotter, look, state = view.plotter, view.look, view.state
    records, close_files = [], []
    for name in ("close", "global"):
        (view.closeup if name == "close" else view.global_view)()
        for key, colours, focus in VARIANTS:
            look.style = colours
            look.dof = True if focus == "release focus" else name == "close"
            look.focal_disk = reference_style.SETTINGS["close_focal_disk"] if focus == "explicit focus" else CONFIG["vtk_focal_disk"]
            look.update(state)
            look.apply()
            if focus == "explicit focus":
                look.refocus()
            else:
                plotter.camera.SetFocalDistance(0.)  # the release's default
            view.title.SetInput(f"{key[0]} / {key[2:].replace('_', ' ').upper()}  ({'close-up' if name == 'close' else 'overview'})")
            plotter.render()
            path = folder/f"{name}_{key}.png"
            plotter.screenshot(str(path))
            if name == "close":
                close_files.append(path)
            records.append(dict(view=name, variant=key, colours=colours, focus=focus, depth_of_field=look.dof,
                                focal_disk=plotter.camera.GetFocalDisk(), focal_distance=plotter.camera.GetFocalDistance(),
                                camera_position=list(plotter.camera.position), particles=len(state.ids)))
            print("STILL", path.name, flush=True)
    images = [Image.open(p).convert("RGB") for p in close_files]
    w, h = images[0].size
    canvas = Image.new("RGB", (2*w, 2*h+70), "#080D16")
    ImageDraw.Draw(canvas).text((20, 20), "FittedFlow matched close-up: A release · B colour only · C explicit focus only · "
                                "D Reference V1 (colour + focus). Same particles, camera, radius and lights.", fill="white")
    for i, im in enumerate(images):
        canvas.paste(im, ((i % 2)*w, 70+(i//2)*h))
    canvas.save(folder/"FittedFlow_Reference_V1_Comparison.png")
    result = dict(status="PASS", records=records, numerical_model_modified=False, lighting_modified=False,
                  source="Rongxi's Reference V1 (feature/reference-v1-upload, 3877c12)")
    (folder/"still_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
