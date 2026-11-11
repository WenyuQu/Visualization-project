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
