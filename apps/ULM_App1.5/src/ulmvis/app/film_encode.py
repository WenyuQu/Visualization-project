"""Encode the same poses and acquisition instants used by the preview."""
import json
from pathlib import Path
from uuid import uuid4
import imageio.v2 as imageio
from .film_scene import rgb_array


def encode(scene, plan, output, advance=lambda i, n: True):
    path=Path(output)
    if path.exists():
        raise FileExistsError(path)
    info=path.with_suffix(".camera.json")
    if plan.mode=="auto" and info.exists():raise FileExistsError(info)
    tmp=path.with_name(".partial_"+uuid4().hex+".mp4")
    created_report=False
    try:
        with imageio.get_writer(str(tmp),fps=plan.fps,codec="libx264",quality=plan.quality,
                                macro_block_size=1,output_params=["-movflags","+faststart"]) as writer:
            for i in range(plan.count):
                if not advance(i,plan.count):
                    return False
                image,_,_,_=scene.draw(plan,i/plan.fps,plan.size)
                writer.append_data(rgb_array(image))
        if not advance(plan.count,plan.count):
            return False
        if not tmp.is_file() or tmp.stat().st_size<512:
            raise RuntimeError("The video encoder did not produce an MP4.")
        if plan.mode=="auto":
            details=scene.search.report(plan)
            with info.open("x",encoding="utf8") as stream:
                created_report=True
                json.dump(details,stream,indent=2,allow_nan=False)
        if path.exists():raise FileExistsError(path)
        tmp.rename(path)
        return True
    except Exception:
        if created_report:info.unlink(missing_ok=True)
        raise
    finally:
        if tmp.is_file():
            tmp.unlink()
