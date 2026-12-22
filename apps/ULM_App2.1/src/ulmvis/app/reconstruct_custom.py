"""Run one explicitly selected reconstruction plug-in in the 3D reader process."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from tempfile import mkdtemp
from typing import Iterator

import numpy as np

if __name__ == "__main__":
    # Isolated Python excludes the working directory, including the run and its tracks.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ulmvis.app import pipeline, reconstruction_plugins as plugins
from ulmvis.app.depth_check import require_depth


@dataclass(frozen=True)
class Batch:
    file_index: int
    xyz_mm: np.ndarray
    time_ms: np.ndarray
    track_id: np.ndarray


class Job:
    """API v1. All acquisitions share physical XYZ coordinates and have independent clocks."""

    api_version = plugins.API_VERSION

    def __init__(self, acquisitions, work_dir: Path):
        self._acquisitions = acquisitions
        self.inputs = tuple(deepcopy(a.record) for a in acquisitions)
        self.work_dir = work_dir
        bounds = np.asarray([a.bounds for a in acquisitions if a.bounds is not None])
        if not len(bounds):
            raise ValueError("The input contains no finite positions with timestamps.")
        self.bounds_mm = np.stack((bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)))

    def batches(self) -> Iterator[Batch]:
        """Yield whole tracks. Reader-local cell numbers restart in each batch."""
        from core.acquisitions import observations
        offset = 0
        for index, acquisition in enumerate(self._acquisitions):
            for xyz, times, ids in observations(acquisition):
                if not len(ids):
                    continue
                ids += offset
                offset = int(ids[-1]) + 1
                yield Batch(index, xyz, times, ids)

    @staticmethod
    def progress(fraction: float, message: str) -> None:
        fraction = float(fraction)
        if not 0 <= fraction <= 1:
            raise ValueError("Progress must be in [0, 1].")
        print(json.dumps(dict(event="plugin_progress", fraction=fraction, message=str(message))), flush=True)


def validate_surface(vertices_mm, triangles):
    """Reject bad connectivity before handing any array to VTK."""
    points, faces = np.asarray(vertices_mm), np.asarray(triangles)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 3
            or points.dtype.kind not in "iuf"):
        raise ValueError("Return at least three XYZ vertices in mm as a real N x 3 array.")
    points = np.ascontiguousarray(points, dtype=np.float64)
    if not np.isfinite(points).all():
        raise ValueError("Surface vertices must all be finite.")
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or faces.dtype.kind not in "iu"):
        raise ValueError("Return a nonempty M x 3 integer array of triangles.")
    if faces.min() < 0 or faces.max() >= len(points):
        raise ValueError("Triangle indices must be zero-based and within the vertex array.")
    for start in range(0, len(faces), 65536):
        a, b, c = points[faces[start:start + 65536]].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        if not np.isfinite(normals).all() or np.any(~normals.any(axis=1)):
            raise ValueError("Remove degenerate triangles and check vertex coordinates.")
    return points, np.ascontiguousarray(faces, dtype=np.int64)


def _load(spec):
    path, source = plugins.verified_source(spec)
    module = module_from_spec(spec_from_file_location("_ulmvis_method", path))
    sys.modules[module.__name__] = module
    # Execute the exact bytes checked above, bypassing stale bytecode and a second file read.
    exec(compile(source, str(path), "exec"), module.__dict__)
    method = getattr(module, "reconstruct", None)
    if not callable(method):
        raise ValueError(f"{path.name} must define reconstruct(job).")
    return method


def run_plugin(run: Path) -> None:
    value = pipeline.read_run(run)
    spec = value["reconstruction_plugin"]
    sys.path.insert(0, str(pipeline.jerman_dir()))
    from core.acquisitions import default_readers, prepare
    from core.inputs import source_names

    method = _load(spec)
    source = run / "tracks"
    names = source_names(source)
    if names != sorted(t["name"] for t in value["tracks"]):
        raise ValueError("The prepared track selection has changed. Start a new run.")
    cache = run / "cache"
    out = run / pipeline.CUSTOM
    out.mkdir(parents=True, exist_ok=False)
    blocks = cache / "playback_blocks"
    blocks.mkdir(parents=True, exist_ok=True)
    acquisitions = prepare(source, names, value["sl_unit_um"], value["sl_frame_ms"],
                           cache / "decoded_tracks", pipeline.previous_caches(run),
                           default_readers(source, names), blocks)
    require_depth(acquisitions)
    work = Path(mkdtemp(prefix="plugin_work_", dir=cache))
    job = Job(acquisitions, work)
    job.progress(0, f"Running {spec['id']}")
    vertices_mm, triangles = method(job)
    points, faces = validate_surface(vertices_mm, triangles)
    job.progress(1, "Saving the vessel surface")
    import pyvista as pv
    mesh = pv.PolyData.from_regular_faces(points, faces)
    target = out / "vessel_surface.vtp"
    mesh.save(target, binary=True)
    if not target.is_file() or not target.stat().st_size:
        raise OSError("Could not write the vessel surface.")
    report = dict(reconstruction_plugin=spec, created=pipeline.now(), units="mm", axes="xyz",
                  vertices=len(points), triangles=len(faces), input_files=[a.record for a in acquisitions])
    # Only the completed report makes a run resumable at the measured-bubbles stage.
    temp = out / "run.json.tmp"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(out / "run.json")


if __name__ == "__main__":
    run_plugin(Path(sys.argv[1]).resolve())
