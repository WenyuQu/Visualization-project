"""Local 120-frame playback cache: generation (once) and read-only replay.

Ported from ``generate_playback.py`` + ``playback_cache.py``. Differences:
paths are explicit (inputs in ``<workspace>/assets/fittedflow``, cache in
``<workspace>/cache/fittedflow``) and the single-builder lock works on Windows, macOS
and Linux instead of Windows only. Generated frames must reproduce the reference
recipe's per-frame particle counts exactly, otherwise the build is rejected.
"""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
from typing import Callable
import uuid

import numpy as np

from ulmvis.common.io import sha256
from .coloring import CONFIG, appearance_arrays, center_speed_from_radius, radius_at_transport_position
from .inputs import INPUT_NAMES, FittedInputs, recipe, verify_inputs

CACHE_FORMAT = "r1-moving-particles-section-color-cache-v2"
FRAMES = 120
START_TIME_S = .04
FRAME_STEP_S = 1/3000
COLOR_KEYS = ("display_radius_mm", "default_palette", "section_color_rule", "section_speed_range_mm_s",
              "section_speed_palette_positions", "section_speed_palette_srgb", "neutral_srgb")
ARRAYS = ("xyz", "speed", "ids", "edge", "rgb", "radius", "section_speed")
_PACKAGE = Path(__file__).resolve().parent
_GENERATOR_SOURCES = ("cache.py", "coloring.py", "dense.py", "model.py", "sampling.py",
                      "resources/appearance.json", "resources/reference_recipe.json")


def source_signature(inputs_dir: Path) -> dict:
    """Hashes of everything that determines the cache content."""
    result = {"src/"+name: sha256(_PACKAGE/name) for name in _GENERATOR_SOURCES}
    result.update({"inputs/"+name: sha256(Path(inputs_dir)/name) for name in INPUT_NAMES})
    return result


def _print(message: str) -> None:
    print(time.strftime("%H:%M:%S")+" "+message, flush=True)


@contextmanager
def generation_lock(directory: Path, timeout_s: float = 900, report: Callable[[str], None] = _print):
    """Byte-range lock released by the OS even if the generating process is killed."""
    path = directory/"playback_generation.lock"
    with path.open("a+b") as lock:
        lock.seek(0, os.SEEK_END)
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        if sys.platform == "win32":
            import msvcrt

            def acquire():
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)

            def release():
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

            def release():
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        started = time.monotonic()
        waiting = False
        while True:
            try:
                acquire()
                break
            except OSError:
                if not waiting:
                    report("Another process is generating/checking the cache. Waiting...")
                    waiting = True
                if time.monotonic()-started >= timeout_s:
                    raise TimeoutError("Fitted-flow cache generation is still busy")
                time.sleep(1)
        try:
            yield
        finally:
            release()


def close_arrays(arrays: dict) -> None:
    for array in arrays.values():
        mmap = getattr(array, "_mmap", None)
        if mmap is not None:
            mmap.close()
    arrays.clear()


class CachedState:
    def __init__(self, sampler: "CachedSampler", index: int, loop: int):
        self.prototype = sampler.prototype
        self.frame_index = index
        self.loop = loop
        row = sampler.info["frames"][index]
        a = row["offset"]
        b = a+row["count"]
        self.t = row["time_s"]
        arrays = sampler.arrays
        self.xyz = arrays["xyz"][a:b]
        self.speed = arrays["speed"][a:b]
        self.ids = arrays["ids"][a:b]
        self.edge = arrays["edge"][a:b]
        self.section_speed_mm_s = arrays["section_speed"][a:b]
        self.display_rgb = arrays["rgb"][a:b]
        self.display_radius = arrays["radius"][a:b]

    def __getattr__(self, name):
        return getattr(self.prototype, name)

    def frame(self):
        return self.xyz, self.speed, None, None


class CachedSampler:
    """Read-only replay of verified particle states; no simulation in the UI loop."""

    def __init__(self, cache_dir: Path, inputs_dir: Path):
        cache_dir = Path(cache_dir)
        inputs_dir = Path(inputs_dir)
        pointer = json.loads((cache_dir/"playback_current.json").read_text(encoding="utf-8"))
        self.folder = (cache_dir/pointer["relative_path"]).resolve()
        if self.folder.parent != cache_dir.resolve() or not self.folder.name.startswith("playback_local_"):
            raise ValueError("Cache pointer is outside the fitted-flow cache directory")
        self.info = json.loads((self.folder/"manifest.json").read_text(encoding="utf-8"))
        if self.info["format"] != CACHE_FORMAT:
            raise ValueError("Rebuild the cache for cross-section coloring")
        if self.info["color_signature"] != {k: CONFIG[k] for k in COLOR_KEYS}:
            raise ValueError("Color cache is stale: run `ulm-fittedflow prepare --force`")
        if (sha256(inputs_dir/"geometry.npz") != self.info["scientific_geometry_sha256"]
                or sha256(inputs_dir/"fit_input.npz") != self.info["fit_input_sha256"]):
            raise ValueError("Playback geometry/fit mismatch: rebuild the particle cache")
        for name, expected in self.info["files"].items():
            path = self.folder/name
            if path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
                raise ValueError("Playback file integrity mismatch: "+name)
        self.arrays = {k: np.load(self.folder/(k+".npy"), mmap_mode="r") for k in ARRAYS}
        rows = self.info["frames"]
        offset = 0
        if len(rows) != FRAMES:
            raise ValueError("Expected the complete 120-frame playback cache")
        for i, row in enumerate(rows):
            if row["offset"] != offset or abs(row["time_s"]-(START_TIME_S+i*FRAME_STEP_S)) > 1e-12:
                raise ValueError("Invalid playback frame index")
            offset += row["count"]
        if any(len(a) != offset for a in self.arrays.values()):
            raise ValueError("Playback array lengths differ")
        inputs = FittedInputs.load(inputs_dir, verify=False)
        lengths = np.array([np.linalg.norm(np.diff(inputs.source_xyz[a:b], axis=0), axis=1).sum()
                            for a, b in zip(inputs.offsets[:-1], inputs.offsets[1:])])
        self.prototype = SimpleNamespace(
            source_xyz=inputs.source_xyz, offsets=inputs.offsets, peak=inputs.peak,
            valid=np.isfinite(inputs.peak) & (np.abs(inputs.peak) > 1e-10), length=lengths)
        self.model = self.prototype
        self.meta = {**self.info["density"], "playback": "read-only particle-cache loop",
                     "loop_duration_video_s": 2., "cache": str(self.folder)}

    def sample(self, time_s: float) -> CachedState:
        step = max(0, int(np.floor((time_s-START_TIME_S)*3000+1e-7)))
        return CachedState(self, step % FRAMES, step//FRAMES)

    def close(self) -> None:
        close_arrays(self.arrays)


def verified_cache(cache_dir: Path, inputs_dir: Path, signature: dict) -> Path | None:
    if not (cache_dir/"playback_current.json").exists():
        return None
    sampler = CachedSampler(cache_dir, inputs_dir)
    try:
        if sampler.info.get("generator_source_sha256") != signature:
            raise ValueError("Generator code or inputs changed since the cache was built")
        if sampler.info.get("status") != "PASS":
            raise ValueError("Incomplete cache")
        return sampler.folder
    finally:
        sampler.close()


def build_cache(cache_dir: Path, inputs_dir: Path, signature: dict, *,
                report: Callable[[str], None] = _print, frame_limit: int | None = None):
    """Generate all frames and return the published folder.

    ``frame_limit`` (checks only) simulates the first frames against the recipe, writes no
    arrays, publishes nothing and returns the frame rows.
    """
    from .dense import DenseSampler
    reference = recipe()
    verify_inputs(inputs_dir)
    if {key: CONFIG[key] for key in COLOR_KEYS} != reference["color_signature"]:
        raise ValueError("Appearance differs from the fixed generation recipe")
    rows = reference["frames"]
    if len(rows) != FRAMES or CONFIG["geometry_radius_scale"] != 1:
        raise ValueError("Expected the fixed 120-frame, 1.0x recipe")
    total = sum(row["count"] for row in rows)
    spec = {
        "xyz": (np.float32, (total, 3)), "speed": (np.float32, (total,)),
        "ids": (np.int64, (total,)), "edge": (np.uint16, (total,)),
        "rgb": (np.uint8, (total, 3)), "radius": (np.float32, (total,)),
        "section_speed": (np.float64, (total,)),
    }
    required = sum(np.dtype(dtype).itemsize*int(np.prod(shape)) for dtype, shape in spec.values())
    if frame_limit is None and shutil.disk_usage(cache_dir).free < required+512*1024**2:
        raise OSError(f"At least {(required+512*1024**2)/1024**3:.1f} GB free disk space is required in {cache_dir}")
    token = uuid.uuid4().hex
    stage = cache_dir/(".playback_build_"+token)
    final = cache_dir/("playback_local_"+token)
    pointer_temp = cache_dir/(".playback_pointer_"+token+".json")
    stage.mkdir(exist_ok=False)
    arrays: dict = {}
    started = time.perf_counter()
    try:
        report(f"Generating {FRAMES} frames (~500,000 moving particles, geometry scale 1.0x).")
        sampler = DenseSampler(FittedInputs.load(inputs_dir, verify=False))
        if sampler.meta != reference["density"]:
            raise ValueError("Model density or seeds differ from the fixed recipe")
        if frame_limit is None:
            for name, (dtype, shape) in spec.items():
                arrays[name] = np.lib.format.open_memmap(stage/(name+".npy"), mode="w+", dtype=dtype, shape=shape)
        frames = []
        offset = 0
        for index, row in enumerate(rows[:frame_limit]):
            state = sampler.sample(row["time_s"])
            xyz, speed, centers, radius = state.frame()
            ids, edge = state.ids, state.edge
            count = len(ids)
            if count != row["count"] or offset != row["offset"]:
                raise ValueError(f"Particle count/index mismatch at frame {index+1}: {count} vs reference {row['count']}")
            if edge.min() < 0 or edge.max() >= 65536 or not state.valid[edge].all():
                raise ValueError("Invalid vessel index")
            if np.unique(ids).size != count:
                raise ValueError("Duplicate particle identity")
            if not np.isfinite(xyz).all() or not np.isfinite(speed).all():
                raise ValueError("Non-finite particle state")
            if np.any(np.linalg.norm(xyz-centers, axis=1) > radius+1e-10):
                raise ValueError("Particle outside its local vessel radius")
            local_radius = radius_at_transport_position(state, edge, state.position)
            section = center_speed_from_radius(state.absq[edge], local_radius)
            np.testing.assert_allclose(section*(1-state.rho**2), speed, rtol=1e-11, atol=1e-10)
            rgb, display_radius = appearance_arrays(ids, state.peak[edge], speed, "section_speed", section_speed=section)
            if arrays:
                values = dict(xyz=xyz, speed=speed, ids=ids, edge=edge, rgb=rgb, radius=display_radius, section_speed=section)
                for name, value in values.items():
                    arrays[name][offset:offset+count] = value
            frames.append(dict(frame=index+1, offset=offset, count=count, time_s=row["time_s"]))
            offset += count
            if index == 0 or (index+1) % 10 == 0:
                report("Frame %d/%d | %.1f s" % (index+1, FRAMES, time.perf_counter()-started))
        if frame_limit is not None:
            return frames
        for array in arrays.values():
            array.flush()
        close_arrays(arrays)
        payload = {name+".npy": dict(sha256=sha256(stage/(name+".npy")), bytes=(stage/(name+".npy")).stat().st_size)
                   for name in spec}
        info = {**reference, "frames": frames, "files": payload,
                "positions": "Float32 cast of locally regenerated original model states",
                "generator_source_sha256": signature,
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "generation_elapsed_s": time.perf_counter()-started,
                "generation_method": "ulmvis.fittedflow.DenseSampler; fixed original seeds and frame times",
                "checks": {"all_frame_counts_match_reference": True, "unique_particle_ids_each_frame": True,
                           "finite_states": True, "particles_inside_local_radius": True,
                           "original_velocity_profile_each_frame": True}}
        (stage/"manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        # Complete data and manifest are published before the pointer is switched.
        stage.rename(final)
        pointer_temp.write_text(json.dumps({"relative_path": final.name}, indent=2), encoding="utf-8")
        os.replace(pointer_temp, cache_dir/"playback_current.json")
        report("Cache ready: %.1f s. Later launches reuse it." % info["generation_elapsed_s"])
        return final
    finally:
        close_arrays(arrays)
        # Remove only this invocation's unpublished files, never existing caches.
        if stage.exists():
            shutil.rmtree(stage)
        if pointer_temp.exists():
            pointer_temp.unlink()


def ensure_cache(cache_dir: Path, inputs_dir: Path, *, force: bool = False,
                 report: Callable[[str], None] = _print) -> Path:
    cache_dir = Path(cache_dir)
    verify_inputs(inputs_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with generation_lock(cache_dir, report=report):
        # The lock guarantees nobody else is using an unpublished staging folder.
        for leftover in cache_dir.glob(".playback_build_*"):
            token = leftover.name.removeprefix(".playback_build_")
            if len(token) == 32 and all(c in "0123456789abcdef" for c in token) and leftover.is_dir():
                report("Removing interrupted unpublished build: "+leftover.name)
                shutil.rmtree(leftover)
        signature = source_signature(inputs_dir)
        if not force:
            try:
                existing = verified_cache(cache_dir, inputs_dir, signature)
            except (OSError, ValueError, KeyError) as exc:
                report("Existing cache could not be reused: "+str(exc))
                existing = None
            if existing is not None:
                report("Verified existing local cache; no generation needed.")
                return existing
        return build_cache(cache_dir, inputs_dir, signature, report=report)


