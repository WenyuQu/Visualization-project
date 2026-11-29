"""Measured bubbles in the run viewer: the rat-brain viewer's code (rendering/rat_brain_viewer).

The first tests cover the earlier numpy playback (kept, no longer used by the app). The stage test runs
its prepare_selection, playback and renderer for real, so it needs numba, OpenCV and h5py on Windows
(Wenyu's .venv314 with pytest installed).
"""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.io import savemat

from ulmvis.measured.playback import MeasuredBubbles, speed_rgb, substeps

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT/"rendering/rat_brain_viewer/app"


def write_measured(folder: Path):
    """Two files; file 0: track 0 at frames 1-3, track 1 at frame 3 only; file 1: track 2 at frames 1-2."""
    folder.mkdir(parents=True)
    np.savez(folder/"measured.npz", xyz=np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [5, 5, 5], [0, 0, 0], [0, 2, 0]], "f4"),
             frame=np.array([1, 2, 3, 3, 1, 2], np.int32), track=np.array([0, 0, 0, 1, 2, 2], np.int32),
             next=np.array([1, 2, -1, -1, 5, -1], np.int32), speed=np.array([400., np.nan, 800.], np.float32),
             hue=np.array([0, 2, 1], np.uint8), track_file=np.array([0, 0, 1], np.int32),
             track_cell=np.array([0, 1, 0], np.int32), track_length=np.array([3, 1, 2], np.int32),
             names=np.array(["a.mat", "b.mat"]), frames_per_file=np.array([3, 2], np.int32), frame_ms=np.array([2.5, 2.5]))
    (folder/"measured.json").write_text(json.dumps({"direction": True, "readers": ["test"]}), encoding="utf-8")
    return MeasuredBubbles(folder)


def test_file_order_overlay_and_straight_line_steps(tmp_path):
    m = write_measured(tmp_path/"m")
    assert (m.frames(True), m.frames(False)) == (5, 3)
    assert [m.locate(p, True) for p in range(1, 6)] == [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2)]
    rows, xyz, moving = m.heads(1, .5, True)
    assert rows.tolist() == [0] and xyz.tolist() == [[.5, 0, 0]] and moving.tolist() == [True]
    rows, xyz, moving = m.heads(3, .5, True)  # last frame of a file and a track end: no step
    assert rows.tolist() == [2, 3] and not moving.any() and xyz[0].tolist() == [2, 0, 0]
    rows, xyz, _ = m.heads(4, 1/6, True)
    assert xyz[0] == pytest.approx([0, 1/3, 0])
    assert sorted(m.rows_at(1, False).tolist()) == [0, 4] and sorted(m.rows_at(2, False).tolist()) == [1, 5]
    assert m.last_in_file(3, True) and not m.last_in_file(4, True)
    assert m.time_s(4, .5, True) == pytest.approx(.0075+.00125)  # file 1 starts after file 0's 3 frames
    with pytest.raises(ValueError):
        m.heads(1, 1., True)


def test_colours_and_sub_steps(tmp_path):
    m = write_measured(tmp_path/"m")
    assert m.colours(np.array([0, 1, 2]), "direction").tolist() == [[255, 207, 98], [190, 165, 199], [100, 214, 255]]
    assert m.colours(np.array([1]), "speed").tolist() == [[143, 145, 155]]  # seen once: unknown grey
    assert speed_rgb(np.array([0, 12, 40, 100])).tolist() == [[61, 98, 182], [38, 150, 210], [255, 207, 62], [255, 207, 62]]
    assert speed_rgb(np.array([6.]))[0].tolist() == [50, 124, 196]  # halfway between the first two stops
    assert [substeps(400, r) for r in (.025, .05, .10, .25, 1.)] == [6, 3, 2, 1, 1]


def test_camera_axes_follow_its_camera_convention():
    from ulmvis.measured.styles import camera_axes
    axes = camera_axes((0, 0, 5), (0, 0, 0), (0, 1, 0))  # looking down -z, y up
    assert np.allclose(axes, np.eye(3))  # right x, up y, towards the viewer z (its Dataset.home)
    axes = camera_axes((3, 1, 2), (0, 0, 0), (0, 0, 1))
    assert np.allclose(np.cross(axes[0], axes[1]), axes[2]) and np.allclose(axes@axes.T, np.eye(3))


needs_rat_code = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("numba", "cv2", "h5py")) or sys.platform != "win32",
    reason="the rat-brain viewer's preparation needs numba, opencv-python-headless and h5py on Windows (.venv314)")


def write_selection(folder: Path):
    """A classic tracks file ([z, x, y, t ms], 1 ms) and a classic SL_linked file without calibration."""
    rng = np.random.default_rng(7)
    folder.mkdir(parents=True)
    cells = np.empty((30, 1), object)
    for k in range(30):
        n, t0, p0 = rng.integers(3, 12), rng.integers(0, 200), rng.uniform(0, 2, 3)
        cells[k, 0] = np.c_[np.full(n, p0[0]), p0[1]+np.arange(n)*.02*(1 if k % 3 else -1), np.full(n, p0[2]),
                            t0+np.arange(n)*1.]
    savemat(folder/"a.mat", {"tracks": cells})
    linked = np.empty((1, 20), dtype=[("centroid_x", "O"), ("centroid_y", "O"), ("centroid_z", "O"), ("frame", "O")])
    for k in range(20):
        n, f0, c = rng.integers(2, 8), rng.integers(1, 90), rng.uniform(10, 200, 3)
        linked[0, k] = (c[0]+np.arange(n)*2., np.full(n, c[1]), np.full(n, c[2]), f0+np.arange(n).astype(float))
    savemat(folder/"b.mat", {"SL_linked": linked})


@needs_rat_code
def test_stage_runs_its_prepare_selection_and_the_viewer_plays_it(tmp_path):
    from ulmvis.app import pipeline
    from ulmvis.measured import prepare_bubbles
    from ulmvis.measured.rat_playback import RatPlayback
    from ulmvis.measured.styles import LOOKS, RatStyles
    run = tmp_path/"run"
    write_selection(run/"tracks")
    (run/"run.json").write_text(json.dumps({"tracks": [{"name": n, "source": n, "bytes": 1} for n in ("a.mat", "b.mat")],
                                            "sl_unit_um": 9., "sl_frame_ms": 2.5}), encoding="utf-8")
    assert prepare_bubbles.main([str(run), "--repo", str(ROOT)]) == 0
    report = json.loads((run/pipeline.MEASURED/"bubbles.json").read_text(encoding="utf-8"))
    assert report["kinds"] == ["tracks", "SL_linked"] and report["sl_values_passed"]
    playback = RatPlayback(pipeline.bubble_cache(run))
    assert playback.names == ["a.mat", "b.mat"] and playback.frames(True) == sum(playback.sequence.lengths)
    position = next(p for p in range(1, playback.frames(True)+1) if len(playback.heads(p, 0., True)[0]))
    rows, moving, source = playback.heads(position, .5, True)
    assert len(rows) and moving.dtype == bool
    assert playback.colours(rows, source, "speed").shape == playback.colours(rows, source, "direction").shape == (len(rows), 3)
    styles = RatStyles(playback)
    cam = playback.data.home("detail", 16/9)
    for _, look in LOOKS:
        rgb, _ = styles.draw(cam, position, .5, True, 64, 36, look, colour="direction")
        assert rgb.shape == (36, 64, 3) and rgb.dtype == np.uint8
