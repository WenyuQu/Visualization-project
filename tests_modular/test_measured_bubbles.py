"""Measured bubbles in the run viewer: the rat-brain viewer's method (rendering/rat_brain_viewer).

The playback tests need only numpy. The reader tests run the rat-brain viewer's own ``packing`` and
``speed_colour`` code, which needs numba (installed in Wenyu's .venv314), and compare against it.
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
needs_numba = pytest.mark.skipif(importlib.util.find_spec("numba") is None,
                                 reason="the rat-brain viewer's code needs numba (Wenyu's .venv314 has it)")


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


@needs_numba
def test_reader_matches_the_rat_brain_viewer(tmp_path, monkeypatch):
    sys.path.insert(0, str(VIEWER))
    from motion import sample_heads
    from packing import POINT, store_block, track_hues
    import ulmvis.measured.read_tracks as reader
    spec = json.loads((VIEWER/"dataset_spec.json").read_text(encoding="utf-8-sig"))
    rng = np.random.default_rng(3)
    ref, mid = np.array(spec["reference"]["direction"]), np.array(spec["reference"]["mid"])
    lengths, starts = rng.integers(1, 30, 60), rng.integers(1, 370, 60)
    parts = []
    for n, first in zip(lengths, starts):
        sign = rng.choice([-1, 0, 1])
        step = sign*ref*rng.uniform(1, 4)+(0 if sign else rng.normal(0, 1, 3))
        parts.append(np.c_[mid/.009+1+rng.normal(0, 20, 3)+np.arange(n)[:, None]*step, first+np.arange(n)])
    values, offset = np.concatenate(parts), np.r_[0, np.cumsum(lengths)]
    xyz, frames = ((values[:, :3]-1)*.009).astype("f4"), values[:, 3].astype("i4")
    # 1) the packing equals its store_block (uid numbering aside)
    pieces, _ = reader.split_gaps(offset, frames)
    mine, _, _ = reader.pack(xyz, frames, pieces, 0, POINT)
    theirs = np.zeros(len(values), POINT)
    cursors = np.r_[0, np.cumsum(np.bincount(frames-1, minlength=400))][:-1].copy()
    store_block(theirs, cursors, xyz, offset, frames, np.zeros(60, "u1"), np.zeros(len(values), "u1"), 1)
    for key in ("p", "prev", "span"):
        assert np.array_equal(mine[key], theirs[key])
    # 2) the whole stage on one of its files: speeds, direction classes, steps
    run = tmp_path/"run"
    (run/"tracks").mkdir(parents=True)
    (run/"tracks/x.mat").write_bytes(b"0")
    entry = spec["files"][0]
    (run/"run.json").write_text(json.dumps({"tracks": [{"name": "x.mat", "source": "/d/"+entry["name"], "bytes": entry["bytes"]}],
                                            "sl_unit_um": 9., "sl_frame_ms": 2.5}), encoding="utf-8")
    monkeypatch.setattr(reader, "sl_linked", lambda mat: True)
    monkeypatch.setattr(reader, "read_sl", lambda mat, unit, dll: (xyz, offset, frames, "test"))
    assert reader.main([str(run), "--repo", str(ROOT)]) == 0
    m = MeasuredBubbles(run/"outputs/measured")
    assert m.direction and np.array_equal(m.hue, track_hues(xyz, offset, np.diff(offset), spec["reference"])[0])
    expected = [np.median(np.linalg.norm(np.diff(xyz[a:b].astype("f8"), axis=0), axis=1)*400) if b-a > 1 else np.nan
                for a, b in zip(offset[:-1], offset[1:])]
    assert np.allclose(m.speed, expected, equal_nan=True, rtol=1e-6)
    rows = np.zeros(m.detections, POINT)
    rows["p"], rows["uid"] = m.xyz, m.track
    prev = np.full(m.detections, -1)
    linked = m.next >= 0
    prev[m.next[linked]] = np.flatnonzero(linked)
    rows["prev"] = prev
    for f in range(1, m.total):
        a, b, c = m.ordered_offsets[f-1:f+2]
        heads, _ = sample_heads(rows, a, b, c, np.zeros(3), np.array([1, 1, 1]), 1., .5)
        _, shown, _ = m.heads(f, .5, True)
        assert np.allclose(np.sort(heads["p"], axis=0), np.sort(shown.astype("f4"), axis=0), atol=1e-6)


@needs_numba
def test_tracks_mat_files_use_wenyus_reader(tmp_path):
    import ulmvis.measured.read_tracks as reader
    run = tmp_path/"run"
    (run/"tracks").mkdir(parents=True)
    cells = np.empty((2, 1), object)
    cells[0, 0] = np.c_[np.linspace(0, 1, 5), np.zeros(5), np.zeros(5), np.arange(5)*2.5]  # z, x, y, t ms
    cells[1, 0] = np.c_[np.zeros(4), np.arange(4)*.01, np.zeros(4), 10+np.array([0, 2.5, 7.5, 10])]  # one missing frame
    savemat(run/"tracks/a.mat", {"tracks": cells})
    (run/"run.json").write_text(json.dumps({"tracks": [{"name": "a.mat", "source": "/x/a.mat", "bytes": 1}],
                                            "sl_unit_um": 9., "sl_frame_ms": 2.5}), encoding="utf-8")
    assert reader.main([str(run), "--repo", str(ROOT)]) == 0
    m = MeasuredBubbles(run/"outputs/measured")
    assert m.speed.tolist() == [100., 4., 4.] and m.track_length.tolist() == [5, 2, 2] and not m.direction
    assert m.heads(1, .5, True)[1].tolist() == [[0, 0, .125]]  # rows [z, x, y] -> x, y, z
