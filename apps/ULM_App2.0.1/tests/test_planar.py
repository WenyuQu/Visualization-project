"""Small, data-independent checks for planar input, timing, filtering and dispatch."""
import json

import numpy as np
import pytest
from scipy.io import savemat

from ulmvis.app import pipeline, planar
from ulmvis.app.planar_canvas import bounds, nice_length, palette, GOLD, BLUE


def save(tmp_path, fields, compressed=False, name="test.mat"):
    p = tmp_path / name
    savemat(p, fields, do_compression=compressed)
    return p


@pytest.mark.parametrize("compressed", [True, False])
def test_numeric_plane_with_gaps(tmp_path, compressed):
    p = save(tmp_path, dict(X=[6, 0, 2], Y=[-8, 0, 1], frame=[104, 100, 102],
                            track_id=[17, 17, 98], frame_rate_hz=400), compressed)
    assert planar.looks_planar(p)
    data, info = planar.prepare_file(p, 400, "µm")
    assert info["axis"] == "Y" and info["first"] == 100 and info["last"] == 104
    assert info["positions"] == 3 and "path_xy" not in data
    np.testing.assert_array_equal(data["frame"], [100, 102, 104])
    np.testing.assert_array_equal(data["ids"][data["group"]], [17, 98, 17])
    np.testing.assert_allclose(data["velocity"][0], [.6, -.8])
    assert np.isnan(data["velocity"][1]).all()
    with pytest.raises(ValueError, match="rate"):
        planar.prepare_file(p, 800, "mm")


def test_repeated_raw_is_separate_from_dense_path(tmp_path):
    p = save(tmp_path, dict(x=[0, .3, 1], z=[1, 1.1, 2], frame=[1, 1.3, 2],
                           X_raw=[0, 0, 1], Z_raw=[1, 1, 2], frame_raw=[1, 1, 2],
                           track_index=[8, 8, 8]))
    arrays, info = planar.prepare_file(p, 100, "mm")
    assert info["rows"] == 3 and info["positions"] == 2
    assert len(arrays["path_xy"]) == 3 and len(arrays["xy"]) == 2


@pytest.mark.parametrize("fields", [
    dict(x=[1, 2], z=[2, 3], frame=[1, 1], track_id=[4, 4]),
    dict(x=1, z=1, y=1, frame=1, track_id=1),
    dict(x=1, z=1, frame=.5, track_id=1),
    dict(x=1, z=np.nan, frame=1, track_id=1),
    dict(x=1, z=1, frame=1, track_id=1, x_raw=1),
    dict(x=[1, 2], z=1, frame=1, track_id=1),
    dict(tracks=np.ones((4, 4))),
])
def test_invalid_or_ambiguous_data(tmp_path, fields):
    with pytest.raises(ValueError):
        planar.prepare_file(save(tmp_path, fields), 100, "mm")


def test_pipeline_keeps_files_separate_and_reopens(tmp_path):
    files = [save(tmp_path, dict(tracks_2d=[[v, 2, 0, 1]]), name=f"{v}.mat") for v in (4, 9)]
    assert all(map(planar.looks_planar, files))
    opts = dict(fps=240., unit="mm")
    with pytest.raises(ValueError, match="Render only"):
        pipeline.create_run(tmp_path, "invalid", files, planar=opts)
    run = pipeline.create_run(tmp_path, "two", files, vessels=False, planar=opts)
    assert [s.key for s in pipeline.pending(run)] == ["prepare", "bubbles"]
    assert "ulmvis.app.planar" in pipeline.command(run, "bubbles")
    pipeline.prepare_tracks(run)
    planar.prepare(run)
    assert not pipeline.pending(run)
    folder = run / pipeline.MEASURED
    files = json.loads((folder / "bubbles.json").read_text())["files"]
    assert [np.load(folder / f["cache"])["xy"][0, 0] for f in files] == [4, 9]


def test_failed_input_never_marks_complete(tmp_path):
    p = save(tmp_path, dict(x=1))
    run = pipeline.create_run(tmp_path, "bad", [p], vessels=False, planar=dict(fps=10, unit="mm"))
    pipeline.prepare_tracks(run)
    with pytest.raises(ValueError):
        planar.prepare(run)
    assert [s.key for s in pipeline.pending(run)] == ["bubbles"]


def test_existing_3d_dispatch(tmp_path):
    p = save(tmp_path, dict(tracks=np.ones((2, 4))))
    assert not planar.looks_planar(p)
    run = pipeline.create_run(tmp_path, "volume", [p])
    assert "planar" not in pipeline.read_run(run)
    assert [s.key for s in pipeline.pending(run)] == ["prepare", "reconstruct", "bubbles"]


def test_scale_and_direction():
    colours, _ = palette(np.array([[0, 1], [0, -1], [1, 0]], float), "direction")
    np.testing.assert_array_equal(colours[:2], [GOLD, BLUE])
    assert nice_length(.049) == pytest.approx(.02)
    assert np.all(bounds(np.zeros((1, 2)))[1] > 0)


def test_projection_metadata_and_local_time(tmp_path):
    basis = [[0., 0., -1.], [-1., 0., 0.]]
    p = save(tmp_path, dict(X=[-2., -3.], Z=[-1., -4.], frame=[8, 8], track_id=[5, 101],
                            projection_axes=basis, overlay_files=2, frame_rate_hz=400))
    arrays, info = planar.prepare_file(p, 400, "mm")
    assert info["horizontal"] == "U" and info["axis"] == "V"
    assert info["projection_axes"] == basis and info["overlay_files"] == 2
    np.testing.assert_array_equal(arrays["frame"], [8, 8])
    np.testing.assert_array_equal(arrays["ids"], [5, 101])


def test_physical_slab_keeps_axis_names(tmp_path):
    p = save(tmp_path, dict(X=1, Z=2, frame=0, track_id=5, projection_axes=np.eye(3)[[0, 2]],
                            slab_y_mm=[3., 3.5], overlay_files=1))
    _, info = planar.prepare_file(p, 200, "mm")
    assert info.get("horizontal", "X") == "X" and info["axis"] == "Z"
    assert info["slab_y_mm"] == [3., 3.5]


@pytest.mark.parametrize("extra", [
    dict(projection_axes=[[1, 0, 0], [1, 0, 0]]),
    dict(projection_axes=[[2, 0, 0], [0, 1, 0]]),
    dict(overlay_files=0),
    dict(overlay_files=1.5),
    dict(slab_y_mm=[4, 3]),
])
def test_reject_invalid_projection_metadata(tmp_path, extra):
    p = save(tmp_path, dict(X=1, Z=2, frame=1, track_id=1, **extra))
    with pytest.raises(ValueError):
        planar.prepare_file(p, 400, "mm")
