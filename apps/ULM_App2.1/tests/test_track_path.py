"""Selection uses measured coordinates even when the preview displays fewer trails."""
from types import SimpleNamespace

import numpy as np
import pytest
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkRenderingCore import vtkCamera, vtkRenderer

from ulmvis.app.inspector import rows_for
from ulmvis.app.track_path import TrackPath, path_geometry
from ulmvis.measured.rat_playback import RatPlayback


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_selected_track_and_inspector_share_one_acquisition(indexed, legacy):
    # Two files both have a local track 1. Frame 3 contains no observations.
    first, second = (100001, 200001) if legacy else (1, 2)
    rows = np.zeros(5, dtype=[("p", "f4", (3,)), ("uid", "u4")])
    rows["uid"] = [second, first, first, second, second]
    rows["p"] = np.arange(15).reshape(5, 3)
    play = RatPlayback.__new__(RatPlayback)
    play._track_cache = None
    play.data = SimpleNamespace(rows=rows, frames=np.array([0, 2, 4, 4, 5]))
    play.sequence = SimpleNamespace(
        rates=[300., 400.], offsets=np.array([0, 2, 5]),
        order=np.array([1, 2, 0, 3, 4]) if indexed else None,
    )
    play.names = ["one.mat", "two.mat"]
    play.ends = np.array([] if legacy else [1, 2])
    samples = play.track_samples(second)
    idx, frames, xyz = samples
    np.testing.assert_array_equal(idx, [0, 3, 4])
    np.testing.assert_array_equal(frames, [1, 2, 4])
    np.testing.assert_array_equal(xyz, rows["p"][idx])
    owner = SimpleNamespace(v=SimpleNamespace(selected=second, data=play), name="demo", spatial=True)
    info = rows_for(owner)
    assert info["file"] == 2 and info["uid"] == "1" and info["hz"] == 400.
    assert info["xyz"] is xyz and play.track_samples(second) is samples
    np.testing.assert_array_equal(play.track_samples(first)[0], [1, 2])
    assert not len(play.track_samples(999999)[0])


def test_path_never_spans_a_gap_or_a_duplicate_frame():
    xyz = np.arange(18, dtype=float).reshape(-1, 3) / 10
    shape = path_geometry(np.array([2, 3, 5, 7, 7, 8]), xyz)
    np.testing.assert_array_equal(vtk_to_numpy(shape.GetPoints().GetData()), xyz)
    np.testing.assert_array_equal(vtk_to_numpy(shape.GetLines().GetConnectivityArray()), [0, 1, 4, 5])
    np.testing.assert_array_equal(vtk_to_numpy(shape.GetVerts().GetConnectivityArray()), [2, 3])


def test_path_outlives_frame_but_respects_raw_view_and_file_changes():
    renderer = vtkRenderer()
    path = TrackPath(renderer)
    camera = vtkCamera()
    camera.ParallelProjectionOn()
    path.set_track(1, np.array([15]), np.array([[1., 2., 3.]]))
    assert path.shape.GetNumberOfVerts() == 1 and path.shape.GetNumberOfLines() == 0
    for raw, block, visible in [(False, None, True), (True, None, False), (False, 0, False), (False, 1, True)]:
        path.update(camera, 800, raw=raw, block=block)
        for actor in (path.line, path.shadow):
            assert bool(actor.GetVisibility()) == visible
            assert not actor.GetPickable()
    path.set_track(0, [2, 3], [[1., 2., 3.], [4., 5., 6.]])
    path.update(camera, 800, raw=False, block=0)
    assert path.shape.GetNumberOfLines() == 1 and path.shape.GetNumberOfVerts() == 0
    assert renderer.GetViewProps().GetNumberOfItems() == 2
    path.clear()
    assert path.shape is None and not path.line.GetVisibility() and not path.shadow.GetVisibility()


def test_clip_crossing_segment_before_projecting():
    camera = vtkCamera()
    camera.SetPosition(0., 0., 1.)
    camera.SetFocalPoint(0., 0., 0.)
    camera.SetClippingRange(.1, 20.)
    path = TrackPath(vtkRenderer())
    path.set_track(0, [1, 2], [[1., 0., -2.], [2., 0., 2.]])

    def limits(**kwargs):
        path.update(camera, 1000, raw=False, block=None, **kwargs)
        path.mapper.Update()
        return path.mapper.GetInput().GetBounds()[4:]

    assert limits() == pytest.approx((-2., .9))
    assert limits(centre=np.zeros(3), half_depth=.2) == pytest.approx((-.2, .2))
    camera.ParallelProjectionOn()
    assert limits() == pytest.approx((-2., 2.))
