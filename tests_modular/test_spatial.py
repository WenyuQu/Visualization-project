"""Independent coordinate, interval, recovery and serialisation witnesses."""
import json
import numpy as np
import pytest
from ulmvis.spatial.depth import CameraDepth
from ulmvis.spatial.controller import DepthController, DepthParameters


def camera(position=(0, 0, 10), focus=(0, 0, 0), reference=None, parallel=True):
    return CameraDepth.from_camera({"position": position, "focal_point": focus, "clipping_range": [.1, 100],
        "parallel_projection": parallel}, np.array([[0, 0, 0], [0, 0, 8]]) if reference is None else np.asarray(reference))


def test_camera_depth_uses_view_direction_and_mm_not_world_z():
    xyz = np.array([[1., 2., 3.], [8., 2., 3.]])
    a = camera(position=(10, 2, 3), focus=(0, 2, 3), reference=xyz)
    np.testing.assert_allclose(a.depths(xyz), [9, 2])
    b = camera(position=(-10, 2, 3), focus=(0, 2, 3), reference=xyz)
    np.testing.assert_allclose(b.depths(xyz), [11, 18])
    assert a.depths(xyz)[0] > a.depths(xyz)[1] and b.depths(xyz)[0] < b.depths(xyz)[1]


def test_perspective_does_not_change_forward_metric():
    xyz = np.array([[0., 0., 3.], [2., 7., 2.]])
    np.testing.assert_array_equal(camera().depths(xyz), camera(parallel=False).depths(xyz))


def test_coincident_depth_degenerate_is_finite_and_centred():
    c = camera(reference=[[0., 0., 3.], [2., 4., 3.]])
    assert c.span_mm == 0
    np.testing.assert_array_equal(c.normalize(c.depths(np.zeros((2, 3)))), [.5, .5])


@pytest.mark.parametrize("position,focus,reference", [((0,0,0),(0,0,0),[[1,2,3]]), ((0,0,0),(0,0,1),[[0,0,-1]]), ((0,0,0),(0,0,1),[[np.nan,0,1]])])
def test_invalid_cameras_and_reference_rejected(position, focus, reference):
    with pytest.raises(ValueError):
        camera(position, focus, reference)


def test_slab_soft_boundary_continuity_and_actual_mm():
    c = camera(position=(0,0,0), focus=(1,0,0), reference=[[2,0,0],[12,0,0]])
    ctl = DepthController(DepthParameters(mode="C", focus=.5, thickness=.2, feather=.1, background_opacity=.1))
    xyz = np.array([[5.,0,0],[5.5,0,0],[6,0,0],[7,0,0],[8,0,0],[8.5,0,0],[9,0,0]])
    np.testing.assert_allclose(ctl.weights(xyz,c), [.1,.55,1,1,1,.55,.1], atol=1e-14)
    assert ctl.physical_window(c)["slab_bounds_mm"] == [6,8]


def test_hidden_slot_reappears_without_geometry_or_lifetime_changes():
    c = camera(position=(0,0,0), focus=(1,0,0), reference=[[2,0,0],[12,0,0]])
    xyz = np.array([[3.,0,0],[7.,0,0],[11.,0,0]])
    frozen = xyz.tobytes()
    ctl = DepthController(DepthParameters(mode="C", focus=.1, thickness=.1, feather=0, background_opacity=0))
    np.testing.assert_array_equal(ctl.weights(xyz,c), [1,0,0])
    ctl.set_depth_focus(.9)
    np.testing.assert_array_equal(ctl.weights(xyz,c), [0,0,1])
    ctl.set_depth_enabled(False)
    np.testing.assert_array_equal(ctl.weights(xyz,c), [1,1,1])
    assert xyz.tobytes() == frozen


def test_depth_opacity_monotone_with_finite_floor():
    c = camera(position=(0,0,0), focus=(1,0,0), reference=[[2,0,0],[12,0,0]])
    xyz = np.column_stack((np.linspace(2,12,101), np.zeros((101,2))))
    ctl = DepthController(DepthParameters(mode="B", minimum_opacity=.12))
    weights = ctl.weights(xyz,c)
    assert np.all(np.diff(weights) <= 1e-14) and weights[0] == 1
    assert weights[-1] == pytest.approx(.12)


def test_roi_is_world_space_not_screen_projection():
    xyz = np.array([[0.,0,2],[0.,0,8],[3.,0,2]])
    ctl = DepthController(DepthParameters(mode="D", focus_roi=((-1,1),(-1,1),(1,3)), context_opacity=.15))
    np.testing.assert_array_equal(ctl.weights(xyz,camera()), [1,.15,.15])


def test_behind_camera_hidden_for_active_depth_modes():
    xyz = np.array([[0.,0,11],[0.,0,np.nan]])
    for mode in ("B","C"):
        assert not DepthController(DepthParameters(mode=mode)).weights(xyz,camera()).any()


def test_parameters_roundtrip_and_invalid_change_atomic():
    ctl = DepthController(DepthParameters(mode="D", focus_roi=((-1,1),(-2,2),(1,3))))
    restored = DepthParameters(**json.loads(json.dumps(ctl.serialize())))
    assert restored == ctl.parameters
    with pytest.raises(ValueError):
        ctl.update(near=.95,far=.2)
    assert ctl.parameters == restored and ctl.revision == 0


@pytest.mark.parametrize("kwargs", [{"thickness":0},{"feather":-1},{"strength":np.nan},{"context_opacity":2},{"focus_roi":((0,0),(1,2),(3,4))}])
def test_parameter_bounds(kwargs):
    with pytest.raises(ValueError):
        DepthParameters(**kwargs)
