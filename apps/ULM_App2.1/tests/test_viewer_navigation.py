"""Small regression checks for the portable viewer. No user data is required."""
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from vtkmodules.vtkRenderingCore import vtkCamera

from ulmvis.app.camera_motion import CameraMotion
from ulmvis.measured.styles import RatStyles


def settle(motion, camera, hz):
    for step in range(200):
        motion.advance(camera, step/hz, hz)
        if not motion.active:
            return
    pytest.fail("Motion never settled")


@pytest.mark.parametrize("hz", [60, 120, 144])
def test_wheel_reaches_the_same_scale_without_overshoot(hz):
    camera = vtkCamera()
    camera.ParallelProjectionOn()
    camera.SetParallelScale(3.)
    motion = CameraMotion()
    motion.add(0., zoom=-np.log(1.21))
    assert motion.advance(camera, 0., hz)
    assert 3./1.21 < camera.GetParallelScale() < 3.
    settle(motion, camera, hz)
    assert camera.GetParallelScale() == pytest.approx(3./1.21)


def test_many_mouse_events_share_one_draw_and_preserve_the_total_rotation():
    camera = vtkCamera()
    reference = vtkCamera()
    reference.Azimuth(30.)
    motion = CameraMotion()
    for _ in range(100):
        motion.add(0., yaw=.3)
    assert motion.advance(camera, 0., 60)
    assert not motion.advance(camera, .001, 60)
    settle(motion, camera, 60)
    np.testing.assert_allclose(camera.GetPosition(), reference.GetPosition(), atol=1.e-10)
    np.testing.assert_allclose(camera.GetFocalPoint(), reference.GetFocalPoint())


def test_pan_does_not_rotate_and_stop_discards_residual_motion():
    camera = vtkCamera()
    direction = camera.GetDirectionOfProjection()
    motion = CameraMotion()
    motion.add(0., pan_x=.1, pan_y=-.05)
    motion.advance(camera, 0., 60)
    np.testing.assert_allclose(camera.GetDirectionOfProjection(), direction)
    pos = camera.GetPosition()
    motion.stop()
    assert not motion.advance(camera, 1., 60)
    assert camera.GetPosition() == pos


def test_pending_pick_uses_the_pressed_image_even_after_another_draw():
    pixels = np.zeros((2, 2, 3), dtype=np.uint8)
    gpu = SimpleNamespace(pixels=lambda: pixels.copy())
    pick = partial(lambda a, b, c, image, *, colour: (int(image[0, 0, 0]), colour),
                   None, None, None, gpu, colour="direction")
    frozen = RatStyles.capture_pick(pick)
    pixels.fill(255)
    assert frozen() == (0, "direction")
    assert RatStyles.capture_pick(frozen) is frozen


def test_perspective_wheel_moves_eye_and_preserves_target_and_angle():
    camera = vtkCamera()
    camera.ParallelProjectionOff()
    camera.SetPosition(0., 0., 5.)
    camera.SetViewAngle(50.)
    motion = CameraMotion()
    motion.add(0., zoom=-np.log(1.21))
    settle(motion, camera, 60)
    assert camera.GetDistance() == pytest.approx(5./1.21)
    assert camera.GetViewAngle() == 50.
    np.testing.assert_allclose(camera.GetFocalPoint(), [0., 0., 0.])
    motion.add(0., pan_x=.1)
    settle(motion, camera, 60)
    shift = -.2 * camera.GetDistance() * np.tan(np.radians(25.))
    assert camera.GetPosition()[0] == pytest.approx(shift)
    assert camera.GetFocalPoint()[0] == pytest.approx(shift)

def test_only_spectral_flow_disables_left_click_picking():
    from PySide6.QtCore import Qt
    from ulmvis.app.run_viewer import RunViewer
    from ulmvis.measured.styles import LOOKS

    for _, look in LOOKS:
        viewer = SimpleNamespace(look=look)
        assert RunViewer._can_pick(viewer, Qt.MouseButton.LeftButton) == (look != "spectral")
        assert RunViewer._can_pick(viewer, Qt.MouseButton.RightButton)
        assert not RunViewer._can_pick(viewer, Qt.MouseButton.MiddleButton)


@pytest.mark.parametrize("focused, sliced", [(True, False), (True, True), (False, True)])
def test_macro_escape_restores_all_depths_in_place(focused, sliced):
    from ulmvis.app.run_viewer import RunViewer

    focus = (1., 0., .25) if focused else None
    checked = []
    draws = []
    viewer = SimpleNamespace(
        guide_button=SimpleNamespace(tour=None), measure=SimpleNamespace(active=False),
        research=SimpleNamespace(track=None),
        look="macro", _focus_point=focus, _parallel_focus=focus, depth_slice=sliced,
        focus_notice=SimpleNamespace(hide=lambda: None), slab=SimpleNamespace(setChecked=checked.append),
        _stop_motion=lambda: None, _show_selection=lambda: None, _press_at=object(), _click_frame=object(),
        _render=lambda: draws.append((viewer._focus_point, viewer.depth_slice)),
    )
    RunViewer._escape(viewer)
    assert draws == [(None, False)] and checked == [False]
    assert viewer._parallel_focus is None and viewer._click_frame is None and viewer._press_at is None
