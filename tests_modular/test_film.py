"""Export film camera path: a full turn around the data, then a zoom into the close-up."""
import numpy as np
import pytest

from ulmvis.measured import film


def views():
    full = film.Shot(np.array([1., 2., 3.]), np.eye(3), 10.)
    turn = film.rotation([1, 1, 0], .7)
    detail = film.Shot(np.array([1.5, 2.2, 2.8]), turn@np.eye(3), 1.)
    return full, detail


def test_turn_then_zoom_then_hold():
    full, detail = views()
    times = film.frame_times()
    assert len(times) == film.FPS*film.SECONDS == 450 and film.SIZE == (1920, 1080) and film.QUALITY == 8
    start, turned = film.shot(0., full, detail), film.shot(film.TURN_END, full, detail)
    for shot in (start, turned):  # the turn ends where it started: one full turn
        assert np.allclose(shot.axes, full.axes) and np.allclose(shot.center, full.center) and shot.height == 10.
    half = film.shot(film.TURN_END/2, full, detail)
    assert np.allclose(half.axes[1], full.axes[1]) and np.allclose(half.axes[2], -full.axes[2])  # facing the other side
    end = film.shot(film.ZOOM_END, full, detail)
    assert np.allclose(end.axes, detail.axes) and np.allclose(end.center, detail.center) and end.height == pytest.approx(1.)
    held = film.shot(film.SECONDS-1/film.FPS, full, detail)
    assert np.allclose(held.axes, detail.axes) and held.height == pytest.approx(1.)


def test_every_frame_is_a_proper_camera():
    full, detail = views()
    heights = []
    for t in film.frame_times():
        shot = film.shot(t, full, detail)
        assert np.allclose(shot.axes@shot.axes.T, np.eye(3), atol=1e-9)
        assert np.allclose(np.cross(shot.axes[0], shot.axes[1]), shot.axes[2], atol=1e-9)  # right, up, towards
        heights.append(shot.height)
    zoom = np.array(heights)[(film.frame_times() > film.TURN_END)]
    assert np.all(np.diff(zoom) <= 1e-12)  # only ever closer


def test_settings_range():
    assert [name for name, _ in film.RESOLUTIONS] == ["720p", "1080p", "1440p", "4K"]
    assert dict(film.RESOLUTIONS)["4K"] == (3840, 2160) and film.SIZE in dict(film.RESOLUTIONS).values()
    assert len(film.frame_times(60)) == 900 and len(film.frame_times(15)) == 225
    assert film.frame_times(60)[-1] < film.SECONDS
    for bad in (14, 61):
        with pytest.raises(ValueError):
            film.frame_times(bad)
