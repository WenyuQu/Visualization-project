"""Preview quality must not change the acquisition, the movie or selection geometry."""
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from ulmvis.app.viewer_display import PreviewPacer, preview_size
from ulmvis.measured.styles import viewer_app

pytest.importorskip("numba")
pytest.importorskip("cv2")
sys.path.insert(0, str(viewer_app()))
try:
    from layer_gpu import _shutter_batch, shutter_indices
    from picking import pick_displayed
    from renderer import Camera, EXPOSURE, Renderer, compact_rows
    from spectral_flow import SpectralRenderer, BACKGROUND
    from speed_colour import NO_SPEEDS
finally:
    sys.path.pop(0)


def test_preview_preserves_aspect_and_never_upscales():
    for w, h in [(3840, 2160), (3440, 1440), (900, 1467), (2331, 1320), (800, 600)]:
        x, y = preview_size(w, h)
        assert 0 < x <= min(w, 1920)
        assert 0 < y <= min(h, 1080)
        assert abs(x / w - y / h) <= 0.5 / min(w, h)
    assert preview_size(3840, 2160) == (1920, 1080)
    assert preview_size(800, 600) == (800, 600)


def test_preview_budget_is_local_to_the_camera():
    live = Camera(np.zeros(3), np.eye(3), 2., performance=True)
    export = Camera(np.zeros(3), np.eye(3), 2.)
    for length, _ in EXPOSURE.values():
        assert live.copy().exposure_frames(length) == 9
        assert export.exposure_frames(length) == length
    assert live.trail(3.5) == 3.5


def test_shorter_history_keeps_every_head_and_restores_export():
    # One isolated historical position, eight frames in the centre and
    # two current heads. The isolated point is too old for the preview.
    rows = np.zeros(11, dtype=[("p", "f4", 3), ("uid", "u4"), ("span", "u2"),
                               ("support", "u1"), ("hue", "u1")])
    rows["uid"] = np.arange(11)
    rows["p"][0, 0] = -.4
    rows["p"][-2:, 0] = [.4, .7]
    data = SimpleNamespace(rows=rows, frames=np.r_[np.arange(10), 11], single_acquisition=True,
                           meta={"blocks": 1}, corners=np.array([[-1., -1., -1.], [1., 1., 1.]]))
    original = rows.copy()
    engine = SpectralRenderer("cpu")
    table = np.zeros((11, 3), np.uint8)
    cam = Camera(np.zeros(3), np.eye(3), 2.)

    def draw():
        image, count = engine.draw(data, table, NO_SPEEDS, cam, 10, None, 400, 400, False)
        assert count == 2
        return image

    standard = draw()
    cam.performance = True
    preview = draw()
    assert tuple(standard[200, 120]) != BACKGROUND
    assert tuple(preview[200, 120]) == BACKGROUND
    for x, uid in [(280.5, 9), (340.5, 10)]:
        hit = pick_displayed(data, cam, 10, preview, x * 2, 401., 12., "spectral", table,
                             current_track=True, viewport=(800, 800))
        assert hit == uid
    cam.performance = False
    np.testing.assert_array_equal(draw(), standard)
    np.testing.assert_array_equal(rows, original)


def test_release_keeps_the_active_device_and_source():
    closed = []
    data = SimpleNamespace()
    engine = Renderer(data)
    engine.spectral = SimpleNamespace(device=SimpleNamespace(close=lambda: closed.append("spectral")))
    engine.layer_device = SimpleNamespace(close=lambda: closed.append("layer"))
    engine.release_inactive("soft")
    engine.release_inactive("clear")
    assert closed == ["spectral"]
    engine.release_inactive("studio")
    assert closed == ["spectral", "layer"]
    assert engine.data is data


def test_slow_preview_uses_elapsed_time_instead_of_slowing_the_recording(monkeypatch):
    from ulmvis.app import run_viewer as viewer
    drawn = []
    data = SimpleNamespace(from_seconds=lambda time, ordered: 1 + time * 400,
                           interval=lambda frame, ordered: (.0025, False))
    state = SimpleNamespace(closed=False, performance=True, data=data, rate=.025,
                            time_anchor=0., frame_anchor=0., next_due=1/60,
                            _motion_hz=60., _update_refresh_rate=lambda: None, preview_pacer=PreviewPacer(),
                            motion=SimpleNamespace(active=False), playing=True, ordered=False,
                            position=1, frames=lambda: 400,
                            show_now=lambda scheduled: drawn.append(state.position + state.phase) if scheduled else None)
    for t in (.010, .050, .055, .200):
        monkeypatch.setattr(viewer, "perf_counter", lambda: t)
        viewer.RunViewer.tick(state)
        if state.preview_pacer.started is not None:
            state.next_due = state.preview_pacer.finish(t + .003, state.next_due)
    assert drawn == pytest.approx([1.5, 3.])


def test_preview_tracks_the_active_display_and_handles_missing_refresh():
    clock = PreviewPacer()
    assert clock.interval(60) == pytest.approx(1 / 60)
    assert clock.interval(144) == pytest.approx(1 / 144)
    assert clock.interval(24) == pytest.approx(1 / 24)
    for invalid in (0., -1., float("nan"), float("inf")):
        assert clock.interval(invalid) == pytest.approx(1 / 60)


def test_preview_adapts_to_slow_draws_and_recovers_without_queueing():
    clock = PreviewPacer()
    due = 0.
    for _ in range(12):
        start = due
        due = clock.begin(start, due, 120)
        assert clock.pending(start + .05)
        due = clock.finish(start + .072, due)
        assert not clock.pending(due)
        assert due >= start + .072
    assert .072 < clock.interval(120) < .080
    for _ in range(20):
        start = due
        due = clock.begin(start, due, 120)
        due = clock.finish(start + .003, due)
    assert clock.interval(120) == pytest.approx(1 / 120)


def test_preview_resumes_after_a_lost_paint_and_ignores_duplicate_completion():
    clock = PreviewPacer()
    clock.begin(0., 0., 60)
    assert not clock.pending(1.)
    due = clock.begin(1., .02, 60)
    assert due > 1.
    due = clock.finish(1.005, due)
    assert clock.finish(1.1, due) == due and clock.cost < .005


def test_preview_does_not_accumulate_small_timer_delays():
    clock = PreviewPacer()
    due = 0.
    for step in range(120):
        start = step / 60 + .001
        due = clock.begin(start, due, 60)
        due = clock.finish(start + .008, due)
    assert due == pytest.approx(2.)


def test_compact_rows_preserves_overlap_empty_blocks_and_order():
    rows = np.arange(48, dtype="f4").reshape(12, 4)
    expected = rows[[0, 1, 3, 4, 5, 9, 10]]
    found = compact_rows(rows, np.array([0, 3, 6, 9]), np.array([2, 3, 0, 2]))
    np.testing.assert_array_equal(found, expected)
    assert compact_rows(rows, np.zeros(0, "i8"), np.zeros(0, "i8")).shape == (0, 4)


def test_one_cold_frame_does_not_throttle_the_next_second():
    clock = PreviewPacer()
    due = clock.begin(0., 0., 60)
    due = clock.finish(.735, due)
    assert due == pytest.approx(.735)
    for _ in range(5):
        start = due
        due = clock.begin(start, due, 60)
        due = clock.finish(start + .007, due)
        assert due - start == pytest.approx(1 / 60)


def test_batched_closeup_matches_independent_shutters_with_gaps():
    rows = np.zeros(15, dtype=[("p", "f4", 3), ("prev", "i4")])
    rows["prev"] = np.arange(15) - 3
    rows["p"][:, 0] = np.linspace(-.88, .88, len(rows))
    rows["p"][6:9, 2] = 3.
    frames = np.arange(0, 16, 3)
    tiles = frames[:-1, None] + np.arange(4)
    ranges = np.array([[0, 1], [2, 3]], np.int32)
    missing = np.array([1, 3, 5])
    view = np.eye(3), np.zeros(3), np.ones(3), 301, 157, True
    result, starts, counts = _shutter_batch(rows, tiles, frames, missing, ranges, *view)
    assert list(counts) == [2, 0, 2]
    for frame, begin, count in zip(missing, starts, counts):
        expected = shutter_indices(rows, tiles[frame-1], ranges, frames[frame-1], rows, *view)
        np.testing.assert_array_equal(result[begin:begin+count], expected)
