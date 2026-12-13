"""Timing, camera and cancellation contracts for the interactive film editor."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from ulmvis.app.film_scene import Plan, Pose, Scene, starting_frame
from ulmvis.app.tour_search import sample_frames
from ulmvis.measured import film


def test_defaults_and_short_acquisitions():
    p = Plan()
    assert (p.rate, p.start, p.fps, p.size, p.quality) == (.025, 50, 60, (1920, 1080), 8)
    assert p.length == 15 and p.count == 900
    assert [starting_frame(n) for n in (1, 19, 50, 400, 900)] == [1, 19, 50, 50, 50]
    assert len(film.frame_times(30)) == 450
    assert p.sample(p.length) == 899 / 60
    assert sample_frames(p.times, p.fps, p.count)[-1] == 899
    assert sample_frames((9, 4, 0), 60, 780) == (779,)


def sequence(ordered):
    # Two acquisitions with different lengths and rates, plus a 400 Hz overlay.
    scene = object.__new__(Scene)
    scene.ordered = ordered
    scene.frames = 110 if ordered else 400
    scene.data = SimpleNamespace(
        file_frames=lambda b: (100, 10)[b],
        position=lambda b, i: (0, 100)[b] + i,
        clock=lambda i, phase, seq: (.25 + (i-101)/100 if seq and i > 100 else (i-1)/400),
        from_seconds=lambda s, seq: (min(110, 101+(s-.25)*100) if s >= .25 else 1+s*400)
                                    if seq else 1+(s*400) % 400,
        interval=lambda i, seq: ((.01 if i > 100 else .0025), i in (100, 110)) if seq
                                else (.0025, i == 400),
        locate=lambda i, seq: ((1, i-100) if i > 100 else (0, i)) if seq else (None, i),
    )
    return scene


def test_overlay_time_uses_output_seconds():
    scene = sequence(False)
    p = Plan()
    assert scene.clock(p, 0.) == (50, 0.)
    assert scene.clock(p, 1.) == (60, 0.)
    assert scene.clock(replace(p, fps=30), 1.) == (60, 0.)
    assert scene.clock(p, p.sample(p.length)) == pytest.approx((199, 5/6))
    assert scene.clock(replace(p, start=400), .1) == (1, 0.)
    assert scene.clock(replace(p, rate=0.), 10.) == (50, 0.)


def test_file_start_is_local_and_does_not_mix_acquisitions():
    scene = sequence(True)
    p = Plan(start=100)
    assert scene.clock(p, .05) == (100, 0.)
    assert scene.clock(p, .10) == (101, 0.)
    assert scene.clock(p, .30) == pytest.approx((101, .5))
    assert scene.clock(replace(p, start_file=1, start=50), 0.) == (110, 0.)
    assert scene.clock(p, 15.) == (110, 0.)
    assert scene.frame_label(110) == "File 2  ·  Frame 10 / 10"


def test_last_export_frame_reaches_destination_even_without_hold():
    scene = sequence(False)
    scene.views = {
        "a": Pose(np.zeros(3), np.eye(3), 10.),
        "b": Pose(np.ones(3), np.eye(3), 1., .5, np.ones(3)),
    }
    p = Plan(mode="move", first="a", last="b", times=(0., 1., 0.))
    assert scene.pose(p, 0.) is scene.views["a"]
    assert scene.pose(p, p.sample(p.length)) is scene.views["b"]
    assert scene.pose(replace(p, full_depth=True), p.sample(p.length)).slab == 0
    orbit = replace(p, mode="orbit", times=(1.,), angle=-75)
    assert np.allclose(scene.pose(orbit, orbit.sample(1.)).axes, scene.views["a"].orbit(-75).axes)


def test_report_error_does_not_publish_partial_files(tmp_path, monkeypatch):
    from ulmvis.app import film_encode

    class Writer:
        def __init__(self, path, **kwargs):
            self.path = path

        def __enter__(self):
            return self

        def append_data(self, data):
            with open(self.path, "ab") as stream:
                stream.write(b"x" * 1024)

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(film_encode.imageio, "get_writer", Writer)
    monkeypatch.setattr(film_encode, "rgb_array", lambda image: image)
    scene = SimpleNamespace(draw=lambda *args: (None,)*4,
                            search=SimpleNamespace(report=lambda p: {"invalid": float("nan")}))
    path = tmp_path / "film.mp4"
    with pytest.raises(ValueError):
        film_encode.encode(scene, Plan(times=(0., .1, 0.)), path)
    assert not list(tmp_path.iterdir())
    path.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        film_encode.encode(scene, Plan(), path)
    assert path.read_bytes() == b"keep"
