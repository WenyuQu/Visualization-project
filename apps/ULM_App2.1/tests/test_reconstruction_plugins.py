"""Regression tests for the opt-in reconstruction interface. No clinical inputs required."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ulmvis.app import pipeline, reconstruction_plugins as plugins
from ulmvis.app.reconstruct_custom import Job, _load, validate_surface


@pytest.fixture
def folder(tmp_path, monkeypatch):
    base = tmp_path / "plugins"
    base.mkdir()
    monkeypatch.setattr(plugins, "directory", lambda: base)
    monkeypatch.setattr(pipeline, "jerman_python", lambda: Path(sys.executable))
    from scipy.io import savemat
    savemat(tmp_path / "tracks.mat", {"tracks": [[1., 2., 3., 0.], [1., 2., 3.1, 1.]]})
    return base


def test_discovery_never_runs_source(folder):
    for filename in ("_helpers.py", "bad-name.py", "Jerman.py", "Y_branch.py", "z2.py", "config.json"):
        (folder / filename).write_text("raise RuntimeError('do not load')", encoding="utf-8")
    (folder / "examples").mkdir()
    (folder / "examples" / "example.py").touch()
    assert list(plugins.installed()) == ["Y_branch", "z2"]
    assert plugins.identify("Y_branch")["api"] == 1
    with pytest.raises(ValueError):
        plugins.identify("../Y_branch")
    with pytest.raises(ValueError):
        plugins.verified_source({"api": 1, "id": "../Y_branch", "sha256": "0" * 64})


def test_resume_requires_original_source_but_reopening_does_not(tmp_path, folder):
    adapter = folder / "branch.py"
    adapter.write_text("def reconstruct(job): return job", encoding="utf-8")
    run = pipeline.create_run(tmp_path, "trial", [tmp_path / "tracks.mat"], plugin="branch")
    spec = pipeline.read_run(run)["reconstruction_plugin"]
    assert spec == plugins.identify("branch")
    assert _load(spec)(42) == 42
    argv = pipeline.command(run, "reconstruct")
    assert "-I" in argv and Path(argv[-2]).name == "reconstruct_custom.py"
    pipeline.prepare_tracks(run)
    adapter.write_text("raise RuntimeError('different revision')", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        pipeline.command(run, "reconstruct")
    with pytest.raises(ValueError, match="changed"):
        _load(spec)
    adapter.rename(folder / "_disabled.py")
    with pytest.raises(ValueError, match="missing"):
        pipeline.command(run, "reconstruct")

    # An unrelated Jerman report or a partially written custom output cannot finish this stage.
    jerman = run / pipeline.JERMAN / "run.json"
    jerman.parent.mkdir(parents=True)
    jerman.touch()
    mesh = pipeline.vessel_mesh(run)
    assert mesh == run / "outputs/custom/vessel_surface.vtp"
    mesh.parent.mkdir(parents=True)
    mesh.touch()
    marker = mesh.parent / "run.json"
    marker.write_text("{}", encoding="utf-8")
    assert pipeline.pending(run)[0].key == "reconstruct"
    assert pipeline.list_runs(tmp_path)[0].next_title.endswith("branch")
    assert pipeline.overall(run, "reconstruct", .5) == pytest.approx(.475)
    moved, = pipeline.set_aside_partial(run, "reconstruct")
    assert moved.parent == run / "failed" and jerman.exists()
    mesh.parent.mkdir()
    marker.write_text(json.dumps({"reconstruction_plugin": spec}), encoding="utf-8")
    assert pipeline.pending(run)[0].key == "reconstruct"
    mesh.touch()
    assert pipeline.pending(run)[0].key == "bubbles"
    bubbles = run / pipeline.MEASURED / "bubbles.json"
    bubbles.parent.mkdir()
    bubbles.touch()
    assert pipeline.pending(run)[0].key == "bubbles"
    cache = bubbles.parent / "selections" / "example"
    cache.mkdir(parents=True)
    (cache / "scene.json").write_text("{}", encoding="utf-8")
    bubbles.write_text(json.dumps({"cache": "selections/example"}), encoding="utf-8")
    assert not pipeline.pending(run)
    assert pipeline.list_runs(tmp_path)[0].complete
    assert pipeline.overall(run) == 1.


def test_builtin_and_render_only_are_independent(tmp_path, folder):
    files = [tmp_path / "tracks.mat"]
    (folder / "broken.py").write_text("raise AssertionError()", encoding="utf-8")
    run = pipeline.create_run(tmp_path, "default", files)
    assert "reconstruction_plugin" not in pipeline.read_run(run)
    assert pipeline.stages(run) == pipeline.STAGES
    assert pipeline.vessel_mesh(run) == run / pipeline.VESSEL_MESH
    assert [Path(p).name for p in pipeline.command(run, "reconstruct")[1:3]] == ["reconstruct_checked.py", "reconstruct.py"]
    skip = pipeline.create_run(tmp_path, "only", files, vessels=False)
    assert pipeline.vessel_mesh(skip) is None
    assert [s.key for s in pipeline.stages(skip)] == ["prepare", "bubbles"]
    with pytest.raises(ValueError, match="3D"):
        pipeline.create_run(tmp_path, "bad", files, vessels=False, plugin="broken")
    with pytest.raises(ValueError, match="missing"):
        pipeline.create_run(tmp_path, "unavailable", files, plugin="missing")
    assert not (tmp_path / "runs/unavailable").exists()
    (folder / "empty.py").touch()
    with pytest.raises(ValueError, match="reconstruct"):
        _load(plugins.identify("empty"))


def test_job_preserves_gaps_and_separates_files_and_batches(tmp_path, monkeypatch, capsys):
    def observations(_):
        for _ in range(2):
            yield (np.array([[1., 2., 3.], [np.nan, 0, 1], [2., 3., 4.]]),
                   np.array([0., 2.5, 0.]), np.array([0, 0, 1], dtype=np.int64))

    monkeypatch.setitem(sys.modules, "core.acquisitions", SimpleNamespace(observations=observations))
    items = [SimpleNamespace(record={"file": name}, bounds=[[1, 2, 3], [2, 3, 4]]) for name in ("a", "b")]
    job = Job(items, tmp_path)
    assert job.api_version == 1
    assert np.array_equal(job.bounds_mm, items[0].bounds)
    job.inputs[0]["file"] = "edited"
    assert items[0].record["file"] == "a"
    for _ in range(2):
        batches = list(job.batches())
        assert [b.file_index for b in batches] == [0, 0, 1, 1]
        assert [b.track_id.tolist() for b in batches] == [[0, 0, 1], [2, 2, 3], [4, 4, 5], [6, 6, 7]]
        assert np.isnan(batches[0].xyz_mm[1, 0]) and batches[0].time_ms[1] == 2.5
    job.progress(.5, "Building mesh")
    progress = pipeline.ProgressParser("reconstruct").feed(capsys.readouterr().out)
    assert progress.message == "Building mesh" and 0 < progress.fraction < 1
    with pytest.raises(ValueError):
        job.progress(float("nan"), "Invalid")


def test_surface_contract():
    points = np.eye(3)
    vertices, triangles = validate_surface(points, [[0, 1, 2]])
    assert np.array_equal(points, vertices) and triangles.dtype == np.int64
    for bad in ([], [[1, 2, 3]], [[0, 1, -1]], [[0, 1, 0]], [[0., 1., 2.]], [[0, 1, 2, 0]]):
        with pytest.raises(ValueError):
            validate_surface(points, bad)
    for bad in (np.zeros((3, 3)), np.full((3, 3), np.nan), points[:, :2]):
        with pytest.raises(ValueError):
            validate_surface(bad, [[0, 1, 2]])
