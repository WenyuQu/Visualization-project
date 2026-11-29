"""Headless half of ``ulm-app``: run folders, stage commands, progress and retries."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.io import savemat

from ulmvis.app import pipeline
from ulmvis.app.config import validate

SRC = Path(__file__).resolve().parents[1]/"src"


def synthetic_tracks(folder: Path, files: int = 4, tracks: int = 600) -> list[Path]:
    """Two joined straight tubes, dense enough for Rongxi's default seeds (22 tracks, 4 files)."""
    rng = np.random.default_rng(0)
    folder.mkdir(parents=True, exist_ok=True)
    result = []
    for f in range(files):
        cells = np.empty((tracks, 1), dtype=object)
        for i in range(tracks):
            a, b = (np.zeros(3), np.array([1.5, 0, 0])) if i % 2 else (np.array([1.5, 0, 0]), np.array([2.5, 1., .3]))
            xyz = a+(b-a)*np.linspace(0, 1, 60)[:, None]+rng.normal(0, .006, (60, 3))
            cells[i, 0] = np.column_stack([xyz[:, 2], xyz[:, 0], xyz[:, 1], 1000*f+np.arange(60)+i*.01])
        path = folder/f"Tracks_{f+1:03d}.mat"
        savemat(path, {"tracks": cells}, do_compression=True)
        result.append(path)
    return result


@pytest.fixture
def files(tmp_path):
    return synthetic_tracks(tmp_path/"incoming", tracks=8)


def test_selection_rules(files, tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        pipeline.check_selection([])
    many = []
    for i in range(200):  # no upper limit
        many.append(tmp_path/"many"/f"tracks_{i:03d}.mat")
        many[-1].parent.mkdir(exist_ok=True)
        many[-1].write_bytes(b"")
    assert len(pipeline.check_selection(many)) == 200
    twin = tmp_path/"twin"/files[0].name.upper()
    twin.parent.mkdir()
    twin.write_bytes(files[0].read_bytes())
    with pytest.raises(ValueError, match="same name"):
        pipeline.check_selection(files+[twin])
    assert [c.name for c in pipeline.check_selection(files)][1] == "tracks_002.mat"
    assert len(pipeline.check_selection(files[:1])) == 1  # Wenyu's method has no minimum


def test_create_run_writes_a_valid_config_and_refuses_reuse(files, tmp_path):
    run = pipeline.create_run(tmp_path, "first", files)
    config = json.loads((run/pipeline.CONFIG_NAME).read_text(encoding="utf-8"))
    validate(config)
    value = pipeline.read_run(run)
    assert len(value["tracks"]) == 4 and (value["sl_unit_um"], value["sl_frame_ms"]) == (9., 2.5)
    assert [s.key for s in pipeline.pending(run)] == ["prepare", "reconstruct", "bubbles"] and pipeline.overall(run) == 0
    with pytest.raises(FileExistsError):
        pipeline.create_run(tmp_path, "first", files)
    with pytest.raises(ValueError, match="Run name"):
        pipeline.create_run(tmp_path, "../escape", files)
    with pytest.raises(ValueError, match="positive"):
        pipeline.create_run(tmp_path, "second", files, sl_unit_um=0)


def test_prepare_links_files_once_and_detects_changes(files, tmp_path):
    run = pipeline.create_run(tmp_path, "r", files)
    events = []
    pipeline.prepare_tracks(run, events.append)
    assert [e["completed"] for e in events] == [1, 2, 3, 4]
    assert sorted(p.name for p in (run/"tracks").glob("*.mat")) == [f"tracks_{i:03d}.mat" for i in range(1, 5)]
    assert pipeline.BY_KEY["prepare"].done(run)
    pipeline.prepare_tracks(run, events.append)  # idempotent
    with files[1].open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match="changed size"):
        pipeline.prepare_tracks(run, events.append)
    for f in files:
        assert f.exists()  # sources untouched


def test_progress_parsers_follow_the_real_log_lines():
    jerman = pipeline.ProgressParser("reconstruct", files=2)
    lines = ["20 um grid, XYZ dimensions [535, 567, 696]", "Acquisition 1/2: 33012 tracks",
             "Acquisition 2/2: 30000 tracks", "Reconstruction saved to D:/x"]
    values = [jerman.feed(line).fraction for line in lines]
    assert values == sorted(values) and values[1] == pytest.approx(.21) and values[-1] == 1
    assert jerman.feed("not json").fraction is None
    assert "no progress" in pipeline.ProgressParser("reconstruct").feed("Acquisition 1/1: 5 tracks").message
    bubbles = pipeline.ProgressParser("bubbles")  # the rat-brain viewer's prepare_selection lines
    values = [bubbles.feed(line).fraction for line in ("Checking 1/2: a.mat", "Checking 2/2: b.mat", "Reading 1/2: a.mat",
              "Reading 2/2: b.mat", "Calculating density and the reference view from the selection…",
              "Scoring track visibility…", "Measured bubbles saved: 166 positions in 50 tracks")]
    assert values == sorted(values) and values[0] == 0 and values[-1] == 1
    assert "2/2" in bubbles.feed("Reading 2/2: b.mat").message
    prepare = pipeline.ProgressParser("prepare")
    assert prepare.feed('{"event": "copy", "completed": 1, "total": 2}').fraction == pytest.approx(.5)


def test_commands_and_retries(files, tmp_path, monkeypatch):
    python = tmp_path/"venv"/"python"
    monkeypatch.setattr(pipeline, "jerman_python", lambda: python)
    run = pipeline.create_run(tmp_path, "r", files, sl_unit_um=9, sl_frame_ms=2.5)
    command = pipeline.command(run, "reconstruct")
    assert command[:2] == [str(python), str(pipeline.jerman_dir()/"reconstruct.py")]
    assert command[2:] == [str(run/"tracks"), "--out", str(run/pipeline.JERMAN), "--sl-unit-um", "9", "--sl-frame-ms", "2.5"]
    bubbles = pipeline.command(run, "bubbles")
    assert bubbles[0] == str(python) and bubbles[2].endswith("prepare_bubbles.py") and bubbles[3] == str(run)
    assert pipeline.command(run, "prepare")[-2:] == ["prepare", str(run)]
    (run/pipeline.MEASURED).mkdir(parents=True)
    moved = pipeline.set_aside_partial(run, "bubbles")
    assert len(moved) == 1 and moved[0].parent == run/"failed" and not (run/pipeline.MEASURED).exists()
    assert pipeline.set_aside_partial(run, "reconstruct") == []


def test_missing_wenyu_environment_is_explained(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "jerman_dir", lambda: tmp_path)
    with pytest.raises(FileNotFoundError, match="venv314"):
        pipeline.jerman_python()


def test_list_runs_reports_progress_and_errors(files, tmp_path):
    run = pipeline.create_run(tmp_path, "r", files)
    pipeline.prepare_tracks(run, lambda e: None)
    pipeline.record(run, "reconstruct", status="failed", error="boom")
    pipeline.record(run, "full_space", status="failed", error="old stage")  # an older run's history is ignored
    (summary,) = pipeline.list_runs(tmp_path)
    assert (summary.name, summary.next_stage, summary.last_error, summary.complete) == ("r", "reconstruct", "boom", False)


def test_render_only_skips_the_reconstruction(files, tmp_path):
    run = pipeline.create_run(tmp_path/"ws", "bubbles_only", files[:2], vessels=False)
    assert not pipeline.has_vessels(run)
    assert [s.key for s in pipeline.pending(run)] == ["prepare", "bubbles"]
    (run/pipeline.BY_KEY["prepare"].marker).parent.mkdir(parents=True, exist_ok=True)
    (run/pipeline.BY_KEY["prepare"].marker).touch()
    weights = {s.key: s.weight for s in pipeline.STAGES}
    assert pipeline.overall(run) == pytest.approx(weights["prepare"]/(weights["prepare"]+weights["bubbles"]))
    full = pipeline.create_run(tmp_path/"ws", "with_vessels", files[:2])
    assert pipeline.has_vessels(full) and [s.key for s in pipeline.pending(full)] == ["prepare", "reconstruct", "bubbles"]


def test_pipeline_imports_no_qt_or_vtk():
    code = ("import sys; import ulmvis.app.pipeline; "
            "assert not any(n.startswith(('PySide6','pyvista','vtkmodules')) for n in sys.modules)")
    run = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, PYTHONPATH=str(SRC)), capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


@pytest.mark.real_data
@pytest.mark.skipif(os.environ.get("ULM_PIPELINE_TEST") != "1", reason="opt-in: runs Wenyu's environment (~1 min)")
def test_real_stage_processes_on_synthetic_tracks(tmp_path):
    files = synthetic_tracks(tmp_path/"incoming")
    run = pipeline.create_run(tmp_path, "e2e", files)
    env = {**pipeline.environment(run), "PYTHONPATH": str(SRC)}
    for key in ("prepare", "reconstruct", "bubbles"):
        parser = pipeline.ProgressParser(key, files=len(files))
        process = subprocess.run(pipeline.command(run, key), cwd=run, env=env, capture_output=True, text=True, encoding="utf-8")
        assert process.returncode == 0, process.stdout[-2000:]+process.stderr[-2000:]
        fractions = [p.fraction for p in map(parser.feed, process.stdout.splitlines()) if p.fraction is not None]
        assert pipeline.BY_KEY[key].done(run) and fractions
    assert pipeline.pending(run) == [] and (run/pipeline.VESSEL_MESH).is_file()
