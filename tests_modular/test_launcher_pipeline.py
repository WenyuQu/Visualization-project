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
    with pytest.raises(ValueError, match="Select 4-16"):
        pipeline.check_selection(files[:3], files[0])
    with pytest.raises(ValueError, match="one of the selected"):
        pipeline.check_selection(files[:4], tmp_path/"other.mat")
    twin = tmp_path/"twin"/files[0].name.upper()
    twin.parent.mkdir()
    twin.write_bytes(files[0].read_bytes())
    with pytest.raises(ValueError, match="same name"):
        pipeline.check_selection(files+[twin], files[0])
    assert [c.name for c in pipeline.check_selection(files, files[1])][1] == "tracks_002.mat"


def test_create_run_writes_a_valid_config_and_refuses_reuse(files, tmp_path):
    run = pipeline.create_run(tmp_path, "first", files, files[2])
    config = json.loads((run/pipeline.CONFIG_NAME).read_text(encoding="utf-8"))
    validate(config)
    assert config["data"] == {**config["data"], "sources": ["tracks"], "source_file": "tracks/tracks_003.mat"}
    value = pipeline.read_run(run)
    assert value["bubble_source"] == "tracks_003.mat" and len(value["tracks"]) == 4
    assert [s.key for s in pipeline.pending(run)][0] == "prepare" and pipeline.overall(run) == 0
    with pytest.raises(FileExistsError):
        pipeline.create_run(tmp_path, "first", files, files[2])
    with pytest.raises(ValueError, match="Run name"):
        pipeline.create_run(tmp_path, "../escape", files, files[2])


def test_prepare_links_files_once_and_detects_changes(files, tmp_path):
    run = pipeline.create_run(tmp_path, "r", files, files[0])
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


def test_progress_parsers_follow_the_real_log_events():
    full = pipeline.ProgressParser("full_space", files=2)
    values = [full.feed(json.dumps(e)).fraction for e in (
        {"event": "memory"}, {"event": "scan", "file": "a"}, {"event": "scan", "file": "b"}, {"event": "grid"},
        {"event": "accumulate", "completed": 1, "total": 2}, {"event": "accumulate", "completed": 2, "total": 2},
        {"event": "segment"}, {"event": "skeletonize"}, {"event": "complete"})]
    assert values == sorted(values) and values[-1] == 1 and values[4] == pytest.approx(.375)
    tube = pipeline.ProgressParser("tubular")
    assert tube.feed('{"event": "tube_field", "completed": 40, "total": 80}').fraction == pytest.approx(.5)
    assert tube.feed("not json").fraction is None
    assert tube.feed('{"event":"radius_statistics"}').fraction == pytest.approx(.5)  # never backwards
    flow = pipeline.ProgressParser("flow")
    progress = flow.feed("Prepared scientific frame 151/450")
    assert progress.fraction == pytest.approx(151/450) and "151/450" in progress.message
    assert pipeline.ProgressParser("preprocess").feed('{"output": "x"}').fraction is None


def test_commands_and_retries(files, tmp_path):
    run = pipeline.create_run(tmp_path, "r", files, files[0])
    assert pipeline.command(run, "preprocess")[-4:] == ["--root", str(run), "--config", pipeline.CONFIG_NAME]
    assert pipeline.command(run, "full_space")[1].endswith("rebuild_full_space.py")
    assert "--resume-incomplete" not in pipeline.command(run, "continuous")
    (run/"outputs/no_scale_no_cap").mkdir(parents=True)
    assert "--resume-incomplete" in pipeline.command(run, "continuous")
    (run/"outputs/full_space_20um").mkdir(parents=True)
    moved = pipeline.set_aside_partial(run, "full_space")
    assert len(moved) == 2 and all(p.parent == run/"failed" for p in moved)
    assert not (run/"outputs/full_space_20um").exists() and not (run/"outputs/no_scale_no_cap").exists()
    assert pipeline.set_aside_partial(run, "tubular") == []


def test_list_runs_reports_progress_and_errors(files, tmp_path):
    run = pipeline.create_run(tmp_path, "r", files, files[0])
    pipeline.prepare_tracks(run, lambda e: None)
    pipeline.record(run, "full_space", status="failed", error="boom")
    (summary,) = pipeline.list_runs(tmp_path)
    assert (summary.name, summary.next_stage, summary.last_error, summary.complete) == ("r", "full_space", "boom", False)


def test_pipeline_imports_no_qt_or_vtk():
    code = ("import sys; import ulmvis.app.pipeline; "
            "assert not any(n.startswith(('PySide6','pyvista','vtkmodules')) for n in sys.modules)")
    run = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, PYTHONPATH=str(SRC)), capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


@pytest.mark.real_data
@pytest.mark.skipif(os.environ.get("ULM_PIPELINE_TEST") != "1", reason="opt-in: runs the real stage scripts (~10 s)")
def test_real_stage_processes_on_synthetic_tracks(tmp_path):
    files = synthetic_tracks(tmp_path/"incoming")
    run = pipeline.create_run(tmp_path, "e2e", files, files[1])
    env = {**pipeline.environment(run), "PYTHONPATH": str(SRC)}
    # continuous/tubular need PyVista and are covered by Rongxi's own tests.
    for key in ("prepare", "full_space", "preprocess", "analyse", "flow"):
        parser = pipeline.ProgressParser(key, files=len(files))
        process = subprocess.run(pipeline.command(run, key), cwd=run, env=env, capture_output=True, text=True, encoding="utf-8")
        assert process.returncode == 0, process.stdout[-2000:]+process.stderr[-2000:]
        fractions = [p.fraction for p in map(parser.feed, process.stdout.splitlines()) if p.fraction is not None]
        assert pipeline.BY_KEY[key].done(run)
        if key in ("prepare", "full_space"):
            assert fractions[-1] == 1
    assert [s.key for s in pipeline.pending(run)] == ["continuous", "tubular"]
