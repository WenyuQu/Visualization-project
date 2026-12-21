"""Launch the shipped workers with synthetic data, using the same commands as Qt."""
import subprocess
import sys

from scipy.io import savemat
from ulmvis.app import pipeline
from ulmvis.measured.rat_playback import RatPlayback


def run_stage(run, key):
    return subprocess.run(pipeline.command(run, key), cwd=run, env=pipeline.environment(run),
                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=180)


def test_broken_input_then_complete_synthetic_run(tmp_path):
    bad = tmp_path / "broken.mat"
    savemat(bad, {"tracks": [[1, 2, 3, 0], [1, 2, float("nan"), 1]]})
    before = bad.read_bytes()
    failed = pipeline.create_run(tmp_path, "broken", [bad], vessels=False)
    assert run_stage(failed, "prepare").returncode == 0
    result = run_stage(failed, "bubbles")
    assert result.returncode != 0
    assert "broken.mat: track 1, point 2, y_mm is NaN" in result.stderr, result.stderr
    assert [stage.key for stage in pipeline.pending(failed)] == ["bubbles"]
    assert bad.read_bytes() == before

    sample = tmp_path / "new input.mat"
    generator = pipeline.jerman_dir() / "examples/make_demo.py"
    subprocess.run([sys.executable, "-I", "-B", generator, sample], check=True, timeout=30)
    original = sample.read_bytes()
    run = pipeline.create_run(tmp_path, "recovered", [sample])
    for stage in pipeline.stages(run):
        result = run_stage(run, stage.key)
        assert result.returncode == 0, result.stdout + "\n" + result.stderr
        assert stage.done(run)
    assert not pipeline.pending(run)
    assert pipeline.vessel_mesh(run).stat().st_size > 0
    cache = pipeline.bubble_cache(run)
    playback = RatPlayback(cache)
    assert (playback.tracks, playback.detections, playback.frames(False)) == (96, 96 * 95, 95)
    assert playback.interval(1, False)[0] == .002
    assert sample.read_bytes() == original and bad.read_bytes() == before
    assert {r.name: r.complete for r in pipeline.list_runs(tmp_path)} == {"broken": False, "recovered": True}
