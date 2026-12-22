"""Exercise the Windows builder without downloading a release or launching the GUI."""
import errno
import hashlib
import subprocess
import sys
from pathlib import Path
import zipfile

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "assemble_desktop.py"


def run_builder(archive, output):
    result = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", SCRIPT, archive, output],
        cwd=output.parent, capture_output=True, encoding="utf-8", timeout=20,
    )
    assert result.returncode == 1
    assert not result.stdout
    assert "Traceback" not in result.stderr
    assert result.stderr.startswith("Build failed.")
    return result.stderr


@pytest.mark.parametrize("case, hint", [
    ("missing", "Check the path"),
    ("directory", "is a folder"),
    ("wrong ZIP", "does not match the release"),
    ("empty", "incomplete"),
])
def test_bad_archive_explains_how_to_retry(tmp_path, case, hint):
    archive = tmp_path / "Selected file.zip"
    output = tmp_path / "New build"
    if case == "directory":
        archive.mkdir()
    elif case == "wrong ZIP":
        with zipfile.ZipFile(archive, "w") as bundle:
            bundle.writestr("unrelated.txt", "Other release")
    elif case == "empty":
        archive.touch()
    error = run_builder(archive, output)
    assert hint in error and "ULM_App2.1.zip" in error
    assert not output.exists()


@pytest.mark.parametrize("existing", ["file", "directory"])
def test_existing_output_stays_intact(tmp_path, existing):
    output = tmp_path / "Previous build"
    if existing == "directory":
        output.mkdir()
    keep = output / "notes.txt" if output.is_dir() else output
    keep.write_bytes(b"keep")
    error = run_builder(tmp_path / "unused.zip", output)
    assert "already exists" in error and "new output folder" in error
    assert keep.read_bytes() == b"keep"


@pytest.mark.parametrize("problem, hint, code", [
    (OSError(errno.ENOSPC, "disk full"), "Free up space", 1),
    (PermissionError("locked"), "Access denied", 1),
    (KeyboardInterrupt(), "cancelled", 130),
])
def test_interrupted_build_can_retry_in_same_folder(tmp_path, monkeypatch, capsys, problem, hint, code):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import assemble_desktop as builder

    monkeypatch.setattr(builder, "ROOT", tmp_path)
    for item in ("run_tests.py", "src/ulmvis/app/launcher.py"):
        source = tmp_path / builder.WINDOWS_APP / item
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("# Synthetic checkout\n", encoding="utf-8")

    archive = tmp_path / "fixture.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for item in ("runtime/python.exe", "reconstruction/jerman_vesselvio/.venv314/Scripts/python.exe",
                     "ULM App.exe"):
            bundle.writestr(f"{builder.WINDOWS_APP.name}/{item}", b"fixture")
    monkeypatch.setattr(builder, "RELEASE_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())

    def interrupt(*args, **kwargs):
        raise problem

    output = tmp_path / "Retry"
    args = [str(archive), str(output)]
    with monkeypatch.context() as patch:
        patch.setattr(builder.shutil, "copyfileobj", interrupt)
        assert builder.main(args) == code
    assert hint in capsys.readouterr().err
    assert not output.exists() and not list(tmp_path.glob(".ulm-*"))
    assert builder.main(args) == 0
    assert (output / "ULM App.exe").read_bytes() == b"fixture"
    assert (output / "workspace").is_dir()
    assert not list(tmp_path.glob(".ulm-*"))
