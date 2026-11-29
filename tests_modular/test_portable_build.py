"""scripts/build_portable.py: the portable folder holds every part the app reads from the checkout."""
import importlib.util
from pathlib import Path
import shutil

import pytest

REPO = Path(__file__).resolve().parents[1]


def load_builder():
    spec = importlib.util.spec_from_file_location("build_portable", REPO/"scripts"/"build_portable.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_python(root: Path) -> Path:
    for name in ("python.exe", "pythonw.exe", "python314.dll", "LICENSE.txt"):
        (root/name).parent.mkdir(parents=True, exist_ok=True)
        (root/name).write_bytes(b"")
    for name in ("DLLs/_ssl.pyd", "Lib/os.py", "Lib/tkinter/__init__.py", "Lib/site-packages/global_only.py"):
        (root/name).parent.mkdir(parents=True, exist_ok=True)
        (root/name).write_text("")
    return root


def fake_venv(venv: Path, home: Path, checkout: Path):
    site = venv/"Lib"/"site-packages"
    (site/"numpy").mkdir(parents=True)
    (site/"numpy"/"__init__.py").write_text("")
    (site/"__editable__.ulmvis-1.pth").write_text(str(checkout/"src"))
    (site/"ulmvis-1.dist-info").mkdir()
    (venv/"pyvenv.cfg").write_text(f"home = {home}\n")


@pytest.mark.skipif(not (REPO/"rendering"/"refrence_v1").is_dir(), reason="checkout without Rongxi's reference code")
def test_portable_folder_has_every_part_the_app_reads(tmp_path, monkeypatch):
    builder = load_builder()
    checkout = tmp_path/"checkout"
    for part in ("pyproject.toml", "src", "reconstruction/jerman_vesselvio", "rendering/rat_brain_viewer/app",
                 "rendering/refrence_v1"):
        source, target = REPO/part, checkout/part
        if source.is_dir():
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", ".venv314", "*.dll"))
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    home = fake_python(tmp_path/"Python314")
    fake_venv(checkout/".venv", home, checkout)
    fake_venv(checkout/builder.JERMAN/".venv314", home, checkout)
    monkeypatch.setattr(builder, "REPO", checkout)
    monkeypatch.setattr(builder.sys, "platform", "win32")
    monkeypatch.setattr(builder, "build_exe", lambda out: False)
    monkeypatch.setattr(builder, "check", lambda out: None)
    out = tmp_path/"ULM_App"
    assert builder.main([str(out)]) == 0

    # what the code finds relative to its own files (pipeline.checkout_root, styles.viewer_app,
    # fittedflow.reference_style, pipeline.command)
    for part in ("pyproject.toml", "src/ulmvis/app/launcher.py", "src/ulmvis/measured/prepare_bubbles.py",
                 "rendering/refrence_v1/app/reference_style.py",
                 "rendering/rat_brain_viewer/app/renderer.py", "rendering/rat_brain_viewer/app/dataset_spec.json",
                 "rendering/rat_brain_viewer/app/bead_closeup.hlsl",
                 "reconstruction/jerman_vesselvio/reconstruct.py", "reconstruction/jerman_vesselvio/core/geometry.py",
                 "reconstruction/jerman_vesselvio/third_party/VesselVio/library/helpers.py",
                 "runtime/python.exe", "runtime/Lib/os.py", "runtime/Lib/tkinter/__init__.py",
                 "runtime/Lib/site-packages/numpy/__init__.py",
                 "reconstruction/jerman_vesselvio/.venv314/Scripts/python.exe",
                 "reconstruction/jerman_vesselvio/.venv314/Scripts/Lib/site-packages/numpy/__init__.py",
                 "ULM App.exe" if (out/"ULM App.exe").exists() else "START_ULM_APP.cmd", "README.txt"):
        assert (out/part).is_file(), part
    site = out/"runtime"/"Lib"/"site-packages"
    assert (site/"ulmvis-portable.pth").read_text().strip() == "../../../src"
    assert (site/"../../../src").resolve() == (out/"src").resolve()
    # nothing that points back into the checkout, no venv marker that would redirect Python
    assert not list(site.glob("__editable__*")) and not list(site.glob("ulmvis-*.dist-info"))
    assert not (out/"reconstruction/jerman_vesselvio/.venv314/pyvenv.cfg").exists()
    assert not (site/"global_only.py").exists()
    # every path the app's code builds from the checkout root exists in the folder too
    code = "\n".join(p.read_text(encoding="utf-8") for p in (REPO/"src"/"ulmvis").rglob("*.py"))
    for part in ("rendering/refrence_v1", "rendering/rat_brain_viewer/app", "reconstruction/jerman_vesselvio"):
        assert (out/part).is_dir(), part
    assert '"rendering"/"refrence_v1"' in code and '"rendering"/"rat_brain_viewer"/"app"' in code
