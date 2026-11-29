"""Build the standalone Windows x64 viewer with its own pinned CPython runtime."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent
PYTHON_VERSION = "3.14.10"
EMBED_NAME = f"python-{PYTHON_VERSION}-embed-amd64.zip"
EMBED_URL = f"https://www.python.org/ftp/python/{PYTHON_VERSION}/{EMBED_NAME}"
EMBED_SHA256 = "90905e64a840557d8c1bc4f5b74db3d7ee85e3ffb217611cac1c7813acea4159"
WHEEL_LOCK = ROOT / "requirements-win-py314.txt"
ARCHIVE_ROOT = "RatBrainViewer_Windows_x64"
NATIVE_MODULES = ("raw_reader", "particle_d3d11", "soft_d3d11")
QT_MODULES = {"__init__.py", "QtCore.pyd", "QtGui.pyd", "QtWidgets.pyd", "QtTest.pyd"}
QT_DLLS = {"Qt5Core.dll", "Qt5Gui.dll", "Qt5Widgets.dll", "Qt5Test.dll",
           "libEGL.dll", "libGLESv2.dll", "opengl32sw.dll", "d3dcompiler_47.dll"}
QT_PLUGINS = {"platforms/qwindows.dll", "platforms/qoffscreen.dll", "platforms/qminimal.dll",
              "styles/qwindowsvistastyle.dll", "imageformats/qjpeg.dll", "imageformats/qico.dll"}


def check_build_host():
    if (sys.platform != "win32" or sys.implementation.name != "cpython"
            or sys.version_info[:2] != (3, 14) or struct.calcsize("P") != 8
            or platform.machine().upper() not in {"AMD64", "X86_64"}
            or sysconfig.get_config_var("Py_GIL_DISABLED")):
        raise RuntimeError("Run the build with standard Windows x64 CPython 3.14.")


def keep_package_file(rel):
    parts = rel.parts
    if parts[0].casefold() in {"bin", "scripts"} or {"tests", "test", "__pycache__"}.intersection(parts):
        return False
    if rel.suffix.lower() in {".pyc", ".pyo"}:
        return False
    if parts[0] != "PyQt5":
        return True
    if len(parts) == 2:
        return rel.name in QT_MODULES or rel.name.startswith("sip.")
    if parts[1:3] == ("Qt5", "bin"):
        return rel.name in QT_DLLS
    if parts[1:3] == ("Qt5", "plugins"):
        return "/".join(parts[3:]) in QT_PLUGINS
    return False


def build_runtime(stage, work, python_zip=None):
    check_build_host()
    if python_zip is None:
        python_zip = work / EMBED_NAME
        with urlopen(EMBED_URL, timeout=90) as response, python_zip.open("xb") as stream:
            shutil.copyfileobj(response, stream)
    with python_zip.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != EMBED_SHA256:
            raise ValueError("The CPython download differs from the official SHA-256.")
    runtime = stage / "runtime"
    with ZipFile(python_zip) as archive:
        archive.extractall(runtime)
    copy_visual_c_runtime(runtime)
    (runtime / "python314._pth").write_text(".\npython314.zip\npackages\n../app\n", encoding="ascii")

    site = work / "installed-wheels"
    subprocess.run([
        sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check", "install",
        "--index-url", "https://pypi.org/simple", "--no-cache-dir", "--only-binary=:all:",
        "--require-hashes", "--no-compile", "--target", str(site), "-r", str(WHEEL_LOCK)
    ], check=True)
    for source in site.rglob("*"):
        rel = source.relative_to(site)
        if source.is_file() and keep_package_file(rel):
            dest = runtime / "packages" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
    version = subprocess.check_output([runtime / "python.exe", "-I", "-c",
                                       "import platform; print(platform.python_version())"], text=True).strip()
    if version != PYTHON_VERSION:
        raise ValueError(f"Unexpected packaged Python version: {version}")


def copy_visual_c_runtime(runtime):
    redist = os.environ.get("VCToolsRedistDir")
    if not redist:
        raise RuntimeError("Use the x64 Native Tools Command Prompt to locate the Visual C++ redistributables.")
    x64 = Path(redist) / "x64"
    for group, names in (("CRT", ("msvcp140.dll", "msvcp140_1.dll")), ("OpenMP", ("vcomp140.dll",))):
        for name in names:
            matches = list(x64.glob(f"Microsoft.VC*.{group}/{name}"))
            if len(matches) != 1:
                raise FileNotFoundError(f"Cannot locate the x64 {name} redistributable under {x64}.")
            shutil.copyfile(matches[0], runtime / name)


def compile_native(app, work):
    compiler = shutil.which("cl")
    target = os.environ.get("VSCMD_ARG_TGT_ARCH", "").lower()
    if not compiler or target != "x64":
        raise RuntimeError("Run in an x64 Native Tools Command Prompt with the Windows SDK installed.")
    for name in NATIVE_MODULES:
        args = [compiler, "/nologo", "/EHsc", "/std:c++17", "/O2", "/MT", "/LD",
                str(app / f"{name}.cpp"), "/Fe:" + str(app / f"{name}.dll")]
        if name != "raw_reader":
            args.extend(["/link", "d3d11.lib", "dxgi.lib", "d3dcompiler.lib"])
        subprocess.run(args, cwd=work, check=True)
        # MSVC also emits import libraries beside the DLL. They are build outputs.
        for suffix in (".lib", ".exp"):
            (app / f"{name}{suffix}").unlink(missing_ok=True)


def copy_program(stage):
    app = stage / "app"
    app.mkdir(parents=True)
    for source in (ROOT / "app").iterdir():
        if source.is_file() and (source.suffix in {".py", ".cpp", ".h", ".hlsl"}
                                 or source.name == "dataset_spec.json"):
            shutil.copyfile(source, app / source.name)
    for name in ("START_VIEWER.cmd", "README.md", "README.txt"):
        shutil.copyfile(ROOT / name, stage / name)
    (stage / "data" / "rat_brain_250225" / "SL_link_vmax150").mkdir(parents=True)


def archive_program(stage, output):
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix="rat-brain-zip-", dir=output.parent) as temp:
        partial = Path(temp) / output.name
        with ZipFile(partial, "x", ZIP_DEFLATED, compresslevel=5) as archive:
            for name in ("app", "runtime", "README.md", "README.txt", "START_VIEWER.cmd"):
                source = stage / name
                files = sorted(source.rglob("*")) if source.is_dir() else [source]
                for file in files:
                    if file.is_file() and "__pycache__" not in file.parts:
                        archive.write(file, Path(ARCHIVE_ROOT) / file.relative_to(stage))
            archive.writestr(ARCHIVE_ROOT + "/data/rat_brain_250225/SL_link_vmax150/", b"")
        partial.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("install_dir", type=Path, help="New directory for the unpacked viewer")
    parser.add_argument("--zip", type=Path, required=True, help="New Windows download ZIP")
    parser.add_argument("--python-zip", type=Path, help="Optional copy of the official CPython embed ZIP")
    args = parser.parse_args()
    check_build_host()
    install = args.install_dir.resolve()
    output = args.zip.resolve()
    if install.exists() or output.exists() or output.is_relative_to(install):
        parser.error("Use new destinations and place the ZIP outside the install directory.")
    install.parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="rat-brain-build-", dir=install.parent) as tmp:
        work = Path(tmp)
        stage = work / "viewer"
        copy_program(stage)
        compile_native(stage / "app", work)
        build_runtime(stage, work, args.python_zip)
        archive_program(stage, output)
        stage.rename(install)
    print(f"Built Python {PYTHON_VERSION}: {output}", flush=True)


if __name__ == "__main__":
    main()
