"""Build a portable ULM App folder that runs on another Windows x64 PC without installing anything.

Run once on the PC where ulm-app already works (both environments set up):

    py -3.14 scripts\\build_portable.py D:\\ULM_App
    py -3.14 scripts\\build_portable.py D:\\ULM_App --rat-release D:\\MicrobubbleViewer_Windows_x64 --zip D:\\ULM_App.zip

The folder copies, unchanged, this checkout's code and the two working environments:
- ``runtime``: Python of ``.venv`` (the app: Qt, PyVista/VTK, the rat-brain viewer's renderer)
- ``reconstruction/jerman_vesselvio/.venv314/Scripts``: Python of Wenyu's ``.venv314`` (reconstruction and
  the rat-brain viewer's preparation), at the path the app already looks for
Each is the base CPython of the venv plus the venv's installed packages. Nothing is downloaded.
``ULM App.exe`` (built with Windows' own C# compiler) starts ``runtime\\python.exe -m ulmvis.app.launcher``
with the workspace ``workspace`` beside it.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

REPO = Path(__file__).resolve().parents[1]
JERMAN = Path("reconstruction/jerman_vesselvio")
RAT_APP = Path("rendering/rat_brain_viewer/app")
REFERENCE_V1 = Path("rendering/refrence_v1")  # Rongxi's colours and sizes for the Spheres style
NATIVE = ("raw_reader.dll", "particle_d3d11.dll", "soft_d3d11.dll", "bead_d3d11.dll", "layer_d3d11.dll")
VC_RUNTIME = ("msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "vcomp140.dll", "concrt140.dll",
              "vcruntime140.dll", "vcruntime140_1.dll")
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".git"}
SKIP_STDLIB = {"site-packages"}  # the rest of the standard library is copied whole

LAUNCHER_CS = r'''
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

static class UlmApp
{
    [STAThread]
    static int Main()
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string python = Path.Combine(root, "runtime", "python.exe");
        string workspace = Path.Combine(root, "workspace");
        if (!File.Exists(python))
        {
            MessageBox.Show("runtime\\python.exe is missing. Extract the whole folder first.", "ULM App");
            return 1;
        }
        Directory.CreateDirectory(workspace);
        string log = Path.Combine(workspace, "ulm-app.log");
        FileStream stream;
        try { stream = new FileStream(log, FileMode.Create, FileAccess.Write, FileShare.Read); }
        catch (IOException)
        {
            log = Path.Combine(workspace, "ulm-app-" + DateTime.Now.Ticks + ".log");
            stream = new FileStream(log, FileMode.Create, FileAccess.Write, FileShare.Read);
        }
        ProcessStartInfo info = new ProcessStartInfo(python,
            "-X utf8 -m ulmvis.app.launcher --root \"" + workspace + "\"");
        info.UseShellExecute = false;
        info.CreateNoWindow = true;
        info.WorkingDirectory = root;
        info.RedirectStandardOutput = true;
        info.RedirectStandardError = true;
        info.EnvironmentVariables.Remove("PYTHONPATH");
        info.EnvironmentVariables.Remove("PYTHONHOME");
        info.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
        using (StreamWriter writer = new StreamWriter(stream))
        using (Process process = new Process())
        {
            writer.AutoFlush = true;
            process.StartInfo = info;
            process.OutputDataReceived += delegate (object s, DataReceivedEventArgs e) { if (e.Data != null) lock (writer) writer.WriteLine(e.Data); };
            process.ErrorDataReceived += delegate (object s, DataReceivedEventArgs e) { if (e.Data != null) lock (writer) writer.WriteLine(e.Data); };
            process.Start();
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
            process.WaitForExit();
            if (process.ExitCode != 0)
            {
                MessageBox.Show("ULM App stopped with an error. Details: " + log, "ULM App");
            }
            return process.ExitCode;
        }
    }
}
'''

START_CMD = '''@echo off
setlocal
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONNOUSERSITE=1"
if not exist "%~dp0workspace" mkdir "%~dp0workspace"
"%~dp0runtime\\python.exe" -X utf8 -m ulmvis.app.launcher --root "%~dp0workspace"
if errorlevel 1 pause
'''

README = '''ULM App (portable, Windows 10/11 x64)

1. Extract the whole ZIP to a short folder you can write to, such as C:\\ULM_App or D:\\ULM_App
   (not Program Files; the folder path must be at most {room} characters long).
2. Double-click "ULM App.exe".
   (No exe? Double-click START_ULM_APP.cmd.)

Runs are saved in the "workspace" folder beside the exe.
"Reconstruct and render": Wenyu's vessels + measured bubbles.
"Render only": measured bubbles without the reconstruction.
If the app closes with an error, see workspace\\ulm-app.log.
'''


def venv_home(venv: Path) -> Path:
    cfg = venv/"pyvenv.cfg"
    if not cfg.is_file():
        raise FileNotFoundError(f"{venv} is not a working environment (no pyvenv.cfg)")
    for line in cfg.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "home":
            home = Path(value.strip())
            if (home/"python.exe").is_file():
                return home
    raise FileNotFoundError(f"The base Python of {venv} was not found (pyvenv.cfg 'home')")


def copy_tree(source: Path, target: Path, skip=lambda rel: False, compiled: bool = False):
    """``compiled``: keep ``__pycache__`` (an environment's .pyc files; copy2 keeps their sources' times)."""
    skip_parts = SKIP_PARTS-{"__pycache__"} if compiled else SKIP_PARTS
    for path in sorted(source.rglob("*")):
        rel = path.relative_to(source)
        if skip_parts.intersection(rel.parts) or skip(rel) or not path.is_file():
            continue
        dest = target/rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)


def copy_python(venv: Path, target: Path, extra_pth: str | None = None):
    """Base CPython of ``venv`` plus the venv's packages; the checkout's editable link is left out."""
    home = venv_home(venv)
    print(f"  Python {home} -> {target}", flush=True)
    target.mkdir(parents=True, exist_ok=True)
    for path in home.iterdir():
        if path.is_file() and (path.suffix.lower() in {".exe", ".dll"} or path.name == "LICENSE.txt"):
            shutil.copy2(path, target/path.name)
    copy_tree(home/"DLLs", target/"DLLs")
    copy_tree(home/"Lib", target/"Lib", skip=lambda rel: rel.parts[0] in SKIP_STDLIB, compiled=True)
    system = Path(os.environ.get("SystemRoot", r"C:\Windows"))/"System32"
    for name in VC_RUNTIME:
        if not (target/name).exists() and (system/name).is_file():
            shutil.copy2(system/name, target/name)
    site, out = venv/"Lib"/"site-packages", target/"Lib"/"site-packages"
    repo = str(REPO).casefold()

    def skip(rel: Path) -> bool:
        top = rel.parts[0].casefold()
        if top.startswith(("__editable__", "ulmvis")) or top.endswith(".egg-link"):
            return True
        if rel.suffix == ".pth" and len(rel.parts) == 1:
            text = (site/rel).read_text(encoding="utf-8", errors="replace").casefold()
            if repo in text:
                print(f"  left out {rel} (points into this checkout)", flush=True)
                return True
        return False
    print(f"  packages {site}", flush=True)
    copy_tree(site, out, skip, compiled=True)
    out.mkdir(parents=True, exist_ok=True)
    if extra_pth:
        (out/"ulmvis-portable.pth").write_text(extra_pth+"\n", encoding="ascii")


def copy_program(out: Path):
    print("Copying the program", flush=True)
    shutil.copy2(REPO/"pyproject.toml", out/"pyproject.toml")  # pipeline.checkout_root() looks for it
    for name in ("README.md", "LICENSE", "NOTICE"):
        if (REPO/name).is_file():
            shutil.copy2(REPO/name, out/name)
    copy_tree(REPO/"src", out/"src", skip=lambda rel: rel.parts[0].endswith(".egg-info"))
    copy_tree(REPO/JERMAN, out/JERMAN, skip=lambda rel: rel.parts[0] == ".venv314")
    copy_tree(REPO/RAT_APP, out/RAT_APP, skip=lambda rel: rel.suffix.lower() in {".lib", ".exp", ".obj"})
    copy_tree(REPO/REFERENCE_V1, out/REFERENCE_V1)


def copy_native(out: Path, release: Path | None) -> list[str]:
    """The rat-brain viewer's GPU renderers (from its release); without them its styles use the CPU."""
    target = out/RAT_APP
    folders = [REPO/RAT_APP] + ([release/"app", release] if release else [])
    missing = []
    for name in NATIVE:
        found = next((f/name for f in folders if (f/name).is_file()), None)
        if found:
            shutil.copy2(found, target/name)
        else:
            missing.append(name)
    return missing


def build_exe(out: Path) -> bool:
    root = Path(os.environ.get("SystemRoot", r"C:\Windows"))/"Microsoft.NET"
    compilers = sorted(root.glob("Framework64/v4*/csc.exe")) + sorted(root.glob("Framework/v4*/csc.exe"))
    if not compilers:
        print("  Windows' C# compiler (csc.exe) not found: use START_ULM_APP.cmd", flush=True)
        return False
    source = out/"ulm_app_launcher.cs"
    source.write_text(LAUNCHER_CS, encoding="utf-8")
    result = subprocess.run([str(compilers[-1]), "/nologo", "/target:winexe", "/optimize+",
                             "/reference:System.Windows.Forms.dll", f"/out:{out/'ULM App.exe'}", str(source)],
                            capture_output=True, text=True)
    source.unlink()
    if result.returncode != 0:
        print(result.stdout+result.stderr, flush=True)
        print("  Could not build ULM App.exe: use START_ULM_APP.cmd", flush=True)
        return False
    return True


CHECK_COMMON = r'''
import importlib, os, sys
from pathlib import Path
REPO, OUT = Path(sys.argv[1]), Path(sys.argv[2])
outside = set()
def watch(event, args):  # nothing may be read from the checkout the folder was built from
    if event in ("open", "os.listdir", "os.scandir") and args and isinstance(args[0], (str, os.PathLike)):
        try:
            Path(os.fspath(args[0])).resolve().relative_to(REPO.resolve())
            outside.add(os.fspath(args[0]))
        except (ValueError, OSError):
            pass
sys.addaudithook(watch)
failed = []
def need(name):
    try:
        importlib.import_module(name)
    except Exception as error:
        failed.append(f"{name}: {type(error).__name__}: {error}")
def finish(label):
    if outside:
        failed.append("read from the checkout instead of the folder: " + ", ".join(sorted(outside)[:5]))
    if failed:
        print("  " + label + " FAILED:\n    " + "\n    ".join(failed), flush=True)
        sys.exit(1)
    print("  " + label + ": ok", flush=True)
'''

CHECK_APP = CHECK_COMMON + r'''
import ctypes, pkgutil
for name in ("PySide6.QtWidgets", "pyvista", "pyvistaqt", "vtkmodules.vtkRenderingOpenGL2", "numba", "cv2", "scipy",
             "imageio.v2", "imageio_ffmpeg"):
    need(name)
# the start window, the stages, the viewer, its styles, the film and the Spheres style (Rongxi's reference code)
for name in ("ulmvis.app.launcher", "ulmvis.app.pipeline", "ulmvis.app.config", "ulmvis.app.run_viewer",
             "ulmvis.measured.rat_playback", "ulmvis.measured.styles", "ulmvis.measured.film",
             "ulmvis.rendering.plotter", "ulmvis.rendering.reference_bubbles", "ulmvis.rendering.fittedflow_look",
             "ulmvis.fittedflow.reference_style", "ulmvis.fittedflow.coloring"):
    need(name)
if not failed:
    import ulmvis, numba, imageio_ffmpeg
    from ulmvis.app import pipeline
    from ulmvis.measured import styles
    if Path(ulmvis.__file__).resolve().parents[1] != (OUT/"src").resolve():
        failed.append(f"ulmvis loaded from {ulmvis.__file__}, not from the folder")
    if pipeline.checkout_root().resolve() != OUT.resolve():
        failed.append(f"the app looks for its parts in {pipeline.checkout_root()}, not in the folder")
    for path in (pipeline.jerman_python(), pipeline.jerman_dir()/"reconstruct.py",
                 Path(pipeline.__file__).parents[1]/"measured"/"prepare_bubbles.py",
                 styles.viewer_app()/"dataset_spec.json", Path(imageio_ffmpeg.get_ffmpeg_exe())):
        if not Path(path).is_file():
            failed.append(f"missing: {path}")
    app = styles.viewer_app()
    sys.path.insert(0, str(app))
    for name in ("renderer", "selection", "acquisition", "motion", "speed_colour", "visibility", "mat_input",
                 "packing", "picking", "beads", "bead_gpu", "layer_gpu", "soft_lighting", "lighting"):
        need(name)
    for dll in sorted(app.glob("*.dll")):  # the GPU renderers load (their DirectX dependencies are part of Windows)
        try:
            ctypes.WinDLL(str(dll))
        except OSError as error:
            failed.append(f"{dll.name} does not load: {error}")
    if numba.njit(lambda x: x+1)(1) != 2:
        failed.append("numba does not compile")
others = []
for info in pkgutil.walk_packages(importlib.import_module("ulmvis").__path__, "ulmvis."):
    try:
        importlib.import_module(info.name)
    except Exception as error:  # not used by the app: reported only
        others.append(f"{info.name}: {type(error).__name__}")
if others:
    print("  (not used by the app, do not load: " + ", ".join(others) + ")", flush=True)
finish("app environment")
'''

CHECK_JERMAN = CHECK_COMMON + r'''
for name in ("numpy", "scipy", "numba", "h5py", "cv2", "igraph", "skimage", "vtk"):
    need(name)
app = OUT/"rendering"/"rat_brain_viewer"/"app"
sys.path.insert(0, str(app))
for name in ("mat_input", "renderer", "selection", "visibility"):  # what prepare_bubbles.py uses
    need(name)
sys.path.insert(0, str(OUT/"reconstruction"/"jerman_vesselvio"))
sys.path.insert(0, str(OUT/"reconstruction"/"jerman_vesselvio"/"third_party"/"VesselVio"))
for name in ("core.inputs", "core.enhance", "core.geometry", "core.sections", "core.topology", "core.votes"):
    need(name)
if not failed:
    import numba
    if numba.njit(lambda x: x+1)(1) != 2:
        failed.append("numba does not compile")
finish("reconstruction and bubbles environment")
'''


def check(out: Path):
    """Loads, from the new folder only, every part the start window, the three stages and the viewer use."""
    print("Checking", flush=True)
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
    env["PYTHONNOUSERSITE"] = "1"
    scratch = Path(tempfile.mkdtemp(prefix="ulm_check_"))
    try:
        for python, script, name in ((out/"runtime"/"python.exe", CHECK_APP, "check_app.py"),
                                     (out/JERMAN/".venv314"/"Scripts"/"python.exe", CHECK_JERMAN, "check_jerman.py")):
            (scratch/name).write_text(script, encoding="utf-8")
            result = subprocess.run([str(python), "-I", str(scratch/name), str(REPO), str(out)], cwd=scratch, env=env)
            if result.returncode != 0:
                raise SystemExit(f"The folder {out} is not usable (see above). Nothing was zipped.")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def archive(out: Path, zip_path: Path):
    print(f"Writing {zip_path}", flush=True)
    partial = zip_path.with_suffix(".partial")
    with ZipFile(partial, "x", ZIP_DEFLATED, compresslevel=5) as z:
        for path in sorted(out.rglob("*")):
            if path.is_file():
                z.write(path, Path(out.name)/path.relative_to(out))
    partial.rename(zip_path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="New folder for the portable app (outside this checkout)")
    parser.add_argument("--rat-release", type=Path,
                        help="Extracted rat-brain viewer release: its GPU DLLs are copied (else its styles use the CPU)")
    parser.add_argument("--zip", type=Path, help="Also write this ZIP to send to others")
    args = parser.parse_args(argv)
    if sys.platform != "win32":
        parser.error("Build on Windows, where the app runs.")
    out = args.out.resolve()
    if out.exists():
        parser.error(f"{out} already exists: choose a new folder")
    if out.is_relative_to(REPO):
        parser.error("Choose a folder outside this checkout")
    if args.zip and args.zip.resolve().exists():
        parser.error(f"{args.zip} already exists")
    app_venv, jerman_venv = REPO/".venv", REPO/JERMAN/".venv314"
    for venv in (app_venv, jerman_venv):
        venv_home(venv)
    out.mkdir(parents=True)
    copy_program(out)
    missing = copy_native(out, args.rat_release)
    print("App environment", flush=True)
    copy_python(app_venv, out/"runtime", extra_pth="../../../src")
    print("Wenyu's environment", flush=True)
    copy_python(jerman_venv, out/JERMAN/".venv314"/"Scripts")
    (out/"START_ULM_APP.cmd").write_text(START_CMD.replace("\n", "\r\n"), encoding="ascii")
    longest = max(len(str(p.relative_to(out))) for p in out.rglob("*"))
    room = 259 - 2 - len(out.name) - longest  # <folder>\<name>\<longest>: Windows paths: 259 characters unless long paths are enabled
    (out/"README.txt").write_text(README.format(room=max(room, 0)).replace("\n", "\r\n"), encoding="utf-8")
    (out/"workspace").mkdir()
    print("ULM App.exe", flush=True)
    exe = build_exe(out)
    check(out)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"Done: {out} ({size/1024**3:.1f} GB)", flush=True)
    print(f"  Others must extract it into a folder path of at most {max(room, 0)} characters (see README.txt)", flush=True)
    if room < 40:
        print("  WARNING: very little room for the folder path; build into a shorter folder name", flush=True)
    print("  Start: " + ("ULM App.exe" if exe else "START_ULM_APP.cmd"), flush=True)
    if missing:
        print("  Without the rat-brain viewer's GPU DLLs (" + ", ".join(missing) + "): its styles use the CPU. "
              "Add --rat-release <its extracted release folder> to include them.", flush=True)
    if args.zip:
        archive(out, args.zip.resolve())
        print(f"  ZIP: {args.zip.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
