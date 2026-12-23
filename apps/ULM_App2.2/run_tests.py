"""Run both portable test suites without installing packages or opening a user run."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "reconstruction/jerman_vesselvio"


def main():
    worker = WORKER / ".venv314/Scripts/python.exe"
    if not worker.is_file() or Path(sys.executable).resolve() != ROOT / "runtime/python.exe":
        sys.exit("Use the extracted Windows package and run .\\runtime\\python.exe -I -B run_tests.py")
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--coverage-tools", type=Path, help="Optional directory containing coverage.py")
    options, pytest_args = parser.parse_known_args()
    tools = options.coverage_tools.resolve() if options.coverage_tools else None
    os.chdir(ROOT)
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "rendering/rat_brain_viewer/app")]
    with tempfile.TemporaryDirectory(prefix="ulmtest-", ignore_cleanup_errors=True) as directory:
        for var in ("TEMP", "TMP", "TMPDIR", "NUMBA_CACHE_DIR", "MPLCONFIGDIR", "PYVISTA_USERDATA_PATH",
                    "XDG_CACHE_HOME", "JOBLIB_TEMP_FOLDER", "QT_SHADER_CACHE_PATH"):
            os.environ[var] = directory
        tempfile.tempdir = directory
        os.environ.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", PYTHONIOENCODING="utf-8")
        os.environ.pop("PYTHONPATH", None)
        os.environ.pop("PYTHONHOME", None)
        command = [worker, "-B", "-X", "utf8", "-m"]
        child_env = os.environ.copy()
        cov = None
        if tools:
            # The optional CI dependency lives outside both portable runtimes.
            sys.path.insert(0, str(tools))
            from coverage import Coverage
            coverage_file = str(ROOT / ".coverage")
            cov = Coverage(data_file=coverage_file,
                           source=[str(ROOT / "src/ulmvis"), str(ROOT / "rendering/rat_brain_viewer/app")])
            child_env.update(PYTHONPATH=str(tools), COVERAGE_FILE=coverage_file)
            command += ["coverage", "run", "--parallel-mode", "--source=core,reconstruct,ulm_mat_calibration,"
                        "ulm_parallel," + str(ROOT / "rendering/rat_brain_viewer/app"), "-m"]
            cov.start()
        print("Reconstruction and acquisition tests", flush=True)
        worker_code = subprocess.call([*command, "unittest", "discover", "-s", "tests"],
                                      cwd=WORKER, env=child_env)
        print("Desktop, rendering and integration tests", flush=True)
        import pytest
        import ulmvis
        if not Path(ulmvis.__file__).resolve().is_relative_to(ROOT / "src"):
            sys.exit("Wrong source tree. Run the command in the extracted package.")
        code = pytest.main(["tests", "-q", "-p", "no:cacheprovider", "--tb=short", *pytest_args])
        if cov:
            cov.stop()
            cov.combine()
            cov.save()
            cov.report(skip_empty=True)
            cov.xml_report(outfile=str(ROOT / "coverage.xml"))
        return int(code) or worker_code


if __name__ == "__main__":
    sys.exit(main())
