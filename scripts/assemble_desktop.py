"""Assemble the checked-out desktop source with a verified Windows binary distribution."""
import argparse
import hashlib
from pathlib import Path
import shutil
import zipfile

from release_policy import WINDOWS_APP, windows_app_source

RELEASE_SHA256 = "7b4d544a5fbef45189c55c16d4d5bc801b8e51fc905690922d226927586fc9d4"
ROOT = Path(__file__).resolve().parents[1]


def assemble(archive: Path, destination: Path):
    if destination.exists():
        raise FileExistsError("Choose a new directory so no existing application or workspace is overwritten.")
    source = ROOT / WINDOWS_APP
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError("Choose a build directory outside the source snapshot.")
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != RELEASE_SHA256:
            raise ValueError("Download the ULM_App2.1.zip Windows asset and check its SHA-256.")
        stream.seek(0)
        destination.mkdir(parents=True)
        with zipfile.ZipFile(stream) as bundle:
            for entry in bundle.infolist():
                if entry.is_dir():
                    continue
                path = Path(entry.filename).relative_to(WINDOWS_APP.name)
                if not (path.parts[0] == "runtime" or ".venv314" in path.parts
                        or path.suffix.lower() in (".dll", ".exe", ".pdf")):
                    continue
                target = destination / path
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(entry) as data, target.open("xb") as output:
                    shutil.copyfileobj(data, output, length=1024**2)

    # Never fall back to old Python sources or shaders inside the binary release.
    for path in source.rglob("*"):
        if not path.is_file() or not windows_app_source(path.relative_to(ROOT)):
            continue
        local = path.relative_to(source)
        if local.name == ".gitattributes" and len(local.parts) == 1:
            continue
        target = destination / local
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        if path.suffix == ".py":
            compile(target.read_bytes(), str(target), "exec")
    (destination / "workspace").mkdir()
    for item in ("runtime/python.exe", "reconstruction/jerman_vesselvio/.venv314/Scripts/python.exe",
                 "ULM App.exe", "run_tests.py", "src/ulmvis/app/launcher.py"):
        if not (destination / item).is_file():
            raise FileNotFoundError(item)
    print("Windows desktop assembled in", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    assemble(args.archive.resolve(), args.destination.resolve())
