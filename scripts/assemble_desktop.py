"""Assemble the Windows desktop app using the checked-out source and a verified release ZIP."""
import argparse
import errno
import hashlib
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import zipfile

from release_policy import WINDOWS_APP, windows_app_source

RELEASE_SHA256 = "8c915c0e3d78611d39ec514a3231c17ca4ff20762181d2a93f5f663cd350c8b1"
RELEASE_ZIP = f"{WINDOWS_APP.name}.zip"
ROOT = Path(__file__).resolve().parents[1]


class BuildError(ValueError):
    """A build problem with a message suitable for the command line."""


def _populate(bundle: zipfile.ZipFile, source: Path, destination: Path):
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
            compile(target.read_bytes(), str(path), "exec")
    (destination / "workspace").mkdir()
    for item in ("runtime/python.exe", "reconstruction/jerman_vesselvio/.venv314/Scripts/python.exe",
                 "ULM App.exe", "run_tests.py", "src/ulmvis/app/launcher.py"):
        if not (destination / item).is_file():
            raise BuildError(f'Missing "{item}". Restore the {WINDOWS_APP.name} checkout and retry.')


def _require_new_folder(destination: Path):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'"{destination}" already exists. Choose a new output folder.')


def assemble(archive: Path, destination: Path):
    source = ROOT / WINDOWS_APP
    _require_new_folder(destination)
    if destination.resolve().is_relative_to(source.resolve()):
        raise BuildError(f'Choose an output folder outside "{source}".')
    if archive.is_dir():
        raise BuildError(f'"{archive}" is a folder. Select the {RELEASE_ZIP} file instead.')
    if not source.is_dir():
        raise BuildError(f'Missing "{source}". Use the complete Windows source linked in the project README.')

    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != RELEASE_SHA256:
            raise BuildError(f'"{archive.name}" is incomplete or does not match the release. '
                             f'Download {RELEASE_ZIP} from the Windows release and retry.')
        stream.seek(0)
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Build on the same drive. Only publish a complete app, even after cancellation.
        with zipfile.ZipFile(stream) as bundle, TemporaryDirectory(dir=destination.parent, prefix=".ulm-") as tmp:
            staged = Path(tmp) / "app"
            staged.mkdir()
            _populate(bundle, source, staged)
            _require_new_folder(destination)
            staged.rename(destination)
    print("Windows desktop assembled in", destination.resolve())


def _io_message(error: OSError, archive: Path, destination: Path) -> str:
    if isinstance(error, FileNotFoundError) and error.filename == str(archive):
        return f'ZIP not found at "{archive}". Check the path or download {RELEASE_ZIP}.'
    if isinstance(error, FileExistsError):
        if error.filename:
            return f'"{error.filename}" already exists. Choose a new output folder.'
        return str(error)
    if error.errno == errno.ENOSPC or getattr(error, "winerror", None) in (39, 112):
        return 'Not enough disk space. Free up space or choose an output folder on another drive.'
    if isinstance(error, PermissionError):
        return 'Access denied. Check that you can read the ZIP and write to the output folder.'
    if getattr(error, "winerror", None) == 206 or error.errno == errno.ENAMETOOLONG:
        return 'The path is too long. Choose a shorter local path for the ZIP and output folder.'
    return f'Cannot access "{error.filename or destination}". Check the path and drive, then retry.'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help=f"path to the original {RELEASE_ZIP}")
    parser.add_argument("destination", type=Path, help="new output folder to create")
    args = parser.parse_args(argv)
    try:
        assemble(args.archive, args.destination)
    except BuildError as error:
        message = str(error)
    except OSError as error:
        message = _io_message(error, args.archive, args.destination)
    except zipfile.BadZipFile:
        message = f'Cannot read the ZIP. Download a fresh copy of {RELEASE_ZIP} and retry.'
    except SyntaxError as error:
        message = f'Cannot compile "{error.filename}" at line {error.lineno}. Check the source and use Python 3.14.'
    except MemoryError:
        message = "Not enough memory. Close other applications and retry."
    except KeyboardInterrupt:
        print("Build cancelled.", file=sys.stderr)
        return 130
    else:
        return 0
    print(f"Build failed. {message}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
