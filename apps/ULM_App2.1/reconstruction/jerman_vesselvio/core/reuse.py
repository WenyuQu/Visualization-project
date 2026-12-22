"""Reuse whole reconstructions only when the inputs, computation and copied outputs match."""
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

OUTPUTS = ("branches.csv", "file_support.npy", "native_graph.npz", "track_votes.npy",
           "vascular_graph.vtp", "vesselness.npy", "vessel_mask.npy", "vessel_surface.vtp")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def signature(records, origin, shape, unit, interval):
    root = Path(__file__).resolve().parents[1]
    sources = [root/"reconstruct.py", root/"ulm_mat_calibration.py", root/"ulm_parallel.py",
               *sorted((root/"core").glob("*.py")), *sorted((root/"core").glob("*.dll")),
               *sorted((root/"third_party"/"VesselVio").rglob("*.py"))]
    versions = {}
    for package in ("numpy", "scipy", "numba", "h5py", "scikit-image", "igraph", "pyvista", "vtk"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return fingerprint(dict(
        inputs=[(r["file"], r["sha256"], r["calibration"]) for r in records],
        grid=[origin.tolist(), shape.tolist()], fallback=[unit, interval],
        implementation=[(p.relative_to(root).as_posix(), digest(p)) for p in sources],
        python=sys.version, packages=versions))


def seal(out, report, key):
    files = {name: digest(out/name) for name in OUTPUTS}
    report["verification"] = dict(key=key, files=files, checksum=fingerprint([key, files, report]))


def restore(previous, out, key):
    for source in previous:
        try:
            report = json.loads((source/"run.json").read_text(encoding="utf-8"))
            proof = report.pop("verification")
            if proof["key"] != key or proof["checksum"] != fingerprint([key, proof["files"], report]):
                continue
            # Copy to private staging and check those bytes. The previous run can
            # disappear or be cleaned while the new run is being prepared.
            with TemporaryDirectory(dir=out) as folder:
                for name in OUTPUTS:
                    dest = Path(folder)/name
                    shutil.copyfile(source/name, dest)
                    if digest(dest) != proof["files"][name]:
                        raise ValueError(f"Changed output {name}")
                for name in OUTPUTS:
                    (Path(folder)/name).replace(out/name)
            return report, source, proof["files"]
        except (OSError, KeyError, ValueError, TypeError, AttributeError):
            continue
    return None
