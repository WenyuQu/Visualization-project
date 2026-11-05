# 中文说明：核验 MAT 格式与 tracks 变量；当前适配器读取 Level-5，不读取 v7.3/HDF5。
"""Identify MAT storage before inspecting explicitly named variables."""

from pathlib import Path

from scipy.io import whosmat


def detect_mat_format(path: Path) -> str:
    """Identify Level-5, HDF5/v7.3, or unsupported files from bounded headers.

    Level-5 does not distinguish MATLAB releases 6 through 7.2. v7.3 is
    deliberately recognized but not parsed by this adapter; h5py is not needed
    for the locally observed data. Unknown formats raise ValueError.
    """
    with path.open("rb") as stream:
        header = stream.read(520)
    if (b"MATLAB 7.3 MAT-file" in header[:128] or
        header.startswith(b"\x89HDF\r\n\x1a\n") or
        header[512:520] == b"\x89HDF\r\n\x1a\n"):
        return "matlab_v7.3_hdf5"
    if header.startswith(b"MATLAB 5.0 MAT-file") and header[126:128] in (b"IM", b"MI"):
        return "matlab_level5"
    raise ValueError(f"Unsupported/unrecognized MAT header: {path}")


def inspect_mat(path: Path, variable: str) -> dict:
    """List variable names/classes/shapes without instantiating track cells.

    Require the explicit target variable to be a MATLAB cell. A numeric Nx4
    elsewhere is never guessed to be a track. whosmat may decompress Level-5
    elements during inspection; it is not a constant-time streaming promise.
    Raise NotImplementedError for HDF5, ValueError for absent/wrong variables.
    """
    format_name = detect_mat_format(path)
    if format_name == "matlab_v7.3_hdf5":
        raise NotImplementedError("MATLAB v7.3/HDF5 detected. This verified Level-5 adapter "
                                  "cannot read it; inspect its references before adding h5py.")
    with path.open("rb") as stream:
        header = stream.read(128).decode("ascii", errors="replace").rstrip("\x00 ")
    variables = [{"name": name, "shape": list(shape), "matlab_class": kind}
                 for name, shape, kind in whosmat(path, appendmat=False)]
    targets = [item for item in variables if item["name"] == variable]
    if not targets or targets[0]["matlab_class"] != "cell":
        raise ValueError(f"Expected explicit cell variable {variable!r}; found {variables}")
    return {"format": format_name, "header": header, "variables": variables,
            "target_variable": variable, "target_cell_shape": targets[0]["shape"],
            "load_granularity": "entire selected MATLAB cell variable; limits apply afterwards"}

