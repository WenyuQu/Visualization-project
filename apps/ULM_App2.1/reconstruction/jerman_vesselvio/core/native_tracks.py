"""Optional bulk reader for reference-based MATLAB tracker cells on Windows x64."""
import ctypes as ct
from pathlib import Path
import sys

import h5py
import numpy as np


_Consume = ct.CFUNCTYPE(ct.c_int, ct.POINTER(ct.c_double), ct.c_int64,
                        ct.POINTER(ct.c_int64), ct.c_int64)


def decode(path, calibration, write_batch, *, centroids=False):
    """Return False for an unsupported layout. The caller must discard partial output."""
    if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        return False
    try:
        hdf = ct.CDLL(str(Path(h5py.__file__).with_name("hdf5.dll")))
        library = ct.CDLL(str(Path(__file__).with_name("read_tracks.dll")))
        read = library.read_centroids if centroids else library.read_tracks
    except (OSError, AttributeError):
        return False
    read.argtypes = [ct.c_void_p, ct.c_int64, _Consume]
    read.restype = ct.c_int
    errors = []

    @_Consume
    def consume(data, rows, lengths, tracks):
        # Both buffers belong to the DLL and are valid only during this callback.
        try:
            points = np.ctypeslib.as_array(data, shape=(rows * 4,)).reshape(rows, 4)
            if not centroids:
                points[:, :3] = calibration.xyz_mm(points[:, :3])
                points[:, 3] = calibration.time_ms(points[:, 3])
            write_batch(points, np.ctypeslib.as_array(lengths, shape=(tracks,)))
            return 0
        except BaseException as error:
            errors.append(error)
            return 1

    try:
        handle = h5py.File(path, "r")
    except OSError:
        return False
    with handle as mat:
        if not isinstance(mat["SL_linked"], h5py.Dataset):
            return False
        result = read(hdf._handle, mat.id.id, consume)
    if errors:
        raise errors[0]
    return result == 0


def centroid_arrays(path):
    """Keep original units and frame numbers for the normal gap and calibration checks."""
    blocks, sizes = [], []

    def collect(points, lengths):
        blocks.append(points.copy())
        sizes.append(lengths.copy())

    if not decode(path, None, collect, centroids=True) or not blocks:
        return None
    return np.concatenate(blocks), np.r_[0, np.cumsum(np.concatenate(sizes))]
