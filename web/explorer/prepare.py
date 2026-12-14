"""Convert tracks_001.mat (Zenodo 10204813) into the LUM1 viewer representation."""
from pathlib import Path
from struct import pack
import sys
from hashlib import sha256
from build import DIGEST, ROOT

try:
    import numpy as np
    from scipy.io import loadmat
except ImportError:
    raise SystemExit("Data conversion requires NumPy and SciPy. See web/explorer/README.md.") from None


def encode_track(t):
    if t.ndim != 2 or t.shape[1] != 4 or len(t) < 2 or not np.isfinite(t).all():
        raise ValueError("Expected finite rows of Z, X, Y and time.")
    if not np.all(np.diff(t[:, 3]) > 0):
        raise ValueError("Timestamps must increase within a track.")
    # Each cell has endpoints on a 2 ms grid. Interior timestamps are irregular.
    start, stop = t[[0, -1], 3] / 2
    if not (0 <= start < stop <= 199 and int(start) == start and int(stop) == stop):
        raise ValueError("Track endpoints are outside the display grid.")
    times = np.arange(start, stop + 1) * 2
    xyz = np.column_stack([np.interp(times, t[:, 3], t[:, k]) for k in (1, 2, 0)])
    lengths = np.linalg.norm(np.diff(t[:, :3].astype(float), axis=0), axis=1)
    speed = lengths.sum() * 1000 / (times[-1] - times[0])
    pos = np.rint(xyz * 2000)
    if abs(pos).max() >= 32768 or speed >= 655.35:
        raise ValueError("Position or speed exceeds the LUM1 format.")
    header = pack('<BBH', int(start), int(stop), round(speed * 100))
    return header + pos.astype('<i2').tobytes()


def prepare(source):
    if not source.is_file():
        raise ValueError("Input file not found. Supply the path to tracks_001.mat.")
    tracks = loadmat(source, variable_names=['tracks'])['tracks'].ravel()
    if len(tracks) != 58188 or sum(map(len, tracks)) != 5672885:
        raise ValueError("Expected tracks_001.mat from Zenodo 10204813.")
    output = bytearray(b'LUM1' + pack('<I', len(tracks)))
    for t in tracks:
        output.extend(encode_track(t))
    if sha256(output).hexdigest() != DIGEST:
        raise ValueError("Converted bytes differ from the reference. Check the input file and package versions.")
    (ROOT / 'tracks.bin').write_bytes(output)
    print(f'Wrote {len(output)} bytes. SHA-256 {DIGEST}')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python3 prepare.py tracks_001.mat')
    try:
        prepare(Path(sys.argv[1]))
    except (OSError, ValueError, KeyError, TypeError, IndexError, NotImplementedError) as exc:
        raise SystemExit(f'Cannot convert this MAT file. {exc}') from None
