"""Per-acquisition MAT calibration for vessel reconstruction and measured-bubble playback."""
from dataclasses import dataclass, replace
from os import PathLike

import h5py
import numpy as np
from scipy.io import loadmat, whosmat


SPACING = ('spacing_um', 'voxel_size_um', 'unit_um')
SPACING_MM = ('spacing_mm', 'voxel_size_mm', 'unit_mm')
INTERVAL = ('frame_ms', 'frame_interval_ms', 'dt_ms')
INTERVAL_S = ('frame_interval_s', 'frame_s', 'dt_s')
RATE = ('frame_rate_hz', 'source_hz', 'fps')
FRAMES = ('n_frames', 'numberOfFramesProcessed')
GROUPS = ('calibration', 'metadata', 'ULM')
FIELDS = (*SPACING, *SPACING_MM, *INTERVAL, *INTERVAL_S, *RATE, *FRAMES, 'coordinate_base', 'frame_base', 'origin_mm', 'scale')


def has_hdf5_header(stream):
    """HDF5 superblocks can follow a MATLAB user block at a power-of-two offset."""
    try:
        stream.seek(0, 2)
        size = stream.tell()
        offset = 0
        while offset + 8 <= size:
            stream.seek(offset)
            if stream.read(8) == b'\x89HDF\r\n\x1a\n':
                return True
            offset = 512 if offset == 0 else 2 * offset
        return False
    finally:
        stream.seek(0)


def _fields(container):
    if isinstance(container, dict):
        return container
    if isinstance(container, h5py.Group):
        keys = (*FIELDS, *GROUPS)
        result = {key: container.attrs[key] for key in keys if key in container.attrs}
        result.update({key: container[key] for key in keys if key in container})
        return result
    return {key: getattr(container, key) for key in getattr(container, '_fieldnames', ())}


def _metadata(container):
    values = {}

    def collect(node, parents, *, in_ulm=False):
        for key, value in _fields(node).items():
            if key not in FIELDS and key not in GROUPS:
                continue
            # MATLAB may wrap a scalar struct or one of its fields in an object reference.
            if isinstance(value, h5py.Dataset) and h5py.check_dtype(ref=value.dtype):
                if value.size != 1:
                    raise ValueError(f'Expected one metadata reference in {key}.')
                ref = np.asarray(value[()]).item()
                if not ref:
                    continue
                value = value.file[ref]
            if key in GROUPS:
                if isinstance(value, h5py.Group):
                    if value.id in parents:
                        continue
                    collect(value, parents | {value.id}, in_ulm=key == 'ULM')
                else:
                    collect(value, parents, in_ulm=key == 'ULM')
                continue
            if key == 'scale':
                size = value.size if isinstance(value, h5py.Dataset) else np.size(value)
                if size != 4:
                    continue
                key = 'ULM.scale' if in_ulm else key
            if isinstance(value, h5py.Dataset):
                if value.size == 0 or np.any(value.attrs.get('MATLAB_empty', False)):
                    continue
                if value.size > 4:
                    raise ValueError(f'Unexpected size for MAT field {key}.')
                value = value[()]
            array = np.asarray(value)
            if array.size == 0:
                continue
            if array.dtype.kind not in 'uif' or array.size > 4:
                raise ValueError(f'Expected a numeric calibration in MAT field {key}.')
            values[key] = array.astype(float).ravel().tolist()

    collect(container, set())
    return values


def _scalar(values, names, default=None):
    for key in names:
        if key in values:
            if len(values[key]) != 1 or not np.isfinite(values[key][0]):
                raise ValueError(f'{key} must be one finite number.')
            return values[key][0]
    return default


def _xyz(value, name):
    vector = np.asarray(value, dtype=float).ravel()
    if vector.size == 1:
        vector = np.repeat(vector, 3)
    if vector.size != 3 or not np.isfinite(vector).all():
        raise ValueError(f'{name} must contain one finite value or three finite XYZ values.')
    return vector


def _positive(value, name):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive.')
    return float(value)


@dataclass
class Format:
    kind: str
    spacing: object
    dt: float | None
    frames: int | None
    frame_base: int
    coord_base: int
    origin: object
    space_source: str = ''
    time_source: str = ''
    also_has_tracks: bool = False

    def resolve(self, fallback_spacing=None, fallback_interval=None, *, timestamp_interval=None):
        if self.kind == 'tracks':
            # Physical observations retain their own timestamps. An optional playback clock
            # applies only when requested in the standalone timestamp viewer.
            dt = self.dt if self.dt is not None else timestamp_interval
            if dt is not None:
                dt = _positive(dt, 'Playback interval (ms)')
            clock = ('MAT metadata' if self.dt is not None else 'user' if dt is not None
                     else 'estimated display interval from timestamps')
            return replace(self, spacing=None, dt=dt, space_source='physical mm', time_source=clock)
        spacing = self.spacing if self.spacing is not None else fallback_spacing
        interval = self.dt if self.dt is not None else fallback_interval
        if spacing is None or interval is None:
            missing = 'spatial unit (µm)' if spacing is None else 'frame interval (ms)'
            raise ValueError(f'Missing SL_linked {missing}. Enter it for files without this metadata.')
        spacing = _xyz(spacing, 'Spatial unit (µm)')
        if np.any(spacing <= 0):
            raise ValueError('Spatial units must be positive.')
        return replace(self, spacing=spacing, dt=_positive(interval, 'Frame interval (ms)'),
                       origin=_xyz(self.origin, 'Origin (mm)'),
                       space_source='MAT metadata' if self.spacing is not None else 'user',
                       time_source='MAT metadata' if self.dt is not None else 'user')

    def xyz_mm(self, native_xyz):
        return (np.asarray(native_xyz, dtype=float) - self.coord_base) * (self.spacing / 1000.) + self.origin

    def time_ms(self, native_frames):
        return (np.asarray(native_frames, dtype=float) - self.frame_base) * self.dt

    def report(self):
        if self.kind == 'tracks':
            return dict(kind=self.kind, unit_um=None, frame_ms=self.dt, space_source='physical mm',
                        time_source='MAT timestamps')
        return dict(kind=self.kind, unit_um=self.spacing.tolist(), frame_ms=self.dt,
                    space_source=self.space_source, time_source=self.time_source,
                    coordinate_base=self.coord_base, frame_base=self.frame_base, origin_mm=self.origin.tolist())


def describe(source, known=None):
    """Read metadata only, leaving a caller-owned MAT stream ready for trajectory decoding."""
    if isinstance(source, (str, bytes, PathLike)):
        with open(source, 'rb') as stream:
            return describe(stream, known)
    try:
        if has_hdf5_header(source):
            with h5py.File(source, 'r') as mat:
                names = set(mat.keys())
                values = _metadata(mat)
        else:
            names = {key for key, _, _ in whosmat(source)}
            source.seek(0)
            values = _metadata(loadmat(source, variable_names=[*FIELDS, *GROUPS],
                                       squeeze_me=True, struct_as_record=False))
    finally:
        source.seek(0)
    kind = next((key for key in ('SL_linked', 'tracks') if key in names), None)
    if kind is None:
        raise ValueError('Expected SL_linked or physical tracks [z_mm, x_mm, y_mm, time_ms].')
    spacing = next((values[key] for key in SPACING if key in values), None)
    if spacing is None:
        mm = next((values[key] for key in SPACING_MM if key in values), None)
        if mm is not None:
            spacing = [v * 1000. for v in mm]
    dt = _scalar(values, INTERVAL)
    if dt is None:
        seconds = _scalar(values, INTERVAL_S)
        if seconds is not None:
            dt = 1000. * seconds
    if dt is None:
        hz = _scalar(values, RATE)
        if hz is not None:
            dt = 1000. / _positive(hz, 'MAT frame rate (Hz)')
        elif 'ULM.scale' in values:
            dt = 1000. * values['ULM.scale'][3]  # The ULM sampling interval is in seconds.
        elif kind == 'tracks' and len(values.get('scale', [])) == 4:
            dt = 1000. * values['scale'][3]
    if dt is not None:
        dt = _positive(dt, 'MAT frame interval (ms)')
    count = _scalar(values, FRAMES, 400 if known else None)
    if count is not None and (count < 1 or count != int(count)):
        raise ValueError('Invalid declared number of frames.')
    frame_base = _scalar(values, ('frame_base',), 1)
    coord_base = _scalar(values, ('coordinate_base',), 1)
    if frame_base not in (0, 1) or coord_base not in (0, 1):
        raise ValueError('frame_base and coordinate_base must be zero or one.')
    return Format(kind, spacing, dt, int(count) if count is not None else None,
                  int(frame_base), int(coord_base), values.get('origin_mm', [0., 0., 0.]),
                  also_has_tracks=kind == 'SL_linked' and 'tracks' in names)


def location(offsets, row, first_track=0):
    """Translate a flattened observation to one-based MATLAB cell and point indices."""
    track = int(np.searchsorted(offsets, row, side="right")) - 1
    return f"track {first_track + track + 1}, point {row - int(offsets[track]) + 1}"


def invalid_observation(values, offsets, fields, first_track=0):
    """Call only on failure so well-formed inputs incur no extra scan."""
    row, col = divmod(int(np.isfinite(values).argmin()), values.shape[1])
    value = values[row, col]
    kind = "NaN" if np.isnan(value) else ("-Inf" if value < 0 else "Inf")
    return ValueError(f"{location(offsets, row, first_track)}, {fields[col]} is {kind}. "
                      "Correct the source value and import the file again.")
