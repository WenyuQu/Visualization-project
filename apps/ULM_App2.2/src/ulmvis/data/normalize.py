"""Transform verified units and coordinate order, preserving time zero."""

import numpy as np

from ulmvis.data.models import RawTrack, Track


def normalize_track(raw: RawTrack) -> Track:
    """Copy [z,x,y,time_ms] (N,4) to [x,y,z] mm and time_s (N,).

    Float32/float64 coordinate precision is retained; integer coordinates are
    promoted to float64. Times are float64 multiplied by 0.001, never shifted.
    Nonfinite rows stay in place with valid_samples=False; masks and original
    row indices preserve provenance. Copies are read-only. Raises ValueError
    for unsupported shapes/dtypes; caller should use the verified adapter.
    """
    values = raw.values
    if (values.ndim != 2 or values.shape[1] != 4 or
        values.dtype.kind not in "fiu"):
        raise ValueError(f"{raw.track_id}: expected real numeric N×4 z,x,y,ms array")
    dtype = values.dtype if values.dtype.kind == "f" else np.dtype("float64")
    xyz = np.array(values[:, [1, 2, 0]], dtype=dtype, copy=True)
    time = values[:, 3].astype(np.float64, copy=True) * 0.001
    indices = np.arange(len(time), dtype=np.int64)
    valid = np.isfinite(xyz).all(axis=1) & np.isfinite(time)
    for array in (xyz, time, indices, valid):
        array.flags.writeable = False
    return Track(
        raw.source_file, raw.block_id, raw.track_id, raw.cell_index, raw.cell_subscripts,
        xyz, time, indices, valid, time_reference="unknown", original_dtype=str(values.dtype),
        original_shape=raw.original_shape,
        processing_records=("columns_zxy_to_xyz", "mm_preserved", "ms_to_s_float64",
                            "time_zero_preserved", "rows_preserved"),
    )

