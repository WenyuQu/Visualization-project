"""Select persistent particle IDs from the existing motion without changing it (ported unchanged)."""
from __future__ import annotations

import numpy as np

SOURCE_BUBBLE_COUNT = 500_000
POINT_FIELDS = frozenset({
    'ids', 'edge', 'xyz', 'speed', 'display_rgb', 'display_radius',
    'section_speed_mm_s', 'position', 'rho', 'theta',
    'cohort', 'local_simulation_id', 'houdini_ids',
})


def validate_count(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError('Bubble count (--count) must be an integer between 1 and 500000')
    if not 1 <= value <= SOURCE_BUBBLE_COUNT:
        raise ValueError('Bubble count (--count) must be between 1 and 500000; a larger count needs a new animation cache')
    return int(value)


def particle_mask(ids: np.ndarray, target: int) -> np.ndarray:
    """Fixed 64-bit ID hash: the same particle is selected throughout its life."""
    target = validate_count(target)
    if target == SOURCE_BUBBLE_COUNT:
        return np.ones(len(ids), dtype=bool)
    x = np.asarray(ids, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    threshold = np.uint64((target * (1 << 64)) // SOURCE_BUBBLE_COUNT)
    return x < threshold


class SelectedState:
    """Keep global vessel parameters intact and slice every per-particle field alike."""
    def __init__(self, source, mask: np.ndarray):
        self._source = source
        self._indices = np.flatnonzero(mask)
        self._frame = None
        self._point_values = {}

    def __getattr__(self, name):
        value = getattr(self._source, name)
        if name in POINT_FIELDS:
            if name not in self._point_values:
                self._point_values[name] = value[self._indices]
            return self._point_values[name]
        return value

    def frame(self):
        if self._frame is None:
            self._frame = tuple(None if value is None else value[self._indices]
                                for value in self._source.frame())
        return self._frame


def select_state(source, target: int):
    target = validate_count(target)
    if target == SOURCE_BUBBLE_COUNT:
        return source
    return SelectedState(source, particle_mask(source.ids, target))


class CountSampler:
    def __init__(self, source, target: int):
        self.source = source
        self.target_count = validate_count(target)
        self.model = source.model
        self.meta = {
            **source.meta,
            'target_count': self.target_count,
            'source_target_count': SOURCE_BUBBLE_COUNT,
            'count_control': 'Expected display count; persistent per-ID nested subset',
            'motion_and_colors_modified': False,
            'physical_concentration_modified': False,
        }

    def sample(self, time_s):
        return select_state(self.source.sample(time_s), self.target_count)

