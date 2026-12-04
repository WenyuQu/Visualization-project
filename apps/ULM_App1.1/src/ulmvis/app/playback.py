"""Monotonic wall-time navigation over immutable cached scientific timestamps."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class PlaybackStatus:
    """Logical target and actual displayed frame are explicitly independent.

    Every time is original data seconds, except the controller's private wall
    anchors. ``buffering`` means that the displayed index differs from the
    current target; it does not relabel an older scientific frame. A request
    generation lets the UI discard asynchronous results from a superseded seek
    or target. No status field changes scientific positions, IDs or attributes.
    """

    is_playing: bool
    multiplier: float
    effective_data_rate: float
    requested_data_time_s: float
    requested_frame_index: int
    target_frame_time_s: float
    displayed_frame_index: int | None
    actual_displayed_data_time_s: float | None
    request_generation: int
    buffering: bool
    at_end: bool


def _finite_number(value: object, name: str) -> float:
    """Refuse boolean/string/nonfinite controls rather than inventing a clock."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f'{name} must be finite numeric')
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f'{name} must be finite numeric')
    return number


class PlaybackController:
    """Play/pause/seek cached frames using base data seconds per wall second.

    The cache time array is independently copied read-only and never rebased.
    Playback maps wall time to a continuous requested data time, then selects
    the nearest available frame without interpolating any scientific array.
    Exact distance ties choose the earlier frame. The available cache endpoint
    governs automatic pause; a configured later offline end is not invented.

    ``pause`` freezes logical requested time. A GUI that promises to freeze the
    currently visible frame should pause then seek to its actual displayed data
    time, cancelling any pending later target. ``status_snapshot`` and
    ``mark_displayed`` never read/advance the clock: a finished frame request
    therefore is not rejected merely because wall time elapsed during IO.
    This class owns no Qt, VTK, files, particle simulation or rendering FPS.
    """

    def __init__(self, data_times_s: Sequence[float] | NDArray, *, base_data_rate: float,
                 multiplier: float = 1., min_multiplier: float = .25,
                 max_multiplier: float = 4., monotonic: Callable[[], float] = perf_counter) -> None:
        raw = np.asarray(data_times_s)
        if raw.ndim != 1 or not len(raw) or raw.dtype.kind not in 'fiu':
            raise ValueError('data_times_s must be a nonempty numeric (N,) array')
        times = np.array(raw, dtype=np.float64, copy=True)
        if not np.isfinite(times).all() or not np.all(times[1:] > times[:-1]):
            raise ValueError('data_times_s must be finite and strictly increasing original seconds')
        self._base_data_rate = _finite_number(base_data_rate, 'base_data_rate')
        low, high = _finite_number(min_multiplier, 'min_multiplier'), _finite_number(max_multiplier, 'max_multiplier')
        value = _finite_number(multiplier, 'multiplier')
        if self._base_data_rate <= 0:
            raise ValueError('base_data_rate must be positive data seconds per wall second')
        if not .25 <= low <= value <= high <= 4.:
            raise ValueError('multiplier range must lie within [0.25,4] and contain its initial value')
        if not callable(monotonic):
            raise ValueError('monotonic must be a wall-clock callable')
        times.flags.writeable = False
        self._times = times
        self._min_multiplier, self._max_multiplier = low, high
        self._multiplier, self._monotonic = value, monotonic
        self._last_wall_time_s: float | None = None
        self._anchor_wall_s = self._read_now(None)
        self._anchor_data_s = float(times[0])
        self._requested_data_s = self._anchor_data_s
        self._requested_index = 0
        self._displayed_index: int | None = None
        self._generation = 0
        self._is_playing = False

    @property
    def data_times_s(self) -> NDArray[np.float64]:
        """Read-only independently owned (N,) cache timestamps in original seconds."""
        return self._times

    @property
    def base_data_rate(self) -> float:
        """Original data seconds per wall second at multiplier 1; unrelated to FPS."""
        return self._base_data_rate

    def _read_now(self, now: float | None) -> float:
        wall = _finite_number(self._monotonic() if now is None else now, 'monotonic wall time')
        if self._last_wall_time_s is not None and wall < self._last_wall_time_s:
            raise ValueError('monotonic wall time must not move backwards')
        self._last_wall_time_s = wall
        return wall

    def nearest_frame_index(self, data_time_s: float) -> int:
        """Nearest cached timestamp, inclusive endpoints; exact ties select earlier."""
        target = _finite_number(data_time_s, 'data_time_s')
        right = int(np.searchsorted(self._times, target, side='left'))
        if right == 0:
            return 0
        if right == len(self._times):
            return len(self._times)-1
        left = right-1
        midpoint = .5*float(self._times[left])+.5*float(self._times[right])
        return left if target <= midpoint else right

    def _set_target(self, requested_time: float, *, force_generation: bool = False) -> None:
        current = min(max(float(requested_time), float(self._times[0])), float(self._times[-1]))
        index = self.nearest_frame_index(current)
        if index != self._requested_index or force_generation:
            self._generation += 1
        self._requested_data_s, self._requested_index = current, index

    def _advance(self, wall: float) -> None:
        if self._is_playing:
            requested = self._anchor_data_s + self._base_data_rate*self._multiplier*(wall-self._anchor_wall_s)
            self._set_target(requested)
            if self._requested_data_s >= float(self._times[-1]):
                self._is_playing = False
                self._anchor_data_s, self._anchor_wall_s = self._requested_data_s, wall

    def status_snapshot(self) -> PlaybackStatus:
        """Read cached navigation state without polling or advancing wall time."""
        displayed = float(self._times[self._displayed_index]) if self._displayed_index is not None else None
        return PlaybackStatus(self._is_playing, self._multiplier, self._base_data_rate*self._multiplier,
            self._requested_data_s, self._requested_index, float(self._times[self._requested_index]),
            self._displayed_index, displayed, self._generation,
            self._displayed_index != self._requested_index, self._requested_data_s >= float(self._times[-1]))

    def tick(self, now: float | None = None) -> PlaybackStatus:
        """Advance logical time once; the GUI may skip intermediate display indices."""
        self._advance(self._read_now(now))
        return self.status_snapshot()

    def play(self, now: float | None = None) -> PlaybackStatus:
        """Resume the current logical time; the last cache frame never auto-loops."""
        wall = self._read_now(now)
        self._advance(wall)
        self._anchor_data_s, self._anchor_wall_s = self._requested_data_s, wall
        self._is_playing = self._requested_data_s < float(self._times[-1])
        return self.status_snapshot()

    def pause(self, now: float | None = None) -> PlaybackStatus:
        """Freeze logical requested time; the GUI may additionally pin visible time."""
        wall = self._read_now(now)
        self._advance(wall)
        self._is_playing = False
        self._anchor_data_s, self._anchor_wall_s = self._requested_data_s, wall
        return self.status_snapshot()

    def set_multiplier(self, multiplier: float, now: float | None = None) -> PlaybackStatus:
        """Change rate continuously by settling the old rate before re-anchoring."""
        value = _finite_number(multiplier, 'multiplier')
        if not self._min_multiplier <= value <= self._max_multiplier:
            raise ValueError(f'multiplier must lie within [{self._min_multiplier},{self._max_multiplier}]')
        wall = self._read_now(now)
        self._advance(wall)
        self._anchor_data_s, self._anchor_wall_s = self._requested_data_s, wall
        self._multiplier = value
        return self.status_snapshot()

    def seek(self, data_time_s: float, now: float | None = None) -> PlaybackStatus:
        """Snap forward/backward to a real cached timestamp, cancelling old requests."""
        index = self.nearest_frame_index(data_time_s)
        wall = self._read_now(now)
        self._set_target(float(self._times[index]), force_generation=True)
        self._anchor_data_s, self._anchor_wall_s = self._requested_data_s, wall
        if self._requested_data_s >= float(self._times[-1]):
            self._is_playing = False
        return self.status_snapshot()

    def mark_displayed(self, frame_index: int, request_generation: int) -> bool:
        """Accept only the last requested target/generation, without a fresh tick.

        False signals a stale asynchronous result; the provider can keep it in
        LRU but the GUI must retain the previously displayed scientific frame.
        Validation failures raise instead of claiming a missing/wrong frame.
        """
        for name, value in (('frame_index',frame_index), ('request_generation',request_generation)):
            if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<0:
                raise ValueError(f'{name} must be a nonnegative integer')
        if not 0 <= frame_index < len(self._times):
            raise IndexError('Displayed frame index lies outside the scientific cache')
        if frame_index != self._requested_index or request_generation != self._generation:
            return False
        self._displayed_index = int(frame_index)
        return True
