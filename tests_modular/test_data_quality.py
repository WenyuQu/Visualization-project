"""Verify physical units, source clocks, row preservation, and continuity QC."""

import numpy as np
import pytest

from ulmvis.data.models import RawTrack
from ulmvis.data.mat_reader import parse_cells
from ulmvis.data.normalize import normalize_track
from ulmvis.data.quality import validate_track


def raw(values, *, identity="source_a.mat"):
    values = np.asarray(values, dtype=np.float64).reshape((-1, 4))
    return RawTrack(identity, identity, f"{identity}::1", 1, (1, 1), values, values.shape)


def test_known_coordinate_and_time_conversion():
    original = raw([[7, -2, 3, 100], [8, -4, 5, 102]])
    track = normalize_track(original)
    np.testing.assert_array_equal(track.xyz_mm, [[-2, 3, 7], [-4, 5, 8]])
    np.testing.assert_allclose(track.time_s, [.100, .102], rtol=0, atol=1e-15)
    np.testing.assert_array_equal(track.source_sample_indices, [0, 1])
    assert track.time_reference == "unknown"
    assert track.time_s[0] != 0


def test_input_not_mutated_and_precision_preserved(cells, source):
    original = cells[0, 0].copy()
    loaded = parse_cells(cells, source, max_tracks=1, max_points=10, strategy="first", seed=0)
    track = normalize_track(loaded.tracks[0])
    track, _ = validate_track(track, max_time_gap_s=.010)
    np.testing.assert_array_equal(cells[0, 0], original)
    assert cells[0, 0].flags.writeable
    assert track.xyz_mm.dtype == np.float32
    assert track.time_s.dtype == np.float64
    assert not np.shares_memory(track.xyz_mm, cells[0, 0])
    assert not np.shares_memory(track.time_s, cells[0, 0])
    assert not track.xyz_mm.flags.writeable
    assert not track.valid_edges.flags.writeable


def test_empty_and_singleton_retained():
    for values, expected in (([], "empty"), ([[1, 2, 3, 20]], "singleton")):
        track, quality = validate_track(normalize_track(raw(values)), max_time_gap_s=.010)
        assert getattr(quality, expected)
        assert track.valid_edges.shape == (0,)
        assert track.xyz_mm.shape == (len(values), 3)


def test_nan_inf_preserved_and_never_bridged():
    original = raw([[1, 2, 3, 0], [np.nan, 2, 3, 2], [1, 2, 3, 4],
                    [1, 2, np.inf, 6], [1, 2, 3, 8], [1, 2, 3, np.nan]])
    track, quality = validate_track(normalize_track(original), max_time_gap_s=.010)
    assert len(track.time_s) == 6
    np.testing.assert_array_equal(track.valid_samples, [True, False, True, False, True, False])
    assert not track.valid_edges.any()
    assert quality.nonfinite_rows == 3
    assert quality.nan_values == 2 and quality.inf_values == 1
    assert np.isnan(original.values[1, 0]) and np.isinf(original.values[3, 2])


def test_duplicate_reverse_and_gap_are_flagged_without_sorting():
    original = raw([[1, 2, 3, t] for t in [0, 2, 2, 1, 30, 32]])
    track, quality = validate_track(normalize_track(original), max_time_gap_s=.010)
    np.testing.assert_allclose(track.time_s, np.array([0, 2, 2, 1, 30, 32]) / 1000)
    np.testing.assert_array_equal(track.valid_edges, [True, False, False, False, True])
    assert quality.duplicate_time_edges == quality.reversed_time_edges == quality.gap_edges == 1
    assert quality.invalid_edges == 3


def test_same_position_different_time_not_removed():
    track, quality = validate_track(normalize_track(raw([[1, 2, 3, 20], [1, 2, 3, 22]])),
                                    max_time_gap_s=.010)
    assert quality.samples == 2
    assert track.valid_edges.tolist() == [True]


def test_nonadjacent_repeated_time_is_reported_without_repair():
    original = raw([[1, 2, 3, t] for t in [0, 2, 1, 2]])
    track, quality = validate_track(normalize_track(original), max_time_gap_s=.010)
    assert quality.duplicate_time_edges == 0
    assert quality.repeated_time_samples_extra == 1
    assert quality.reversed_time_edges == 1
    assert not quality.strictly_increasing_time
    np.testing.assert_allclose(track.time_s, [0, .002, .001, .002])


def test_distinct_blocks_never_shift_or_synchronize_times():
    a = normalize_track(raw([[1, 2, 3, 100], [2, 3, 4, 102]], identity="a/tracks_001.mat"))
    b = normalize_track(raw([[10, 20, 30, 500], [11, 21, 31, 502]], identity="b/tracks_001.mat"))
    assert a.block_id != b.block_id and a.track_id != b.track_id
    assert a.time_s[0] == .100 and b.time_s[0] == .500
    assert a.time_reference == b.time_reference == "unknown"
    np.testing.assert_array_equal(b.xyz_mm[0], [20, 30, 10])


@pytest.mark.parametrize("threshold", [0, -1, np.nan, np.inf])
def test_invalid_gap_threshold_rejected(threshold):
    with pytest.raises(ValueError, match="finite and positive"):
        validate_track(normalize_track(raw([])), max_time_gap_s=threshold)

