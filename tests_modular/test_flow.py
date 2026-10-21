"""Geometry, speed, instance lifetimes and display-budget correctness."""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

from ulmvis.flow.paths import pack_paths
from ulmvis.flow.selection import allocate, spatial_order
from ulmvis.flow.simulation import FlowSchedule
from ulmvis.app.config import preset
from ulmvis.common.io import contained_path
from ulmvis.data.models import Track
from ulmvis.data.quality import validate_track
from ulmvis.analysis.segments import split_valid_segments


def bank_for(xyz, times=None):
    xyz = np.asarray(xyz, float)
    if times is None:
        times = np.arange(len(xyz), dtype=float)
    return pack_paths([(xyz, np.asarray(times, float), np.arange(len(xyz)), 1)])


@pytest.mark.parametrize("xyz", [
    [[0, 0, 0], [1, 0, 0], [2, 0, 0]],
    [[0, 0, 0], [1, 0, 0], [1, 1, 0]],
    [[2, 0, 0], [1, 0, 0], [0, 0, 0]],
    [[0, 0, 0], [0, 0, 0], [1, 0, 0]],
    [[0, 0, 0], [1, 0, 0], [1, 0, 0]],
    [[0, 0, 0], [1e-9, 0, 0]],
])
def test_vertices_and_dense_samples_stay_on_original_edges(xyz):
    bank = bank_for(xyz)
    arc = np.linspace(0, bank.length_mm[0], 101)
    pos, tangent, edge = bank.evaluate(np.zeros(len(arc), np.int64), arc)
    a, b = bank.xyz_mm[edge], bank.xyz_mm[edge+1]
    d = b-a
    fraction = np.sum((pos-a)*d, axis=1)/np.sum(d*d, axis=1)
    np.testing.assert_allclose(pos, a+fraction[:, None]*d, atol=1e-15)
    assert np.all(fraction >= -1e-14) and np.all(fraction <= 1+1e-14)
    np.testing.assert_allclose(np.linalg.norm(tangent, axis=1), 1)
    np.testing.assert_allclose(bank.evaluate(np.zeros(len(xyz), int), bank.vertex_s_mm)[0], xyz, atol=1e-15)


@pytest.mark.parametrize("arc", [-1e-8, 1.00000001, float("nan"), float("inf")])
def test_out_of_support_rejected(arc):
    bank = bank_for([[0, 0, 0], [1, 0, 0]])
    with pytest.raises(ValueError):
        bank.evaluate(np.array([0]), np.array([arc]))


def test_mean_speed_uses_arc_and_all_original_elapsed_time():
    bank = bank_for([[0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 1, 0]], [2, 2.2, 2.7, 3])
    assert bank.length_mm[0] == 2
    assert bank.duration_data_s[0] == 1
    assert bank.V_total_representative[0] == 2
    assert bank.source_rows.tolist() == [0, 1, 2, 3]
    np.testing.assert_allclose(bank.V_total_measured, [5, 2.5, 5/3, 10/3])


def test_parallel_and_reverse_paths_never_exchange():
    xyz = np.array([[0, 0, 0], [1, 0, 0]], float)
    bank = pack_paths([(xyz, np.array([0., 1.]), np.arange(2), 1),
                       (xyz[::-1]+[0, .001, 0], np.array([0., 1.]), np.arange(2), 2)])
    schedule = FlowSchedule(bank, np.array([0, 1]), np.array([.1, .1]))
    for t in np.linspace(0, 10, 77):
        f = schedule.frame(t)
        np.testing.assert_allclose(f.positions_mm[:, 1], [0, .001])
        np.testing.assert_allclose(f.positions_mm[:, 0].sum(), 1)
        np.testing.assert_allclose(f.tangents[:, 0], [1, -1])


def test_arc_speed_through_corner_not_chord():
    bank = bank_for([[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    schedule = FlowSchedule(bank, np.array([0]), np.array([.8]))
    a, b = schedule.frame(0), schedule.frame(.4)
    np.testing.assert_allclose((b.arc_mm-a.arc_mm)/.4, bank.V_total_representative)
    assert np.linalg.norm(b.positions_mm-a.positions_mm)/.4 < bank.V_total_representative[0]


def test_all_interframe_cycles_logged_and_new_ids():
    bank = bank_for([[0, 0, 0], [.1, 0, 0]], [0, .001])
    schedule = FlowSchedule(bank, np.array([0, 0]), np.array([.0001, .0006]))
    a, b = schedule.frame(0), schedule.frame(.0055)
    slot, generation, time = schedule.events_between(a, b)
    assert len(slot) == 11
    assert len(np.unique(generation*2+slot)) == 11
    assert np.all((time > 0) & (time <= .0055))
    assert not set(a.instance_ids) & set(b.instance_ids)


def test_rebirth_tail_only_current_instance():
    bank = bank_for([[0, 0, 0], [1, 0, 0]])
    schedule = FlowSchedule(bank, np.array([0]), np.array([.999]))
    old, new = schedule.frame(0), schedule.frame(.002)
    tails, paths, alpha = schedule.tails(new, fraction=.2, samples=5)
    assert old.instance_ids[0] != new.instance_ids[0]
    assert np.all(tails[:, 0] >= 0) and np.all(tails[:, 0] <= new.positions_mm[0, 0])
    assert tails[:, 0].max() < .002
    assert np.all(paths == 0)
    assert np.all(alpha <= new.opacity[0])


def test_reproducibility_seek_and_playback_scale():
    bank = bank_for([[0, 0, 0], [1, 0, 0]])
    schedule = FlowSchedule(bank, np.array([0]), np.array([.123]))
    first = schedule.frame(.2)
    schedule.frame(100)
    again = schedule.frame(.2)
    np.testing.assert_array_equal(first.positions_mm, again.positions_mm)
    np.testing.assert_array_equal(first.instance_ids, again.instance_ids)
    slow, fast = schedule.frame(.01*2), schedule.frame(.04*2)
    np.testing.assert_array_equal(slow.representative_speed_mm_s, fast.representative_speed_mm_s)
    np.testing.assert_allclose(fast.arc_mm-slow.arc_mm, bank.V_total_representative*.06)


def test_gap_reversal_invalid_source_rows_are_not_joined():
    xyz = np.c_[np.arange(6)*.01, np.zeros((6, 2))]
    times = np.array([0, .001, .002, .1, .101, .102])
    track = Track("a", "block1", "a::1", 1, (1,), xyz, times, np.arange(6), np.ones(6, bool))
    checked, _ = validate_track(track, max_time_gap_s=.01)
    prepared = split_valid_segments(checked)
    assert [(s.start, s.stop) for s in prepared.segments] == [(0, 3), (3, 6)]
    parts = [(xyz[s.start:s.stop], times[s.start:s.stop], np.arange(s.start, s.stop), 1) for s in prepared.segments]
    bank = pack_paths(parts)
    assert bank.edge_left.tolist() == [0, 1, 3, 4]
    bad = replace(track, time_s=np.array([0, .001, .002, 0, .001, .002]))
    checked, _ = validate_track(bad, max_time_gap_s=.01)
    assert split_valid_segments(checked).rejected_reason == "overlapping_valid_time_segments"


@pytest.mark.parametrize("xyz,times,rows", [
    ([[0, 0, 0], [0, 0, 0]], [0, 1], [0, 1]),
    ([[0, 0, 0], [1, 0, 0]], [1, 0], [0, 1]),
    ([[0, 0, 0], [1, 0, 0]], [0, 1], [0, 2]),
    ([[0, 0, 0], [float("nan"), 0, 0]], [0, 1], [0, 1]),
])
def test_unreliable_or_stationary_paths_rejected(xyz, times, rows):
    with pytest.raises(ValueError):
        pack_paths([(np.array(xyz), np.array(times), np.array(rows), 1)])


def test_sparse_cells_receive_budget_and_seed_is_repeatable():
    xyz = np.r_[np.zeros((100, 3)), [[10, 0, 0], [20, 0, 0]]]
    a = spatial_order(xyz, 1., np.random.default_rng(42))
    b = spatial_order(xyz, 1., np.random.default_rng(42))
    np.testing.assert_array_equal(a, b)
    assert 100 in a[:3] and 101 in a[:3]


def test_stratified_phases_and_path_cap():
    bank = bank_for([[0, 0, 0], [1, 0, 0]])
    config = preset()["flow"]
    config.update(particle_budget=100, max_particles_per_path=4)
    paths, phase = allocate(bank, config)
    assert len(paths) == 4
    assert np.floor(phase*4).tolist() == [0, 1, 2, 3]


def test_root_paths_and_pickle_free_roundtrip(tmp_path):
    bank = bank_for([[0, 0, 0], [1, 0, 0]])
    path = tmp_path/"paths.npz"
    bank.save(path)
    loaded = type(bank).load(path)
    for key in bank.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(bank, key), getattr(loaded, key))
        assert not getattr(loaded, key).flags.writeable
    with pytest.raises(ValueError):
        contained_path(tmp_path, "../outside")


def test_no_global_flicker_with_stratified_equal_duration_paths():
    bank = bank_for([[0, 0, 0], [1, 0, 0]])
    schedule = FlowSchedule(bank, np.zeros(100, int), (np.arange(100)+.5)/100)
    visible = [np.count_nonzero(schedule.frame(t).opacity > .2) for t in np.linspace(0, 20, 501)]
    assert min(visible) >= 96 and max(visible)-min(visible) <= 1


def test_accelerated_arc_search_matches_independent_search_at_ulp_boundaries():
    rng = np.random.default_rng(87)
    xyz = np.cumsum(rng.normal(size=(1007, 3)), axis=0)
    xyz[3] = xyz[2]
    bank = bank_for(xyz)
    knots = np.r_[bank.vertex_s_mm, np.linspace(0, bank.length_mm[0], 65)]
    arcs = np.clip(np.r_[knots, np.nextafter(knots, -np.inf), np.nextafter(knots, np.inf),
                         rng.uniform(0, bank.length_mm[0], 10000)], 0, bank.length_mm[0])
    positions, _, left = bank.evaluate(np.zeros(len(arcs), int), arcs)
    expected = bank.edge_left[np.maximum(0, np.searchsorted(bank.vertex_s_mm[bank.edge_left], arcs, side="right")-1)]
    np.testing.assert_array_equal(left, expected)
    assert not bank.arc_search_brackets.flags.writeable
