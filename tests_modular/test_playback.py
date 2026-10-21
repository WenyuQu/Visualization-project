"""Viewer wall-time controls preserve scientific cache timestamps, without Qt."""

from dataclasses import FrozenInstanceError
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from ulmvis.app.playback import PlaybackController


class FakeMonotonic:
    """An explicit wall clock avoids sleeps and timer/GPU-dependent assertions."""

    def __init__(self, time=0.):
        self.time=float(time)
        self.calls=0

    def __call__(self):
        self.calls+=1
        return self.time


def make_controller(times=(0.,.1,.2,.4,1.), *, rate=.05, **options):
    clock=FakeMonotonic()
    return PlaybackController(times,base_data_rate=rate,monotonic=clock,**options),clock


@pytest.mark.parametrize('times', [[], [[0.,1.]], [0.,0.], [1.,0.], [0.,np.nan],
                                   [0.,np.inf], [True,False], ['0.','1.'], [0.,1+2j]])
def test_invalid_cache_timestamps_fail_instead_of_fabricating_frames(times):
    with pytest.raises(ValueError,match='data_times_s'):
        make_controller(times)


@pytest.mark.parametrize('options', [{'rate':0.}, {'rate':-1.}, {'rate':True}, {'rate':np.nan},
    {'multiplier':.1}, {'multiplier':5.}, {'multiplier':True}, {'multiplier':np.inf},
    {'min_multiplier':.1}, {'max_multiplier':5.}, {'min_multiplier':2.},
    {'max_multiplier':.5}])
def test_invalid_rate_and_multiplier_controls_fail_fast(options):
    with pytest.raises(ValueError):
        make_controller(**options)


def test_timestamps_preserve_origin_and_are_independent_readonly():
    times=np.array([-.005,.01,.03,.09])
    original=times.copy()
    controller,clock=make_controller(times)
    times[:]=9.
    np.testing.assert_array_equal(controller.data_times_s,original)
    assert not controller.data_times_s.flags.writeable
    initial=controller.status_snapshot()
    assert initial.requested_data_time_s==-.005 and initial.target_frame_time_s==-.005
    assert initial.actual_displayed_data_time_s is None and initial.buffering
    with pytest.raises(FrozenInstanceError):
        initial.is_playing=True


@pytest.mark.parametrize('multiplier,expected',[(.5,.05),(1.,.1),(2.,.2),(4.,.4)])
def test_wall_time_progression_scales_data_rate_not_rendering_fps(multiplier,expected):
    controller,clock=make_controller(multiplier=multiplier)
    controller.play()
    clock.time=2.
    status=controller.tick()
    assert status.requested_data_time_s==pytest.approx(expected)
    assert status.effective_data_rate==pytest.approx(.05*multiplier)
    assert status.multiplier==multiplier


def test_pause_and_resume_preserve_logical_time_without_a_wall_gap_jump():
    controller,clock=make_controller()
    controller.play()
    clock.time=2.
    paused=controller.pause()
    assert paused.requested_data_time_s==.1 and not paused.is_playing
    clock.time=20.
    assert controller.tick().requested_data_time_s==.1
    controller.play()
    clock.time=22.
    assert controller.tick().requested_data_time_s==.2


def test_speed_changes_preserve_continuous_time_and_apply_only_after_anchor():
    controller,clock=make_controller()
    controller.play()
    clock.time=2.
    changed=controller.set_multiplier(2.)
    assert changed.requested_data_time_s==.1
    clock.time=3.
    assert controller.tick().requested_data_time_s==.2
    changed=controller.set_multiplier(.5)
    assert changed.requested_data_time_s==.2
    clock.time=7.
    assert controller.tick().requested_data_time_s==pytest.approx(.3)


def test_paused_multiplier_change_never_advances_data_time():
    controller,clock=make_controller()
    controller.seek(.2)
    clock.time=90.
    status=controller.set_multiplier(4.)
    assert status.requested_data_time_s==.2 and not status.is_playing
    controller.play()
    clock.time=91.
    assert controller.tick().requested_data_time_s==pytest.approx(.4)


def test_irregular_cache_queries_are_nearest_and_ties_choose_earlier():
    controller,_=make_controller((0.,2.,5.,9.))
    for requested,index in ((-100.,0),(0.,0),(1.,0),(1.1,1),(2.,1),(3.5,1),(3.6,2),(100.,3)):
        assert controller.nearest_frame_index(requested)==index
    state=controller.seek(3.6)
    assert state.requested_frame_index==2
    assert state.requested_data_time_s==state.target_frame_time_s==5.


def test_actual_d6_grid_midpoints_match_provider_earlier_tie_rule():
    # Recorded D6 clock contract: 245 saved frames, preserving the -5 ms origin.
    times=np.array([-.005+.05*(index/30) for index in range(245)])
    controller,_=make_controller(times)
    for left in range(len(times)-1):
        midpoint=.5*times[left]+.5*times[left+1]
        assert controller.nearest_frame_index(midpoint)==left
        assert controller.nearest_frame_index(np.nextafter(midpoint,-np.inf))==left
        assert controller.nearest_frame_index(np.nextafter(midpoint,np.inf))==left+1


def test_backward_seek_restores_fixed_cache_indices_without_a_new_particle_state():
    controller,clock=make_controller()
    for time,index in ((.4,3),(.1,1),(.2,2),(.1,1)):
        state=controller.seek(time)
        assert controller.mark_displayed(index,state.request_generation)
        assert controller.status_snapshot().actual_displayed_data_time_s==time
    assert not controller.status_snapshot().is_playing
    controller.play()
    clock.time=2.
    assert controller.tick().requested_data_time_s==.2


def test_seek_while_playing_anchors_new_time_and_keeps_play_state_until_endpoint():
    controller,clock=make_controller()
    controller.play()
    clock.time=2.
    state=controller.seek(.4)
    assert state.is_playing and state.requested_data_time_s==.4
    clock.time=4.
    assert controller.tick().requested_data_time_s==.5
    assert not controller.seek(100.).is_playing


def test_buffering_retains_actual_displayed_time_and_rejects_stale_completions():
    controller,clock=make_controller()
    first=controller.status_snapshot()
    assert controller.mark_displayed(0,first.request_generation)
    controller.play()
    clock.time=2.
    waiting=controller.tick()
    assert waiting.requested_frame_index==1 and waiting.buffering
    assert waiting.actual_displayed_data_time_s==0.
    stale_generation=waiting.request_generation
    changed=controller.seek(.4)
    assert not controller.mark_displayed(1,stale_generation)
    assert controller.status_snapshot().actual_displayed_data_time_s==0.
    assert controller.mark_displayed(3,changed.request_generation)
    shown=controller.status_snapshot()
    assert not shown.buffering and shown.actual_displayed_data_time_s==.4


def test_finished_frame_acceptance_never_polls_wall_clock_or_starves_loading():
    controller,clock=make_controller()
    controller.play()
    clock.time=2.
    target=controller.tick()
    calls=clock.calls
    clock.time=12.
    assert controller.mark_displayed(1,target.request_generation)
    snapshot=controller.status_snapshot()
    assert clock.calls==calls
    assert snapshot.requested_data_time_s==.1 and snapshot.actual_displayed_data_time_s==.1
    assert not snapshot.buffering
    later=controller.tick()
    assert later.requested_data_time_s==pytest.approx(.6) and later.buffering


def test_cached_same_target_ticks_do_not_cancel_an_inflight_read():
    controller,clock=make_controller()
    controller.play()
    clock.time=.01
    one=controller.tick()
    clock.time=.02
    two=controller.tick()
    assert one.requested_frame_index==two.requested_frame_index==0
    assert one.request_generation==two.request_generation
    assert controller.mark_displayed(0,one.request_generation)


def test_tick_cadence_changes_neither_requested_data_time_nor_cache_identity():
    # 30/120Hz UI scheduling is deliberately absent from the scientific clock.
    slow,_=make_controller()
    fast,_=make_controller()
    slow.play(now=0.)
    fast.play(now=0.)
    once=slow.tick(now=2.)
    for wall in np.linspace(0.,2.,121):
        many=fast.tick(now=float(wall))
    assert once.requested_data_time_s==many.requested_data_time_s==.1
    assert once.requested_frame_index==many.requested_frame_index==1


def test_fast_playback_skips_display_indices_without_interpolating_timestamps():
    times=np.array([.05*(index/30) for index in range(25)])
    controller,_=make_controller(times,multiplier=4.)
    controller.play(now=0.)
    status=controller.tick(now=.05)
    assert status.requested_frame_index==6  # indices1..5 may be skipped on screen
    assert status.target_frame_time_s==times[6]
    assert controller.mark_displayed(6,status.request_generation)
    assert controller.status_snapshot().actual_displayed_data_time_s==times[6]


def test_seek_same_index_cancels_pending_request_and_pause_gui_can_pin_visible_frame():
    controller,clock=make_controller()
    initial=controller.status_snapshot()
    controller.mark_displayed(0,initial.request_generation)
    controller.play()
    clock.time=2.
    pending=controller.tick()
    controller.pause()
    visible=controller.status_snapshot().actual_displayed_data_time_s
    pinned=controller.seek(visible)
    assert not pinned.is_playing and pinned.requested_frame_index==0
    assert pinned.request_generation>pending.request_generation
    assert not controller.mark_displayed(1,pending.request_generation)
    clock.time=20.
    assert controller.tick().requested_data_time_s==0.


def test_end_autopause_uses_last_available_time_and_never_extrapolates_or_loops():
    times=np.array([-.005+.05*(index/30) for index in range(245)])
    controller,clock=make_controller(times)
    controller.play()
    clock.time=99.
    end=controller.tick()
    assert not end.is_playing and end.at_end and end.buffering
    assert end.requested_frame_index==244
    assert end.requested_data_time_s==times[-1] < .403
    assert controller.mark_displayed(244,end.request_generation)
    clock.time=100.
    assert not controller.play().is_playing
    assert controller.tick().requested_data_time_s==times[-1]
    assert controller.seek(times[61]).requested_frame_index==61
    assert controller.play().is_playing


def test_single_frame_is_legal_and_never_plays_a_fake_interval():
    controller,clock=make_controller((.123,))
    state=controller.play()
    assert state.at_end and not state.is_playing
    clock.time=5.
    assert controller.tick().requested_data_time_s==.123
    assert controller.seek(-1.).requested_frame_index==0


@pytest.mark.parametrize('value',[True,'2',0.,.1,4.1,np.nan,np.inf])
def test_invalid_multiplier_updates_do_not_change_state(value):
    controller,_=make_controller()
    initial=controller.status_snapshot()
    with pytest.raises(ValueError,match='multiplier'):
        controller.set_multiplier(value)
    assert controller.status_snapshot()==initial


@pytest.mark.parametrize('method,args', [('tick',{'now':-1.}), ('play',{'now':np.nan}),
                                      ('pause',{'now':True}), ('seek',{'data_time_s':'1'})])
def test_invalid_or_backwards_wall_clock_is_explicit(method,args):
    controller,_=make_controller()
    with pytest.raises(ValueError):
        getattr(controller,method)(**args)


@pytest.mark.parametrize('index,generation,error', [(-1,0,ValueError),(99,0,IndexError),
                                                  (0,-1,ValueError),(True,0,ValueError),(0,True,ValueError)])
def test_invalid_displayed_identity_never_labels_a_wrong_frame(index,generation,error):
    controller,_=make_controller()
    with pytest.raises(error):
        controller.mark_displayed(index,generation)


def test_controller_import_does_not_load_qt_pyvista_or_vtk():
    source=("import sys; from ulmvis.app.playback import PlaybackController; "
            "assert not any(n.startswith(('PySide6','pyvista','vtkmodules','qtpy')) for n in sys.modules)")
    run=subprocess.run([sys.executable,'-c',source],cwd=Path(__file__).resolve().parents[2],
                       capture_output=True,text=True,timeout=15)
    assert run.returncode==0,run.stderr
