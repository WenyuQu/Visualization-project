"""Actual Qt controls, motion-safe depth changes, recovery and camera tests."""
from pathlib import Path
from datetime import datetime,timezone
from uuid import uuid4
from time import perf_counter,sleep
from unittest.mock import patch
import numpy as np
from ulmvis.common.io import write_json
from ulmvis.common.io import frame_hash,array_hash
def invariants(scene,snapshot):
    for name,batch in zip(("structure","detail","head","tail"),scene.batches):
        np.testing.assert_array_equal(batch.mesh["display_rgba"][:,:3],scene.layer_base[name][:,:3])
        np.testing.assert_array_equal(batch.mesh["V_total_representative_raw"],batch.mesh["V_total_representative"])
        assert batch.mesh.n_lines==0 and tuple(batch.actor.scale)==(1,1,1)
    np.testing.assert_array_equal(scene.heads.mesh.points,snapshot.frame.positions_mm[scene.displayed_slot_indices])



def validate(directory:Path,root:Path,output:Path):
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import Qt,QPoint
    from PySide6.QtTest import QTest
    from ulmvis.app.viewer import DepthViewer
    from ulmvis.data.scene_assets import SceneAssets
    app=QApplication.instance() or QApplication([])
    session=output
    def forbidden(*_args,**_kwargs):raise AssertionError("Scientific/source/support work called inside depth viewer")
    def pump(seconds=.15,until=None):
        end=perf_counter()+seconds
        while perf_counter()<end:
            app.processEvents();sleep(.005)
            if until and until():return
        if until:assert until(),"GUI operation timed out"
    with patch("scipy.io.loadmat",side_effect=forbidden),patch("ulmvis.flow.simulation.FlowSchedule.frame",side_effect=forbidden),patch("ulmvis.flow.simulation.FlowSchedule.tails",side_effect=forbidden),patch("ulmvis.flow.paths.PathBank.evaluate",side_effect=forbidden),patch("ulmvis.analysis.support.support_scores",side_effect=forbidden):
        assets=SceneAssets(directory,root=root)
        window=DepthViewer(assets,session=session)
        window.show();pump(1)
        assert window.plotter.isValid() and window.plotter.isVisible()
        window.draw();app.processEvents()
        window.pause()
        initial=frame_hash(window.current.frame)
        xyz_hash=[array_hash(b.mesh.points) for b in window.scene.batches]
        static_mtimes=[b.mesh.GetPoints().GetMTime() for b in window.scene.batches[:2]]
        actor_ids=[b.ids for b in window.scene.batches]
        checks=[]
        try:
            for mode in "ABCD":
                window.mode_box.setCurrentIndex(window.mode_box.findData(mode));pump(.1)
                invariants(window.scene,window.current)
                assert frame_hash(window.current.frame)==initial
                assert [array_hash(b.mesh.points) for b in window.scene.batches]==xyz_hash
                checks.append(window.scene.metadata())
            assert checks[0]['display_coverage']['structure']['full_weight']==window.scene.structure.mesh.n_points
            assert checks[3]['display_coverage']['structure']['full_weight']<checks[0]['display_coverage']['structure']['full_weight']
            window.mode_box.setCurrentIndex(1)
            window.near_spin.setValue(.99);pump(.3,until=lambda:not window.depth_timer.isActive())
            assert window.scene.depth_controller.parameters.near==.1 and window.near_spin.value()==.1
            window.mode_box.setCurrentIndex(2);pump(.1)
            focus_slider=window.depth_widgets["focus"][0]
            for value in range(0,1001,10):focus_slider.setValue(value)
            pump(.5,until=lambda:not window.depth_timer.isActive())
            assert window.scene.depth_controller.parameters.focus==1
            coalescing={"requests":window.control_requests,"updates":window.scene.depth_update_count}
            assert coalescing["updates"]<coalescing["requests"]
            sweeps=[]
            for value in range(0,1001,100):
                focus_slider.setValue(value);pump(.3,until=lambda:not window.depth_timer.isActive())
                sweeps.append({"focus":value/1000,"coverage":dict(window.scene.coverage),"physical":window.scene.depth_controller.physical_window(window.scene.camera_depth)})
            # Genuine Qt key event, not only direct controller calls.
            focus_slider.setFocus();before=focus_slider.value()
            QTest.keyClick(focus_slider,Qt.Key.Key_Left);pump(.3,until=lambda:not window.depth_timer.isActive())
            assert focus_slider.value()<before
            for width in (200,350,500):
                window.depth_widgets["thickness"][0].setValue(width);pump(.3,until=lambda:not window.depth_timer.isActive())
                assert abs(window.scene.depth_controller.parameters.thickness-width/1000)<1e-12
            for alpha in (0,15,30):
                window.background_slider.setValue(alpha);pump(.3,until=lambda:not window.depth_timer.isActive())
                assert abs(window.scene.depth_controller.parameters.background_opacity-alpha/100)<1e-12
            window.depth_widgets["focus"][1].setValue(window.scene.camera_depth.physical(.5));pump(.3,until=lambda:not window.depth_timer.isActive())
            assert abs(window.scene.depth_controller.parameters.focus-.5)<.001
            window.background_slider.setValue(12);window.depth_widgets["thickness"][0].setValue(350);pump(.3,until=lambda:not window.depth_timer.isActive())
            # Small slider motion stays continuous before byte-alpha quantisation.
            weights={k:v.copy() for k,v in window.scene.layer_weights.items()}
            window.queue_parameters(focus=window.scene.depth_controller.parameters.focus+.001);pump(.3,until=lambda:not window.depth_timer.isActive())
            max_weight_change=max(float(np.max(np.abs(window.scene.layer_weights[k]-v),initial=0)) for k,v in weights.items())
            assert max_weight_change<=.026
            before_forward=window.scene.camera_depth.forward.copy()
            window.plotter.camera.azimuth+=28
            pump(.4,until=lambda:not np.allclose(before_forward,window.scene.camera_depth.forward))
            focus_slider.setValue(350);pump(.3,until=lambda:not window.depth_timer.isActive())
            assert [array_hash(b.mesh.points) for b in window.scene.batches]==xyz_hash
            assert [b.mesh.GetPoints().GetMTime() for b in window.scene.batches[:2]]==static_mtimes
            window.enabled_box.setChecked(False);pump(.3,until=lambda:not window.depth_timer.isActive())
            for name,batch in zip(("structure","detail","head","tail"),window.scene.batches):
                np.testing.assert_array_equal(batch.mesh["display_rgba"],window.scene.layer_base[name])
            window.enabled_box.setChecked(True);pump(.3,until=lambda:not window.depth_timer.isActive())
            # Start real cached playback, while slider requests are in flight.
            start=perf_counter();commits=window.commits;events=window.render_events
            window.toggle_play()
            for value in (250,350,450,550,650,750,650,550):
                focus_slider.setValue(value);pump(.18)
            window.pause();pump(.15)
            playing={"wall_s":perf_counter()-start,"commits":window.commits-commits,"render_events":window.render_events-events,"viewport_size":list(window.plotter.window_size)}
            assert playing["commits"]>3
            paused=window.current_index;pump(.2);assert window.current_index==paused
            invariants(window.scene,window.current)
            assert frame_hash(window.current.frame)==window.cache.records[window.current_index]["science"]
            window.camera_preset("Reset")
            window.grab().save(str(session/"viewer_global.png"))
            # Auxiliary controls remain optional and use world coordinates.
            for name in ("Front","Side","Top","Reset"):
                window.camera_preset(name);pump(.1)
            window.perspective_box.setChecked(True);pump(.1)
            assert not window.scene.camera_depth.parallel_projection
            assert window.scene.camera_depth.clipping_mm[0]>0
            window.perspective_box.setChecked(False);pump(.1)
            window.view_box.setCurrentIndex(1);pump(.2)
            for mode in "ABCD":
                window.mode_box.setCurrentIndex(window.mode_box.findData(mode));pump(.1);invariants(window.scene,window.current)
            window.mode_box.setCurrentIndex(3)
            window.context_spin.setValue(.05);pump(.3,until=lambda:not window.depth_timer.isActive())
            window.toggle_aid("axes",True);window.toggle_aid("roi",True);window.toggle_aid("box",True)
            window.draw();pump(.1);window.grab().save(str(session/"viewer_closeup.png"))
            window.focus_roi();pump(.15)
            assert [b.ids for b in window.scene.batches]==actor_ids
            window.seek_index(448);pump(3,until=lambda:window.current_index==448)
            window.controller.set_multiplier(4.);window.toggle_play();pump(3,until=lambda:window.current_index==449)
            pump(.15);assert not window.controller.status_snapshot().is_playing
            assert not window.last_error and window.cache.statistics()["frames"]<=2
            result={"passed":True,"all_modes":checks,"slab_sweep":sweeps,"coalescing":coalescing,
                "slider_latency_samples":window.control_latencies,"camera_update_samples_ms":window.camera_latencies,
                "small_focus_step_max_factor_change":max_weight_change,"playback_with_slider":playing,
                "scientific_entrypoints_forbidden":True,"raw_rgb_geometry_source_frame_unchanged":True,
                "static_geometry_mtimes_unchanged_on_depth_and_camera":True,"zero_opacity_recovers_on_disable":True,
                "near_far_width_background_camera_rotation_playback_tested":True,"perspective_clipping_and_presets":True,
                "pause_rejects_late_results":True,"end_pauses":True}
        finally:
            window.close();app.processEvents()
        assert window.cache.closed and not window.loader.thread_worker.isRunning()
        result["clean_shutdown"]=True
        write_json(session/"validation.json",result)
        print(f"GUI_VALIDATED={session}; slider samples={len(result['slider_latency_samples'])}; playback={playing}",flush=True)


if __name__=="__main__":
    import argparse,os
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--scene",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if os.environ.get("ULM_GUI_TEST")!="1":parser.error("Set ULM_GUI_TEST=1 for an actual Qt/OpenGL test")
    from ulmvis.common.io import contained_path
    from ulmvis.rendering.plotter import configure_runtime
    configure_runtime(args.root)
    validate(contained_path(args.root,args.scene),args.root,contained_path(args.root,args.output))
