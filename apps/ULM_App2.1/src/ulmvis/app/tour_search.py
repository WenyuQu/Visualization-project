"""Connect the independent 3D target finder to an open ULM recording."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import lru_cache
import math
import numpy as np

from ulmvis.measured.tour_targets import bounded_sample, find_targets
from ulmvis.measured.tour_visibility import visible_fork

AUTO = "@auto"
POOL = ThreadPoolExecutor(max_workers=1,thread_name_prefix="film-target")


def automatic(key):
    return key == AUTO or key.startswith("@target/")


def options(targets):
    n = {"branch":0,"segment":0}
    choices = []
    for target in targets:
        kind = target.kind
        n[kind] += 1
        title = "Branch candidate" if kind=="branch" else "Vessel segment"
        choices.append((f"{title} {n[kind]}", f"@target/{kind}/{n[kind]}"))
    return choices


def select(targets,key):
    keys = [k for _,k in options(targets)]
    if not keys:
        raise ValueError("No clear branch or continuous vessel in the closing frames. Choose a manual view or change the start frame.")
    if key == AUTO:return 0
    if key not in keys:raise ValueError("Choose an available target for this timing.")
    return keys.index(key)


@lru_cache(maxsize=256)
def sample_frames(times, fps, count):
    # Include the actual last encoded frame even when End hold is zero.
    first = min(count-1,math.ceil(sum(times[:2])*fps-1.e-9))
    return tuple(int(i) for i in np.unique(np.rint(np.linspace(first,count-1,18))))


class Search:
    def __init__(self,scene):
        self.scene=scene
        # Cache small geometry reports per open run. No playback rows or Qt
        # objects are retained here when the editor closes.
        viewer = scene.viewer
        if not hasattr(viewer, "_film_results"):
            viewer._film_results = (OrderedDict(), OrderedDict())
        self.ready, self.checked = viewer._film_results
        self.pending = {}

    def key(self,p):
        return (self.scene.ordered,p.start_file,p.start,p.rate,p.times,p.fps,p.look=="spectral")

    def display_key(self,p):
        return (self.key(p),p.look,p.colour,p.full_depth,self.scene.light,
                self.scene.vessels,self.scene.opacity)

    def check_display(self,p,targets,meta):
        # The same three-dimensional skeleton can look disconnected or merged
        # once dot size, depth and visible history are included. Test the displayed
        # image before offering a branch. Keep the raw geometry for other styles.
        from .film_scene import Pose, rgb_array
        from dataclasses import replace
        output=sample_frames(p.times,p.fps,p.count)
        check=sorted(set((output[0],output[len(output)//2],output[-1])))
        kept=[]
        rejected=[]
        for candidate in targets:
            if candidate.kind=="segment":
                kept.append(candidate)
                continue
            pose=Pose.of(candidate)
            if p.full_depth:pose.slab=0.
            rings=[]
            for frame in check:
                img,*_=self.scene.render_pose(replace(p,ruler=False),frame/p.fps,(960,540),pose)
                rings.append(visible_fork(rgb_array(img),candidate,p.look=="spectral"))
            evidence=dict(candidate.evidence,checked_output_frames=check,separated_rings_out_of_five=rings)
            # The ending must stay readable all the way out along the arms.
            # Allow partial visibility in the earlier samples of the hold.
            if rings[-1]==5 and min(rings)>=3:
                kept.append(replace(candidate,evidence=evidence))
            else:
                rejected.append(dict(center=candidate.center.tolist(),separated_rings_out_of_five=rings))
        return kept,dict(meta,display_check_size=[960,540],rejected_in_preview=rejected)

    def launch(self,p):
        key=self.key(p)
        if key in self.ready or key in self.pending:return
        for old,(future,_) in list(self.pending.items()):
            if future.cancel():del self.pending[old]
        frames=sample_frames(p.times,p.fps,p.count)
        instants=list(dict.fromkeys(self.scene.clock(p,i/p.fps) for i in frames))
        samples=[]
        for index,phase in instants:
            # Copy the positions before the viewer reuses its interpolation buffer.
            rows=self.scene.data.heads(index,phase,self.scene.ordered)[0]
            samples.append(bounded_sample(rows["p"]))
        axes=np.asarray(self.scene.data.data.home("side",16/9).axes,float)
        task=POOL.submit(find_targets,samples,axes,16/9,p.look=="spectral")
        self.pending[key]=(task,dict(output_frames_zero_based=frames,source_frame_and_phase=instants))

    def collect(self):
        for key,(future,timing) in list(self.pending.items()):
            if not future.done():continue
            try:
                targets,meta=future.result()
                self.ready[key]=(targets,dict(meta,**timing))
            except Exception as exc:
                self.ready[key]=([],dict(error=str(exc),**timing))
            del self.pending[key]
            while len(self.ready)>16:self.ready.popitem(last=False)

    def result(self,p):
        # Direct scripted exports can wait. The interactive editor polls instead.
        key=self.key(p)
        self.launch(p)
        if key in self.pending:
            self.pending[key][0].result()
            self.collect()
        targets,meta=self.ready[key]
        if "error" in meta:raise RuntimeError(meta["error"])
        display=self.display_key(p)
        if display not in self.checked:
            self.checked[display]=self.check_display(p,targets,meta)
            while len(self.checked)>24:self.checked.popitem(last=False)
        return self.checked[display]

    def target(self,p,key):
        targets,_=self.result(p)
        return targets[select(targets,key)]

    def report(self,p):
        from ulmvis.app.bookmark_store import recording_key
        end=self.scene.pose(p,(p.count-1)/p.fps)
        report=dict(recording=recording_key(self.scene.data.data.meta),settings=asdict(p),
                    camera=dict(center_mm=end.center.tolist(),axes=end.axes.tolist(),height_mm=end.height,
                                slice_half_depth_mm=end.slab,
                                focus_mm=None if end.focus is None else end.focus.tolist()),
                    selection="manual",timeline=self.scene.timeline,light=self.scene.light,
                    reconstructed_vessels=self.scene.vessels,vessel_opacity=self.scene.opacity,
                    start_file_number=(p.start_file+1 if self.scene.ordered else None))
        if automatic(p.last):
            targets,meta=self.result(p)
            idx=select(targets,p.last)
            report.update(selection=options(targets)[idx][0],analysis=meta,selected_index=idx,
                          candidates=[x.record() for x in targets],
                          interpretation="Appearance in sampled localisations. Anatomical connectivity is unverified.",
                          depth="Geometry is ranked with a proposed slice. The image check uses the selected depth setting.")
        return report
