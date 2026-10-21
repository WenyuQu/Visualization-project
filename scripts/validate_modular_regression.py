"""Independent original-versus-packaged D8-R3 regression; requires retained baseline."""
from __future__ import annotations
import argparse
from dataclasses import fields
import json
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main()->None:
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline-run","reference-flow","analysis","scene","output"):
        p.add_argument("--"+flag,type=Path,required=True)
    args=p.parse_args()
    from ulmvis.common.io import contained_path,write_json,array_hash,frame_hash
    from ulmvis.data.scene_assets import SceneAssets
    from ulmvis.flow.paths import PathBank
    from ulmvis.rendering.scene import DepthScene
    from ulmvis.rendering.plotter import create_plotter
    from ulmvis.export.media import environment
    from experiments.d8r3.scene import DepthAssets as OldAssets,DepthScene as OldScene
    from experiments.d8r2.compare import plotter_for
    paths={k:contained_path(ROOT,v) for k,v in vars(args).items()}
    output=paths["output"];output.mkdir(parents=True,exist_ok=False)
    old,new=OldAssets(paths["baseline_run"]),SceneAssets(paths["scene"],root=ROOT)
    bank0=PathBank.load(paths["reference_flow"]/"guide_paths.npz")
    bank1=PathBank.load(paths["analysis"]/"guide_paths.npz")
    numerical={}
    for key in bank0.__dataclass_fields__:
        a,b=getattr(bank0,key),getattr(bank1,key)
        np.testing.assert_array_equal(a,b)
        numerical[key]=array_hash(b)
    del bank0,bank1
    with np.load(paths["reference_flow"]/"display_schedule.npz",allow_pickle=False) as a,np.load(paths["analysis"]/"schedule.npz",allow_pickle=False) as b:
        for key in b.files:np.testing.assert_array_equal(a[key],b[key])
    for key in old.support:np.testing.assert_array_equal(old.support[key],new.support[key])
    for key in old.cache.static:np.testing.assert_array_equal(old.cache.static[key],new.cache.static[key])
    frames=[]
    for index in range(len(old.cache.records)):
        a,b=old.cache.get_frame(index),new.cache.get_frame(index)
        h0,h1=frame_hash(a.frame),frame_hash(b.frame)
        assert h0==old.cache.records[index]["science"] and h1==new.cache.records[index]["science"] and h0==h1
        for f in fields(a.frame):np.testing.assert_array_equal(getattr(a.frame,f.name),getattr(b.frame,f.name))
        for x,y in zip(a.tails,b.tails,strict=True):np.testing.assert_array_equal(x,y)
        frames.append({"index":index,"t_sim_s":b.frame.t_sim_s,"fields_exact":len(fields(a.frame)),"tail_arrays_exact":3})
        if index%100==0:print(f"Verified cached frame {index+1}/{len(old.cache.records)}",flush=True)
    screenshots=[]
    from PIL import Image
    for view in ("global","closeup"):
        pl0=plotter_for([1920,1080]);pl1=create_plotter(ROOT,size=(1920,1080))
        try:
            scene0,scene1=OldScene(pl0,old,view=view),DepthScene(pl1,new,view=view)
            a,b=old.cache.get_frame(225),new.cache.get_frame(225)
            scene0.display(a);scene1.display(b)
            pl0.show(interactive=False,auto_close=False);pl1.show(interactive=False,auto_close=False)
            for mode in "ABCD":
                scene0.set_depth_mode(mode);scene1.set_depth_mode(mode)
                scene0.draw();scene1.draw()
                rgb0,rgb1=pl0.screenshot(return_img=True),pl1.screenshot(return_img=True)
                delta=np.abs(rgb0.astype(np.int16)-rgb1.astype(np.int16))
                # Declared before inspection: max 2/255 and at most 0.01% channels >1.
                passed=int(delta.max())<=2 and float(np.mean(delta>1))<=.0001
                assert passed,(view,mode,int(delta.max()),float(np.mean(delta>1)))
                for batch0,batch1 in zip(scene0.batches,scene1.batches,strict=True):
                    np.testing.assert_array_equal(batch0.mesh.points,batch1.mesh.points)
                    for key in ("V_total_representative_raw","display_rgba","splat_multiplier"):
                        np.testing.assert_array_equal(batch0.mesh[key],batch1.mesh[key])
                    assert tuple(batch1.actor.scale)==(1,1,1) and batch1.mesh.n_lines==0
                assert scene0.colors.metadata()==scene1.colors.metadata()
                assert scene0.camera_spec==scene1.camera_spec
                Image.fromarray(rgb0).save(output/f"{view}_{mode}_before.png")
                Image.fromarray(rgb1).save(output/f"{view}_{mode}_after.png")
                screenshots.append({"view":view,"mode":mode,"frame":225,"max_channel_difference":int(delta.max()),
                                    "mean_absolute_difference":float(delta.mean()),"fraction_channels_gt1":float(np.mean(delta>1)),
                                    "pixel_exact":bool(np.array_equal(rgb0,rgb1)),"passed":passed})
        finally:pl0.close();pl1.close()
    old.cache.close();new.close()
    result={"passed":True,"environment":environment(),"path_arrays_exact":numerical,"support_arrays_exact":len(old.support),
            "schedule_allocation_phase_static_indices_exact":True,"static_arrays_exact":len(old.cache.static),
            "actual_decoded_cache_frames":len(frames),"frames":frames,"screenshots":screenshots,
            "render_tolerance":{"max_channel_delta":2,"max_fraction_channels_gt1":.0001,"same_environment_required":True},
            "raw_geometry_speed_rgba_size_camera_color_exact":True,"native_size":[1920,1080],
            "scope":"same Windows/VTK driver; portability to other GPU drivers is not a pixel-exact promise"}
    write_json(output/"validation.json",result)
    print(json.dumps({"passed":True,"frames":len(frames),"screenshots":len(screenshots),"all_pixels_exact":all(r["pixel_exact"] for r in screenshots)}),flush=True)


if __name__=="__main__":main()
