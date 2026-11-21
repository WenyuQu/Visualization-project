"""Native PyVista/VTK reference-inspired export; original numerical modules reused."""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import pyvista as pv
from PIL import Image, ImageDraw, ImageFont
from dense_model import DenseSampler
from houdini_look import ViewerLook, CONFIG
from reference_style import (SETTINGS, display_arrays, speed_rgb, set_close_camera,
    set_global_camera, focus_camera, camera_path)

ROOT = Path(__file__).resolve().parent
pv.global_theme.allow_empty_mesh = True

def sha_bytes(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

class Scene:
    def __init__(self, state, resolution=(1280,720), live=False):
        self.plotter = pv.Plotter(off_screen=not live, window_size=resolution,
            title='FittedFlow Reference V1 | Native VTK')
        xyz, speed, _, _ = state.frame()
        self.cloud = pv.PolyData(xyz.astype(np.float32)); self.cloud['speed'] = speed.astype(np.float32)
        old = self.plotter.add_mesh(self.cloud, scalars='speed', render_points_as_spheres=True,
            point_size=5.5, lighting=False, show_scalar_bar=False)
        self.look = ViewerLook(self.plotter, self.cloud, state, [old], preset='houdini', dof=False)
        self.plotter.enable_anti_aliasing('ssaa')
        self._dof = False
        self.update(state)
    def update(self, state, profile='reference'):
        xyz, speed, _, _ = state.frame()
        data = pv.PolyData(xyz.astype(np.float32)); data['speed'] = speed.astype(np.float32)
        self.cloud.copy_from(data)
        rgb, radius, section = display_arrays(state,profile)
        self.cloud['houdini_rgb'] = rgb; self.cloud['display_radius_mm'] = radius
        self.cloud.set_active_scalars('speed')
        self.last_arrays = dict(xyz=sha_bytes(xyz), speed=sha_bytes(speed), ids=sha_bytes(state.ids),
            radii=sha_bytes(radius), section=sha_bytes(section), count=len(state.ids))
    def dof(self, enabled, disk=None, explicit_focus=True):
        enabled=bool(enabled)
        if enabled!=self._dof:
            self.look.dof=enabled; self.look.apply(); self._dof=enabled
        if disk is not None:self.plotter.camera.SetFocalDisk(float(disk))
        if enabled and explicit_focus:focus_camera(self.plotter.camera,self.plotter.camera.GetFocalDisk())
        if not explicit_focus:self.plotter.camera.SetFocalDistance(0.)
    def shot(self):
        self.plotter.render()
        return self.plotter.screenshot(return_img=True)
    def close(self): self.plotter.close()

def font(size,bold=False):
    for p in ([Path('C:/Windows/Fonts/arialbd.ttf' if bold else 'C:/Windows/Fonts/arial.ttf'),
        Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if bold else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')]):
        if p.exists():return ImageFont.truetype(str(p),size)
    return ImageFont.load_default()

def label_image(raw, title, subtitle, profile='reference', model_time=.04, stage=None):
    im=Image.fromarray(raw).convert('RGB'); w,h=im.size
    d=ImageDraw.Draw(im,'RGBA')
    d.rectangle((0,0,w,85),fill=(7,12,22,232))
    d.rectangle((0,h-40,w,h),fill=(7,12,22,235))
    d.text((24,14),title,font=font(23,True),fill='white')
    d.text((25,47),subtitle,font=font(12),fill='#AEBED2')
    x,y,barw=w-341,39,300
    d.text((x,12),'Modelled section centre speed (mm/s)',font=font(12),fill='#D8E3EF')
    values=np.linspace(0,60,barw)
    if profile=='reference':colors=speed_rgb(values)
    else:
        from houdini_look import section_speed_colors
        colors=section_speed_colors(values)
    strip=np.rint(255*np.repeat(colors[None,:,:],9,axis=0)).astype(np.uint8)
    im.paste(Image.fromarray(strip),(x,y));d=ImageDraw.Draw(im)
    for i,v in enumerate([0,15,30,45,60]):
        xx=x+i*(barw-1)/4;d.text((xx,y+14),str(v),font=font(11),fill='#AEBED2',anchor='mt')
    left=f'Synthetic tracers  |  Model t = {model_time:.4f} s  |  Slow motion 0.02x'
    right='Original geometry / flow / particle radius'
    d.text((25,h-26),left,font=font(12),fill='#AEBED2')
    d.text((w-25,h-26),right,font=font(12),fill='#AEBED2',anchor='ra')
    if stage:d.text((25,68),stage.upper(),font=font(10),fill='#6B829D')
    return im

def make_stills(out):
    sampler=DenseSampler(500000); state=sampler.sample(.04)
    scene=Scene(state);records=[];snapshots={}
    for view in ('close','global'):
        (set_close_camera(scene.plotter.camera) if view=='close' else
         set_global_camera(scene.plotter.camera,state.source_xyz))
        for name,profile,dof,explicit in [('A_release','original',True,False),
             ('B_colour_only','reference',True,False),
             ('C_focus_only','original',view=='close',True),
             ('D_reference_v1','reference',view=='close',True)]:
            scene.update(state,profile)
            scene.dof(dof, SETTINGS['close_focal_disk'] if explicit else CONFIG['vtk_focal_disk'], explicit)
            started=time.perf_counter();raw=scene.shot();elapsed=time.perf_counter()-started
            file=out/f'{view}_{name}.png'
            title={'A_release':'A / ORIGINAL RELEASE','B_colour_only':'B / COLOUR ONLY',
                'C_focus_only':'C / FOCUS ONLY','D_reference_v1':'D / REFERENCE V1'}[name]
            label_image(raw,title,('Matched close-up' if view=='close' else 'Matched overview')+
                '  |  Same particles, camera and lighting',profile).save(file)
            snapshots[f'{view}_{name}']=file
            records.append(dict(view=view,variant=name,profile=profile,depth_of_field=dof,
                camera_position=list(scene.plotter.camera.position), camera_target=list(scene.plotter.camera.focal_point),
                focal_disk=scene.plotter.camera.GetFocalDisk(),
                focal_distance=scene.plotter.camera.GetFocalDistance(),seconds=elapsed,**scene.last_arrays))
            print('STILL',file.name,'seconds',round(elapsed,2),flush=True)
    scene.close()
    for field in ('xyz','speed','ids','radii','section','count'):
        assert len({r[field] for r in records})==1,field+' changed between matched stills'
    for view in ('close','global'):
        for field in ('camera_position','camera_target'):
            assert len({tuple(r[field]) for r in records if r['view']==view})==1,field+' changed'
    (out/'still_validation.json').write_text(json.dumps(dict(status='PASS',matched_data_fields=['xyz','speed','ids','radii','section'],records=records,
        numerical_model_modified=False,lighting_modified=False),indent=2))
    build_comparison(out,snapshots)

def build_comparison(out,snapshots):
    canvas=Image.new('RGB',(2560,1570),'#080D16');d=ImageDraw.Draw(canvas)
    d.text((30,18),'FITTEDFLOW  /  MATCHED CLOSE-UP COMPARISON',font=font(30,True),fill='white')
    d.text((31,58),'Same native VTK engine, particle state, camera, radius and lights. Only colour and focus settings vary.',font=font(20),fill='#ADBFD4')
    keys=['close_A_release','close_B_colour_only','close_C_focus_only','close_D_reference_v1']
    for i,key in enumerate(keys):canvas.paste(Image.open(snapshots[key]),((i%2)*1280,100+(i//2)*720))
    d.text((31,1544),'A original defaults   B colour only   C explicit focus only   D colour + explicit focus   |   Display improvement study; no new measurements',font=font(18),fill='#ADBFD4')
    canvas.save(out/'FittedFlow_Reference_V1_Comparison.png')

def make_movie(out,frames=240,fps=30,preview=False):
    import imageio.v2 as imageio
    sampler=DenseSampler(500000);state=sampler.sample(.04);scene=Scene(state)
    scene.dof(True,0.,True)
    movie=out/'FittedFlow_Reference_V1_720p30.mp4'
    writer=imageio.get_writer(str(movie),fps=fps,codec='libx264',quality=None,macro_block_size=2,
        ffmpeg_params=['-crf','17','-pix_fmt','yuv420p','-movflags','+faststart'])
    records=[];started=time.perf_counter()
    try:
        for i in range(frames):
            t=.04+i/fps*SETTINGS['model_seconds_per_video_second']
            state=sampler.sample(t);scene.update(state)
            pose=camera_path(scene.plotter.camera,i/max(1,frames-1),state.source_xyz)
            raw=scene.shot()
            im=label_image(raw,'FITTEDFLOW / REFERENCE V1',
                'Native particle rendering  |  Blue / cyan / gold speed map',model_time=t,stage=pose['stage'])
            writer.append_data(np.asarray(im))
            if i in (0,frames//2,frames-1):im.save(out/f'Film_{i:04d}.png')
            records.append(dict(frame=i,model_time_s=t,pixel_sha256=sha_bytes(np.asarray(im)),
                particle_count=len(state.ids),camera=pose))
            if i%10==0:print('MOVIE',i+1,'/',frames,'elapsed',round(time.perf_counter()-started,1),flush=True)
    finally:
        writer.close();scene.close()
    result=dict(status='RENDERED',file=movie.name,fps=fps,frames=frames,duration_s=frames/fps,
        resolution=[1280,720],source_geometry_unchanged=True,flow_unchanged=True,
        model_time_scale=.02,synthetic_particles=True,measured_track_replay=False,
        settings=SETTINGS,records=records,seconds=time.perf_counter()-started,
        renderer='Native VTK OpenGL sphere mapper, EGL/Mesa software in cloud')
    (out/'movie_validation.json').write_text(json.dumps(result,indent=2))
    print('MOVIE_DONE',movie,round(result['seconds'],1),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['stills','movie'],default='movie')
    parser.add_argument('--frames',type=int,default=240);parser.add_argument('--fps',type=int,default=30)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/reference_v1')
    args=parser.parse_args()
    if args.frames<=0 or args.fps<=0:parser.error('Positive frames and fps required')
    args.output.mkdir(parents=True,exist_ok=True)
    (make_stills(args.output) if args.mode=='stills' else make_movie(args.output,args.frames,args.fps))

if __name__=='__main__':main()
