"""Use the original release's portable runtime and numerical modules."""
from pathlib import Path
import os, runpy, sys, traceback

ROOT=Path(__file__).resolve().parent
if not (ROOT/'app/data/geometry.npz').is_file():
    raise SystemExit('Extract this add-on into the original FittedFlow release folder, next to OPEN_VIEWER.cmd.')
sys.path.insert(0,str(ROOT/'app'))
os.environ['MPLBACKEND']='Agg'
os.environ['MPLCONFIGDIR']=str(ROOT/'app/cache/matplotlib')
os.environ['PYVISTA_USERDATA_PATH']=str(ROOT/'app/cache/pyvista')
ffmpeg=list((ROOT/'dependencies/imageio_ffmpeg/binaries').glob('ffmpeg*.exe'))
if ffmpeg:os.environ['IMAGEIO_FFMPEG_EXE']=str(ffmpeg[0])
mode=sys.argv[1] if len(sys.argv)>1 else 'movie'
if mode not in ('movie','stills'):raise SystemExit('Use movie or stills')
output=ROOT/'app/outputs/reference_v1';output.mkdir(parents=True,exist_ok=True)
sys.argv=[str(ROOT/'app/reference_v1.py'),'--mode',mode,'--output',str(output)]+sys.argv[2:]
try:
    runpy.run_path(sys.argv[0],run_name='__main__')
except BaseException:
    traceback.print_exc()
    raise
print('Saved outputs:',output)
if os.name=='nt':os.startfile(output)
