"""Portable entry point. Keep generated viewer data on a local volume."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

APP=Path(__file__).resolve().parent
ROOT=APP.parent
def in_onedrive(path):
    cloud_roots=(os.environ.get(key) for key in ('OneDrive','OneDriveCommercial','OneDriveConsumer'))
    return (any(path.is_relative_to(Path(value).resolve()) for value in cloud_roots if value)
            or any(part.casefold()=='onedrive' or part.casefold().startswith('onedrive - ') for part in path.parts))


def local_state_root(install):
    if not in_onedrive(install):
        return install
    default=Path.home()/'AppData'/'Local'
    for base in (Path(os.environ.get('LOCALAPPDATA') or default), default):
        target=base.resolve()/'RatBrainViewer'
        if not in_onedrive(target):
            return target
    raise RuntimeError('Extract the viewer to a local folder outside OneDrive.')


STATE_ROOT=local_state_root(ROOT)
CACHE=STATE_ROOT/'cache'/'rat_brain_250225'
DEFAULT=ROOT/'data'/'rat_brain_250225'/'SL_link_vmax150'
SETTING=STATE_ROOT/'data_location.json'


def configured_folder():
    for setting in dict.fromkeys((SETTING, ROOT/'data_location.json')):
        try:return ROOT/Path(json.loads(setting.read_text('utf-8'))['folder'])
        except (OSError,ValueError,KeyError,TypeError):continue
    return DEFAULT


def main():
    from tempfile import NamedTemporaryFile
    parser=argparse.ArgumentParser()
    sources=parser.add_mutually_exclusive_group()
    sources.add_argument('--data',type=Path,help='Folder of MAT files, or a single MAT.')
    sources.add_argument('--files',type=Path,nargs='+',help='MAT files in playback order.')
    parser.add_argument('--select-files',action='store_true',help='Open the MAT selection dialog at startup.')
    parser.add_argument('--unit-um',nargs='+',type=float,help='Centroid spacing in µm: one value or XYZ.')
    parser.add_argument('--frame-ms',type=float,help='Frame or timestamp playback interval in ms.')
    parser.add_argument('--override-calibration',action='store_true',help=argparse.SUPPRESS)  # legacy CLI flag
    parser.add_argument('--closeup-overlay',action='store_true',help='Open the current selection in front view with frame overlay, flow direction and Microbubble close-up.')
    parser.add_argument('--look',choices=['studio','beads','clean','clear','soft'],help='Initial rendering style (clean: Vessel focus, clear: Crisp).')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--check-data',action='store_true')
    parser.add_argument('--ready-file',type=Path,help=argparse.SUPPRESS)
    options=parser.parse_args()
    if options.override_calibration:
        print('--override-calibration is deprecated. MAT calibration takes precedence.', flush=True)
    os.environ['OPENBLAS_NUM_THREADS']='1'
    os.environ['NUMBA_CACHE_DIR']=str(STATE_ROOT/'cache'/'numba')
    plugins=ROOT/'runtime'/'packages'/'PyQt5'/'Qt5'/'plugins'
    os.environ['QT_PLUGIN_PATH']=str(plugins)
    os.environ['QT_QPA_PLATFORM_PLUGIN_PATH']=str(plugins/'platforms')
    from selection import files_in,prepare_selection,scene_ready,source_paths
    spec=json.loads((APP/'dataset_spec.json').read_text('utf-8'))
    setting=STATE_ROOT/'mat_selection.json'
    try: state=json.loads(setting.read_text('utf-8'))
    except (OSError,ValueError): state={}
    cache_root=STATE_ROOT/'cache'/'selections'
    explicit=bool(options.data or options.files)
    if explicit:
        paths=source_paths(options.files or files_in(options.data))
        state=dict(files=list(map(str,paths)),folder=str(paths[0].parent))
    elif not state:
        suggested=configured_folder()
        if suggested.is_dir():
            try:state['files']=list(map(str,files_in(suggested)));state['folder']=str(suggested)
            except ValueError: pass
    if options.unit_um is not None:state['space']=options.unit_um;state.pop('key',None)
    if options.frame_ms is not None:state['interval']=options.frame_ms;state.pop('key',None)

    def remember(value,cache):
        paths=source_paths(value['files'])
        value=dict(value,key=cache.name,stamps=[[p.stat().st_size,p.stat().st_mtime_ns] for p in paths])
        setting.parent.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(dir=setting.parent,mode='w',encoding='utf-8',delete=False) as tmp:
            json.dump(value,tmp,ensure_ascii=False)
        Path(tmp.name).replace(setting)
        return value

    def build(value,status):
        return prepare_selection(value['files'],cache_root,spec,value.get('space'),value.get('interval'),
                                 timestamp_interval=value.get('interval'),report=status)
    def reusable(value):
        key=value.get('key','')
        if len(key)!=64 or any(c not in '0123456789abcdef' for c in key):return None
        try: stamps=[[p.stat().st_size,p.stat().st_mtime_ns] for p in source_paths(value['files'])]
        except (KeyError,ValueError,OSError):return None
        cache=cache_root/key
        return cache if stamps==value.get('stamps') and scene_ready(cache,key) else None
    if options.check_data or options.prepare_only:
        if not state.get('files'):parser.error('Pass --files or --data to specify your MAT input.')
        if options.check_data:
            from mat_input import describe
            from prepare_local import digest
            known={f['sha256']:f for f in spec['files']}
            for p in source_paths(state['files']):
                fmt=describe(p,known.get(digest(p)))
                print(f'{p.name}: {fmt.kind}; spatial calibration={fmt.spacing or "physical mm or user entry"}; interval={fmt.dt} ms',flush=True)
            if not options.prepare_only:return 0
        cache=build(state,lambda msg:print(msg,flush=True))
        remember(state,cache);print(f'Prepared scene: {cache}',flush=True);return 0

    from PyQt5 import QtWidgets as Q
    from viewer import application,Window
    from mat_dialog import MatSelection,prepare_with_progress
    app=application()
    view=None
    def new_window(cache,parent=None):
        closeup=options.closeup_overlay
        look=parent.look if parent else (options.look or ('beads' if closeup else 'soft'))
        colour=parent.colour if parent else ('direction' if closeup else 'speed')
        ordered=parent.ordered if parent else not closeup
        mode=parent.mode if parent else ('front' if closeup else None)
        return Window(receipt=options.ready_file,look=look,colour=colour,scene_dir=cache,
                      ordered=ordered,rate=parent.rate if parent else .10,on_choose=select,view_mode=mode)

    def select(parent=None,prompt=True):
        nonlocal view,state
        current=dict(state)
        was_playing=bool(parent and parent.playing)
        if was_playing:parent.set_playing(False)
        while True:
            if prompt:
                dialog=MatSelection(current,parent)
                if dialog.exec_()!=Q.QDialog.Accepted:break
                current=dialog.result_state
            try:
                cache=None if prompt else reusable(current)
                if cache is None:cache=prepare_with_progress(parent,lambda status:build(current,status))
                if cache is None:break
                next_view=new_window(cache,parent)
                state=remember(current,cache)
                if parent:next_view.setGeometry(parent.geometry())
                next_view.show();view=next_view
                if parent:parent.close()
                return True
            except (OSError,ValueError,KeyError,TypeError,RuntimeError) as e:
                Q.QMessageBox.warning(parent,'Check selected files',str(e))
                prompt=True
        if was_playing:parent.set_playing(True)
        return False
    # A verified legacy cache remains usable offline. Explicit selections always rebuild from their own inputs.
    if not state.get('files') and not options.select_files and (CACHE/'scene.json').is_file():
        from prepare_local import ready
        if ready(CACHE,spec):
            view=new_window(CACHE)
            view.show()
    if view is None:
        if not select(prompt=options.select_files or not (explicit or state.get('key'))):return 0
    return app.exec_()


if __name__=='__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    try:
        sys.exit(main())
    except Exception:
        detail=traceback.format_exc()
        print(detail,file=sys.stderr,flush=True)
        try:
            log=STATE_ROOT/'cache'/'startup_error.txt'
            log.parent.mkdir(parents=True,exist_ok=True)
            log.write_text(detail,encoding='utf-8')
            print(f'Error log: {log}',file=sys.stderr,flush=True)
        except OSError:pass
        sys.exit(1)
