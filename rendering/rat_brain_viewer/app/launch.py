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


def choose_folder(spec, given):
    from prepare_local import data_folder,write_json
    if given:return data_folder(given,spec)
    suggested=configured_folder()
    for path in dict.fromkeys((suggested,DEFAULT)):
        try:return data_folder(path,spec)
        except ValueError as error:print(error,flush=True)
    from PyQt5.QtWidgets import QFileDialog,QMessageBox
    from viewer import application
    from PyQt5.QtWidgets import QApplication
    app=QApplication.instance() or application()
    start=next((p for p in (suggested,suggested.parent,ROOT/'data',ROOT) if p.is_dir()),ROOT)
    while True:
        selected=QFileDialog.getExistingDirectory(
            None,'Select the rat brain data folder (rat_brain_250225 or SL_link_vmax150)',str(start),
            QFileDialog.ShowDirsOnly | QFileDialog.DontUseNativeDialog)
        if not selected:return None
        try:
            folder=data_folder(Path(selected),spec)
            SETTING.parent.mkdir(parents=True,exist_ok=True)
            saved=folder.relative_to(ROOT) if STATE_ROOT==ROOT and folder.is_relative_to(ROOT) else folder
            write_json(SETTING,{'folder':str(saved)})
            return folder
        except ValueError as error:
            start=Path(selected);QMessageBox.warning(None,'Check the rat brain data folder',str(error))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,help='Folder containing SL_link_*.mat, or its rat_brain_250225 parent.')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--check-data',action='store_true',help='Check filenames and sizes, without building.')
    parser.add_argument('--ready-file',type=Path,help=argparse.SUPPRESS)
    options=parser.parse_args()
    os.environ['OPENBLAS_NUM_THREADS']='1'
    os.environ['NUMBA_CACHE_DIR']=str(STATE_ROOT/'cache'/'numba')
    plugins=ROOT/'runtime'/'packages'/'PyQt5'/'Qt5'/'plugins'
    os.environ['QT_PLUGIN_PATH']=str(plugins)
    os.environ['QT_QPA_PLATFORM_PLUGIN_PATH']=str(plugins/'platforms')
    from prepare_local import data_folder,prepare,ready
    spec=json.loads((APP/'dataset_spec.json').read_text('utf-8'))
    if options.check_data:
        folder=data_folder(options.data or configured_folder(),spec)
        print(f'Verified the names and sizes of {len(spec["files"])} source files in {folder}.',flush=True)
        return 0
    app=None
    if not options.prepare_only:
        from viewer import application
        app=application()
    if STATE_ROOT!=ROOT:
        print(f'Local cache folder: {CACHE}',flush=True)
    if not ready(CACHE,spec):
        legacy=ROOT/'cache'/'rat_brain_250225'
        if STATE_ROOT!=ROOT and (legacy/'scene.json').is_file():
            from prepare_local import import_existing_cache
            import_existing_cache(legacy,CACHE,spec)
        if not ready(CACHE,spec):
            folder=choose_folder(spec,options.data)
            if folder is None:return 0
            prepare(folder,spec,CACHE)
    if options.prepare_only:return 0
    from viewer import Window
    view=Window(receipt=options.ready_file,look='soft',colour='speed',scene_dir=CACHE)
    view.show()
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
