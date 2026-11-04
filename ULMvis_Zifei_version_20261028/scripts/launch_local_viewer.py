"""Local shortcut: run this source tree using the existing portable runtime and data."""
from pathlib import Path
import sys,json,traceback
source=Path(__file__).resolve().parents[1]
data=Path(r'C:\Users\17059\Documents\Codex\ULMvis_Portable_Windows_x64')
log=(source/'local_viewer.log').open('w',encoding='utf-8',buffering=1)
sys.stdout=sys.stderr=log
sys.dont_write_bytecode=True
sys.path[:0]=[str(source/'src'),str(data/'dependencies'),str(source)]
try:
    from ulmvis.app import reconstruction_view as rv
    assert Path(rv.__file__).resolve().is_relative_to(source)
    BaseView=rv.ReconstructionView
    class DataBoundView(BaseView):
        def __init__(self,directory,parent=None):
            super().__init__(data/'assets/vessel',parent)
    rv.ReconstructionView=DataBoundView
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import QTimer
    app=QApplication.instance() or QApplication([])
    def ready():
        windows=[w for w in app.topLevelWidgets() if w.isVisible() and hasattr(w,'reconstruction_panel')]
        if not windows:return
        w=windows[0];w.setWindowTitle('ULMvis · 全部显示版源码 · 原始采样点功能')
        w.showNormal();w.raise_();w.activateWindow();timer.stop()
    timer=QTimer();timer.timeout.connect(ready);timer.start(1000)
    from ulmvis.app.cli import run
    run('viewer',['--root',str(data),'--config','desktop_config.json'])
except BaseException:
    traceback.print_exc()
    try:
        from PySide6.QtWidgets import QApplication,QMessageBox
        app=QApplication.instance() or QApplication([])
        QMessageBox.critical(None,'启动失败','请查看源码目录中的 local_viewer.log。')
    except Exception:pass
