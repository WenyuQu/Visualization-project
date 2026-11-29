"""Launch the original ULMvis viewer with the additive native reconstruction tab."""
from bootstrap import ROOT
import sys
import traceback

def main():
    from ulmvis.app.cli import run
    return run('viewer',['--root',str(ROOT),'--config','desktop_config.json'])

if __name__ == '__main__':
    log = (ROOT/'desktop.log').open('a',encoding='utf-8',buffering=1)
    sys.stdout = sys.stderr = log
    try:
        main()
    except BaseException as exc:
        if isinstance(exc,SystemExit) and not exc.code:
            raise
        traceback.print_exc()
        from PySide6.QtWidgets import QApplication,QMessageBox
        app=QApplication.instance() or QApplication([])
        QMessageBox.critical(None,'ULMvis 启动失败',f'{exc}\n\n详细记录：{ROOT / "desktop.log"}')
        sys.exit(1)

