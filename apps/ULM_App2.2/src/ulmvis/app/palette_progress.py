"""First-use progress for the display-only branch palette."""
from concurrent.futures import ThreadPoolExecutor

from PySide6 import QtCore as C, QtWidgets as W

TIP = ("Give tracks on the same branch a shared direction colour. Ambiguous tracks "
       "keep their own colour. Clear this box to see opposing flow within a branch.")


class BranchColours(W.QCheckBox):
    """Optional grouping for the direction palette in the viewer and film editor."""

    def __init__(self, picker: W.QComboBox, initial: str):
        super().__init__("Branch colours")
        self.setToolTip(TIP)
        self.setCursor(C.Qt.CursorShape.PointingHandCursor)
        self.picker = picker
        self.setChecked(initial == "branch")
        picker.setCurrentIndex(picker.findData("direction" if self.isChecked() else initial))
        picker.currentIndexChanged.connect(self._sync)
        if picker.currentData() != "direction":
            self.hide()

    def _sync(self):
        # Keep the preference when visiting Track speed, but never apply it there.
        self.setVisible(self.picker.currentData() == "direction")

    def mode(self) -> str:
        base = self.picker.currentData()
        return "branch" if base == "direction" and self.isChecked() else base

    def prepare(self, parent, styles) -> bool:
        if prepare_palette(parent, styles):
            return True
        # Cancelling or failing the first calculation leaves individual colours in place.
        with C.QSignalBlocker(self):
            self.setChecked(False)
        return False


def prepare_palette(parent, styles):
    if styles.palette is not None:
        return True
    # Only the NumPy/SciPy computation runs off the GUI thread. Cancelling the
    # dialog leaves the current picture intact and permits reusing a pending job.
    if styles.pending is None:
        from branch_colours import build
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ULM-colours")
        styles.pending = pool.submit(build, styles.axis_source(styles.playback.data))
        pool.shutdown(wait=False)
    job = styles.pending
    if not job.done():
        dialog = W.QProgressDialog("Matching tracks to branches…", "Cancel", 0, 0, parent)
        dialog.setMinimumDuration(0)
        dialog.setWindowTitle("Branch colours")
        dialog.setMinimumWidth(340)
        poll = C.QTimer(dialog)
        poll.timeout.connect(lambda: dialog.accept() if job.done() else None)
        poll.start(60)
        dialog.exec()
        poll.stop()
        dialog.deleteLater()
        if not job.done():
            return False
    try:
        styles.palette = job.result()
        return True
    except Exception as exc:
        W.QMessageBox.warning(parent, "Branch colours unavailable", str(exc))
        return False
    finally:
        styles.pending = None
