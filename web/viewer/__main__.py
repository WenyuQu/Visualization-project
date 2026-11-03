"""Start the app:  python -m viewer [path/to/data.npz]"""

from __future__ import annotations

import argparse
import sys

from PySide6.QtWidgets import QApplication, QMessageBox

from viewer.data import DatasetError, load_dataset, make_demo_dataset
from viewer.ui import MainWindow
from viewer.ui.theme import apply_theme


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Bubble Flow Viewer")
    parser.add_argument("data", nargs="?", help=".npz or .mat file (omit to use demo data)")
    args = parser.parse_args(argv)

    app = QApplication(sys.argv[:1])
    apply_theme(app)
    dataset = make_demo_dataset()
    if args.data:
        try:
            dataset = load_dataset(args.data)
        except DatasetError as exc:
            QMessageBox.warning(None, "Could not open file", f"{exc}\n\nShowing demo data instead.")
    window = MainWindow(dataset)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
