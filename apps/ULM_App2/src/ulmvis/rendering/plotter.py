"""Lazy VTK/PyVista scene creation with caches inside the configured workspace."""
from __future__ import annotations
import os
from pathlib import Path


def configure_runtime(root: Path) -> None:
    for variable, name in (("MPLCONFIGDIR","matplotlib"),("PYVISTA_USERDATA_PATH","pyvista")):
        directory=root/"cache/ulmvis"/name
        directory.mkdir(parents=True,exist_ok=True)
        os.environ[variable]=str(directory)


def create_plotter(root: Path, *, size: tuple[int,int]=(1920,1080), off_screen: bool=True):
    configure_runtime(root)
    import pyvista as pv
    from pyvista.plotting.themes import Theme
    theme=Theme()
    theme.background,theme.font.color="black","white"
    plotter=pv.Plotter(off_screen=off_screen,window_size=size,theme=theme,notebook=False,lighting="none")
    plotter.enable_trackball_style()
    return plotter
