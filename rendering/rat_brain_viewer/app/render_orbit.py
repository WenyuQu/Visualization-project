"""Render an orbit and close-up using the viewer's measured microbubble playback."""
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PyQt5 import QtCore, QtWidgets

from acquisition import AcquisitionSequence
from motion import between_frames
from renderer import Renderer


def write_orbit(view, path, progress):
    fps, count = 30, 450
    size = (1280, 720)
    data = view.data
    seq = AcquisitionSequence(data)
    renderer = Renderer(data)
    start = seq.clock(view.frame, view.phase, view.ordered)
    origin = view.camera.copy()
    origin.center = data.corners.mean(axis=0)
    offsets = data.corners - origin.center
    projected = offsets @ origin.axes.T
    origin.height = max(data.min_field, 2.1 * max(abs(projected[:, 1]).max(),
                        np.hypot(projected[:, 0], projected[:, 2]).max() * size[1] / size[0]))
    origin.slab = 0.
    target = np.asarray(view.pivot if view.pivot is not None else data.meta['reference']['mid'])
    final_height = max(data.min_field, origin.height / 6)
    with NamedTemporaryFile(dir=path.parent, suffix='.mp4', delete=False) as f:
        temp = Path(f.name)
    writer = None
    try:
        writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
        if not writer.isOpened():
            raise OSError('Could not open the MP4 encoder.')
        last_frame = None
        for i in range(count):
            if not progress(i):
                return False
            if i >= 420:
                writer.write(last_frame)
                continue
            cam = origin.copy()
            cam.orbit(math.tau * min(1., i / 209.), 0.)
            zoom = np.clip((i - 210) / 209., 0., 1.)
            zoom = zoom * zoom * (3 - 2 * zoom)
            cam.center = origin.center + (target - origin.center) * zoom
            cam.height = origin.height * (final_height / origin.height) ** zoom
            pos = seq.from_seconds(start + i * view.rate / fps, view.ordered)
            frame = int(pos)
            block, local = seq.locate(frame, view.ordered)
            source = seq.source(block)
            renderer.use_source(source)
            phase = 0. if seq.interval(frame, view.ordered)[1] else pos - frame
            heads = between_frames(source, local, phase)
            rgb, _ = renderer.draw(cam, local, *size, view.look, view.light,
                                   colour=view.colour, heads=heads)
            if view.look in ('clean', 'clear') and renderer.device_kind != 'gpu':
                raise RuntimeError(renderer.layer_error or 'Hardware GPU unavailable.')
            last_frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            writer.write(last_frame)
        writer.release()
        writer = None
        check = cv2.VideoCapture(str(temp))
        try:
            if int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != count or not check.read()[0]:
                raise OSError('Could not verify the encoded movie.')
        finally:
            check.release()
        os.replace(temp, path)
        return True
    finally:
        if writer is not None:
            writer.release()
        temp.unlink(missing_ok=True)


def export_orbit(view):
    playing = view.playing
    view.set_playing(False)
    try:
        name, _ = QtWidgets.QFileDialog.getSaveFileName(view, 'Export orbit video',
                        'microbubble_orbit.mp4', 'MP4 video (*.mp4)')
        if not name:
            return
        path = Path(name)
        if path.suffix.lower() != '.mp4':
            path = Path(name + '.mp4')
            if path.exists() and QtWidgets.QMessageBox.question(view, 'Replace video?', str(path)) != QtWidgets.QMessageBox.Yes:
                return
        dialog = QtWidgets.QProgressDialog('Rendering microbubble video…', 'Cancel', 0, 450, view)
        dialog.setWindowModality(QtCore.Qt.ApplicationModal)
        dialog.setMinimumDuration(0)
        def progress(i):
            dialog.setValue(i)
            return not dialog.wasCanceled()
        try:
            saved = write_orbit(view, path, progress)
        finally:
            dialog.close()
        if saved:
            view.statusBar().showMessage('Video saved: ' + str(path), 10000)
    except Exception as error:
        QtWidgets.QMessageBox.warning(view, 'Video export failed', str(error))
    finally:
        if playing:
            view.set_playing(True)
