"""English MAT selection and local preparation progress."""
from pathlib import Path

from PyQt5 import QtCore, QtWidgets as Q
from selection import files_in


class MatSelection(Q.QDialog):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Select MAT files')
        self.resize(720,540)
        self.folder=Path(state.get('folder') or Path.home())
        self.paths={}
        layout=Q.QVBoxLayout(self)
        bar=Q.QHBoxLayout();layout.addLayout(bar)
        for title,slot in [('Add files…',self.add_files),('Add folder…',self.add_folder),
                           ('Check all',lambda:self.check(True)),('Uncheck all',lambda:self.check(False)),('Clear list',self.clear_list)]:
            button=Q.QPushButton(title);button.clicked.connect(slot);bar.addWidget(button)
        self.list=Q.QListWidget();self.list.setAccessibleName('MAT files in playback order')
        self.list.setStyleSheet('QListWidget { background:#1b1927; border:1px solid #51495e; } '
                                'QListWidget::item { padding:3px 5px; }')
        layout.addWidget(self.list)
        self.summary=Q.QLabel();layout.addWidget(self.summary)
        self.list.itemChanged.connect(self.update_count)
        form=Q.QFormLayout();layout.addLayout(form)
        self.space=Q.QLineEdit();self.space.setPlaceholderText('From file, or enter e.g. 9 or 8, 12, 20')
        self.time=Q.QLineEdit();self.time.setPlaceholderText('From file, or enter e.g. 2.5')
        form.addRow('Centroid spacing (µm, XYZ)',self.space)
        form.addRow('Frame / display interval (ms)',self.time)
        self.override=Q.QCheckBox('Use these entries even when the file supplies calibration')
        layout.addWidget(self.override)
        note=Q.QLabel('Coordinates in physical tracks are already in mm. Missing centroid calibration must be entered before playback. Files play in the listed order.')
        note.setWordWrap(True);layout.addWidget(note)
        self.buttons=Q.QDialogButtonBox(Q.QDialogButtonBox.Open|Q.QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.validate);self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        checked={Path(p) for p in state.get('files',[])}
        for p in state.get('available',state.get('files',[])):
            self.add([Path(p)],Path(p) in checked)
        if state.get('space'): self.space.setText(', '.join(format(v,'g') for v in state['space']))
        if state.get('interval'): self.time.setText(format(state['interval'],'g'))
        self.override.setChecked(bool(state.get('override')))
        self.update_count()

    def add(self,paths,checked=True):
        for path in paths:
            p=Path(path).resolve()
            if p in self.paths:
                if checked:self.paths[p].setCheckState(QtCore.Qt.Checked)
                continue
            item=Q.QListWidgetItem(f'{p.name}     {p.parent}')
            self.paths[p]=item
            item.setToolTip(str(p));item.setData(QtCore.Qt.UserRole,str(p))
            item.setFlags(item.flags()|QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.Checked if checked else QtCore.Qt.Unchecked)
            self.list.addItem(item)
        self.update_count()

    def rows(self):
        return [self.list.item(i) for i in range(self.list.count())]

    def clear_list(self):
        self.paths.clear();self.list.clear();self.update_count()

    def check(self,on):
        self.list.blockSignals(True)
        for item in self.rows(): item.setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)
        self.list.blockSignals(False);self.update_count()

    def add_files(self):
        files,_=Q.QFileDialog.getOpenFileNames(self,'Add MATLAB track files',str(self.folder),'MATLAB files (*.mat);;All files (*)')
        if files: self.folder=Path(files[0]).parent;self.add(sorted(files,key=str.casefold))

    def add_folder(self):
        result=Q.QFileDialog.getExistingDirectory(self,'Add a folder of MAT files',str(self.folder))
        if not result:return
        self.folder=Path(result)
        try:self.add(files_in(self.folder))
        except ValueError as e:Q.QMessageBox.warning(self,'No track files',str(e))

    def update_count(self):
        n=sum(i.checkState()==QtCore.Qt.Checked for i in self.rows())
        self.summary.setText(f'{n} of {self.list.count()} files selected')
        self.buttons.button(Q.QDialogButtonBox.Open).setEnabled(bool(n))

    def validate(self):
        import math
        try:
            values=[float(v) for v in self.space.text().replace(',',' ').split()]
            dt=float(self.time.text()) if self.time.text().strip() else None
            if len(values) not in (0,1,3) or any(not math.isfinite(x) or x<=0 for x in values):
                raise ValueError('Enter one positive spacing or three positive XYZ spacings in µm.')
            if dt is not None and (not math.isfinite(dt) or dt<=0): raise ValueError('Enter a positive interval in milliseconds.')
        except ValueError as e:Q.QMessageBox.warning(self,'Check calibration',str(e));return
        self.result_state=dict(folder=str(self.folder),files=[i.data(QtCore.Qt.UserRole) for i in self.rows() if i.checkState()],
                               available=[i.data(QtCore.Qt.UserRole) for i in self.rows()],
                               space=values or None,interval=dt,override=self.override.isChecked())
        self.accept()


class ImportJob(QtCore.QThread):
    status=QtCore.pyqtSignal(str)
    def __init__(self,build):
        super().__init__()
        self.build=build;self.cache=None;self.error=None
    def run(self):
        try:self.cache=self.build(self.update)
        except Exception as e:self.error=e
    def update(self,message):
        if self.isInterruptionRequested(): raise InterruptedError('Import cancelled.')
        self.status.emit(message)


def prepare_with_progress(parent,build):
    job=ImportJob(build)
    dialog=Q.QProgressDialog('Checking selection…','Cancel',0,0,parent)
    dialog.setWindowTitle('Preparing selected MAT files')
    dialog.setMinimumDuration(0);dialog.setWindowModality(QtCore.Qt.ApplicationModal)
    # Run the worker to completion before releasing its thread or its cache lock.
    loop=QtCore.QEventLoop()
    job.status.connect(dialog.setLabelText);dialog.canceled.connect(job.requestInterruption)
    job.finished.connect(loop.quit)
    dialog.show();job.start();loop.exec_();job.wait();dialog.close()
    if job.isInterruptionRequested() or isinstance(job.error,InterruptedError): return None
    if job.error: raise job.error
    return job.cache
