"""Check the new assets and exercise the actual Qt reconstruction widget offscreen."""
from pathlib import Path
import sys
import os
import json
root=Path(sys.argv[1]).resolve()
sys.path[:0]=[str(root/'dependencies'),str(root/'src')]
sys.dont_write_bytecode=True
import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QEventLoop,QTimer
from ulmvis.app.reconstruction_view import ReconstructionView
app=QApplication([])
panel=ReconstructionView(root/'assets/vessel')
panel.resize(1400,900)
panel.show(); app.processEvents()
loop=QEventLoop(); QTimer.singleShot(2500,loop.quit); loop.exec()
for name in ['surface','skeleton','tracks']:
    panel.layers[name].setChecked(False); app.processEvents()
    assert not getattr(panel,{'surface':'surface_actor','skeleton':'skeleton_actor','tracks':'track_actor'}[name]).visibility
    panel.layers[name].setChecked(True); app.processEvents()
    assert getattr(panel,{'surface':'surface_actor','skeleton':'skeleton_actor','tracks':'track_actor'}[name]).visibility
panel.layers['skeleton'].setChecked(False)
panel.layers['tracks'].setChecked(False)
panel.opacity.setValue(50); app.processEvents()
assert abs(panel.surface_actor.prop.opacity-.5)<1e-8
panel.opacity.setValue(100)
panel.camera(panel.plotter.view_xy); app.processEvents()
panel.camera(panel.plotter.view_isometric); app.processEvents()
out=root/'outputs/full_space_20um'
panel.plotter.screenshot(str(out/'full_space_preview.png'))
panel.grab().save(str(out/'full_space_window.png'))
result={'passed':True,'actual_Qt_widget_loaded':True,'layer_toggles':True,'opacity':True,'camera':True,'screenshot':True,'display_test':'native Windows Qt and VTK rendering'}
(out/'viewer_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result),flush=True)
panel.shutdown(); panel.close(); app.processEvents()
