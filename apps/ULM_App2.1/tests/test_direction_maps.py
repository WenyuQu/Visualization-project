"""Small exact examples exercise counting independently of the active camera."""
import json

import numpy as np
import pytest

from ulmvis.app.direction_maps import compute, defaults, render, save_counts


def test_planar_interleaved_votes_and_export(tmp_path):
    # Two opposite tracks share the first bin. Repeated visits count only once.
    xy = np.array([[0, .1], [0, 1.1], [0, .2], [0, .15], [0, 1.1], [0, .1],
                   [3, 2], [4, 2], [6, 0]])
    ids = np.array([41, 9, 41, 9, 41, 9, 70, 70, 77])
    opts = dict(defaults(xy, "UV"), bin_um=1000, limit=1)
    meta, grids = compute(xy, ids, "UV", opts)
    assert meta["counts"] == dict(total_tracks=4, short=1, zero_vertical_displacement=1,
                                  directional_tracks=2, input_positions=9)
    assert meta["panels"][0]["track_bin_pairs"] == 4
    assert meta["panels"][0]["vertical"] == "V"
    for a in grids.values():
        np.testing.assert_array_equal(a, [[1], [1]])
    assert render(meta, grids).startswith(b"\x89PNG")
    save_counts(tmp_path/"map.npz", meta, grids)
    with np.load(tmp_path/"map.npz", allow_pickle=False) as z:
        assert json.loads(str(z["metadata_json"])) == meta
        for name, expected in grids.items():
            np.testing.assert_array_equal(z[name], expected)


def test_slabs_and_translation():
    # Both tracks move toward +Z. Only their first position falls in the Y slab.
    xyz = np.array([[-1., -1., 0], [-1., -1., 0], [0, 1., 1], [0, 1., 2]])
    ids = np.array([0, 1, 0, 1])
    opts = dict(defaults(xyz, "XYZ"), bin_um=1000, limit=1, thickness=2.,
                y=[20.], x=[10.], offset=[10.,20.,30.])
    meta, grids = compute(xyz, ids, "XYZ", opts)
    a,b = meta["panels"]
    assert a["positions"] == 2 and b["positions"] == 4
    assert a["extent_mm"] == [9,11,30,33]
    assert a["interval_mm"] == [19,21]
    assert a["normal"] == "Y" and b["normal"] == "X"
    assert grids["plane_01_positive"][0,0] == 2
    assert grids["plane_02_positive"].sum() == 4
    assert not grids["plane_01_negative"].any()
    assert not grids["plane_02_negative"].any()
    _, unshifted = compute(xyz, ids, "XYZ", dict(opts,y=[0.],x=[0.],offset=[0.]*3))
    for k in grids:
        np.testing.assert_array_equal(grids[k], unshifted[k])
    single, values = compute(xyz, ids, "XYZ", dict(opts,y=[]))
    assert single["panels"][0]["horizontal"] == "Y"
    assert render(single, values).startswith(b"\x89PNG")


@pytest.mark.parametrize("changes", [dict(minimum=4), dict(bin_um=0), dict(bin_um=.001),
                                    dict(y=[],x=[]), dict(thickness=-1), dict(offset=[0]),
                                    dict(y=[1e6],x=[]), dict(x=[np.nan]), dict(limit=0)])
def test_invalid_or_empty_selection(changes):
    xyz = np.array([[0.,0.,0.],[1.,1.,1.]])
    with pytest.raises(ValueError):
        compute(xyz, np.array([0,0]), "XYZ", dict(defaults(xyz,"XYZ"), **changes))


def test_dialog_generation_reload_and_invalidation(tmp_path):
    from time import monotonic, sleep
    from PySide6 import QtWidgets as W
    from ulmvis.app.direction_dialog import DirectionDialog

    app = W.QApplication.instance() or W.QApplication([])
    points = np.array([[0., 0.], [1., 1.]])
    for first in (True, False):
        dlg = DirectionDialog(None, points, np.array([0, 0]), "XZ", tmp_path, "example")
        dlg.show()
        if first:
            dlg.step.setText("100")
            dlg.build.click()
            dlg.reject()
            assert dlg.isVisible()
        deadline = monotonic() + 20
        while dlg.result is None and monotonic() < deadline:
            app.processEvents()
            sleep(.01)
        assert dlg.result is not None, dlg.status.text()
        assert dlg.result[0]["settings"]["bin_um"] == 100
        assert dlg.png.isEnabled() and dlg.npz.isEnabled()
        dlg.down.toggle()
        assert not dlg.png.isEnabled() and not dlg.npz.isEnabled()
        dlg.reject()
        dlg.deleteLater()
        app.processEvents()


def test_exact_micrometre_edge():
    xy = np.array([[0., 0.], [1.125, 1.125]], dtype=np.float32)
    _, grids = compute(xy, np.array([1, 1]), "XZ", dict(defaults(xy, "XZ"), bin_um=9))
    assert grids["plane_01_positive"][125, 125] == 1
