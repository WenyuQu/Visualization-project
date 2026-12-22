"""The saved branch view is local to the matching acquisition and the detail button."""
from types import SimpleNamespace

import numpy as np
import pytest

from ulmvis.measured.view_presets import viewer_home


def recording():
    return dict(
        blocks=168, heads=16626256, tracks=5747763,
        world_bounds=[[0.0826903731, -0.0086202249, 0.0009719537],
                      [10.5816755295, 11.1204528809, 13.7273626328]],
        counts_per_block=[
            166589, 112923, 99238, 102942, 103137, 108969, 103798, 105175, 107212, 104296,
            77827, 96613, 113153, 88141, 120418, 100908, 110793, 108240, 108728, 120255,
            115037, 101004, 105307, 104561, 99316, 98319, 97672, 98013, 99950, 120055,
            110636, 125635, 111499, 100471, 93343, 88293, 108326, 103544, 110412, 112236,
            103400, 109339, 84000, 96168, 92347, 105619, 115292, 94875, 100123, 101823,
            87232, 100550, 100525, 101122, 105387, 89925, 119464, 92057, 85560, 99341,
            93298, 81519, 110242, 103665, 101753, 107772, 121441, 96765, 113051, 104456,
            110050, 77131, 110939, 111778, 84710, 100255, 89601, 97018, 86092, 90918,
            107665, 98785, 88905, 74605, 101279, 94593, 80620, 99216, 91108, 92468,
            102534, 91416, 94132, 105217, 95013, 84304, 114147, 99803, 81717, 93770,
            88214, 84569, 104500, 86047, 82660, 93647, 77648, 103278, 105607, 99444,
            101590, 99517, 99076, 96130, 95136, 90745, 96541, 93357, 89590, 91445,
            96406, 99155, 95145, 94693, 104315, 88821, 88669, 99415, 83133, 102777,
            95696, 95633, 113995, 86943, 99430, 96094, 101129, 86973, 102668, 80062,
            103718, 97104, 111440, 110188, 93248, 75066, 87312, 87172, 82985, 106303,
            101951, 111131, 100328, 97802, 93460, 95275, 83197, 108055, 94764, 83020,
            97502, 91768, 100074, 92386, 108699, 100953, 93209, 97369,
        ],
    )


def dataset(meta):
    return SimpleNamespace(meta=meta, home=lambda mode, aspect: (mode, aspect))


@pytest.mark.parametrize("aspect", [16/9, 4/3, 2.4])
def test_saved_branch_fits_and_survives_reordering(aspect):
    meta = recording()
    meta["counts_per_block"].reverse()
    view = viewer_home(dataset(meta), "detail", aspect)
    np.testing.assert_allclose(view.center, [5.28, 8.38, 8.745])
    np.testing.assert_allclose(view.axes @ view.axes.T, np.eye(3), atol=1.e-7)
    assert np.linalg.det(view.axes) == pytest.approx(1.)
    assert view.height == pytest.approx(max(1.22625, 2.18/aspect))
    assert view.slab == pytest.approx(.76)


def test_unrelated_runs_and_overviews_keep_their_own_framing():
    meta = recording()
    for mode in ("side", "front"):
        assert viewer_home(dataset(meta), mode, 1.5) == (mode, 1.5)
    different_counts = recording()
    different_counts["counts_per_block"][0] += 1
    different_counts["counts_per_block"][1] -= 1
    shifted = recording()
    shifted["world_bounds"][0][0] += .1
    for other in ({}, dict(meta, blocks=1), dict(meta, counts_per_block=None), different_counts, shifted):
        assert viewer_home(dataset(other), "detail", 1.5) == ("detail", 1.5)
