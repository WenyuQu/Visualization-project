"""Synthetic regression checks for independent macro style and branch colour choices."""
from types import SimpleNamespace
import json
import sys

import numpy as np
import pytest

from ulmvis.measured.styles import LOOKS, COLOURS, viewer_app

pytest.importorskip("numba")
pytest.importorskip("cv2")
sys.path.insert(0, str(viewer_app()))
try:
    import branch_colours as bc
    import cinematic
    from renderer import Camera
    from speed_colour import NO_SPEEDS
    from spectral_flow import sparse_floor
finally:
    sys.path.pop(0)


def scene(folder, n=18):
    dtype = [('p', 'f4', 3), ('uid', 'u4'), ('prev', 'i4'), ('span', 'u2'),
             ('hue', 'u1'), ('support', 'u1')]
    rows = np.zeros(n*6, dtype=dtype)
    rows['uid'] = np.tile(np.arange(n)+1, 6)
    rows['prev'] = np.arange(n*6)-n
    rows['prev'][:n] = -1
    rows['span'] = 6
    rows['support'] = 255
    rows['p'][:, 0] = np.repeat(np.linspace(-.05,.05,6), n)
    rows['hue'][n-1::n] = 1
    world = [[-1.,-1.,-1.],[1.,1.,1.]]
    return SimpleNamespace(rows=rows, folder=folder, single_acquisition=True,
                           corners=np.array(world), frames=np.arange(0,7*n,n),
                           meta=dict(world_bounds=world, blocks=1, tracks=n, track_ends=[n]))


def test_independent_presets():
    assert LOOKS[0] == ('Side lighting','studio') and ('Cinematic','macro') in LOOKS
    assert COLOURS == (('Flow direction','direction'), ('Track speed','speed'))
    assert cinematic.HISTORY == 28


def test_even_and_odd_acquisitions_must_agree():
    file = np.repeat(np.arange(6), 3)
    edge = np.zeros_like(file)
    assert bc._majorities(edge, file, file % 2, 1).tolist() == [2]
    assert bc._majorities(edge, file, np.ones_like(file), 1).tolist() == [1]
    assert bc._majorities(edge[:15], file[:15], np.zeros(15), 1).tolist() == [2]


def test_one_busy_file_cannot_outvote_other_recordings():
    file = np.repeat(np.arange(6), [200,3,3,3,3,3])
    assert bc._majorities(np.zeros_like(file),file,(file == 0).astype(int),1).tolist() == [0]


def test_equally_close_branches_keep_original_hue():
    uid = np.array([1,2])
    labels = np.full(3,2,'u1')
    tangent = np.array([[1.,0.,0.],[0.,1.,0.]])
    bc._attach(uid,np.full((2,2),.02),np.array([[0,1],[0,1]]),np.array([0,1]),tangent,
               np.array([.1,.1]),np.array([0,1],'u1'),tangent,np.array([False,True]),labels)
    assert labels.tolist() == [2,2,1]


def test_render_only_consensus_does_not_mutate_observations(tmp_path):
    data = scene(tmp_path)
    raw = data.rows.copy()
    palette = bc.build(data)
    assert palette.method == "Local 3D consensus"
    assert palette.assigned == 18
    copy = palette.paint(data.rows)
    assert np.all(copy['hue'] == 0)
    np.testing.assert_array_equal(raw, data.rows)
    for key in ('uid','prev','span','p','support'):
        np.testing.assert_array_equal(copy[key], raw[key])


def test_no_majority_keeps_all_hues(tmp_path):
    data = scene(tmp_path)
    data.rows['hue'] = data.rows['uid'] % 2
    p = bc.build(data)
    assert p.assigned == 0 and p.method == "Original track hues"
    np.testing.assert_array_equal(data.rows, p.paint(data.rows))


def test_physical_tracks_can_split_but_must_match_source(tmp_path):
    data = scene(tmp_path/'measured'/'selections'/'run')
    j = tmp_path/'jerman'
    j.mkdir()
    cal = dict(kind='tracks', frame_ms=2., space_source='physical mm')
    item = dict(sha256='abc', calibration=cal, tracks=2, rows=108)
    (j/'run.json').write_text(json.dumps(dict(input_files=[item])))
    np.savez(j/'native_graph.npz', xyz=[[0.,0.,0.]], tangent=[[1.,0.,0.]], uv=[[0,1]],
             branch=[0], diameter_um=[0.], branch_diameter_um=[100.], source_radius_mm=[.05])
    data.meta['inputs'] = [dict(sha256='abc', tracks=18, source_samples=108, **cal)]
    assert bc._graph(data)[3][0] == pytest.approx(.05)
    data.meta['inputs'][0]['source_samples'] = 99
    assert bc._graph(data) is None
    data.meta['inputs'][0].update(source_samples=108,sha256='def')
    assert bc._graph(data) is None


def test_macro_does_not_move_or_reweight_observations_when_recoloured(tmp_path):
    data = scene(tmp_path)
    table = np.full((19,3),255,'u1')
    args = (*cinematic.normals(data), sparse_floor(data))
    raw = cinematic.pack(data.rows,table,NO_SPEEDS,cinematic.NO_LABELS,*args)
    tagged = cinematic.pack(data.rows,table,NO_SPEEDS,bc.build(data).labels,*args)
    assert np.count_nonzero(raw[:,8] != tagged[:,8]) == 6
    np.testing.assert_array_equal(raw[:,:8],tagged[:,:8])
    np.testing.assert_array_equal(raw[:,9:],tagged[:,9:])


@pytest.mark.skipif(sys.platform != 'win32', reason='Direct3D 11 software rasterizer')
def test_macro_warp_readback_and_depth_slice(tmp_path):
    data = scene(tmp_path)
    cam = Camera(np.zeros(3),np.eye(3),1.,.10)
    table = np.full((19,3),255,'u1')
    engine = cinematic.MacroRenderer(data, 'warp')
    def draw():
        return engine.draw(data,table,NO_SPEEDS,cinematic.NO_LABELS,cam,6,None,243,155,False)
    a, n = draw()
    assert n == 18 and a.shape == (155,243,3) and a.max() > 80
    cam.center[2] = .5
    b, n = draw()
    assert n == 0 and b.max() < 50
    cam.center[2] = 0.
    np.testing.assert_array_equal(a,draw()[0])


@pytest.mark.skipif(sys.platform != 'win32', reason='Direct3D 11 software rasterizer')
def test_macro_direction_colours_survive_zoom_and_refocus(tmp_path):
    """Sample separated dot centres in the foreground, focal and rear layers."""
    data = scene(tmp_path, 3)
    data.rows['p'] = np.tile([[-.25, 0., 0.], [.25, 0., 0.], [0., 0., 0.]], (6, 1))
    data.rows['hue'] = np.tile([0, 1, 2], 6)
    table = np.full((4, 3), 255, 'u1')
    engine = cinematic.MacroRenderer(data, 'warp')
    cam = Camera(np.zeros(3), np.eye(3), 1.)
    # Branch consensus swaps the first two assignments and leaves the third uncertain.
    for labels in (cinematic.NO_LABELS, np.array([2, 1, 0, 2], 'u1')):
        for height in (2.41, 12.05, .6025):
            cam.height = height
            dx = round(.25 * 241 / height)
            for depth in (1., 0., -1.):
                cam.center[2] = depth
                rgb, count = engine.draw(data, table, NO_SPEEDS, labels, cam, 1, None, 401, 241, False)
                assert count == 3
                # Subtract the empty background. Opacity and edge softness may change.
                row = rgb[120].astype(float) - rgb[0, 0]
                gold, blue = row[200 - dx], row[200 + dx]
                if labels.size:
                    gold, blue = blue, gold
                assert gold[0] > 40 and gold[1] > .60 * gold[0] > gold[2]
                assert blue[2] > 40 and blue[1] > .50 * blue[2] > blue[0]
                lilac = row[200]
                assert min(lilac) > .65 * max(lilac) > 10


def test_positive_depth_pick_weight_has_no_zoom_cliff():
    # A near-side vessel 4 mm towards the camera used to receive almost no weight.
    for support in (.12, .45, .9):
        close = cinematic._pick_weight(.8, support, 0., 4., 1., 1., 0)
        wide = cinematic._pick_weight(.8, support, 0., 4., .1, 1., 0)
        assert close == pytest.approx(wide)
        assert close > .10
        if support >= .45:
            assert close > cinematic._pick_weight(.8, support, 0., -4., 1., 1., 0)
    assert cinematic._pick_weight(.8, .75, 0., 0., 1., 1., 0) > close


@pytest.mark.skipif(sys.platform != 'win32', reason='Direct3D 11 software rasterizer')
def test_foreground_survives_zoom_and_still_obeys_explicit_slice(tmp_path):
    data = scene(tmp_path, 1)
    data.rows['p'] = [0., 0., 4.]
    data.rows['hue'] = 0
    data.corners[1, 2] = 5.
    table = np.full((2,3),255,'u1')
    cam = Camera(np.zeros(3),np.eye(3),12.,0.)
    engine = cinematic.MacroRenderer(data, 'warp')
    def draw():
        return engine.draw(data,table,NO_SPEEDS,cinematic.NO_LABELS,cam,6,None,401,241,False)
    for height in (12.,8.,6.,5.,4.,2.,1.):
        cam.height = height
        image, count = draw()
        assert count == 1
        assert int(image[120,200,0])-int(image[0,0,0]) > 40
    cam.slab = .5
    clipped, count = draw()
    assert count == 0 and clipped.max() < 50
    cam.center[2] = 4.
    refocused, count = draw()
    assert count == 1 and refocused[120,200,0] > 100


@pytest.mark.skipif(sys.platform != 'win32', reason='Direct3D 11 software rasterizer')
def test_foreground_visible_over_an_opaque_crossing(tmp_path):
    data = scene(tmp_path, 2)
    data.corners[1, 2] = 5.
    data.rows['p'][::2] = [0., 0., 4.]
    data.rows['p'][1::2] = [0., 0., 0.]
    table = np.full((3,3),255,'u1')
    cam = Camera(np.zeros(3),np.eye(3),1.,0.)
    engine = cinematic.MacroRenderer(data, 'warp')
    image, count = engine.draw(data,table,NO_SPEEDS,cinematic.NO_LABELS,cam,6,None,401,241,False)
    # A gold foreground needs to remain visible even when every subsequent
    # source observation in the focal layer is blue.
    assert count == 2 and image[120,200,0] > 70


def test_macro_cutaway_tracks_a_world_point_and_protects_the_focal_layer():
    point = np.array([.96, .5, 0.])
    cam = Camera(np.zeros(3), np.eye(3), 2., focus_point=tuple(point))
    for degrees, height in ((0, 2.), (24, .8), (-35, 1.3)):
        c = cam.copy()
        c.orbit(np.deg2rad(degrees), .1)
        c.height = height
        # Move the camera sideways and restore the chosen focus depth.
        c.center += .1*c.axes[1]
        c.center += ((point-c.center) @ c.axes[2])*c.axes[2]
        x, y, _ = c.axes @ (point-c.center)
        params = cinematic.view(c, 601, 401, False, 0., True)
        gain = cinematic._transmission
        assert gain(x, y, .55, params) == 0.
        assert gain(x, y, .06, params) == gain(x, y, -1., params) == 1.
        assert 0. < gain(x, y, .19, params) < 1.
        assert 0. < gain(x+1.55*params[7, 2], y, 1., params) < 1.
        assert gain(x+2.2*params[7, 2], y, .8, params) == 1.
        c.focus_point = None
        assert gain(x, y, 9., cinematic.view(c, 601, 401, False, 0., True)) == 1.


def test_macro_uses_an_eligible_centreline_without_moving_the_focus(tmp_path):
    from scipy.spatial import cKDTree
    data = scene(tmp_path)
    data._macro_graph = (cKDTree([[.21, 0., .06]]), [0], np.array([[.8, 0., .6]]), [.16], 1)
    cam = Camera(np.zeros(3), np.eye(3), 2., focus_point=(.2, 0., 0.))
    settings = cinematic.view(cam, 600, 400, False, 0., True, data)
    assert np.allclose(settings[7,:2], [.2, 0.])
    assert settings[7, 3] >= .22
    # A tilted segment stays protected on its near side.
    assert cinematic._transmission(.55, 0., .44, settings) == 1.
    assert cinematic._transmission(-.15, 0., .44, settings) == 0.
    assert cinematic._transmission(.83, 0., 1.5, settings) == 0.
    assert cinematic._transmission(.2, .63, 1.5, settings) > .5
    cam.focus_point = (-.4, .2, 0.)
    fallback = cinematic.view(cam, 600, 400, False, 0., True, data)
    assert np.array_equal(fallback[8], [1.,0.,1.,0.])


@pytest.mark.skipif(sys.platform != 'win32', reason='Direct3D 11 software rasterizer')
def test_macro_cutaway_removes_foreground_from_both_layers_and_picking(tmp_path):
    data = scene(tmp_path, 2)
    data.rows['p'][::2] = [.3, -.1, .8]
    data.rows['p'][1::2] = [.3, -.1, 0.]
    table = np.full((3,3),255,'u1')
    cam = Camera(np.zeros(3), np.eye(3), 1.2)
    engine = cinematic.MacroRenderer(data, 'warp')
    def draw():
        return engine.draw(data, table, NO_SPEEDS, cinematic.NO_LABELS, cam, 6, None, 401, 241, False)
    full, n = draw()
    assert n == 2
    cam.focus_point = (.3, -.1, 0.)
    clear, n = draw()
    assert n == 1 and int(full[140,260,0])-int(clear[140,260,0]) > 50
    # Removing only the front dot must match a slice containing just the blue dot.
    cam.focus_point = None
    cam.slab = .1
    sliced, n = draw()
    assert n == 1 and np.array_equal(clear, sliced)
    cam.slab = 0.
    restored, n = draw()
    assert n == 2 and np.array_equal(restored, full)
    cam.focus_point = (.3, -.1, 0.)
    params = cinematic.view(cam, 401, 241, False, 0., True, data)
    def hit(end):
        return cinematic._hit(data.rows, np.array([10, end]), np.array([[0, 1]]),
                              table, 0., True, cam.center, cam.axes, 0., 200.,
                              60., -20., 10., 241, params, 12., 0)[0]
    assert hit(11) == -1 and hit(12) == 11


def test_macro_film_tracks_the_selected_endpoint_when_the_camera_moves():
    from ulmvis.app.film_scene import Pose, Scene
    a = Pose(np.zeros(3), np.eye(3), 4.)
    b = Pose(np.array([.5,0.,0.]), np.eye(3), 2., focus=np.array([.4,.5,.2]))
    scene = Scene.__new__(Scene)
    mid = scene._macro_focus(scene.between(a,b,.5), a,b,.5)
    assert np.allclose(mid.focus, b.focus)
    assert mid.focus_strength == pytest.approx(.5)
    assert mid.depth() == pytest.approx(.1)
    orbit = b.orbit(45.)
    mid = scene._macro_focus(scene.between(b, orbit, .5), b, orbit, .5)
    assert np.allclose(mid.focus, b.focus) and mid.focus_strength == 1.
    assert mid.depth() == pytest.approx((b.focus-mid.center) @ mid.axes[2])


@pytest.mark.skipif(sys.platform != 'win32', reason='Direct3D 11 software rasterizer')
def test_macro_resolved_dot_retains_a_soft_narrow_edge_on_zoom(tmp_path):
    """Measure the red channel of an isolated gold dot along its right radius."""
    data = scene(tmp_path, 1)
    data.rows['p'] = 0.
    data.rows['hue'] = 0
    table = np.full((2,3),255,'u1')
    engine = cinematic.MacroRenderer(data, 'warp')
    radii = []
    for height in (.85, .50, .35):
        cam = Camera(np.zeros(3), np.eye(3), height)
        rgb, count = engine.draw(data, table, NO_SPEEDS, cinematic.NO_LABELS,
                                 cam, 1, None, 641, 441, False)
        assert count == 1
        red = rgb[220,320:,0].astype(float)
        assert red[0] - red[-1] > 160
        profile = (red-red[-1])/(red[0]-red[-1])

        def crossing(level):
            i = int(np.flatnonzero(profile < level)[0])
            return i-1 + (profile[i-1]-level)/(profile[i-1]-profile[i])

        radii.append(crossing(.5))
        # Leave a visible transition while avoiding a wide, hazy border.
        assert .8 < crossing(.20)-crossing(.80) < 2.4
    assert radii[0] < radii[1] < radii[2] and radii[2] > 2.*radii[0]


@pytest.mark.skipif(sys.platform != 'win32', reason='Direct3D 11 software rasterizer')
@pytest.mark.parametrize('z', [-1.25, 0., 1.25])
def test_macro_resolves_separated_dots_across_depth_and_pan(tmp_path, z):
    """Translation must preserve both the sharp pair and the defocused pattern."""
    data = scene(tmp_path, 2)
    data.corners[:, 2] = [-2., 2.]
    # At 300 px/mm the two recorded centres are twelve pixels apart.
    data.rows['p'][::2] = [-.02, 0., z]
    data.rows['p'][1::2] = [.02, 0., z]
    data.rows['hue'] = 0
    table = np.full((3,3), 255, 'u1')
    engine = cinematic.MacroRenderer(data, 'warp')
    cam = Camera(np.zeros(3), np.eye(3), 441/300.)
    def profile():
        rgb, count = engine.draw(data, table, NO_SPEEDS, cinematic.NO_LABELS,
                                 cam, 1, None, 641, 441, False)
        assert count == 2
        return rgb[220, :, 0].astype(int)
    red = profile()
    if z == 0.:
        assert min(red[314], red[326]) - red[320] > 45
        assert abs(red[320]-red[0]) <= 2
    else:
        # Light from the two out-of-focus dots now reaches the gap between them.
        assert red[320] - red[0] > 15
        assert min(red[314], red[326]) > red[320]
    cam.center[0] += 1./300.
    np.testing.assert_allclose(profile()[300:340], red[301:341], atol=2)


@pytest.mark.skipif(sys.platform != 'win32', reason='Direct3D 11 software rasterizer')
@pytest.mark.parametrize('side', [-1., 1.])
def test_macro_focus_band_and_continuous_depth_spread(tmp_path, side):
    """Check radial spread independently of changes in brightness or pigment."""
    data = scene(tmp_path, 1)
    data.rows['p'] = 0.
    data.rows['hue'] = 0
    data.corners[:, 2] = [-5., 5.]
    engine = cinematic.MacroRenderer(data, 'warp')
    table = np.full((2, 3), 255, 'u1')
    cam = Camera(np.zeros(3), np.eye(3), 1.14)
    def draw(depth):
        cam.center[2] = -side * depth
        image, n = engine.draw(data, table, NO_SPEEDS, cinematic.NO_LABELS,
                               cam, 1, None, 801, 601, False)
        assert n == 1
        return image
    sharp = draw(0.)
    # The existing rear visibility gain varies slightly even inside the sharp
    # band. Compare the illuminated footprint independently of that gain.
    near = draw(.1)
    np.testing.assert_array_equal(np.any(sharp != sharp[0, 0], axis=2),
                                  np.any(near != near[0, 0], axis=2))
    y, x = np.ogrid[-300:301, -400:401]
    def radius(image):
        red = image[:, :, 0].astype(float)
        signal = np.maximum(0., red - red[0, 0])
        return np.sqrt(np.sum((x*x+y*y)*signal)/signal.sum())
    assert abs(radius(near) - radius(sharp)) < .001
    widths = [radius(draw(d)) for d in (0., .4, .8, 1.25, 2., 4.)]
    assert np.all(np.diff(widths) > 0)
    assert widths[-1] > 2 * widths[0]
    np.testing.assert_array_equal(sharp, draw(0.))


@pytest.mark.skipif(sys.platform != 'win32', reason='Direct3D 11 software rasterizer')
def test_macro_defocused_edge_does_not_pop_during_pan(tmp_path):
    """Light may overlap the frame while the recorded centre is outside."""
    data = scene(tmp_path, 1)
    data.rows['p'] = [202. * 1.14 / 241., 0., -2.5]
    data.rows['hue'] = 0
    data.corners[:, 2] = [-3., 3.]
    engine = cinematic.MacroRenderer(data, 'warp')
    table = np.full((2, 3), 255, 'u1')
    cam = Camera(np.zeros(3), np.eye(3), 1.14)
    def draw(width):
        return engine.draw(data, table, NO_SPEEDS, cinematic.NO_LABELS,
                           cam, 1, None, width, 241, False)
    crop, outside = draw(401)
    full, inside = draw(441)
    assert outside == 0 and inside == 1
    assert int(crop[120, -1, 0]) - int(crop[0, 0, 0]) > 20
    np.testing.assert_allclose(crop, full[:, 20:-20], atol=1)


@pytest.mark.skipif(sys.platform != 'win32', reason='Direct3D 11 software rasterizer')
def test_macro_clear_focus_keeps_near_and_far_dots_sharp(tmp_path):
    data = scene(tmp_path, 1)
    data.rows['p'] = 0.
    data.rows['hue'] = 0
    data.corners[:, 2] = [-6., 6.]
    table = np.full((2, 3), 255, 'u1')
    engine = cinematic.MacroRenderer(data, 'warp')
    cam = Camera(np.zeros(3), np.eye(3), 1.14, macro_depth=0.)
    assert cam.copy().macro_depth == 0.

    def draw(z):
        cam.center[2] = -z
        return engine.draw(data, table, NO_SPEEDS, cinematic.NO_LABELS,
                           cam, 1, None, 401, 241, False)

    sharp, n = draw(0.)
    assert n == 1 and sharp.max() > 100
    for depth in (-4., -.35, .35, 4.):
        image, n = draw(depth)
        assert n == 1
        np.testing.assert_array_equal(image, sharp)
    # Manual slicing still uses the original depth, even with the lens off.
    cam.slab = .5
    assert draw(4.)[1] == 0
    cam.slab = 0.
    cam.macro_depth = 1.
    cam.focus_point = (0., 0., -4.)
    assert draw(4.)[1] == 0
    cam.focus_point = None
    cam.macro_depth = 0.
    np.testing.assert_array_equal(draw(4.)[0], sharp)


def test_macro_current_view_and_bookmark_keep_cleared_focus():
    from ulmvis.app.film_scene import Scene, pose_from_view
    view = dict(position=[0., 0., 8.], target=[0., 0., 0.], up=[0., 1., 0.],
                height_mm=2., focus=None)
    a = pose_from_view(view)
    b = pose_from_view(dict(view, focus=[.3, .2, .4]))
    scene = Scene.__new__(Scene)
    assert a.macro_depth == a.orbit(60.).macro_depth == 0.
    assert b.macro_depth == 1.
    for end, expected in ((a.orbit(45.), 0.), (b, .5)):
        mid = scene._macro_focus(scene.between(a, end, .5), a, end, .5)
        assert mid.macro_depth == pytest.approx(expected)
    c = pose_from_view(dict(view, focus=[-.1, .2, .4]))
    mid = scene._macro_focus(scene.between(b, c, .5), b, c, .5)
    assert mid.macro_depth == 1. and mid.focus_strength == 0.


@pytest.mark.skipif(sys.platform != 'win32', reason='Direct3D 11 software rasterizer')
def test_macro_crossing_uses_camera_depth_even_when_focus_is_clear(tmp_path):
    """The front colour must reverse with the eye, including within one optical layer."""
    data = scene(tmp_path, 2)
    data.rows['p'] = np.tile([[0., 0., .056], [0., 0., -.056]], (6, 1))
    table = np.full((3, 3), 255, 'u1')
    engine = cinematic.MacroRenderer(data, 'warp')
    cam = Camera(np.zeros(3), np.eye(3), 1., macro_depth=0.)

    def centre(labels=cinematic.NO_LABELS):
        rgb, n = engine.draw(data, table, NO_SPEEDS, labels, cam, 6, None, 121, 91, False)
        assert n == 2
        return rgb[45, 60].astype(int)

    for lens in (0., 1., .3, 0.):
        cam.macro_depth = lens
        cam.axes = np.eye(3)
        gold = centre()
        cam.axes = np.diag([-1., 1., -1.])
        blue = centre()
        assert gold[0] > gold[2] + 60
        assert blue[2] > blue[0] + 60
    # Switching the colour labels cannot determine which sample is in front.
    swapped = centre(np.array([2, 1, 0], 'u1'))
    assert swapped[0] > swapped[2] + 60


@pytest.mark.skipif(sys.platform != 'win32', reason='Direct3D 11 software rasterizer')
def test_macro_depth_order_includes_trails_and_reused_interpolation_slots(tmp_path):
    """The newest observation cannot overwrite a nearer trail, even in a different batch."""
    data = scene(tmp_path, 1)
    data.rows['p'] = [0., 0., .35]
    data.rows['hue'] = 0
    data.rows['p'][-1, 2] = -.55
    data.rows['hue'][-1] = 1
    table = np.full((2, 3), 255, 'u1')
    cam = Camera(np.zeros(3), np.eye(3), 1., macro_depth=0.)
    engine = cinematic.MacroRenderer(data, 'warp')

    def centre(z):
        heads = SimpleNamespace(rows=data.rows[-1:].copy())
        heads.rows['p'][0, 2] = z
        rgb, n = engine.draw(data, table, NO_SPEEDS, cinematic.NO_LABELS, cam,
                             6, heads, 121, 91, False)
        assert n == 1
        return rgb[45, 60].astype(int)

    first = centre(-.55)
    assert first[0] > first[2] + 30
    near = centre(.55)
    assert near[2] > near[0] + 30
    np.testing.assert_array_equal(centre(-.55), first)


@pytest.mark.skipif(sys.platform != 'win32', reason='Direct3D 11 software rasterizer')
@pytest.mark.parametrize("local_order", [False, True])
def test_macro_order_handles_partial_blocks_equal_depth_and_empty_frames(local_order):
    """Compare a shuffled multi-block exposure with a stable back-to-front reference."""
    device = cinematic.MacroDevice(True)
    if local_order and not device.supports_local:
        pytest.skip("Local sort requires the v4 renderer")
    device.local_order = local_order
    cam = Camera(np.zeros(3), np.eye(3), 1., macro_depth=0., performance=local_order)
    settings = cinematic.view(cam, 157, 135, False, 1., True)
    rng = np.random.default_rng(719)
    # Include repeated depths, both signs, and points on the camera plane.
    dots = np.zeros((1039, 12), 'f4')
    dots[:, :2] = rng.uniform(-.44, .44, (len(dots), 2))
    dots[:, 2] = rng.integers(-15, 16, len(dots)) / 32.
    dots[:, 3] = .032
    dots[:, 7] = dots[:, 10] = 1.
    dots[:, 8] = rng.integers(0, 2, len(dots))

    def draw(slot):
        return device.draw(157, 135, settings, [slot], [1.], False)

    device.upload(0, dots)
    first = draw(0)
    assert first.max() > 150
    device.upload(1, dots[np.argsort(dots[:, 2], kind="stable")])
    np.testing.assert_array_equal(first, draw(1))
    device.upload(1, dots[:0])
    assert draw(1).max() < 50
    np.testing.assert_array_equal(first, draw(0))
    # Equal depth retains insertion order.
    pair = dots[:2].copy()
    pair[:, :3] = 0.
    pair[:, 8] = [0, 1]
    device.upload(0, pair)
    assert draw(0)[67, 78, 2] > 160
    device.upload(0, pair[::-1].copy())
    assert draw(0)[67, 78, 0] > 160


@pytest.mark.skipif(sys.platform != 'win32', reason='Direct3D 11 software rasterizer')
def test_macro_pick_obeys_visible_order_for_both_camera_directions(tmp_path):
    data = scene(tmp_path, 2)
    data.rows['p'] = np.tile([[0., 0., -.5], [0., 0., .5]], (6, 1))
    data.tiles = np.column_stack((data.frames[:-1], data.frames[1:]))
    data.frustum = lambda *_: (None, np.array([[0, 1]]))
    cam = Camera(np.zeros(3), np.eye(3), 1., macro_depth=0.)
    table = np.full((3, 3), 255, 'u1')
    engine = cinematic.MacroRenderer(data, 'warp')
    for sign in (1., -1.):
        cam.axes = np.diag([sign, 1., sign])
        rgb, _ = engine.draw(data, table, NO_SPEEDS, cinematic.NO_LABELS, cam,
                             6, None, 121, 91, False)
        args = (data, cam, 6, None, table, rgb, 60.5, 45.5, 4.)
        xyz, frame = cinematic.pick(*args, False)
        assert frame == 6 and xyz[2] == .5*sign
        assert cinematic.pick(*args, True) == (2 if sign > 0 else 1)


def test_macro_weak_front_dot_does_not_steal_the_pick():
    rows = np.array([42, 73])
    hits = [(.5, 0, 0, .05, rows), (-.3, 0, 1, .9, rows)]
    assert cinematic._visible_sample(hits, False) == (73, 0)
    assert cinematic._visible_sample(hits, True) == (73, 0)
    # An opaque, older trail can be focused but cannot be selected as a live head.
    hits[0] = (.5, 1, 0, 1., rows)
    assert cinematic._visible_sample(hits, False) == (42, 1)
    assert cinematic._visible_sample(hits, True) is None


def test_macro_track_snap_cannot_jump_behind_a_trail(tmp_path):
    from picking import pick_displayed
    data = scene(tmp_path, 1)
    data.rows['p'] = [0., 0., .45]
    data.rows['p'][-1] = [.06, 0., -.55]
    data.tiles = np.column_stack((data.frames[:-1], data.frames[1:]))
    data.frustum = lambda *_: (None, np.array([[0, 1]]))
    cam = Camera(np.zeros(3), np.eye(3), 1., macro_depth=0.)
    table = np.full((2, 3), 255, 'u1')
    rgb = np.full((101, 101, 3), [245, 188, 37], 'u1')
    args = data, cam, 6, rgb, 50.5, 50.5, 10., 'macro', table
    assert pick_displayed(*args, current_track=True) is None
    data.rows['p'][-1, 2] = .44
    assert pick_displayed(*args, current_track=True) == 1


@pytest.mark.skipif(sys.platform != "win32", reason="Direct3D 11 software rasterizer")
def test_lost_gpu_uses_real_software_renderer_for_same_frame(tmp_path, monkeypatch):
    from unittest.mock import Mock
    data = scene(tmp_path)
    args = (data, np.full((19, 3), 255, "u1"), NO_SPEEDS, cinematic.NO_LABELS,
            Camera(np.zeros(3), np.eye(3), 1., .10), 6, None, 243, 155, False)
    factory = cinematic.MacroDevice
    gpu = Mock(backend="gpu")
    gpu.upload.side_effect = RuntimeError("device removed")
    monkeypatch.setattr(cinematic, "MacroDevice", lambda warp: factory(True) if warp else gpu)
    engine = cinematic.MacroRenderer(data)
    pixels, count = engine.draw(*args)
    assert engine.device.backend == "warp"
    gpu.close.assert_called_once()
    assert count == 18 and pixels.shape == (155, 243, 3) and pixels.max() > 80
    np.testing.assert_array_equal(pixels, engine.draw(*args)[0])


@pytest.mark.skipif(sys.platform != "win32", reason="Direct3D 11 software rasterizer")
def test_macro_fast_path_matches_depth_sort_through_focus_and_motion(tmp_path):
    data = scene(tmp_path, 2)
    data.rows["p"] = np.tile([[0., 0., -.25], [0., 0., .25]], (6, 1))
    data.tiles = np.column_stack((data.frames[:-1], data.frames[1:]))
    data.rows["hue"] = np.tile([0, 1], 6)
    engine = cinematic.MacroRenderer(data, "warp")
    camera = Camera(np.zeros(3), np.eye(3), 1., macro_depth=0.)
    for lens in (0., 1.):
        camera.macro_depth = lens
        for direction in (1., -1.):
            camera.axes[2, 2] = direction
            frames = []
            for mode in (False, True, False):
                camera.performance = mode
                rgb, count = engine.draw(data, np.full((19, 3), 255, "u1"), NO_SPEEDS,
                                         cinematic.NO_LABELS, camera, 6, None, 157, 135, False)
                assert count == 2
                frames.append(rgb)
            # The six-frame acquisition fits both exposure budgets. The macro
            # preview has a smaller maximum blur footprint when focused.
            np.testing.assert_array_equal(frames[0], frames[2])
            if not lens:
                np.testing.assert_array_equal(frames[0], frames[1])
            else:
                assert frames[1].max() > 50
