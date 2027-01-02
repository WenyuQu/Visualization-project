"""Reference-inspired display only; fitted transport and source data are untouched."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from houdini_look import CONFIG, appearance_arrays, ROOT as SOURCE_ROOT
from section_coloring import section_speed_for_state

ROOT = Path(__file__).resolve().parent
SETTINGS = {
    'speed_range_mm_s': [0.0, 60.0],
    'palette_positions': [0.0, 0.28, 0.44, 0.57, 0.80, 1.0],
    'palette_srgb': [[0.008, 0.10, 0.78], [0.008, 0.40, 1.0],
                     [0.015, 0.70, 0.98], [1.0, 0.68, 0.07],
                     [1.0, 0.43, 0.008], [0.97, 0.25, 0.005]],
    'close_focal_disk': 0.25,
    'overview_focal_disk': 0.0,
    'display_radius_mm': CONFIG['display_radius_mm'],
    'model_seconds_per_video_second': 0.02,
    'reference': 'Physics for Medicine Paris LinkedIn video; appearance inspiration only',
    'colour_meaning': 'Local modelled cross-section centre speed magnitude; not artery/vein labels',
}
config_file = ROOT / 'reference_v1.json'
if config_file.exists():
    SETTINGS.update(json.loads(config_file.read_text(encoding='utf-8-sig')))

def speed_rgb(values):
    """Continuous fixed quantitative scale; saturates display RGB only."""
    values = np.asarray(values, dtype=float)
    lo, hi = SETTINGS['speed_range_mm_s']
    knots = np.asarray(SETTINGS['palette_positions'], dtype=float)
    colors = np.asarray(SETTINGS['palette_srgb'], dtype=float)
    if not (0 <= lo < hi and len(knots) >= 2 and knots[0] == 0 and knots[-1] == 1
            and np.all(np.diff(knots) > 0) and colors.shape == (len(knots), 3)
            and np.all(np.isfinite(colors)) and np.all((colors >= 0) & (colors <= 1))):
        raise ValueError('Invalid reference palette')
    u = np.clip((values - lo) / (hi - lo), 0, 1)
    rgb = np.column_stack([np.interp(u, knots, colors[:, j]) for j in range(3)])
    rgb[~np.isfinite(values)] = CONFIG['neutral_srgb']
    return rgb

def display_arrays(state, profile='reference'):
    section = section_speed_for_state(state)
    speed = state.frame()[1]
    # The original function computes the same stable radii from the same IDs.
    original_rgb, radii = appearance_arrays(state.ids, state.peak[state.edge], speed,
        palette='section_speed', section_speed=section)
    rgb = (np.rint(255 * speed_rgb(section)).astype(np.uint8)
           if profile == 'reference' else original_rgb)
    return rgb, radii, section

def release_close_camera():
    ref = json.loads((SOURCE_ROOT / 'data/houdini_camera.json').read_text(encoding='utf-8-sig'))
    matrix = np.asarray(ref['camera_world_matrix']).reshape(4, 4)
    position = matrix[3, :3]
    target = position - matrix[2, :3] * ref['camera_focus']
    up = matrix[1, :3]
    angle = float(np.degrees(2*np.arctan(ref['old_aperture_mm']/(2*ref['camera_focal_mm']))))
    return position, target, up, angle

def set_close_camera(camera):
    position, target, up, angle = release_close_camera()
    camera.parallel_projection = False
    camera.position = position; camera.focal_point = target; camera.up = up
    camera.view_angle = angle; camera.clipping_range = (0.01, 200.)

def set_global_camera(camera, bounds):
    center = (bounds.min(axis=0) + bounds.max(axis=0))/2
    camera.parallel_projection = True
    camera.position = center + [0, 0, 40]
    camera.focal_point = center; camera.up = (0, 1, 0)
    camera.parallel_scale = 7.2; camera.clipping_range = (0.01, 200.)

def focus_camera(camera, disk):
    """With automatic focus disabled VTK uses FocalDistance, not the look-at alone."""
    camera.SetFocalDistance(float(camera.GetDistance()))
    camera.SetFocalDisk(float(disk))

def smoothstep(x):
    x = float(np.clip(x, 0., 1.))
    return x*x*(3. - 2.*x)

def camera_path(camera, progress, bounds):
    """One continuous perspective shot: overview, push in, local hold/orbit."""
    q = float(np.clip(progress, 0, 1))
    center = (bounds.min(axis=0) + bounds.max(axis=0))/2
    near_pos, near_target, near_up, angle = release_close_camera()
    # Same optical axis as the release's close-up; retreat for the overview.
    axis = near_pos-near_target; axis /= np.linalg.norm(axis)
    far_pos = center + axis*75.5
    move = smoothstep((q-.12)/.58)
    pos = (1-move)*far_pos + move*near_pos
    target = (1-move)*center + move*near_target
    # A small lateral move during the final hold reveals depth without spinning.
    hold = smoothstep((q-.70)/.30)
    right = np.cross(-axis, near_up); right /= np.linalg.norm(right)
    pos = pos + right*.22*hold
    target = target + right*.12*hold
    camera.parallel_projection = False
    camera.position = pos; camera.focal_point = target; camera.up = near_up
    camera.view_angle = angle; camera.clipping_range = (.01, 200.)
    disk = SETTINGS['close_focal_disk'] * smoothstep((q-.36)/.35)
    focus_camera(camera, disk)
    return dict(progress=q, stage='Overview' if q<.12 else ('Push-in' if q<.70 else 'Close-up'),
        position=pos.tolist(), target=target.tolist(), focal_distance=float(camera.GetFocalDistance()),
        focal_disk=float(disk))

