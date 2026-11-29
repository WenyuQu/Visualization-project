"""Display ROI/camera geometry in unchanged world millimetres."""
from __future__ import annotations
import numpy as np

def roi_mask(positions: np.ndarray, bounds) -> np.ndarray:
    if bounds is None:
        return np.ones(len(positions), dtype=bool)
    bounds = np.asarray(bounds)
    return np.all((positions >= bounds[:, 0]) & (positions <= bounds[:, 1]), axis=1)


def fitted_camera(xyz: np.ndarray, *, direction=(1., 1., .75), aspect=16/9, fill=.86, align_major_axis=False) -> dict:
    centre = (np.min(xyz, axis=0)+np.max(xyz, axis=0))/2
    forward = -np.asarray(direction)/np.linalg.norm(direction)
    right = np.cross(forward, [0., 0., 1.]); right /= np.linalg.norm(right)
    if align_major_axis:
        _, axes = np.linalg.eigh(np.cov(xyz.T))
        major = axes[:, -1]
        right = major-np.dot(major, forward)*forward
        right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rel = xyz-centre
    x, y = rel@right, rel@up
    half = max(np.max(np.abs(y)), np.max(np.abs(x))/aspect)/fill
    distance = max(float(np.linalg.norm(np.ptp(xyz, axis=0))*2.5), 10.)
    return {"position": (centre-forward*distance).tolist(), "focal_point": centre.tolist(), "view_up": up.tolist(),
            "parallel_projection": True, "parallel_scale": float(half), "view_angle": 30.,
            "clipping_range": [.01, distance*3], "orientation_basis": "PCA major-axis display alignment" if align_major_axis else "world Z up"}


def rotate_camera(camera: dict, angle_deg: float) -> dict:
    result = dict(camera)
    a = np.deg2rad(angle_deg)
    rotation = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    centre = np.asarray(camera["focal_point"])
    result["position"] = (centre+rotation@(np.asarray(camera["position"])-centre)).tolist()
    result["view_up"] = (rotation@np.asarray(camera["view_up"])).tolist()
    return result


def depth_factors(xyz: np.ndarray, camera: dict, near: float, far: float, floor: float) -> np.ndarray:
    forward = np.asarray(camera["focal_point"])-camera["position"]
    forward /= np.linalg.norm(forward)
    depth = (xyz-np.asarray(camera["position"]))@forward
    u = np.clip((depth-near)/max(far-near, 1e-12), 0, 1)
    u = u*u*(3-2*u)
    return 1-(1-floor)*u
