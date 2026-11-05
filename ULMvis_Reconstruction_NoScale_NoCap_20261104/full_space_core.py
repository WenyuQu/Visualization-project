# 中文说明：基础重建算法：所有坐标以毫米计，输入轨迹列序是 Z、X、Y、毫秒时间。
"""重建所需的体素计数、连续性约束和保守连通域筛选。"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class Grid:
    """坐标轴顺序为 XYZ，origin 是体素下边界，所有空间单位为 mm。"""

    origin: tuple[float, float, float]
    shape: tuple[int, int, int]
    spacing: float

    @classmethod
    def from_bounds(cls, bounds, spacing, padding=2):
        if spacing <= 0:
            raise ValueError("体素边长必须大于零")
        bounds = np.asarray(bounds, dtype=float)
        low = np.floor(bounds[:, 0] / spacing) - padding
        high = np.ceil(bounds[:, 1] / spacing) + padding + 1
        return cls(tuple(float(v) for v in low * spacing), tuple(int(v) for v in high - low), float(spacing))

    def metadata(self):
        return {"origin_mm": [float(v) for v in self.origin], "shape_xyz": [int(v) for v in self.shape],
                "spacing_mm": self.spacing, "array_order": "XYZ / C",
                "vtk_point_origin_mm": list(np.asarray(self.origin) + self.spacing / 2)}

    @classmethod
    def from_metadata(cls, value):
        return cls(tuple(value["origin_mm"]), tuple(value["shape_xyz"]), value["spacing_mm"])


def track_geometry(values, max_gap_ms=10., max_edge_mm=.15):
    """转换原始 ZXY 列序；异常时间或空间跳跃只断开边，不修改原数据。"""
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != 4:
        raise ValueError("只接受已经验证的 N×4 轨迹")
    xyz = values[:, [1, 2, 0]].astype(np.float64, copy=False)
    valid = np.isfinite(values).all(axis=1)
    with np.errstate(invalid="ignore", over="ignore"):
        dt = np.diff(values[:, 3].astype(np.float64))
        distances = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    edges = (valid[:-1] & valid[1:] & (dt > 0) & (dt <= max_gap_ms)
             & (distances <= max_edge_mm))
    return xyz, valid, edges, distances


def track_voxels(values, grid: Grid, shift_mm=None, *, max_gap_ms=10., max_edge_mm=.15):
    """每条来源轨迹对同一体素只贡献一次，细分仅发生在原连续有效边内。"""
    xyz, valid, edges, distances = track_geometry(values, max_gap_ms, max_edge_mm)
    points = xyz[valid]
    # 中文说明：最长轴的采样间距不超过半个体素，避免长线段仅投影端点。
    selected = np.flatnonzero(edges & (distances > grid.spacing / 2))
    if len(selected):
        pieces = np.ceil(distances[selected] / (grid.spacing / 2)).astype(np.int64)
        interior = pieces - 1
        repeated = np.repeat(np.arange(len(selected)), interior)
        starts = np.repeat(np.cumsum(interior) - interior, interior)
        steps = np.arange(int(interior.sum())) - starts + 1
        alpha = steps / pieces[repeated]
        edge_indices = selected[repeated]
        extra = xyz[edge_indices] + alpha[:, None] * (xyz[edge_indices + 1] - xyz[edge_indices])
        points = np.concatenate((points, extra), axis=0)
    if not len(points):
        return np.empty(0, dtype=np.int64)
    if shift_mm is not None:
        points = points + np.asarray(shift_mm)
    indices = np.floor((points - np.asarray(grid.origin)) / grid.spacing).astype(np.int64)
    if np.any(indices < 0) or np.any(indices >= np.asarray(grid.shape)):
        raise ValueError("轨迹超出预先确定的网格；拒绝裁切或夹到边界")
    return np.unique(np.ravel_multi_index(indices.T, grid.shape))


def file_support(bits):
    """十五个文件各占一个二进制位，返回不同文件的重复支持数。"""
    table = np.fromiter((int(i).bit_count() for i in range(65536)), dtype=np.uint8, count=65536)
    return table[bits]


def clean_mask(smoothed, raw_counts, support, *, low, high, seed_tracks, seed_files, min_voxels):
    """弱信号仅在连接到多轨迹、多文件强支持区域时保留，不执行闭运算补桥。"""
    weak = smoothed >= low
    strong = (smoothed >= high) & (raw_counts >= seed_tracks) & (support >= seed_files)
    labels, number = ndimage.label(weak, structure=ndimage.generate_binary_structure(3, 3))
    sizes = np.bincount(labels.ravel(), minlength=number + 1)
    seeded = np.zeros(number + 1, dtype=bool)
    seeded[np.unique(labels[strong])] = True
    keep = seeded & (sizes >= min_voxels)
    keep[0] = False
    result = keep[labels]
    chosen_sizes = sizes[keep]
    metrics = {"weak_voxels": int(weak.sum()), "strong_voxels": int(strong.sum()),
               "kept_voxels": int(result.sum()), "components_before": int(number),
               "components_after": int(keep.sum()),
               "largest_component_voxels": int(chosen_sizes.max(initial=0)),
               "removed_voxels": int(weak.sum() - result.sum())}
    return result, metrics


def translation_check(reference, moving, spacing):
    """在 log 计数体上估计整体平移；仅报告证据，不自动移动原始数据。"""
    from scipy.fft import rfftn, irfftn
    a = np.log1p(reference).astype(np.float32)
    b = np.log1p(moving).astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    cross = rfftn(a) * np.conj(rfftn(b))
    cross /= np.maximum(np.abs(cross), 1.e-12)
    correlation = irfftn(cross, s=a.shape)
    peak = np.asarray(np.unravel_index(np.argmax(correlation), a.shape))
    shift = np.where(peak > np.asarray(a.shape) // 2, peak - np.asarray(a.shape), peak)
    # 中文说明：大体积用双精度归约，避免 float32 的自相关结果超过 1。
    denominator = float(np.sqrt(np.sum(a * a, dtype=np.float64) * np.sum(b * b, dtype=np.float64)))
    before = float(np.sum(a * b, dtype=np.float64) / denominator) if denominator else 0.
    shifted = ndimage.shift(b, shift, order=0, mode="constant", cval=0., prefilter=False)
    after = float(np.sum(a * shifted, dtype=np.float64) / denominator) if denominator else 0.
    return {"suggested_shift_voxels_xyz": shift.tolist(), "suggested_shift_mm_xyz": (shift * spacing).tolist(),
            "correlation_before": before, "correlation_after_candidate": after,
            "applied": False, "method": "50 um log-count phase correlation; translation screen only"}
