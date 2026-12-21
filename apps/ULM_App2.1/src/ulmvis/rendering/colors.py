"""Raw mm/s to explicit display-only robust normalisation and exact colorbars."""
from __future__ import annotations

from dataclasses import replace
import numpy as np
from .color_scale import ColorScale
from .color_scale import rgba


class DisplayColors:
    def __init__(self, original: dict, *, limits=None, gamma: float = 1., label: str = "C0 original"):
        self.source_scale = ColorScale(**original)
        self.limits = tuple(original["limits_mm_s"] if limits is None else limits)
        if len(self.limits) != 2 or not np.isfinite(self.limits).all() or self.limits[1] <= self.limits[0] or not .2 <= gamma <= 3:
            raise ValueError("Finite increasing display range and supported positive gamma required")
        self.gamma, self.label = float(gamma), label
        self.mode = "original" if label.startswith("C0") else "robust"

    def normalize(self, raw: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(raw)-self.limits[0])/(self.limits[1]-self.limits[0]), 0, 1)**self.gamma

    def inverse(self, u: np.ndarray) -> np.ndarray:
        return self.limits[0]+np.asarray(u)**(1/self.gamma)*(self.limits[1]-self.limits[0])

    def rgb(self, raw: np.ndarray) -> np.ndarray:
        # Normalisation is private temporary display data, never a speed field.
        return rgba(self.normalize(raw), replace(self.source_scale, limits_mm_s=(0., 1.)), 1.)[:, :3]

    def rgba(self, raw: np.ndarray, alpha) -> np.ndarray:
        result = np.empty((len(raw), 4), np.uint8)
        result[:, :3] = self.rgb(raw)
        result[:, 3] = np.rint(255*np.clip(alpha, 0, 1)).astype(np.uint8)
        return result

    def metadata(self) -> dict:
        return {"raw_quantity": "V_total_representative_raw", "raw_units": "mm/s",
                "display_scalar_range": list(self.limits), "display_normalization": "clip((v-lo)/(hi-lo),0,1)^gamma",
                "gamma": self.gamma, "label": self.label, "raw_values_changed": False,
                "bar": "uniform normalised colors; inverse physical-speed ticks, nonuniform in speed iff gamma differs from 1"}
