"""Frozen physical speed scale and display-only RGBA transfer."""
from __future__ import annotations
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Protocol
import numpy as np


class ColorAttributes(Protocol):
    valid: np.ndarray
    speed_mm_s: np.ndarray
    signed_component_mm_s: np.ndarray

@dataclass(frozen=True)
class ColorScale:
    """Clip-wide transfer function; saturation never modifies physical values."""

    mode: str
    limits_mm_s: tuple[float, float]
    title: str
    source_statistics: dict
    rgb_stops: tuple[tuple[int, int, int], ...]
    stop_positions: tuple[float, ...] | None = None


def hex_rgb(color: str) -> np.ndarray:
    """Decode a validated #RRGGBB display color."""
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.uint8)


def color_stop_positions(scale: ColorScale) -> np.ndarray:
    """Place the signed neutral anchor at physical zero, including asymmetric ranges."""
    if scale.stop_positions is not None:
        positions = np.asarray(scale.stop_positions, dtype=float)
        if (positions.shape != (len(scale.rgb_stops),) or not np.isfinite(positions).all()
            or positions[0] != 0 or positions[-1] != 1 or np.any(np.diff(positions) <= 0)):
            raise ValueError("Color stop positions must match RGB stops and increase from zero to one")
        return positions
    if scale.mode == "signed_component":
        lo, hi = scale.limits_mm_s
        return np.array([0., -lo / (hi - lo), 1.])
    return np.linspace(0, 1, len(scale.rgb_stops))


def map_attributes_rgba(attributes: ColorAttributes, scale: ColorScale, *, opacity: float,
                        uniform_color: str, neutral_color: str,
                        age_s: np.ndarray | None = None, duration_s: float = 1., fade_power: float = 1.) -> tuple[np.ndarray, dict]:
    """Map original attributes to RGBA; invalid values are neutral, never dropped.

    Actor opacity is one and mapper opacity array absent in D. Layer opacity and
    monotone age fade are combined once in this array's alpha channel.
    """
    n = len(attributes.valid)
    values = attributes.signed_component_mm_s if scale.mode == "signed_component" else attributes.speed_mm_s
    valid = attributes.valid & np.isfinite(values)
    rgba = np.empty((n, 4), dtype=np.uint8)
    rgba[:, :3] = hex_rgb(neutral_color)
    if scale.mode == "uniform":
        rgba[valid, :3] = hex_rgb(uniform_color)
    elif n:
        u = np.clip((values[valid] - scale.limits_mm_s[0]) / (scale.limits_mm_s[1] - scale.limits_mm_s[0]), 0, 1)
        stops = np.asarray(scale.rgb_stops)
        for i in range(3):
            rgba[valid, i] = np.rint(np.interp(u, color_stop_positions(scale), stops[:, i])).astype(np.uint8)
    alpha = np.full(n, opacity, dtype=float)
    if age_s is not None:
        if age_s.shape != (n,) or not np.isfinite(age_s).all() or duration_s <= 0:
            raise ValueError("Tail ages must align and duration must be positive")
        alpha *= np.clip(1 - age_s / duration_s, 0, 1) ** fade_power
    rgba[:, 3] = np.rint(255 * alpha).astype(np.uint8)
    rgba.flags.writeable = False
    return rgba, {"attribute_invalid_count": int((~valid).sum()),
                  "below_display_range": int((values[valid] < scale.limits_mm_s[0]).sum()) if scale.mode != "uniform" else 0,
                  "above_display_range": int((values[valid] > scale.limits_mm_s[1]).sum()) if scale.mode != "uniform" else 0}

def rgba(speed: np.ndarray, scale: ColorScale, alpha: np.ndarray | float) -> np.ndarray:
    attributes = SimpleNamespace(valid=np.isfinite(speed), speed_mm_s=speed, signed_component_mm_s=speed)
    colors = map_attributes_rgba(attributes, scale, opacity=1., uniform_color="#ffb347", neutral_color="#737d8c")[0].copy()
    colors[:, 3] = np.rint(255*np.asarray(alpha)).astype(np.uint8)
    return colors
