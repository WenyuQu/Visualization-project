"""Colorbar uses uniform colour coordinates with the correct inverse speed ticks."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from functools import lru_cache
from PIL import ImageFont

@lru_cache(maxsize=8)
def font(size: int):
    # Pillow's bundled font makes the exported UI portable across machines.
    return ImageFont.load_default(size=size)



def annotate(rgb: np.ndarray, colors, title: str, *, note: str = "") -> np.ndarray:
    image = Image.fromarray(rgb).convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    ratio = width/1920
    draw.text((int(28*ratio), int(22*ratio)), title, font=font(max(12, int(25*ratio))), fill="#e5eef8")
    draw.text((int(28*ratio), int(60*ratio)), note, font=font(max(9, int(17*ratio))), fill="#a1b4c9")
    draw.text((int(28*ratio), int(height-39*ratio)), "Raw track-mean speed unchanged | Synthetic animation",
              font=font(max(9, int(18*ratio))), fill="#93a7bd")
    x, y, w, h = int(width*.62), int(height-50*ratio), int(width*.35), max(6, int(12*ratio))
    u = np.linspace(0, 1, w)
    rgb_bar = colors.rgb(colors.inverse(u))
    image.paste(Image.fromarray(np.repeat(rgb_bar[None], h, axis=0)), (x, y))
    draw.text((x, int(y-60*ratio)), f"V_total (mm/s) | {colors.label}", font=font(max(8, int(16*ratio))), fill="#cbd9e8")
    for pos, speed in zip(np.linspace(0, 1, 5), colors.inverse(np.linspace(0, 1, 5))):
        text = f"{speed:.1f}"
        f = font(max(9, int(15*ratio)))
        box = draw.textbbox((0, 0), text, font=f)
        draw.text((x+pos*(w-1)-(box[2]-box[0])/2, int(y-23*ratio)), text, font=f, fill="#cbd9e8")
    if colors.gamma != 1:
        draw.text((x, int(y-84*ratio)), f"Power display gamma={colors.gamma:g}; inverse mm/s ticks", font=font(max(8, int(15*ratio))), fill="#e0b88d")
    return np.asarray(image)
