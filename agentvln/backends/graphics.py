import math

import numpy as np
from PIL import Image, ImageDraw

from ..contracts import Picture


def costmap(grid, center, yaw, resolution=0.1):
    costs = np.asarray(grid).reshape(60, 60)
    rgb = np.full((60, 60, 3), (247, 165, 64), dtype=np.uint8)
    rgb[costs == 0] = (225, 229, 233)
    rgb[costs == 254] = (16, 22, 29)
    rgb[costs == 255] = (80, 85, 94)
    image = Image.fromarray(rgb).resize((480, 480), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    x, y = (v * 8 for v in center)
    draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill="#2860de")
    draw.line((x, y, x + 30 * math.cos(yaw), y - 30 * math.sin(yaw)), width=6, fill="#2860de")
    return Picture.from_image(f"Costmap +Y up, {60 * resolution:.1f} m wide", image)


def render(sim):
    k = sim["K"]
    image = Image.new("RGB", (k["w"], k["h"]), "#b8c7ce")
    draw = ImageDraw.Draw(image)
    for y in range(k["cy"] + 1, k["h"]):
        z = k["f"] * sim["height"] / (y - k["cy"])
        shade = 150 - int(78 * y / k["h"])
        if abs(z - round(z)) < 0.01:
            shade -= 24
        draw.line((0, y, k["w"], y), fill=(shade, shade + 8, shade + 14))
    colors = [(), (156, 170, 183), (50, 100, 139), (194, 92, 49), (198, 148, 93)]
    for i, (tile, top, base, distance, side, phase) in enumerate(sim["columns"]):
        shade = max(0.25, 1 - distance * 0.0045 - side * 0.2)
        if phase < 3 or phase > 97 or (tile != 4 and phase * 9 % 100 < 23):
            shade *= 0.68
        color = tuple(round(c * shade) for c in colors[tile])
        draw.line((i, top, i, base), fill=color)
        if tile == 1:
            draw.line((i, base - (base - top) // 3, i, base), fill="#23415b")
    return Picture.from_image("front", image)
