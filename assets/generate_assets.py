"""Generate Omni-Harness logo.png and icon.png using Pillow + math."""

from __future__ import annotations

import math
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    raise SystemExit("Install Pillow: pip install Pillow") from None

OBSIDIAN = (11, 15, 23)
CYAN = (34, 211, 238)
VIOLET = (139, 92, 246)
WHITE = (230, 237, 243)
DIM = (60, 72, 92)

HERE = Path(__file__).parent


def _lerp_color(a: tuple, b: tuple, t: float) -> tuple:
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _draw_glow_circle(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    r: int,
    color: tuple,
    layers: int = 6,
) -> None:
    for i in range(layers, 0, -1):
        alpha = int(255 * (i / layers) ** 2)
        thickness = layers - i + 1
        rr = r + (layers - i) * 2
        bbox = (cx - rr, cy - rr, cx + rr, cy + rr)
        c = (*color[:3], alpha)
        draw.ellipse(bbox, outline=c, width=thickness)


def _draw_orbit(
    img: Image.Image,
    cx: int,
    cy: int,
    rx: int,
    ry: int,
    angle_deg: float,
    color: tuple,
    width: int = 3,
) -> None:
    """Draw an ellipse rotated by angle_deg degrees (approximated via polyline)."""
    draw = ImageDraw.Draw(img, "RGBA")
    angle = math.radians(angle_deg)
    pts = []
    steps = 200
    for i in range(steps + 1):
        t = 2 * math.pi * i / steps
        x0 = rx * math.cos(t)
        y0 = ry * math.sin(t)
        xr = x0 * math.cos(angle) - y0 * math.sin(angle)
        yr = x0 * math.sin(angle) + y0 * math.cos(angle)
        pts.append((cx + xr, cy + yr))
    for i in range(len(pts) - 1):
        alpha = int(190 + 65 * math.sin(2 * math.pi * i / steps))
        c = (*color[:3], alpha)
        draw.line([pts[i], pts[i + 1]], fill=c, width=width)


def _draw_bracket(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    size: int,
    color: tuple,
    width: int = 3,
) -> None:
    """Draw stylised </> brackets centered at (cx, cy)."""
    h = size // 2
    q = size // 4
    # <
    draw.line([(cx - q, cy), (cx - q - h, cy - h)], fill=color, width=width)
    draw.line([(cx - q, cy), (cx - q - h, cy + h)], fill=color, width=width)
    # >
    draw.line([(cx + q, cy), (cx + q + h, cy - h)], fill=color, width=width)
    draw.line([(cx + q, cy), (cx + q + h, cy + h)], fill=color, width=width)
    # /
    draw.line([(cx + q // 2, cy - h + 4), (cx - q // 2, cy + h - 4)], fill=WHITE, width=width)


def make_icon(size: int = 512) -> Image.Image:
    img = Image.new("RGBA", (size, size), (*OBSIDIAN, 255))
    draw = ImageDraw.Draw(img, "RGBA")

    # Rounded square mask
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size - 1, size - 1], radius=size // 7, fill=255)
    img.putalpha(mask)

    cx, cy = size // 2, size // 2
    r_outer = size // 3

    # Glow core
    for step in range(20, 0, -1):
        a = int(8 * step)
        rr = step * 4
        draw.ellipse(
            (cx - rr, cy - rr, cx + rr, cy + rr),
            fill=(*_lerp_color(VIOLET, CYAN, step / 20), a),
        )

    # Orbits
    _draw_orbit(img, cx, cy, r_outer, r_outer // 2, 0, CYAN, width=3)
    _draw_orbit(img, cx, cy, r_outer, r_outer // 2, 60, VIOLET, width=3)
    _draw_orbit(img, cx, cy, r_outer // 2, r_outer, 90, _lerp_color(CYAN, VIOLET, 0.5), width=2)

    _DOT_ANGLES = [(0, CYAN), (60, VIOLET), (120, CYAN), (180, VIOLET), (240, CYAN), (300, VIOLET)]

    # Node dots on orbit intersections
    draw2 = ImageDraw.Draw(img, "RGBA")
    for angle, color in _DOT_ANGLES:
        a = math.radians(angle)
        nx = int(cx + r_outer * math.cos(a))
        ny = int(cy + r_outer // 2 * math.sin(a))
        draw2.ellipse((nx - 7, ny - 7, nx + 7, ny + 7), fill=(*color, 240))

    # Bracket
    _draw_bracket(draw2, cx, cy, size // 7, (*CYAN, 220), width=max(2, size // 90))

    return img


def make_logo(w: int = 1280, h: int = 720) -> Image.Image:
    img = Image.new("RGBA", (w, h), (*OBSIDIAN, 255))
    draw = ImageDraw.Draw(img, "RGBA")

    # Subtle grid
    for x in range(0, w, 60):
        draw.line([(x, 0), (x, h)], fill=(*DIM, 25), width=1)
    for y in range(0, h, 60):
        draw.line([(0, y), (w, y)], fill=(*DIM, 25), width=1)

    cx, cy = w // 2, h // 2 - 60
    r_outer = 160

    # Glow core
    for step in range(30, 0, -1):
        a = int(6 * step)
        rr = step * 5
        draw.ellipse(
            (cx - rr, cy - rr, cx + rr, cy + rr),
            fill=(*_lerp_color(VIOLET, CYAN, step / 30), a),
        )

    # Orbits
    _draw_orbit(img, cx, cy, r_outer, r_outer // 2, 0, CYAN, width=4)
    _draw_orbit(img, cx, cy, r_outer, r_outer // 2, 60, VIOLET, width=4)
    _draw_orbit(img, cx, cy, r_outer // 2, r_outer, 90, _lerp_color(CYAN, VIOLET, 0.5), width=3)

    _DOT_ANGLES2 = [(0, CYAN), (60, VIOLET), (120, CYAN), (180, VIOLET), (240, CYAN), (300, VIOLET)]
    draw2 = ImageDraw.Draw(img, "RGBA")
    for angle, color in _DOT_ANGLES2:
        a = math.radians(angle)
        nx = int(cx + r_outer * math.cos(a))
        ny = int(cy + r_outer // 2 * math.sin(a))
        draw2.ellipse((nx - 9, ny - 9, nx + 9, ny + 9), fill=(*color, 240))

    _draw_bracket(draw2, cx, cy, 90, (*CYAN, 220), width=4)

    # Title text
    try:
        font_title = ImageFont.truetype("arial.ttf", 80)
        font_sub = ImageFont.truetype("arial.ttf", 28)
    except OSError:
        font_title = ImageFont.load_default()
        font_sub = font_title

    title = "OMNI-HARNESS"
    tx, ty = w // 2, cy + r_outer + 60
    # Shadow
    draw2.text((tx + 3, ty + 3), title, font=font_title, fill=(0, 0, 0, 180), anchor="mm")
    # Gradient-ish: draw twice with two colours blended
    draw2.text((tx, ty), title, font=font_title, fill=(*CYAN, 240), anchor="mm")

    subtitle = "Autonomous AI Agent  •  Kimi K3  ·  OpenCode  ·  Playwright  ·  MCP"
    draw2.text((tx, ty + 90), subtitle, font=font_sub, fill=(*DIM, 220), anchor="mm")

    # Corner accent lines
    accent_len = 60
    for px, py, dx, dy in [
        (40, 40, 1, 1),
        (w - 40, 40, -1, 1),
        (40, h - 40, 1, -1),
        (w - 40, h - 40, -1, -1),
    ]:
        draw2.line([(px, py), (px + dx * accent_len, py)], fill=(*CYAN, 160), width=2)
        draw2.line([(px, py), (px, py + dy * accent_len)], fill=(*VIOLET, 160), width=2)

    return img


if __name__ == "__main__":
    HERE.mkdir(parents=True, exist_ok=True)

    icon = make_icon(512)
    icon_path = HERE / "icon.png"
    icon.save(str(icon_path))
    print(f"Saved icon  -> {icon_path}")

    logo = make_logo(1280, 720)
    logo_path = HERE / "logo.png"
    logo.save(str(logo_path))
    print(f"Saved logo  -> {logo_path}")
