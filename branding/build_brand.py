"""Build RAPTOR brand assets (SVG + PNG/ICO) from the raptor.brand pixel grids.

Run from the repo root with Pillow available (a build/test dependency, never
needed by the raptor runtime):

    .venv/Scripts/python.exe -X utf8 branding/build_brand.py

Outputs (branding/):
    favicon.svg                   mini pixel skull on the rounded tile
    raptor-mark.svg               big pixel skull on the rounded tile (SVG)
    raptor-mark-transparent.svg   big pixel skull only (SVG, transparent)
    raptor-mini.svg               mini pixel skull only (SVG, transparent)
    raptor-logo.svg               horizontal lockup (SVG text)
    raptor-icon.png               512px app icon (tile)
    raptor-mark.png               256px mark (tile)
    raptor-mark-transparent.png   512px mark only (transparent)
    raptor-icon.ico               multi-size Windows icon (PyInstaller uses it)
    raptor-lockup.png             1400x380 lockup on a dark glass panel
    raptor-banner.png             1600x560 README hero banner
    raptor-social.png             1280x640 repository social preview

Every pixel block is drawn at an integer scale (no resampling) so the 8-bit
look stays crisp; the grids and palette are read from raptor.brand, the single
source of truth shared with the dashboard, report and favicon.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw, ImageFilter, ImageFont  # noqa: E402

from raptor import brand  # noqa: E402

OUT = Path(__file__).resolve().parent
C = brand.COLORS


def _rgb(hexstr: str) -> tuple[int, int, int]:
    h = hexstr.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _lerp(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))  # type: ignore[return-value]


def _tri_gradient(w: int, h: int, stops: list[tuple[float, tuple[int, int, int]]],
                  diag: bool = True) -> Image.Image:
    """3-stop gradient image (RGB), diagonal or vertical."""
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            t = (x + y) / (w + h - 2) if diag else x / max(1, w - 1)
            if t <= stops[1][0]:
                u = t / max(1e-9, stops[1][0])
                c = _lerp(stops[0][1], stops[1][1], u)
            else:
                u = (t - stops[1][0]) / max(1e-9, 1.0 - stops[1][0])
                c = _lerp(stops[1][1], stops[2][1], u)
            px[x, y] = c
    return img


PIXEL_RGB = {k: _rgb(v) for k, v in brand.PIXEL.items()}


def _stamp_sprite(canvas: Image.Image, rows: tuple[str, ...], *, scale: int | None = None,
                  center: bool = True, x: int | None = None, y: int | None = None) -> tuple[int, int, int, int]:
    """Draw a pixel grid with integer blocks; returns (x, y, w, h)."""
    size = canvas.size[0]
    gh, gw = len(rows), len(rows[0])
    if scale is None:
        # largest integer block size that keeps a margin around the sprite
        scale = max(1, round((size * 0.84) / gh))
    sw, sh = gw * scale, gh * scale
    x0 = (size - sw) // 2 if center and x is None else (x or 0)
    y0 = (size - sh) // 2 if center and y is None else (y or 0)
    d = ImageDraw.Draw(canvas)
    for gy, row in enumerate(rows):
        for gx, ch in enumerate(row):
            if ch in PIXEL_RGB:
                px0, py0 = x0 + gx * scale, y0 + gy * scale
                d.rectangle([px0, py0, px0 + scale - 1, py0 + scale - 1], fill=PIXEL_RGB[ch] + (255,))
    return x0, y0, sw, sh


def _draw_tile(size: int, *, glow: bool = True) -> Image.Image:
    """Rounded dark app tile with the pixel skull (big >=128px, mini below)."""
    rows = brand.SKULL_ROWS if size >= 128 else brand.SKULL_MINI_ROWS
    radius = max(2, round(size * brand.TILE_RADIUS / brand.TILE_VIEW))
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size - 1, size - 1], radius=radius, fill=255)
    bg = _tri_gradient(size, size, [(0.0, (28, 34, 43)), (0.55, (14, 18, 24)), (1.0, (7, 9, 12))])
    canvas.paste(bg, (0, 0), mask)
    # thin border
    d = ImageDraw.Draw(canvas)
    bw = max(1, round(size * 2.2 / 256))
    d.rounded_rectangle([max(1, bw), max(1, bw), size - 1 - bw, size - 1 - bw],
                        radius=max(1, radius - bw), outline=(59, 70, 82, 255), width=bw)
    if glow:
        g = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        cx, cy = int(size * 0.52), int(size * 0.42)
        r = int(size * 0.42)
        ImageDraw.Draw(g).ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 110, 31, 84))
        g = g.filter(ImageFilter.GaussianBlur(max(1, int(size * 0.10))))
        canvas = Image.alpha_composite(canvas, Image.composite(g, Image.new("RGBA", (size, size), (0, 0, 0, 0)), mask))
    _stamp_sprite(canvas, rows)
    return canvas


def _draw_sprite(size: int, rows: tuple[str, ...]) -> Image.Image:
    """Transparent canvas with the sprite centred (integer scale)."""
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    _stamp_sprite(canvas, rows)
    return canvas


def _font(paths: list[str], size: int, variation: str | None = None) -> ImageFont.FreeTypeFont:
    for p in paths:
        try:
            f = ImageFont.truetype(p, size)
            if variation:
                try:
                    f.set_variation_by_name(variation)
                except Exception:  # noqa: BLE001 - static font or no variation support
                    pass
            return f
        except OSError:
            continue
    return ImageFont.load_default(size=size)  # type: ignore[call-arg]


FONT_BLACK = [r"C:\Windows\Fonts\seguibl.ttf", r"C:\Windows\Fonts\ariblk.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
FONT_SEMI = [r"C:\Windows\Fonts\bahnschrift.ttf", r"C:\Windows\Fonts\segoeuib.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
FONT_REG = [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\consola.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


def _text_mask(text: str, font: ImageFont.FreeTypeFont, tracking: float, pad: int = 24) -> Image.Image:
    """Render tracked text to a tight L mask."""
    asc, desc = font.getmetrics()
    widths = [font.getlength(ch) for ch in text]
    total = int(sum(widths) + tracking * (len(text) - 1))
    h = asc + desc
    m = Image.new("L", (total + pad * 2, h + pad * 2), 0)
    d = ImageDraw.Draw(m)
    x = pad
    for ch, w in zip(text, widths):
        d.text((x, pad), ch, font=font, fill=255)
        x += w + tracking
    box = m.getbbox()
    return m.crop(box) if box else m


def _grad_text_mask(mask: Image.Image, colors: list[tuple[float, tuple[int, int, int]]]) -> Image.Image:
    """Fill a text mask with a horizontal gradient."""
    w, h = mask.size
    grad = _tri_gradient(w, h, colors, diag=False)
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    layer.paste(grad.convert("RGBA"), (0, 0), mask)
    return layer


WORD_GRAD = [(0.0, _rgb(C["amber_hi"])), (0.55, _rgb(C["amber"])), (1.0, _rgb(C["ember"]))]


def _flame_streaks(base: Image.Image) -> None:
    """Low-contrast rising ember streaks sweeping up the right side of a banner."""
    w, h = base.size
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ember = _rgb(C["ember"])
    amber = _rgb(C["amber"])
    for x_top, x_bot, w0f, w1f, alpha, col in [
        (0.58, 0.50, 0.10, 0.012, 26, ember),
        (0.70, 0.61, 0.085, 0.010, 34, amber),
        (0.82, 0.72, 0.075, 0.008, 24, ember),
        (0.93, 0.84, 0.06, 0.006, 18, amber),
    ]:
        xt, xb = x_top * w, x_bot * w
        y0, y1 = -h * 0.10, h * 1.10
        dx, dy = xb - xt, y1 - y0
        length = math.hypot(dx, dy)
        nx, ny = -dy / length, dx / length
        w0, w1 = h * w0f, h * w1f
        pts = [(xt + nx * w0 / 2, y0 + ny * w0 / 2), (xt - nx * w0 / 2, y0 - ny * w0 / 2),
               (xb - nx * w1 / 2, y1 - ny * w1 / 2), (xb + nx * w1 / 2, y1 + ny * w1 / 2)]
        d.polygon([(int(x), int(y)) for x, y in pts], fill=col + (alpha,))
    layer = layer.filter(ImageFilter.GaussianBlur(2))
    base.alpha_composite(layer)


def _compose(width: int, height: int, *, style: str = "panel", mark_px: int | None = None,
             word_px: int | None = None, x_margin: int | None = None,
             center: bool = False, small: str = "", small_px: int | None = None) -> Image.Image:
    """Compose the horizontal lockup: tile mark + RAPTOR + rule + tagline (+ small line)."""
    base = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    if style == "hero":
        bg = _tri_gradient(width, height, [(0.0, (19, 24, 31)), (0.5, (10, 13, 17)), (1.0, (6, 8, 10))])
        base.paste(bg, (0, 0))
        g = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        gx, gy = int(width * 0.16), int(height * 0.50)
        r = int(height * 0.44)
        ImageDraw.Draw(g).ellipse([gx - r, gy - r, gx + r, gy + r], fill=(255, 110, 31, 44))
        base = Image.alpha_composite(base, g.filter(ImageFilter.GaussianBlur(int(height * 0.14))))
        _flame_streaks(base)
        # 3px gradient hairline along the top
        line = Image.new("RGBA", (width, 3), (0, 0, 0, 0))
        lp = line.load()
        for x in range(width):
            lp[x, 0] = _lerp(_rgb(C["amber"]), _rgb(C["claw"]), x / max(1, width - 1)) + (255,)
        base.alpha_composite(line, (0, 0))
    elif style == "panel":
        bg = _tri_gradient(width, height, [(0.0, (23, 28, 36)), (0.55, (14, 18, 23)), (1.0, (8, 10, 13))])
        mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, width - 1, height - 1], radius=34, fill=255)
        base.paste(bg, (0, 0), mask)
        ImageDraw.Draw(base).rounded_rectangle([2, 2, width - 3, height - 3], radius=33,
                                               outline=(52, 64, 76, 255), width=2)
        g = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        gx, gy = int(width * 0.20), int(height * 0.45)
        r = int(height * 0.50)
        ImageDraw.Draw(g).ellipse([gx - r, gy - r, gx + r, gy + r], fill=(255, 110, 31, 38))
        g = g.filter(ImageFilter.GaussianBlur(int(height * 0.15)))
        base = Image.alpha_composite(base, Image.composite(g, Image.new("RGBA", (width, height), (0, 0, 0, 0)), mask))

    mark_px = mark_px or int(height * 0.72)
    word_px = word_px or int(height * 0.40)
    margin = x_margin if x_margin is not None else int(width * 0.055)
    mark = _draw_tile(mark_px)
    f_word = _font(FONT_BLACK, word_px)
    wm = _text_mask("RAPTOR", f_word, word_px * 0.085)
    gap_after_mark = int(word_px * 0.30)
    tx_gap = int(word_px * 0.30)

    f_tag = _font(FONT_SEMI, max(13, int(word_px * 0.165)), "SemiBold")
    tag_txt = brand.TAGLINE.upper()
    tm = _text_mask(tag_txt, f_tag, max(2.0, word_px * 0.045))
    rule_w = max(30, int(word_px * 0.32))
    rule_h = max(3, int(word_px * 0.034))
    gap1 = int(word_px * 0.17)
    gap2 = int(word_px * 0.13)
    text_w = max(wm.width, rule_w + gap1 + tm.width)
    block_w = mark_px + gap_after_mark + text_w
    if small:
        f_sm = _font(FONT_REG, small_px or max(12, int(word_px * 0.14)))
        sm = _text_mask(small, f_sm, 1.2)
        block_w = max(block_w, mark_px + gap_after_mark + sm.width)
    x0 = (width - block_w) // 2 if center else margin
    y_mid = height // 2 + (int(height * 0.02) if style == "panel" else 0)
    base.alpha_composite(mark, (x0, y_mid - mark_px // 2))
    tx = x0 + mark_px + gap_after_mark
    head_h = wm.height + gap2 + max(rule_h, tm.height)
    ty = y_mid - head_h // 2
    base.alpha_composite(_grad_text_mask(wm, WORD_GRAD), (tx, ty))
    ry = ty + wm.height + gap2
    d = ImageDraw.Draw(base)
    d.rounded_rectangle([tx, ry, tx + rule_w, ry + rule_h], radius=rule_h // 2, fill=_rgb(C["ember"]) + (255,))
    tag = Image.new("RGBA", tm.size, _rgb(C["dim"]) + (255,))
    tag.putalpha(tm)
    base.alpha_composite(tag, (tx + rule_w + gap1, ry + rule_h // 2 - tm.height // 2))
    if small:
        f_sm = _font(FONT_REG, small_px or max(12, int(word_px * 0.14)))
        sm = _text_mask(small, f_sm, 1.2)
        ty2 = ry + max(rule_h, tm.height) + int(word_px * 0.15)
        sml = Image.new("RGBA", sm.size, _rgb(C["dim"]) + (215,))
        sml.putalpha(sm)
        base.alpha_composite(sml, (tx, ty2))
    return base


def main() -> int:
    OUT.mkdir(exist_ok=True)
    (OUT / "raptor-mark.svg").write_text(brand.skull_svg(256, tile=True, uid="solo"), encoding="utf-8")
    (OUT / "raptor-mark-transparent.svg").write_text(brand.skull_svg(256, tile=False, uid="free"), encoding="utf-8")
    (OUT / "raptor-mini.svg").write_text(brand.mini_svg(160, tile=False, uid="mini"), encoding="utf-8")
    (OUT / "favicon.svg").write_text(brand.favicon_svg(), encoding="utf-8")
    (OUT / "raptor-logo.svg").write_text(brand.lockup_svg(1120, 300), encoding="utf-8")

    _draw_tile(512).save(OUT / "raptor-icon.png")
    _draw_tile(256).save(OUT / "raptor-mark.png")
    _draw_sprite(512, brand.SKULL_ROWS).save(OUT / "raptor-mark-transparent.png")

    ico_sizes = [16, 24, 32, 48, 64, 128, 256]
    frames = [_draw_tile(s) for s in ico_sizes]
    frames[-1].save(OUT / "raptor-icon.ico", format="ICO",
                    sizes=[(s, s) for s in ico_sizes], append_images=frames[:-1])

    _compose(1400, 380, style="panel").save(OUT / "raptor-lockup.png")
    _compose(1600, 560, style="hero", mark_px=350, word_px=214, x_margin=96,
             small="raptor  ·  local AI cockpit  ·  llama.cpp  ·  pixel skull").save(OUT / "raptor-banner.png")
    _compose(1280, 640, style="hero", mark_px=320, word_px=188, center=True,
             small="raptor  ·  local AI cockpit  ·  llama.cpp").save(OUT / "raptor-social.png")

    print("RAPTOR brand assets written to", OUT)
    for p in sorted(OUT.iterdir()):
        if p.suffix.lower() in {".svg", ".png", ".ico"}:
            print(f"  {p.name:<30} {p.stat().st_size:>9,d} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
