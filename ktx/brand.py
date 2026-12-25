"""RAPTOR brand constants, palette and 8-bit pixel-skull art (pure stdlib).

RAPTOR is the product identity of the ``ktx`` local AI cockpit (formerly
KineT-rex Super). Everything visual that ships in the code - the dashboard
header, the HTML report, favicons and the frozen executable's icon - comes
from the single pixel grid and palette in this module.

The mascot is a hand-drawn 24x28 pixel flaming skull (flame tongues and
embers above, bone cranium, glowing amber eye sockets, fanged jaw) with a
12x15 "mini" sprite for small sizes. The 8-bit sprites are original work
drawn on a character grid; ``branding/build_brand.py`` rasterises the same
grids to PNG/ICO (with Pillow, build-time only) for docs and the Windows
executable icon.

Attribution: the upstream Apache-2.0 KineT-rex modules in ``tools/kinetrex/``
are untouched and remain the work of Blaze-Workshop. RAPTOR is the branding
layer of this fork, not a rename of upstream.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

NAME = "RAPTOR"
TAGLINE = "Local inference, evolved."
DESCRIPTOR = "local AI cockpit"
APP = "raptor"
ENGINE = "ktx"
LEGACY_NAME = "KineT-rex Super"
UPSTREAM = "KineT-rex"
MASCOT = "pixel flaming skull"

#: UI palette (hex). Mirrored as CSS custom properties by ``css_vars()``.
COLORS = {
    "void": "#0B0D10",
    "panel": "#12161C",
    "panel2": "#171C23",
    "line": "#26303A",
    "line2": "#1B222A",
    "ink": "#F2EFE9",
    "dim": "#8E9BAA",
    "amber": "#FFA13A",
    "amber_hi": "#FFC15E",
    "ember": "#FF6E1F",
    "claw": "#FF4826",
    "green": "#6FE3A1",
    "blue": "#6FB4FF",
    "red": "#FF6B5E",
}

#: Pixel legend for the skull sprites (letter -> hex).
PIXEL = {
    "Y": "#FFE27A",  # flame core / glowing eyes
    "A": "#FFA13A",  # amber flame
    "O": "#FF6E1F",  # ember flame
    "R": "#E8401F",  # red flame tips / embers
    "B": "#F2EFE9",  # bone
    "S": "#BDB6A6",  # bone shadow
    "T": "#8D8779",  # bone deep shade
    "K": "#14181E",  # sockets, nose, gaps
    "W": "#FFF6E0",  # hot white (unused cells / highlights)
}

#: Big mascot, 24 x 28 cells. '.' = transparent.
SKULL_ROWS = (
    ".....R......R...R.......",  # 0
    "....RO.....RO..RO.......",  # 1
    "....OA..R..OA.ROA.......",  # 2
    "...ROA.RO.ROA.ROAY..R...",  # 3
    "...OAY.ROA.OA.ROAY.RO...",  # 4
    "..ROAY.ROAY.OA.ROAY.RO..",  # 5
    "..OAAY.OAAY.OAY.ROAY.RO.",  # 6
    ".ROAAYROAAYY.OAYYOAAYRO.",  # 7
    ".OAAYYAAAYYYYYAAAYYAAYO.",  # 8
    ".ROAAYYAAAYYYYYYAAAYYAO.",  # 9
    ".OAAYY..BBBBBBBB..YYAAO.",  # 10
    "..OAY.BBBBBBBBBBBB.YAO..",  # 11
    "..ROA.BBBBBBBBBBBB.AOR..",  # 12
    ".OAY.BBBBBBKBBKBBBB.YAO.",  # 13
    ".OAY.BBBBBKKKBKKKBB.YAO.",  # 14
    ".OAY.BBBBBKYKBKYKBB.YAO.",  # 15
    ".OAY.BBBBBKKKBKKKBB.YAO.",  # 16
    "..OAY.BBBBBBBBBBBB.YAO..",  # 17
    "..ROA.SBBBBBKKBBBB.ASO..",  # 18
    "...ROA.SBBBBKKBBB.AOR...",  # 19
    "....OA..SSBBBBBB..AO....",  # 20
    ".....O..BBKBBKBB..O.....",  # 21
    "........BBKBBKBB........",  # 22
    "........BSKBSKBS........",  # 23
    ".........BBKBBK.........",  # 24
    ".........SSKSSK.........",  # 25
    "..........TTTT..........",  # 26
    "........................",  # 27
)

#: Mini mascot, 12 x 15 cells, simplified for favicons and tiny sizes.
SKULL_MINI_ROWS = (
    ".R....R...R.",  # 0
    ".RO..RO..RO.",  # 1
    ".OA..ROA.OA.",  # 2
    "ROA..OAY.ROA",  # 3
    "OAAYROAAYAAO",  # 4
    ".OABBBBBBAO.",  # 5
    "..BKKBBKKB..",  # 6
    "..BKYBBKYB..",  # 7
    "..BKKBBKKB..",  # 8
    "..BBBKKBBB..",  # 9
    "..BBBKKBBB..",  # 10
    "...BKBBKB...",  # 11
    "...BKBBKB...",  # 12
    "...SKSSKS...",  # 13
    "....STTS....",  # 14
)

#: Tile geometry (256-unit viewBox): rounded-square background for icons.
TILE_VIEW = 256
TILE_RADIUS = 56


def _runs(rows: tuple[str, ...]) -> list[tuple[int, int, int, str]]:
    """Merge each row into (x, y, run_length, char) horizontal runs."""
    out: list[tuple[int, int, int, str]] = []
    width = len(rows[0])
    for y, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(f"ragged pixel row {y}: {len(row)} != {width}")
        x = 0
        while x < width:
            ch = row[x]
            end = x + 1
            while end < width and row[end] == ch:
                end += 1
            if ch != ".":
                if ch not in PIXEL:
                    raise ValueError(f"unknown pixel letter {ch!r} at row {y}")
                out.append((x, y, end - x, ch))
            x = end
    return out


def _pixel_rects(rows: tuple[str, ...], *, scale: int = 1) -> str:
    rects = []
    for x, y, run, ch in _runs(rows):
        rects.append(
            f'<rect x="{x * scale}" y="{y * scale}" width="{run * scale}" '
            f'height="{scale}" fill="{PIXEL[ch]}"/>'
        )
    return "".join(rects)


def _sprite_group(rows: tuple[str, ...]) -> tuple[str, int, int, int, int]:
    """Tile placement: returns (rects, scale, width, height, x, y) in 256-box."""
    w, h = len(rows[0]), len(rows)
    scale = 7 if h > 20 else 12
    sw, sh = w * scale, h * scale
    return _pixel_rects(rows, scale=scale), scale, sw, sh, (TILE_VIEW - sw) // 2, (TILE_VIEW - sh) // 2


def pixel_svg(rows: tuple[str, ...], *, height: int | None = None, tile: bool = False,
              uid: str = "a", cls: str = "", label: str = "RAPTOR pixel flaming skull") -> str:
    """Inline SVG for a pixel grid.

    ``tile=False``: just the sprite, viewBox ``0 0 width height`` (cells at 1:1).
    ``tile=True``: rounded 256-unit dark tile with ember glow + centred sprite
    (integer scale so pixels stay crisp), used for favicons and the app icon.
    ``uid`` keeps SVG ids unique when several marks appear on one page.
    """
    w, h = len(rows[0]), len(rows)
    attrs = ""
    if height:
        if tile:
            attrs = f' width="{height}" height="{height}"'
        else:
            width = round(height * w / h, 2)
            attrs = f' width="{width:g}" height="{height}"'
    cl = f' class="{cls}"' if cls else ""
    if not tile:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}"{attrs}{cl} '
            f'shape-rendering="crispEdges" role="img" aria-label="{label}">'
            f'<title>{label}</title>{_pixel_rects(rows)}</svg>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {TILE_VIEW} {TILE_VIEW}"{attrs}{cl} '
        f'shape-rendering="crispEdges" role="img" aria-label="{label}">'
        f'<title>{label}</title>{_tile_body(rows, uid)}</svg>'
    )


def _tile_body(rows: tuple[str, ...], uid: str) -> str:
    """Inner markup of the rounded 256-unit tile (defs + background + sprite)."""
    c = COLORS
    rects, _scale, _sw, _sh, px, py = _sprite_group(rows)
    return (
        f'<defs>'
        f'<linearGradient id="rb{uid}" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0" stop-color="#1C222B"/><stop offset=".55" stop-color="#0E1218"/>'
        f'<stop offset="1" stop-color="#07090C"/></linearGradient>'
        f'<radialGradient id="rg{uid}" cx=".52" cy=".46" r=".55">'
        f'<stop offset="0" stop-color="{c["ember"]}" stop-opacity=".34"/>'
        f'<stop offset=".55" stop-color="{c["ember"]}" stop-opacity=".12"/>'
        f'<stop offset="1" stop-color="{c["ember"]}" stop-opacity="0"/></radialGradient>'
        f'</defs>'
        f'<rect x="1.5" y="1.5" width="253" height="253" rx="{TILE_RADIUS}" fill="url(#rb{uid})"/>'
        f'<rect x="1.5" y="1.5" width="253" height="253" rx="{TILE_RADIUS}" fill="url(#rg{uid})"/>'
        f'<rect x="2.4" y="2.4" width="251.2" height="251.2" rx="54" fill="none" '
        f'stroke="#3B4652" stroke-width="2.2"/>'
        f'<g transform="translate({px},{py})">{rects}</g>'
    )


def skull_svg(height: int | None = None, *, tile: bool = False, uid: str = "sk",
              cls: str = "", label: str = "RAPTOR pixel flaming skull") -> str:
    """The 24x28 pixel skull (big sprite)."""
    return pixel_svg(SKULL_ROWS, height=height, tile=tile, uid=uid, cls=cls, label=label)


def mini_svg(height: int | None = None, *, tile: bool = False, uid: str = "mn",
             cls: str = "", label: str = "RAPTOR pixel skull") -> str:
    """The 12x15 pixel skull (small sprite)."""
    return pixel_svg(SKULL_MINI_ROWS, height=height, tile=tile, uid=uid, cls=cls, label=label)


def icon_svg(height: int = 256) -> str:
    """App icon: big sprite on the dark rounded tile."""
    return skull_svg(height, tile=True, uid="ico")


def favicon_svg() -> str:
    """Favicon: mini sprite on the dark rounded tile, 64px intrinsic."""
    return mini_svg(64, tile=True, uid="fav", label="RAPTOR")


def favicon_uri() -> str:
    """``data:`` URI of the SVG favicon (for ``<link rel="icon">``)."""
    return "data:image/svg+xml," + quote(favicon_svg(), safe="~()*!.'")


def lockup_svg(width: int = 1120, height: int = 300, *, dark: bool = True) -> str:
    """Horizontal logo lockup (tile mark + RAPTOR wordmark + tagline), SVG text."""
    c = COLORS
    dim = c["dim"] if dark else "#4E5A66"
    mark_px = int(height * 0.80)
    x_mark = int(height * 0.14)
    y_mark = (height - mark_px) // 2
    tx = x_mark + mark_px + int(height * 0.14)
    word_px = int(height * 0.50)
    tag_px = max(14, int(height * 0.105))
    mark = (
        f'<svg x="{x_mark}" y="{y_mark}" width="{mark_px}" height="{mark_px}" '
        f'viewBox="0 0 {TILE_VIEW} {TILE_VIEW}" shape-rendering="crispEdges">'
        f'{_tile_body(SKULL_ROWS, "lk")}</svg>'
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="RAPTOR - {TAGLINE}">'
        f'<defs><linearGradient id="lkw" x1="0" y1="0" x2="1" y2="0">'
        f'<stop offset="0" stop-color="{c["amber_hi"]}"/><stop offset=".55" stop-color="{c["amber"]}"/>'
        f'<stop offset="1" stop-color="{c["ember"]}"/></linearGradient></defs>'
        f'{mark}'
        f'<text x="{tx}" y="{int(height * 0.56)}" font-family="Segoe UI, Helvetica Neue, Arial, sans-serif" '
        f'font-weight="900" font-size="{word_px}" letter-spacing="{int(word_px * 0.06)}" '
        f'fill="url(#lkw)">RAPTOR</text>'
        f'<rect x="{tx + 2}" y="{int(height * 0.63)}" width="{int(word_px * 0.30)}" '
        f'height="{max(3, int(height * 0.014))}" rx="2" fill="{c["ember"]}"/>'
        f'<text x="{tx + int(word_px * 0.30) + int(height * 0.05)}" y="{int(height * 0.67)}" '
        f'font-family="Segoe UI, Helvetica Neue, Arial, sans-serif" font-weight="600" '
        f'font-size="{tag_px}" letter-spacing="{int(tag_px * 0.22)}" fill="{dim}">'
        f'{TAGLINE.upper()}</text>'
        f'</svg>'
    )


_ASCII = {"Y": "*", "A": "%", "O": "#", "R": "+", "B": "@", "S": "o", "T": ".", "K": " ", "W": "*"}


def ascii_mark(rows: tuple[str, ...] | None = None) -> str:
    """Plain-ASCII rendering of a pixel grid (default: the mini skull)."""
    rows = rows or SKULL_MINI_ROWS
    return "\n".join("".join(_ASCII.get(ch, " ") for ch in row) for row in rows)


def css_vars() -> str:
    """Brand palette as CSS custom properties for the built-in pages."""
    return ";".join(f"--{k.replace('_', '-')}:{v}" for k, v in COLORS.items())


def as_dict() -> dict[str, Any]:
    """Brand facts for JSON payloads (health/status endpoints)."""
    return {
        "name": NAME, "tagline": TAGLINE, "descriptor": DESCRIPTOR,
        "app": APP, "engine": ENGINE, "legacy_name": LEGACY_NAME,
        "upstream": UPSTREAM, "mascot": MASCOT, "palette": dict(COLORS),
    }
