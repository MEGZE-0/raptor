# RAPTOR brand assets

**RAPTOR** — *Local inference, evolved.* — is the product identity of the `raptor`
local AI cockpit (formerly KineT-rex Super). The mascot is an original 8-bit
pixel flaming skull: flame tongues and embers above, bone cranium, glowing amber
eye sockets and a fanged jaw.

## Source of truth

Every mark comes from the pixel grids in [`raptor/brand.py`](../raptor/brand.py):

| Constant | Size | Used for |
|---|---|---|
| `SKULL_ROWS` | 24 × 28 cells | dashboard / report logo tile, `raptor-icon.ico`, banner, lockup |
| `SKULL_MINI_ROWS` | 12 × 15 cells | favicon (`/favicon.svg`, data URI), tiny icon sizes |
| `PIXEL` | letter → hex | `Y` glow, `A` amber, `O` ember, `R` red tips, `B` bone, `S`/`T` bone shadows, `K` sockets/gaps, `W` highlight |
| `COLORS` | UI palette | CSS custom properties (`css_vars()`) and JSON (`as_dict()`) |

The runtime renders SVGs from those grids with the standard library only
(`brand.skull_svg`, `brand.mini_svg`, `brand.favicon_svg`, `brand.lockup_svg`);
the dashboard favicon, `/logo.svg`, report favicon and report header all use
it directly, so they can never drift from the icon.

## Regenerating the static files

Pillow is needed only at build time (it is already in the dev/build venv):

```bash
.venv/Scripts/python.exe -X utf8 branding/build_brand.py   # Windows
python3 branding/build_brand.py                             # Linux / macOS
```

Outputs in this folder:

| File | What it is |
|---|---|
| `favicon.svg` | mini skull on the dark rounded tile, 64 px intrinsic |
| `raptor-mark.svg` | big skull on the dark rounded tile (uses the 256-unit viewBox) |
| `raptor-mark-transparent.svg` | big skull only, transparent background |
| `raptor-mini.svg` | mini skull only, transparent background |
| `raptor-logo.svg` | horizontal lockup (tile + `RAPTOR` + tagline), SVG text |
| `raptor-icon.png` | 512 px app icon tile |
| `raptor-mark.png` | 256 px mark tile |
| `raptor-mark-transparent.png` | 512 px transparent sprite |
| `raptor-icon.ico` | multi-size Windows icon (16, 24, 32, 48, 64, 128, 256) used by `packaging/raptor.spec` |
| `raptor-lockup.png` | 1400 × 380 lockup on a dark glass panel |
| `raptor-banner.png` | 1600 × 560 README hero banner |
| `raptor-social.png` | 1280 × 640 repository social preview |

PNG/ICO pixels are drawn at integer scales (no resampling) so the sprite stays
crisp; the rounded tile, ember glow and gradients are the only smooth elements,
matching the SVG renderer.

## Palette

| Token | Hex | Role |
|---|---|---|
| `void` | `#0B0D10` | page background |
| `panel` / `panel2` | `#12161C` / `#171C23` | cards, tile |
| `line` | `#26303A` | borders |
| `ink` | `#F2EFE9` | text (bone) |
| `dim` | `#8E9BAA` | secondary text |
| `amber` / `amber_hi` | `#FFA13A` / `#FFC15E` | primary accent, flames |
| `ember` / `claw` | `#FF6E1F` / `#FF4826` | glow, flame tips |
| `green` / `blue` / `red` | `#6FE3A1` / `#6FB4FF` / `#FF6B5E` | status |

## Attribution

The `RAPTOR` name, tagline, palette, pixel skull and all files here are original
work for this fork. The upstream Apache-2.0 KineT-rex TUI modules in
`tools/kinetrex/` are untouched (Blaze-Workshop); see `LICENSE`,
`packaging/LICENSE-BINARY.txt` and `packaging/THIRD_PARTY_NOTICES.md`.
