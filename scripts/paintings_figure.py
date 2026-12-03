"""Contact sheet across the painting scenes: the original camera above, a step
to the side below.

    python scripts/paintings_figure.py            # all painting scenes
    python scripts/paintings_figure.py last_supper arnolfini

Writes outputs/paintings/contact_sheet.jpg. Each scene must already have been
rendered by scripts/render_views.py; the sideways view is found by name, since
--move scales the step per scene (the painted rooms run from 2 m to 26 m deep).
"""

import argparse
import sys
import unicodedata
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Scene -> the caption under its column.
PAINTINGS = {
    "st_augustine": "Carpaccio, St Augustine",
    "van_gogh_bedroom": "Van Gogh, The Bedroom",
    "arnolfini": "Van Eyck, Arnolfini Portrait",
    "last_supper": "Leonardo, The Last Supper",
    "las_meninas": "Velázquez, Las Meninas",
    "night_cafe": "Van Gogh, The Night Café",
    "school_of_athens": "Raphael, School of Athens",
}

TILE_H = 260


def side_view(odir: Path) -> Path | None:
    """The leftward view in odir, whatever step it was rendered at."""
    hits = sorted(odir.glob("left_*_filled.jpg"))
    return hits[0] if hits else None


def fit(path: Path, height: int) -> Image.Image:
    im = Image.open(path).convert("RGB")
    return im.resize((max(1, round(im.width * height / im.height)), height), Image.LANCZOS)


def caption(img: Image.Image, text: str, at_top: bool) -> Image.Image:
    # Pillow's built-in bitmap font has no accented glyphs, and draws a box for
    # each one, so captions are folded to ASCII (Velazquez, Night Cafe).
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    d = ImageDraw.Draw(img, "RGBA")
    y = 0 if at_top else img.height - 18
    d.rectangle([0, y, img.width, y + 18], fill=(0, 0, 0, 170))
    d.text((4, y + 4), text, fill=(255, 255, 255))
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scenes", nargs="*", default=None)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "paintings" / "contact_sheet.jpg"))
    a = ap.parse_args()

    names = a.scenes or list(PAINTINGS)
    columns = []
    for name in names:
        odir = ROOT / "outputs" / name
        original, side = odir / "original_filled.jpg", side_view(odir)
        if not original.exists() or side is None:
            print(f"skipping {name}: run scripts/render_views.py first")
            continue
        step = side.name.split("_")[1]
        top = caption(fit(original, TILE_H), PAINTINGS.get(name, name), at_top=True)
        bottom = caption(fit(side, TILE_H), f"{step} left", at_top=False)
        columns.append((top, bottom))
    if not columns:
        return 1

    pad = 6
    width = sum(max(t.width, b.width) for t, b in columns) + pad * (len(columns) + 1)
    sheet = Image.new("RGB", (width, TILE_H * 2 + pad * 3), "white")
    x = pad
    for top, bottom in columns:
        sheet.paste(top, (x, pad))
        sheet.paste(bottom, (x, TILE_H + pad * 2))
        x += max(top.width, bottom.width) + pad
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)
    print("wrote", out, sheet.size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
