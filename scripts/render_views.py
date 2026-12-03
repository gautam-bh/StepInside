"""Render novel views of a TIP scene to images (for figures and evaluation).

    python scripts/render_views.py data/annotations/hallway.json
    -> outputs/hallway/  one image per viewpoint, holes vs. simple fill,
                         plus a contact sheet and a GIF sweep.

Camera offsets are in meters relative to the input camera:
x = right, y = up, z = forward.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tip import build_scene, load_annotation  # noqa: E402
from tip.render import render_view  # noqa: E402
from tip.textures import extract_textures, load_image, push_pull_fill  # noqa: E402

VIEWS = {
    "original": (0.0, 0.0, 0.0),
    "left_0.3m": (-0.3, 0.0, 0.0),
    "right_0.3m": (0.3, 0.0, 0.0),
    "forward_1.5m": (0.0, 0.0, 1.5),
    "up_0.3m": (0.0, 0.3, 0.0),
    "through_door_9m": (0.0, 0.0, 9.0),
}


def scaled_views(move: float) -> dict:
    """The standard viewpoints, with every offset multiplied by `move`.

    The rooms a painting implies range from a 2 m chamber (the Arnolfini) to a
    26 m hall (Van Gogh's cafe, whose tilted floor puts the horizon almost on
    the wall/floor junction). A 0.3 m step shows nothing in the big ones, so
    the demo step is scaled per scene instead of the geometry being retuned."""
    if move == 1.0:
        return dict(VIEWS)
    out = {}
    for name, pos in VIEWS.items():
        label_m = [p for p in name.split("_") if p.endswith("m")]
        new = tuple(c * move for c in pos)
        if label_m:
            d = max(abs(c) for c in new)
            name = name.replace(label_m[-1], f"{d:.2g}m")
        out[name] = new
    return out


def label(img: Image.Image, text: str) -> Image.Image:
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 8 + 7 * len(text), 20], fill=(0, 0, 0))
    d.text((4, 4), text, fill=(255, 255, 255))
    return img


def to_img(rgb):
    return Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("annotation")
    ap.add_argument("--scale", type=float, default=0.5, help="output resolution relative to input")
    ap.add_argument("--out", help="output dir (default outputs/<annotation name>)")
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--move", type=float, default=1.0,
                    help="scale every camera offset (and the GIF sweep) by this factor")
    a = ap.parse_args()

    ann = load_annotation(a.annotation)
    image = load_image(ann.image)
    h, w = image.shape[:2]
    scene = build_scene(ann, w, h)
    raw = extract_textures(scene, image, [f.polygon for f in ann.foreground])
    box_names = {p.name for p in scene.planes if p.kind in ("box", "lathe")}
    filled = {k: (push_pull_fill(v) if k in box_names else v) for k, v in raw.items()}

    name = Path(a.annotation).stem
    out = Path(a.out or ROOT / "outputs" / name)
    out.mkdir(parents=True, exist_ok=True)

    # A forward view that lands at or past the deepest box sees nothing but
    # holes (a one-room painting has no corridor to walk down), so drop it.
    far = scene.boxes[-1].z1
    views = {k: v for k, v in scaled_views(a.move).items() if v[2] < far * 0.95}

    tiles_holes, tiles_fill = [], []
    for view, pos in views.items():
        rgb_h, hole = render_view(scene, raw, position=pos, scale=a.scale, background=(1.0, 0.0, 1.0))
        rgb_f, _ = render_view(scene, filled, position=pos, scale=a.scale)
        to_img(rgb_h).save(out / f"{view}_holes.jpg", quality=90)
        to_img(rgb_f).save(out / f"{view}_filled.jpg", quality=90)
        print(f"{view:<14} pos={pos}  hole pixels {hole.mean():5.1%}")
        tiles_holes.append(label(to_img(rgb_h), f"{view} (holes magenta)"))
        tiles_fill.append(label(to_img(rgb_f), f"{view} (push-pull fill)"))

    tw, th = tiles_holes[0].size
    sheet = Image.new("RGB", (tw * len(views), th * 2), "white")
    for i, (t1, t2) in enumerate(zip(tiles_holes, tiles_fill)):
        sheet.paste(t1, (i * tw, 0))
        sheet.paste(t2, (i * tw, th))
    sheet.save(out / "contact_sheet.jpg", quality=88)
    print("wrote", out / "contact_sheet.jpg")

    if not a.no_gif:
        frames = []
        n = 24
        for i in range(n):
            ph = 2 * np.pi * i / n
            pos = (0.35 * a.move * np.sin(ph), 0.08 * a.move * np.sin(2 * ph),
                   0.6 * a.move * (1 - np.cos(ph)) / 2)
            rgb, _ = render_view(scene, filled, position=pos, scale=a.scale * 0.6)
            frames.append(to_img(rgb))
        frames[0].save(out / "sweep.gif", save_all=True, append_images=frames[1:], duration=80, loop=0)
        print("wrote", out / "sweep.gif")


if __name__ == "__main__":
    main()
