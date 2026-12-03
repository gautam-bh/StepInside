"""Render raw / push-pull / diffusion using identical geometry and camera poses.

python scripts/render_completion.py data/annotations/hallway.json \
    scenes/hallway_diffusion --out outputs/hallway_diffusion
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tip import build_scene, load_annotation
from tip.render import render_view


def read_texture(path):
    return np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32) / 255


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("annotation", type=Path)
    ap.add_argument("scene", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--scale", default=0.35, type=float)
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--move", default=1.0, type=float,
                    help="scale every camera offset (and the sweep) by this factor, as render_views.py does")
    a = ap.parse_args()
    meta = json.loads((a.scene / "scene.json").read_text())
    ann = load_annotation(a.annotation)
    scene = build_scene(ann, meta["width"], meta["height"])
    expected = {p.name for p in scene.planes}
    if expected != {p["name"] for p in meta["planes"]}:
        ap.error("Annotation geometry and exported scene surfaces differ")
    # Guard against silently rendering textures on changed room/camera geometry.
    from tip.export import to_three
    if not np.allclose(scene.principal, meta["principal"]) or not np.isclose(scene.focal, meta["focal"]):
        ap.error("Annotation camera differs from exported scene")
    by_name = {p.name: p for p in scene.planes}
    for p in meta["planes"]:
        if "corners" in p and not np.allclose([to_three(c) for c in by_name[p["name"]].corners], p["corners"]):
            ap.error(f"Geometry changed for {p['name']}")
    modes = ["holes", "simple"] + (["patch"] if any(p.get("texture_patch") for p in meta["planes"]) else []) + ["diffusion"]
    variants = {k: {} for k in modes}
    preserved = {}
    for p in meta["planes"]:
        raw = read_texture(a.scene / p["texture"])
        simple = read_texture(a.scene / p["texture_filled"]) if p.get("texture_filled") else raw
        completed = read_texture(a.scene / p["texture_diffusion"]) if p.get("texture_diffusion") else simple
        patched = read_texture(a.scene / p["texture_patch"]) if p.get("texture_patch") else simple
        textures = dict(holes=raw, simple=simple, patch=patched, diffusion=completed)
        for mode in variants:
            variants[mode][p["name"]] = textures[mode]
        known = raw[..., 3] >= 0.5
        for method in ("patch", "diffusion"):
            if p.get("texture_"+method):
                preserved.setdefault(method, {})[p["name"]] = float(np.max(np.abs(raw[..., :3][known] - textures[method][..., :3][known])))
    m = a.move
    views = [("original", (0, 0, 0)), ("left", (-0.3*m, 0, 0)),
             ("right", (0.3*m, 0, 0)), ("up", (0, 0.3*m, 0))]
    a.out.mkdir(parents=True, exist_ok=True)
    w, h = round(scene.width*a.scale), round(scene.height*a.scale)
    sheet = Image.new("RGB", (len(modes)*w, len(views)*(h+28)), "#151515")
    draw = ImageDraw.Draw(sheet)
    for row, (name, pos) in enumerate(views):
        for col, (mode, textures) in enumerate(variants.items()):
            rgb, _ = render_view(scene, textures, position=pos, scale=a.scale, background=(1, 0, 1))
            image = Image.fromarray(np.round(rgb*255).astype(np.uint8))
            image.save(a.out / f"{name}_{mode}.png")
            sheet.paste(image, (col*w, row*(h+28)+28))
            draw.text((col*w+8, row*(h+28)+8), f"{name} / {mode}", fill="white")
            print("Rendered", name, mode, flush=True)
    sheet.save(a.out / "comparison.jpg", quality=92)
    checks = {"known_texel_max_error": preserved, "completed_surfaces": {k: sorted(v) for k,v in preserved.items()},
              "note": "Pixel-preservation checks, not reconstruction quality metrics. Other surfaces use push-pull."}
    (a.out / "checks.json").write_text(json.dumps(checks, indent=2)+"\n")
    if not a.no_gif:
        frames = []
        for phase in np.linspace(0, 2*np.pi, 24, endpoint=False):
            pos = (0.3*m*np.sin(phase), 0.05*m*np.sin(2*phase), 0.12*m*(1-np.cos(phase)))
            rgb, _ = render_view(scene, variants["diffusion"], position=pos, scale=min(a.scale, 0.25))
            frames.append(Image.fromarray(np.round(rgb*255).astype(np.uint8)))
        frames[0].save(a.out / "diffusion_sweep.gif", save_all=True, append_images=frames[1:], duration=100, loop=0)
    print("Wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
