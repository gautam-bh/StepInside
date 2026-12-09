"""Write a TIP scene to disk for the three.js viewer.

Layout of scenes/<name>/:
    scene.json            geometry and camera (three.js coordinates)
    <plane>.png           RGBA texture, alpha=0 where the photo has no data
    <plane>_filled.png    the same texture with push-pull fill (baseline)
    <plane>_bulge.png     foreground cutouts: how far each part of the cutout
                          bulges out of its billboard (see cutout_bulge)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .geometry import Scene
from .textures import push_pull_fill, to_pil


def to_three(p: np.ndarray) -> list[float]:
    """TIP camera frame (Z forward) to three.js (camera looks down -Z)."""
    return [round(float(p[0]), 5), round(float(p[1]), 5), round(float(-p[2]), 5)]


def cutout_bulge(alpha: np.ndarray, width_m: float, thick: float = 0.35, max_cols: int = 160):
    """Rounded relief for a flat cutout, so it reads as a solid thing with
    some body instead of a sheet of paper.

    Each point of the silhouette bulges out of the billboard (toward the
    camera at the front, away from it at the back) by
        h = T * sqrt(1 - (1 - min(d / T, 1))^2)
    where d is its distance to the silhouette's edge: a quarter circle of
    radius T around the outline and flat inside it, a rounded slab rather
    than a cylinder. T = thick * the cutout's half-width at its thickest
    point, so a figure gets a body and a chair leg, whose d never gets far
    from 0, stays thin.

    Returns (8-bit map of h / T on a grid at most max_cols wide, T in metres)."""
    import cv2

    inside = (alpha > 0.5).astype(np.uint8)
    if not inside.any():
        return np.zeros((2, 2), np.uint8), 0.0
    m_per_px = width_m / alpha.shape[1]
    d = cv2.distanceTransform(np.pad(inside, 1), cv2.DIST_L2, 5)[1:-1, 1:-1] * m_per_px
    T = thick * float(d.max())
    t = np.minimum(d / max(T, 1e-9), 1.0)
    h = np.sqrt(np.clip(1 - (1 - t) ** 2, 0, 1)) * inside
    # Grid for the mesh: the mesh's vertices sample this map.
    cols = min(max_cols, alpha.shape[1])
    rows = max(2, round(cols * alpha.shape[0] / alpha.shape[1]))
    h = cv2.resize(h.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)
    h = cv2.GaussianBlur(h, (0, 0), 0.8)
    return (np.clip(h, 0, 1) * 255 + 0.5).astype(np.uint8), T


def write_scene(scene: Scene, textures: dict, out_dir, image_name: str, source_image=None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    planes = []
    for plane in scene.planes:
        tex = textures[plane.name]
        to_pil(tex).save(out / f"{plane.name}.png", optimize=True)
        entry = {
            "name": plane.name,
            "kind": plane.kind,
            "segment": plane.segment,
            "texture": f"{plane.name}.png",
            "hole_fraction": round(float((tex[..., 3] < 0.5).mean()), 4),
        }
        if plane.kind == "lathe":
            # three.js LatheGeometry input: axis position and (radius, y) profile, bottom to top.
            entry["axis"] = [round(float(plane.ax), 5), round(float(-plane.az), 5)]
            entry["profile"] = [[round(float(r), 5), round(float(y), 5)] for r, y in zip(plane.radius, plane.ys)]
        elif plane.kind == "tube":
            # three.js CylinderGeometry (open ended), turned to lie along -z.
            entry["tube"] = {"center": [round(float(plane.cx), 5), round(float(plane.cy), 5)],
                             "radius": round(float(plane.r), 5),
                             "z": [round(float(-plane.z0), 5), round(float(-plane.z1), 5)]}
        else:
            # Order: top-left, top-right, bottom-right, bottom-left of the texture.
            entry["corners"] = [to_three(c) for c in plane.corners]
        if plane.kind == "foreground":
            from PIL import Image

            hmap, T = cutout_bulge(tex[..., 3], float(np.linalg.norm(plane.corners[1] - plane.corners[0])))
            Image.fromarray(hmap, "L").save(out / f"{plane.name}_bulge.png", optimize=True)
            entry["bulge"] = {"texture": f"{plane.name}_bulge.png", "depth": round(T, 5)}
        if plane.kind in ("box", "lathe", "tube"):
            to_pil(push_pull_fill(tex)).convert("RGB").save(out / f"{plane.name}_filled.jpg", quality=92)
            entry["texture_filled"] = f"{plane.name}_filled.jpg"
        planes.append(entry)

    if source_image is not None:
        to_pil(source_image).save(out / "input.jpg", quality=92)

    meta = {
        "image": image_name,
        "width": scene.width,
        "height": scene.height,
        "focal": scene.focal,
        "principal": list(scene.principal),
        # Room segments in three.js coordinates (z is negative going forward).
        "boxes": [
            {"x": [b.xl, b.xr], "y": [b.yf, b.yc], "z": [-b.z0, -b.z1]} for b in scene.boxes
        ],
        "planes": planes,
    }
    (out / "scene.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out
