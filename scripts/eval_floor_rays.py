"""Score the floor/side-wall junction tracer against the saved annotations.

    python scripts/eval_floor_rays.py              # every annotated scene
    python scripts/eval_floor_rays.py hallway      # just these

For each scene and each side, `tip.floor_junction.floor_ray` is run at the
annotation's own vanishing point, and the ray is crossed with the reference
back wall's bottom edge. The error printed is that crossing minus the
reference's own bottom corner on that side, in full-resolution pixels: how far
the junction ray misplaces the back wall's bottom corner.

Same reference caveat as scripts/eval_back_wall.py: for the paintings the
reference is a hand estimate of the room read off the architecture, not ground
truth.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tip.auto_annotate import _lab  # noqa: E402
from tip.floor_junction import corner_on_ray, floor_ray  # noqa: E402
from tip.textures import load_image  # noqa: E402

CIRCULAR = {"mona_lisa"}  # its annotation is the automatic output, see eval_back_wall.py


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenes", nargs="*")
    ap.add_argument("--near", type=float, default=80.0,
                    help="an error this size or smaller counts as found (px)")
    a = ap.parse_args()
    names = set(a.scenes)

    errs = []
    print(f"{'scene':20s} {'side':6s} {'weight':>7s} {'corner x':>9s} {'reference':>10s} {'error':>8s}")
    for path in sorted((ROOT / "data" / "annotations").glob("*.json")):
        if names and path.stem not in names:
            continue
        if not names and path.stem in CIRCULAR:
            continue
        ann = json.loads(path.read_text())
        if "back_wall" not in ann or "vanishing_point" not in ann:
            continue
        lab = _lab(load_image(ROOT / ann["image"]))
        vp, bw = ann["vanishing_point"], ann["back_wall"]
        for side, ref in (("left", bw[0]), ("right", bw[2])):
            theta, weight = floor_ray(lab, vp, side)
            if not np.isfinite(theta) or weight <= 0:
                print(f"{path.stem:20s} {side:6s} {weight:7.2f} {'-':>9s} {ref:10.0f} {'-':>8s}")
                continue
            x = corner_on_ray(vp, theta, bw[3])
            if not np.isfinite(x):
                print(f"{path.stem:20s} {side:6s} {weight:7.2f} {'-':>9s} {ref:10.0f} {'-':>8s}")
                continue
            err = x - ref
            errs.append(abs(err))
            print(f"{path.stem:20s} {side:6s} {weight:7.2f} {x:9.0f} {ref:10.0f} {err:+8.0f}")

    if errs:
        errs = np.array(errs)
        print(f"\n{len(errs)} rays · median |error| {np.median(errs):.0f} px · "
              f"{(errs <= a.near).sum()} within {a.near:.0f} px")
    return 0


if __name__ == "__main__":
    sys.exit(main())
