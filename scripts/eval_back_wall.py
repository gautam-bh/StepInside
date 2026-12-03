"""Score the automatic back-wall search against the saved annotations.

    python scripts/eval_back_wall.py                 # every annotated scene
    python scripts/eval_back_wall.py last_supper     # just these

Prints the IoU between the rectangle `find_back_wall` returns and the one in
`data/annotations/<scene>.json`, at that annotation's vanishing point, so the
back-wall search is measured on its own rather than through the VP search.

Reference caveat: for the hallway and St Augustine the reference is a real
annotation (hand-made and automatic respectively). For the other paintings the
reference is a *hand estimate* of the room, read off the architecture - good
enough to rank methods against, not ground truth. Nothing in this repo knows
the true geometry of Leonardo's refectory.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tip.auto_annotate import (_lab, _segments, downscale, find_back_wall,  # noqa: E402
                               gradients, stop_votes, to_gray)
from tip.textures import load_image  # noqa: E402


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


# mona_lisa's saved annotation IS the automatic output, kept as the negative
# control, so scoring against it is circular and would always read ~1.0.
CIRCULAR = {"mona_lisa"}


def scenes(names):
    for path in sorted((ROOT / "data" / "annotations").glob("*.json")):
        if names and path.stem not in names:
            continue
        if not names and path.stem in CIRCULAR:
            continue
        ann = json.loads(path.read_text())
        if "back_wall" not in ann or "vanishing_point" not in ann:
            continue
        yield path.stem, ann


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenes", nargs="*")
    ap.add_argument("--max-side", type=int, default=640)
    a = ap.parse_args()

    rows = []
    print(f"{'scene':20s} {'IoU':>6s}  {'found':>28s}  {'reference':>28s}")
    for name, ann in scenes(set(a.scenes)):
        image = load_image(ROOT / ann["image"])
        small, s = downscale(image, a.max_side)
        gx, gy = gradients(to_gray(small), sigma=1.0)
        vp = tuple(v * s for v in ann["vanishing_point"])
        try:
            segs = _segments(image, max_side=1600, min_frac=0.008, margin_deg=1.0)
            stops = stop_votes(segs, ann["vanishing_point"], small.shape[1], small.shape[0], scale=s)
            found, _ = find_back_wall(gx, gy, vp, lab=_lab(small), stops=stops)
        except ValueError as e:
            print(f"{name:20s} {'-':>6s}  {e}")
            continue
        ref = [v * s for v in ann["back_wall"]]
        score = iou(found, ref)
        rows.append(score)
        fmt = lambda r: "[" + ", ".join(f"{v / s:6.0f}" for v in r) + "]"  # noqa: E731
        print(f"{name:20s} {score:6.2f}  {fmt(found):>28s}  {fmt(ref):>28s}")
    if rows:
        print(f"\n{len(rows)} scenes · mean IoU {np.mean(rows):.3f} · "
              f"{sum(r > 0.7 for r in rows)} at IoU > 0.7")
    return 0


if __name__ == "__main__":
    sys.exit(main())
