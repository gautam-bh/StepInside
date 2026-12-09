"""Score the cutout detector against hand-read boxes of what should be found.

    python scripts/eval_cutouts.py                 # every scene with targets
    python scripts/eval_cutouts.py night_cafe

There is no pixel ground truth for these paintings, so the reference is a
bounding box per object, read off the painting by hand (TARGETS below). For
each target the script reports the best box-IoU over the cutouts the detector
returned, so it measures two things at once: whether the object was found at
all, and whether it was found whole rather than as one brush stroke of it.

Reference caveat: the boxes are my own reading of where each object is. They
are good enough to tell "a chair back" from "a chair" - which is the failure
this benchmark exists for - and not accurate enough to rank two near-identical
answers.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tip.annotations import load_annotation  # noqa: E402
from tip.cutouts import find_cutouts  # noqa: E402
from tip.geometry import build_scene  # noqa: E402
from tip.textures import load_image  # noqa: E402

# scene -> {object name: (x0, y0, x1, y1)} in full-resolution pixels.
TARGETS = {
    "night_cafe": {
        "billiard table": (470, 420, 910, 770),
        "waiter in white": (818, 317, 920, 535),
        "foreground chair": (150, 710, 585, 1009),
        "right chair": (1100, 540, 1279, 790),
        "stove pillar": (133, 471, 266, 667),
        "left drinkers": (0, 350, 290, 540),
    },
    "last_supper": {
        "table": (330, 430, 960, 530),
        "christ": (600, 290, 700, 470),
    },
}


def box_iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenes", nargs="*")
    ap.add_argument("--hit", type=float, default=0.5, help="box-IoU counted as found whole")
    ap.add_argument("--points", type=int, default=None, help="SamAutomaticMaskGenerator points_per_side")
    ap.add_argument("--grow-points", type=int, default=None, help="points spread over a part when growing it")
    ap.add_argument("--grow-wide", type=float, default=None, help="second, wider grow box (x margin as a fraction of the part's width)")
    ap.add_argument("--grow-prefer", choices=["small", "large"], default=None,
                    help="which near-tie answer to take when growing a part")
    ap.add_argument("--stab-tie", type=float, default=None, help="stability band counted as a tie")
    ap.add_argument("--join-gap", type=float, default=None,
                    help="keep a detached piece of the grown mask within this fraction of the image height")
    ap.add_argument("--subtract-beyond", type=float, default=None,
                    help="0 restores the old blanket subtraction of overlapping SAM masks")
    ap.add_argument("--occluded-frac", type=float, default=None,
                    help="fraction of an object's bottom hidden by a nearer one before its depth is corrected (>1 disables)")
    ap.add_argument("--max-cut", type=float, default=None,
                    help="fraction of an object's width that may run off the image bottom")
    ap.add_argument("--saved", action="store_true",
                    help="score the cutouts saved in the annotation instead of re-running the detector")
    a = ap.parse_args()

    names = [n for n in TARGETS if not a.scenes or n in a.scenes]
    scores = []
    for name in names:
        ann = load_annotation(ROOT / "data" / "annotations" / f"{name}.json")
        image = load_image(ann.image)
        if a.saved:
            raw = json.loads((ROOT / "data" / "annotations" / f"{name}.json").read_text())
            boxes = []
            for f in raw.get("foreground", []):
                p = np.array(f["polygon"], float)
                boxes.append((p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()))
        else:
            scene = build_scene(ann, image.shape[1], image.shape[0])
            kw = {k: v for k, v in (("points", a.points), ("grow_points", a.grow_points),
                                    ("grow_wide", a.grow_wide),
                                    ("grow_prefer", a.grow_prefer), ("stab_tie", a.stab_tie),
                                    ("join_gap", a.join_gap), ("subtract_beyond", a.subtract_beyond),
                                    ("occluded_frac", a.occluded_frac), ("max_cut", a.max_cut)) if v is not None}
            cutouts, _ = find_cutouts(image, scene, **kw)
            boxes = []
            for c in cutouts:
                p = np.asarray(c.polygon, float)
                boxes.append((p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()))

        print(f"\n{name}: {len(boxes)} cutouts")
        for obj, tgt in TARGETS[name].items():
            best = max((box_iou(tgt, b) for b in boxes), default=0.0)
            scores.append(best)
            flag = "  found whole" if best >= a.hit else ("  PARTIAL" if best > 0.15 else "  MISSED")
            print(f"  {obj:20s} best box-IoU {best:.2f}{flag}")

    if scores:
        s = np.array(scores)
        print(f"\n{len(s)} targets · mean best box-IoU {s.mean():.3f} · "
              f"{(s >= a.hit).sum()} found whole · {(s <= 0.15).sum()} missed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
