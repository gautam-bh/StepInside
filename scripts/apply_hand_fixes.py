"""Apply hand-set room geometry (configs/hand_fixes.json) and re-detect everything else.

    python scripts/apply_hand_fixes.py                 # every painting in the config
    python scripts/apply_hand_fixes.py st_ursula       # just one

For each painting the vanishing point and back-wall corners (and any deeper
corridor boxes) come from the config. Room-aligned objects, solids, wall
boxes and standing cutouts are then detected automatically inside that
corrected room, exactly as scripts/annotate.py does after its own search.
Writes data/annotations/<name>.json.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tip.annotations import Annotation, RoomObject, save_annotation  # noqa: E402
from tip.auto_annotate import (add_cutouts, add_solids, add_wall_things, downscale,  # noqa: E402
                               find_room_objects, gradients, to_gray)
from tip.cutouts import sam_available  # noqa: E402
from tip.textures import load_image  # noqa: E402

CONFIG = ROOT / "configs" / "hand_fixes.json"


def room_objects(image, vp, rects, max_side=640):
    """find_room_objects on the downscaled image, mapped back to full-res pixels."""
    small, s = downscale(image, max_side)
    gx, gy = gradients(to_gray(small), sigma=1.0)
    to_small = lambda v: (v + 0.5) * s - 0.5  # noqa: E731
    to_full = lambda v: (v + 0.5) / s - 0.5  # noqa: E731
    objs = find_room_objects(gx, gy, tuple(to_small(v) for v in vp), [[to_small(v) for v in r] for r in rects])
    return [RoomObject(f"object{i + 1}", [round(float(to_full(v)), 1) for v in front], round(float(to_full(b)), 1))
            for i, (front, b, _) in enumerate(objs)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="paintings to fix (default: all in the config)")
    a = ap.parse_args()
    fixes = {k: v for k, v in json.loads(CONFIG.read_text()).items() if not k.startswith("_")}
    for name in a.names or fixes:
        fx = fixes[name]
        image_path = ROOT / "data" / "images" / f"{name}.jpg"
        image = load_image(image_path)
        ann = Annotation(image=str(image_path.relative_to(ROOT)), vanishing_point=tuple(fx["vanishing_point"]),
                         back_wall=tuple(fx["back_wall"]), focal_35mm=fx.get("focal_35mm", 26.0),
                         segments=fx.get("segments", []))
        print(f"== {name}: VP {ann.vanishing_point}, back wall {ann.back_wall}, {len(ann.segments)} deeper boxes",
              flush=True)
        ann.objects = room_objects(image, ann.vanishing_point, [ann.back_wall] + ann.segments)
        add_solids(ann, image)
        add_wall_things(ann, image)
        if sam_available():
            add_cutouts(ann, image)
        print(f"   {len(ann.objects)} objects, {len(ann.solids)} solids, {len(ann.reliefs)} wall boxes, "
              f"{len(ann.tubes)} pipes, {len(ann.foreground)} cutouts", flush=True)
        save_annotation(ann, ROOT / "data" / "annotations" / f"{name}.json")


if __name__ == "__main__":
    main()
