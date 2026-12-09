"""Give the foreground cutouts of already-built scenes rounded depth, in place
(see tip.export.cutout_bulge), without rebuilding them.

    python scripts/add_bulges.py                 # every scene in scenes/
    python scripts/add_bulges.py scenes/night_cafe
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tip.export import cutout_bulge  # noqa: E402


def add_bulges(scene_dir: Path) -> int:
    path = scene_dir / "scene.json"
    meta = json.loads(path.read_text())
    n = 0
    for p in meta["planes"]:
        if p["kind"] != "foreground":
            continue
        rgba = np.asarray(Image.open(scene_dir / p["texture"]).convert("RGBA"), dtype=np.float32) / 255
        tl, tr = np.array(p["corners"][0]), np.array(p["corners"][1])
        hmap, T = cutout_bulge(rgba[..., 3], float(np.linalg.norm(tr - tl)))
        Image.fromarray(hmap, "L").save(scene_dir / f"{p['name']}_bulge.png", optimize=True)
        p["bulge"] = {"texture": f"{p['name']}_bulge.png", "depth": round(T, 5)}
        n += 1
    path.write_text(json.dumps(meta, indent=2) + "\n")
    return n


if __name__ == "__main__":
    dirs = [Path(a) for a in sys.argv[1:]] or sorted(d for d in (ROOT / "scenes").iterdir() if (d / "scene.json").exists())
    for d in dirs:
        print(f"{d.name}: {add_bulges(d)} cutouts")
